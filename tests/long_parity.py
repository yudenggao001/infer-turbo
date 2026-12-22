"""Audit long greedy outputs, with and without speculative acceptance.

Replay the flagged inputs of an earlier candidate round plus controls.
Only aggregate counts and mismatch positions are emitted. No changes
to the production scheduler, decoding configuration or archived results.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import read_inputs
from qwen_engine.graphs import DecodeGraph, capture
from qwen_engine.model import Model, Runner


def cases(args):
    name = getattr(args, "case", "S1")
    digest, rows = read_inputs(args.inputs, name)
    data = json.loads(args.candidate.read_bytes())["cases"][name]
    measured = data["rounds"][0]["samples"]
    assert digest == data["data_sha256"]
    pairs = list(zip(rows, measured, strict=True))
    assert all(a["id"] == b["id"] for a, b in pairs)
    offset = getattr(args, "offset", 0)
    if offset < 0 or not 1 <= args.batch <= 8 or offset + args.batch > len(pairs):
        raise ValueError(f"Invalid {name} audit slice")
    by_alert = sorted(pairs, key=lambda item: not item[1]["repetitive"])
    return by_alert[offset : offset + args.batch]


def run_prefill(runner, inputs, budget):
    """Exercise the scheduler's rectangular equal-length prompt splits."""
    if not budget:
        return [runner.prefill([i], ids, [0])[0] for i, ids in enumerate(inputs)]
    rows = list(range(len(inputs)))
    width, rem = divmod(budget, len(rows))
    length = inputs[0].size(1)
    if (
        rem
        or width <= 0
        or width % 128
        or length % width
        or any(ids.shape != (1, length) for ids in inputs)
    ):
        raise ValueError("Use equal prompts and complete 128-token tiles dividing their length")
    ids = torch.cat(inputs)
    for start in range(0, length, width):
        stop = start + width
        tail = ids[:, stop : stop + 1].contiguous() if stop < length else None
        result = runner.prefill(rows, ids[:, start:stop].contiguous(), [start] * len(rows), tail)
        if (result is None) != (tail is not None):
            raise ValueError("Expected output only at the prompt boundary")
    return result


def single(model, n):
    # Use the real non-MTP decode branch. Keep the model's existing
    # physical cache assignments; each ordinary step reads and replaces
    # the base page of each row. No speculative GDN lookup or acceptance.
    torch.npu.synchronize()
    s, u = torch.npu.Stream(), torch.npu.Stream()
    with (
        torch.npu.stream(s),
        patch.object(model, "draft", 0),
        patch.object(model.layout, "draft", 0),
    ):
        g = DecodeGraph(model, "target", n, 1, s, u)
        assert g.b.pages.ndim == 1 and g.b.accepted is None
    torch.npu.synchronize()
    return g


def repeat(ids):
    return max(Counter(ids).values()) / len(ids)


@torch.inference_mode()
def run(args, device):
    groups = slices(args)
    n = len(groups[0])
    model = Model(
        args.model,
        device=device,
        slots=8,
        max_length=75808,
        kv_tokens=147456,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    capture(model, list(range(1, n + 1)))
    g = single(model, n)
    # A numeric discrepancy does not invalidate the independent prefill
    # of a later group. Report the entire requested scope, then fail.
    compare_all(args, device, model, g, groups)


def compare_all(args, device, model, graph, groups):
    total = 0
    for selected in groups:
        total += compare_group(args, device, model, graph, selected)
    if total:
        raise AssertionError(f"Long decode differed from single-step target at {total} positions")


def slices(args):
    from copy import copy

    if args.groups < 1 or args.groups * args.batch > 64:
        raise ValueError("Expected between 1 and 64 audit requests")
    part = copy(args)
    groups = []
    for i in range(args.groups):
        part.offset = args.offset + i * args.batch
        groups.append(cases(part))
    return groups


def compare_group(args, device, model, g, selected):
    n = len(selected)
    inputs = [torch.tensor([x["prompt"]], device=device) for x, _ in selected]
    length = inputs[0].size(1)
    stride = (length + args.tokens + 127 + 2 * model.draft) // 128
    assert stride * n <= model.layout.num_blocks
    model.layout.blocks.zero_()
    table = model.layout.blocks[:n, :stride]
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).reshape(n, stride))
    rows = list(range(n))

    def prefill(runner):
        return run_prefill(runner, inputs, args.prefill_budget)

    r = Runner(model)
    sequences = prefill(r)
    steps = 0
    while min(map(len, sequences)) < args.tokens:
        active = [i for i, x in enumerate(sequences) if len(x) < args.tokens]
        packets = r.decode(active)
        for i, src in zip(active, packets, strict=True):
            sequences[i].extend(src)
        steps += 1
        if steps % 256 == 0 and not model.rank:
            print("speculative", steps, min(map(len, sequences)), flush=True)
    sequences = [x[: args.tokens] for x in sequences]
    digest = [hashlib.sha256(json.dumps(x).encode()).hexdigest() for x in sequences]
    if not model.rank:
        print(
            json.dumps(
                {
                    "spec_steps": steps,
                    "prefill_budget": args.prefill_budget,
                    "old_alerts": [x["repetitive"] for _, x in selected],
                    "full_sequence_matches": [
                        h == x["output_sha256"] for h, (_, x) in zip(digest, selected, strict=True)
                    ]
                    if args.tokens == selected[0][0]["max_tokens"]
                    else None,
                    "max_token_share": [repeat(x) for x in sequences],
                }
            ),
            flush=True,
        )
    fresh = Runner(model)
    reference = prefill(fresh)
    pending = torch.zeros((model.layout.slots, 1), device=device, dtype=torch.long)
    ref = torch.tensor(sequences, device=device).T.contiguous()
    counts = [1] * n
    for j in range(args.tokens - 1):
        # Compare each output at the same accepted prefix even if an
        # earlier argmax disagrees. Keep all mismatches in the report.
        pending[:n, 0].copy_(ref[j])
        b = g.inputs.stage(pending, rows, [length + j] * n, counts)
        _, predicted = g.replay(b)
        for dst, v in zip(reference, predicted.flatten().tolist(), strict=True):
            dst.append(v)
        if (j + 1) % 1024 == 0 and not model.rank:
            print("single", j + 1, flush=True)
    bad = [
        [i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b]
        for x, y in zip(sequences, reference, strict=True)
    ]
    total = sum(map(len, bad))
    if not model.rank:
        print(
            json.dumps(
                {
                    "positions": args.tokens * n,
                    "mismatches": total,
                    "per_row": list(map(len, bad)),
                    "first_indices": [x[:8] for x in bad],
                    "teacher_forced_max_token_share": [repeat(x) for x in reference],
                }
            ),
            flush=True,
        )
    return total


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--groups", type=int, default=1, help="Consecutive batches on one model")
    parser.add_argument("--case", choices=["S1", "S2", "S5"], default="S1")
    parser.add_argument("--mtp", type=int, choices=[7, 15, 31], default=15)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--prefill-budget", type=int, default=0)
    args = parser.parse_args()
    limit = 8192 if args.case == "S1" else 300
    if args.tokens is None:
        args.tokens = limit
    if args.case != "S1" and args.batch > 4:
        parser.error("20K audit batches must fit the 147456-token KV pool")
    assert 1 <= args.tokens <= limit and os.getenv("QWEN_GRAPH_INPUTS") == "1"
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
