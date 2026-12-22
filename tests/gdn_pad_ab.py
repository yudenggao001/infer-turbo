"""TP4 GDN output tails. Alternate the copy and direct paths on identical prompts."""

import argparse
import json
import os
from contextlib import nullcontext
from itertools import accumulate, chain, combinations
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch, Delta
from qwen_engine.model import Model
from qwen_engine.rs_prefill import _Half


def cases(prompts, budget=20480):
    # Select by shape only. Both members of the pair have ragged TP tails.
    candidates = [p for p in prompts if 2560 <= len(p) <= budget and len(p) % 4]
    if not candidates:
        raise ValueError("Need a ragged prompt")
    pairs = [
        sorted(pair, key=len)
        for pair in combinations(candidates, 2)
        if len(pair[0]) != len(pair[1]) and sum(map(len, pair)) <= budget
    ]
    if not pairs:
        raise ValueError("Need two ragged prompts within the token budget")
    return [
        ("single", [max(candidates, key=len)]),
        ("packed", max(pairs, key=lambda pair: sum(map(len, pair)))),
    ]


def compare(model, prompts, repeat):
    sizes = list(map(len, prompts))
    rows = list(reversed(range(len(prompts))))
    ids = torch.tensor([list(chain.from_iterable(prompts))], device=model.device, dtype=torch.long)
    ends = torch.tensor(list(accumulate(sizes)), device=model.device, dtype=torch.long) - 1
    norms = {id(layer.post) for layer in model.layers if isinstance(layer.attn, Delta)}
    submit = _Half.submit
    modes = ("copy", "direct")
    samples = {m: [] for m in modes}
    fields = ("hidden", "next_hidden", "top1", "next_top1")

    def run(mode, ref=None, audit=False):
        direct = mode == "direct"
        model.rs_gdn_pad = direct
        current = Batch(
            model.layout,
            ids,
            rows,
            [0] * len(rows),
            prefill=True,
            lengths=sizes if len(sizes) > 1 else None,
        )
        errors = []
        count = volume = 0

        def traced(h, data, norm, following=None):
            nonlocal count, volume
            submit(h, data, norm, following)
            if id(norm) in norms and h.pad:
                n = h.batch.ids.numel()
                buf = h.partial
                count += 1
                volume += n * buf.size(1) * buf.element_size()
                invalid = (data.data_ptr() == buf.data_ptr()) != direct
                invalid |= data.numel() != (n + (h.pad if direct else 0)) * buf.size(1)
                bad = (buf[n:].view(torch.int16) != buf[n - 1 : n].view(torch.int16)).any()
                errors.append(bad.int() + int(invalid))

        with patch.object(_Half, "submit", traced) if audit else nullcontext():
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter()
            hidden = model.forward(current)
            torch.npu.synchronize()
            elapsed = torch.tensor([(perf_counter() - start) * 1000], device=model.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if audit:
            failed = torch.tensor([int(not count)], device=model.device, dtype=torch.int32)
            if errors:
                failed += torch.stack(errors).sum().int()
            dist.all_reduce(failed)
            if failed.item():
                raise AssertionError("Expected direct RS input and exact tail replicas")
        if hidden.shape[:2] != ids.shape:
            raise AssertionError("TP padding escaped from RS")
        top = model.top1(hidden.index_select(1, ends).transpose(0, 1).contiguous())
        feed = top if ref is None else ref[2]
        nxt = model.forward(Batch(model.layout, feed, rows, sizes))
        outputs = (hidden, nxt, top, model.top1(nxt))
        if ref is not None:
            bad = torch.stack(
                [
                    (a.view(torch.int16) != b.view(torch.int16)).any().int()
                    if a.dtype == torch.bfloat16
                    else (a != b).any().int()
                    for a, b in zip(outputs, ref, strict=True)
                ]
            )
            bad[0] += (~torch.isfinite(hidden)).any().int()
            bad[1] += (~torch.isfinite(nxt)).any().int()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.any().item():
                raise AssertionError(
                    f"{mode} failed {dict(zip(fields, bad.tolist(), strict=True))}"
                )
        return elapsed.item(), outputs, count, volume

    _, reference, count, volume = run("copy", audit=True)
    _, _, direct_count, direct_volume = run("direct", reference, audit=True)
    if (count, volume) != (direct_count, direct_volume):
        raise AssertionError("Inconsistent eligible projections")
    for turn in range(repeat):
        for mode in modes if turn % 2 == 0 else reversed(modes):
            samples[mode].append(run(mode, reference)[0])
    ms = {k: median(v) for k, v in samples.items()}
    return {
        "layers": len(model.layers),
        "eliminated_cats": count,
        "avoided_copy_mib": volume / 2**20,
        "samples_ms": samples,
        "median_ms": ms,
        "prefill_saving_pct": 100 * (1 - ms["direct"] / ms["copy"]),
        "bitwise_match": dict.fromkeys(fields, True),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--mtp", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 20 or not 0 <= args.layers <= 64:
        parser.error("Invalid repeats or layer limit")
    with (args.inputs / "longbench24.jsonl").open(encoding="utf8") as f:
        workload = cases([json.loads(line)["prompt"] for line in f])
    os.environ.update(
        HCCL_DETERMINISTIC="strict",
        QWEN_W8A8_PACKED="1",
        QWEN_OVERLAP_MIN_TOKENS="4096",
        QWEN_OVERLAP_SERIAL="0",
        QWEN_OVERLAP_TILE="1",
        QWEN_PREFILL_QUANT="1",
        QWEN_RS_PREFILL="1",
        QWEN_RS_GATE_PAD="1",
        QWEN_RS_DOWN_PAD="1",
        QWEN_RS_GDN_PAD="0",
        QWEN_GATE16="div",
        QWEN_QKV17="1",
        QWEN_GDN_FRESH="1",
        QWEN_P2P_PREFILL="0",
    )
    os.environ.setdefault("QWEN_RS_WINDOW", "16384")
    os.environ.setdefault("QWEN_RS_ORDER", "stagger")
    os.environ.setdefault("QWEN_GDN_GROUP_TOKENS", "10240")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Requires TP4")
        model = Model(
            args.model,
            device=device,
            slots=4,
            max_length=20481,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            kv_tokens=4 * 20992,
            gdn_backend="infer_ops",
            draft=args.mtp,
        )
        if args.layers:
            model.layers = model.layers[: args.layers]
        table = model.layout.blocks
        table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 4).T)
        for name, prompts in workload:
            result = compare(model, prompts, args.repeat)
            if not model.rank:
                print(json.dumps({"case": name, **result}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
