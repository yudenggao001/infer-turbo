"""DSpark verification replay against the one-column target. No timing."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from tests.long_parity import single


def exercise(m, case, n, limit, folder, offset):
    _, inputs = read_inputs(folder, case)
    prompt = [x["prompt"] for x in inputs[offset : offset + n]]
    assert len(prompt) == n
    size = [len(x) for x in prompt]
    rows = list(range(n))
    start = 0
    for row, l in enumerate(size):
        pages = (l + limit + 2 * m.draft + m.layout.block - 1) // m.layout.block
        m.layout.blocks[row, :pages] = torch.arange(
            start, start + pages, device=m.device, dtype=torch.int32
        )
        start += pages

    def prime(r):
        return [
            r.prefill([i], torch.tensor([x], device=m.device), [0])[0] for i, x in enumerate(prompt)
        ]

    r = Runner(m)
    seq = prime(r)
    counts = []
    while min(map(len, seq)) < limit:
        active = [i for i, x in enumerate(seq) if len(x) < limit]
        for i, part in zip(active, r.decode(active), strict=True):
            seq[i].extend(part)
            counts.append(len(part))
    fixed = [x[:limit] for x in seq]
    with patch.object(m, "dspark", None):
        g = single(m, n)
    ref = prime(Runner(m))
    pending = torch.zeros((m.layout.slots, 1), device=m.device, dtype=torch.long)
    tokens = torch.tensor(fixed, device=m.device).T.contiguous()
    for j in range(limit - 1):
        pending[:n, 0].copy_(tokens[j])
        b = g.inputs.stage(pending, rows, [l + j for l in size], [1] * n)
        _, pred = g.replay(b)
        for y, t in zip(ref, pred.flatten().tolist(), strict=True):
            y.append(t)
    if getattr(m.dspark, "ops", None) is not None and m.dspark.gen[1].item():
        raise RuntimeError("DSpark Markov communication error")
    bad = [(i, j) for i in rows for j in range(limit) if ref[i][j] != fixed[i][j]]
    if not m.rank:
        print(
            "AUDIT",
            json.dumps(
                {
                    "case": case,
                    "offset": offset,
                    "batch": n,
                    "positions": n * limit,
                    "mismatches": len(bad),
                    "first": bad[:4],
                    "packets": len(counts),
                    "accepted": sum(counts),
                    "longest": max(counts),
                }
            ),
            flush=True,
        )
    assert not bad and max(counts) > 1


@torch.inference_mode()
def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dspark", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["smoke", "S1", "S2", "S3", "S4", "S5"], required=True)
    p.add_argument("--groups", type=int, default=1)
    p.add_argument(
        "--candidate", type=Path, help="S1 HTTP results for full 8192-token replay per group"
    )
    args = p.parse_args()
    if args.candidate and (args.case != "S1" or args.groups > 8):
        p.error("Full replay requires S1 and at most eight groups")
    if args.groups < 1 or os.getenv("QWEN_GRAPH_INPUTS") != "1":
        p.error("Use positive --groups and the matching graph-input profile")
    scenarios = json.loads(
        (Path(__file__).resolve().parents[1] / "profiles/910b4-tp4-dspark.json").read_bytes()
    )["scenarios"]
    case = "S4" if args.case == "smoke" else args.case
    flags = scenarios[case]["serve_args"]

    def number(flag):
        return int(flags[flags.index(flag) + 1])

    sizes = {"S1": (8, 512), "S2": (4, 300), "S3": (8, 128), "S4": (8, 64), "S5": (1, 300)}
    samples = [("S3", 8, 128), ("S4", 4, 64), ("S1", 2, 128), ("S2", 2, 80), ("S5", 1, 80)]
    if args.case != "smoke":
        samples = [(case, *sizes[case])]
    device = "npu:" + os.environ["LOCAL_RANK"]
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        m = Model(
            args.model,
            device=device,
            slots=number("--slots"),
            max_length=number("--max-length"),
            kv_tokens=number("--kv-tokens"),
            draft=number("--dspark-tokens"),
            dspark=args.dspark,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            gdn_backend="infer_ops",
        )
        capture(m, list(range(1, number("--slots") + 1)))
        if args.candidate:
            from tests.long_parity import compare_group, slices

            args.batch, args.tokens, args.offset, args.prefill_budget = 8, 8192, 0, 0
            with patch.object(m, "dspark", None):
                graph = single(m, args.batch)
            for group in slices(args):
                if compare_group(args, device, m, graph, group):
                    raise AssertionError("S1 diverged from same-prefix single-column target")
            return
        for name, n, limit in samples:
            for i in range(args.groups):
                exercise(m, name, n, limit, args.inputs, i * n)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
