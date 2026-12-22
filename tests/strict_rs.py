# SPDX-License-Identifier: Apache-2.0
"""Identify TP4 strict BF16 ReduceScatter arithmetic per destination element.
Synthetic data only. No model or custom extension required.
"""

import argparse
import itertools
import json
import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

H = 5120
# Rank-major triples. Each column is one collective. Each set separates
# the 26 classes below. Dyadic scaling preserves the rounding witnesses.
PROBES = {
    "down": [[984, -704, -968], [-370, 62, 632], [-836, -113, 73], [75, 512, -732]],
    "gdn": [[254, -434, -54], [-988, -704, -222], [-127, 996, -22], [808, 49, 880]],
    "o": [[864, -266, -600], [-231, -928, -118], [-948, 988, 151], [302, -43, 708]],
}
K = {"down": 4352, "gdn": 1536, "o": 1536}
TYPES = {"down": "W8A8", "gdn": "BF16", "o": "W8A8"}


def trees(x):
    """R = BF16 RNE. All unrounded adds here are exact sums in FP32."""

    def R(v):
        return v.bfloat16().float()

    out = {"F": R(sum(x))}
    for a, b, c, d in itertools.permutations(range(4)):
        if b < a:
            continue
        ab = R(x[a] + x[b])
        out[f"L{a}{b}{c}{d}"] = R(R(ab + x[c]) + x[d])
        if c < d:
            out[f"P{a}{b}"] = R(ab + (x[c] + x[d]))
            if a == 0:
                out[f"B{a}{b}{c}{d}"] = R(ab + R(x[c] + x[d]))
        if b < c:
            out[f"T{a}{b}{c}"] = R(R(x[a] + x[b] + x[c]) + x[d])
    return {k: v.bfloat16() for k, v in out.items()}


def bits(x):
    return x.contiguous().view(torch.int16).numpy().view(np.uint16)


def pack(values):
    code = 0
    for shift, value in enumerate(values):
        code |= int(value) << (16 * shift)
    return code


def labels(kind):
    x = torch.tensor(PROBES[kind], dtype=torch.float32) / 256
    assert torch.equal(x, x.bfloat16().float())
    codes = {pack(bits(v)): key for key, v in trees(x).items()}
    if len(codes) != 26:
        raise AssertionError("ambiguous witnesses")
    return x, codes


def relative(key, rank):
    if key.startswith("?") or key == "F":
        return key
    a = [(int(c) - rank) % 4 for c in key[1:]]
    if key[0] == "B":
        left, right = sorted([sorted(a[:2]), sorted(a[2:])])
        a = left + right
    elif key[0] == "L":
        a = sorted(a[:2]) + a[2:]
    else:
        a.sort()
    return key[0] + "".join(map(str, a))


def summarize(code, book, rank):
    """Detect boundaries even inside a row. Report local flat element offsets."""
    flat = code.ravel()
    changed = flat[1:] != flat[:-1]
    count = int(changed.sum()) + 1
    if count == 1:
        unique, sizes = [int(flat[0])], [flat.size]
        marks = [0]
    else:
        unique, sizes = np.unique(flat, return_counts=True)
        marks = [0, *(np.flatnonzero(changed)[:15] + 1)]

    def name(k):
        return book.get(int(k), f"?{int(k):012x}")

    dist_counts = {name(k): int(n) for k, n in zip(unique, sizes)}
    fields = {
        "absolute": dist_counts,
        "owner_relative": {relative(k, rank): n for k, n in dist_counts.items()},
        "runs": count,
        "unknown_elements": sum(n for k, n in dist_counts.items() if k.startswith("?")),
    }
    if count > 1:
        fields["first_starts"] = [[int(i), name(flat[i])] for i in marks]
        fields["first_stride_gcd"] = int(np.gcd.reduce(np.diff(marks)))
    return fields


def audit(code, book, actual, expected, active):
    bad = 0
    recognized = 0
    for k, label in book.items():
        if label not in active:
            continue
        selection = code == k
        recognized += int(selection.sum())
        bad += int((selection & (actual != bits(expected[label]))).sum())
    return bad + code.size - recognized


def emit(**obj):
    print(json.dumps(obj, separators=(",", ":")), flush=True)


def run_one(m, kind, rep, rank, device, args):
    x, book = labels(kind)
    rows = m // 4
    src = torch.empty((m, H), dtype=torch.bfloat16, device=device)
    dst = src.new_empty((rows, H))

    def collect():
        dist.reduce_scatter_tensor(dst, src, op=dist.ReduceOp.SUM, async_op=True).wait()
        return bits(dst.cpu())

    code = np.zeros((rows, H), dtype=np.uint64)
    for j in range(3):
        src.fill_(float(x[rank, j]))
        observed = collect()
        code.view(np.uint16).reshape(rows, H, 4)[:, :, j] = observed
    info = summarize(code, book, rank)
    if not args.no_check:
        # Independent signs and magnitudes for every feature. The short
        # pattern repeats exactly at each destination shard boundary.
        idx = list(PROBES).index(kind)
        rng = torch.Generator().manual_seed(202019 + m + 17 * rep + idx)
        block = 4 if rows % 4 == 0 else 1
        test = torch.randint(-2048, 2049, (4, block, H), generator=rng).bfloat16().float() / 512
        src.copy_(test[rank].bfloat16().to(device).repeat(m // block, 1))
        actual = collect().reshape(-1, H * block)
        expected = trees(test.reshape(4, -1))
        info["audit_bad"] = audit(
            code.reshape(-1, H * block), book, actual, expected, info["absolute"]
        )
    emit(kind=kind, rows=m, rank=rank, rep=rep, **info)
    return int(bool(info["unknown_elements"] or info.get("audit_bad", 0)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[2048, 4096, 5120, 8192, 10240])
    p.add_argument("--kinds", choices=list(PROBES), nargs="+", default=list(PROBES))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--no-check", action="store_true")
    args = p.parse_args()
    if args.repeat < 1 or not all(4 <= m <= 32768 and m % 4 == 0 for m in args.rows):
        p.error("Use positive repeats and a TP-aligned row count up to 32768")
    if (
        int(os.environ.get("WORLD_SIZE", "-1")) != 4
        or int(os.environ.get("LOCAL_WORLD_SIZE", "4")) != 4
    ):
        p.error("Use one node with four torchrun ranks")
    if os.environ.setdefault("HCCL_DETERMINISTIC", "strict") != "strict":
        p.error("Set HCCL_DETERMINISTIC=strict")
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=300))
    try:
        if rank != dist.get_rank():
            raise RuntimeError("Expected local rank == global rank")
        if not rank:
            emit(
                phase="setup",
                rows=args.rows,
                repeat=args.repeat,
                input="synthetic_BF16",
                projections={k: [TYPES[k], K[k], H] for k in args.kinds},
                classes=26,
                audit=not args.no_check,
                mode="strict",
            )
        failures = 0
        for rep in range(args.repeat):
            for m in args.rows:
                for kind in args.kinds:
                    failures += run_one(m, kind, rep, rank, device, args)
        status = torch.tensor([failures], device=device, dtype=torch.int32)
        dist.all_reduce(status)
        if not rank:
            emit(
                phase="summary",
                failed_rank_cases=int(status.item()),
                rank_cases=args.repeat * len(args.rows) * len(args.kinds) * 4,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
