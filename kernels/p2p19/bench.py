# SPDX-License-Identifier: Apache-2.0
"""TP4 BF16 P2P microbenchmark for 910B4. No vLLM or model invocation."""

import argparse
import json
from statistics import median

import torch
import torch.distributed as dist
from p2p19 import MAX_CORES, Bound, H


def mismatch(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError((a.shape, b.shape, a.dtype, b.dtype))
    dt = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    return (a.contiguous().view(dt) != b.contiguous().view(dt)).sum()


def check_ring(rings, before=None, expected=None):
    flags = rings.gen.view(MAX_CORES, 8)[:, :2].contiguous()
    root = flags.clone()
    dist.broadcast(root, 0)
    invalid = (flags != root).any() | (flags[:, 1] != 0).any()
    if before is not None:
        delta = flags[:, 0] - before
        invalid |= (delta < 0).any() | (delta.sum() != expected)
    status = invalid.int().reshape(1)
    dist.all_reduce(status)
    if status.item():
        raise RuntimeError("Ring generation, sticky error or rank discrepancy")
    return flags[:, 0].clone()


def verify(bound, reference, actual, shard):
    import torch_npu

    counts = []
    for (h, r), (y, res) in zip(reference, actual, strict=True):
        q, s = torch_npu.npu_dynamic_quant(h, dst_type=torch.int8)
        q2, s2 = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
        leader = y.clone()
        dist.broadcast(leader, 0)
        counts.append(
            torch.stack(
                [
                    mismatch(h, y),
                    mismatch(bound.local(r) if shard else r, res),
                    mismatch(q, q2),
                    mismatch(s, s2),
                    mismatch(leader, y),
                ]
            )
        )
    totals = torch.stack(counts).sum(0)
    dist.all_reduce(totals, op=dist.ReduceOp.MAX)
    return totals.tolist()


def capture(fn):
    dist.barrier()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        output = fn()

    def replay():
        graph.replay()
        return output

    return replay


def measure(args, operations, bound, m):
    keys = list(operations)
    samples = {k: [] for k in keys}
    for fn in operations.values():
        for _ in range(3):
            fn()
    for turn in range(args.rounds):
        offset = turn % len(keys)
        for key in keys[offset:] + keys[:offset]:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            before = check_ring(bound.rings)
            dist.barrier()
            torch.npu.synchronize()
            start.record()
            for _ in range(args.iters):
                operations[key]()
            end.record()
            end.synchronize()
            us = 1000 * start.elapsed_time(end) / (args.iters * args.chain)
            peak = torch.tensor([us], device=bound.rings.ipc.device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            samples[key].append(peak.item())
            check_ring(bound.rings, before, advances(key, m, args.chain * args.iters))
    values = {k: median(v) for k, v in samples.items()}
    return {
        "samples_us": samples,
        "median_us": values,
        "saved_128_ms": {
            k: (values["base"] - v) * 128 / 1000 for k, v in values.items() if k != "base"
        },
    }


def advances(mode, m, count):
    return (m // 2 if mode == "shard" else m) * count


def trial(args, bound, m):
    rings = bound.rings
    device = rings.ipc.device
    data = torch.empty((args.chain, m, H), dtype=torch.bfloat16, device=device)
    residual = torch.empty_like(data[0])
    gamma = torch.empty((args.chain, H), dtype=torch.bfloat16, device=device)
    eps = 1e-6

    def refill(index):
        rng = torch.Generator().manual_seed(5190 + index)
        gamma.copy_(1 + torch.randn(gamma.shape, generator=rng) * 0.2)
        res = torch.randn(residual.shape, generator=rng)
        rng.manual_seed(9381 + index * 4 + bound.rank)
        x = torch.randn(data.shape, generator=rng)
        # Identical residual across ranks, independent partial projections.
        # Include zeros and cancellation values that expose an order change.
        if index % 3 == 1:
            x[:, 0].zero_()
            res[0].zero_()
        if index % 3 == 2:
            x[:, -1, ::3] = [2**20, 0.03125, -(2**20), 1][bound.rank]
            res[-1, ::3] = 0
        data.copy_(x)
        residual.copy_(res)

    def execute(mode):
        shard = mode == "shard"
        r = bound.local(residual) if shard else residual
        output = []
        for i in range(args.chain):
            if mode == "base":
                h, r = rings.ops.p2p_ar_rmsnorm(
                    data[i], r, gamma[i], rings.ipc, rings.gen, eps, 0.0
                )
            else:
                h, r = bound.call(data[i], r, gamma[i], eps, shard=shard)
            output.append((h, r))
        return output

    refill(0)
    ops = {key: (lambda k=key: execute(k)) for key in ("base", *args.modes)}
    columns = [
        "hidden_bf16",
        "residual_bf16",
        "codes_int8",
        "scale_fp32",
        "rank_hidden",
    ]
    maxima = {key: [0] * len(columns) for key in ops}

    def check(key, fn, ref):
        before = check_ring(rings)
        got = fn()
        check_ring(rings, before, advances(key, m, args.chain))
        diff = verify(bound, ref, got, key == "shard")
        maxima[key] = list(map(max, maxima[key], diff))
        if any(diff):
            raise AssertionError(f"T={m} mode={key}: {dict(zip(columns, diff))}")

    # Every eager and captured implementation shares the SAME live ring.
    # Do not reset counters between modes, replays, input updates or T changes.
    ref = execute("base")
    for key, fn in ops.items():
        check(key, fn, ref)
    if args.graph:
        ops = {key: capture(fn) for key, fn in ops.items()}
    for i in range(1, args.inputs + 1):
        refill(i)
        ref = execute("base")
        for key, fn in ops.items():
            check(key, fn, ref)
    timings = measure(args, ops, bound, m)
    refill(args.inputs + 1)
    ref = execute("base")
    for key, fn in ops.items():
        check(key, fn, ref)
    if not bound.rank:
        print(
            json.dumps(
                {
                    "rows": m,
                    "graph": args.graph,
                    "chain": args.chain,
                    "diff_columns": columns,
                    "max_differences": maxima,
                    **timings,
                }
            ),
            flush=True,
        )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", type=int, default=[32, 64, 96, 128])
    p.add_argument("--modes", nargs="+", choices=["direct", "shard"], default=["direct", "shard"])
    p.add_argument("--chain", type=int, default=8)
    p.add_argument("--inputs", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    args = p.parse_args(argv)
    if min(args.inputs, args.chain, args.iters, args.rounds) <= 0:
        p.error("All counts must be positive")
    if any(not 4 <= t <= 160 or t % 4 for t in args.rows):
        p.error("Rows must be divisible by four in [4,160]")
    if len(args.modes) != len(set(args.modes)):
        p.error("Duplicate modes")
    return args


@torch.inference_mode()
def main():
    import os

    import torch_npu  # noqa: F401

    from qwen_engine.p2p import _rings

    args = parse()
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 4:
        raise ValueError("Requires single-node TP4")
    torch.set_num_threads(2)
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Requires TP4")
        rings = _rings(dist.get_rank(), device)
        bound = Bound(rings)
        torch.npu.synchronize()
        with torch.npu.stream(torch.npu.Stream()):
            for m in args.rows:
                trial(args, bound, m)
            torch.npu.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
