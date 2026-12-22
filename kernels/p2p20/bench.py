# SPDX-License-Identifier: Apache-2.0
"""Paired TP4 P2P19 plus native dynamic quant vs P2P20. No model or vLLM."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import p2p20
import torch
import torch.distributed as dist

H = 5120
MAX_CORES = 48
COLUMNS = ["bf16", "residual", "codes", "scale", "rank_codes", "rank_scale", "gate18"]


def is_quant(layout, i):
    # One four-layer Qwen block has three GDN layers and one full attention.
    # Its eight reductions are MLP, GDN, MLP, GDN, MLP, QKV, MLP, GDN/norm.
    return layout == "pure" or i % 8 in (0, 2, 4, 5, 6)


def mismatch(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError((a.shape, b.shape, a.dtype, b.dtype))
    dt = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    return (a.contiguous().view(dt) != b.contiguous().view(dt)).sum()


def check_ring(rings, before=None, m=None, count=None):
    flags = rings.gen.view(MAX_CORES, 8)[:, :2].contiguous()
    leader = flags.clone()
    dist.broadcast(leader, 0)
    invalid = (flags != leader).any() | (flags[:, 1] != 0).any()
    if before is not None:
        delta = flags[:, 0] - before
        invalid |= (delta[: m // 4] != 2 * count).any() | (delta[m // 4 :] != 0).any()
    status = invalid.int().reshape(1)
    dist.all_reduce(status)
    if status.item():
        raise RuntimeError("Ring generation, sticky error or rank discrepancy")
    return flags[:, 0].clone()


def gate18_check(ring, m):
    if m > 32:
        raise ValueError("Gate18 requires T <= 32")
    import gate18
    from infer_ops.ops.quant import pack_w8a8_weight

    rng = torch.Generator().manual_seed(1841 + ring.rank)
    device = ring.rings.ipc.device
    codes = torch.randint(-127, 128, (8704, 5120), dtype=torch.int8, generator=rng)
    weight = pack_w8a8_weight(codes.to(device))
    scale = (0.002 + 0.002 * torch.rand(8704, generator=rng)).bfloat16().to(device)
    launch = gate18.prepare()

    def project(q, s):
        return launch(q, weight, scale, s.reshape(-1), 0, 17)

    return project


def verify(reference, outputs, gate):
    checks = []
    for i, (expected, got) in enumerate(zip(reference, outputs, strict=True)):
        h, r, q, s = expected
        act, res, codes, step = got
        zero = r.new_zeros((), dtype=torch.int64)
        hidden_diff = mismatch(h, act) if act is not None else zero
        diff = [hidden_diff, mismatch(r, res)]
        if q is None:
            diff.extend([zero] * 5)
        else:
            cq, cs = codes.clone(), step.clone()
            dist.broadcast(cq, 0)
            dist.broadcast(cs, 0)
            diff.extend(
                [
                    mismatch(q, codes),
                    mismatch(s, step),
                    mismatch(cq, codes),
                    mismatch(cs, step),
                ]
            )
            diff.append(mismatch(gate(q, s), gate(codes, step)) if gate and not i else zero)
        checks.append(torch.stack(diff))
    totals = torch.stack(checks).sum(0)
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


def measure(args, operations, rings, m, layout):
    samples = {k: [] for k in operations}
    for fn in operations.values():
        for _ in range(3):
            fn()
    for turn in range(args.rounds):
        order = list(operations)
        for key in order if turn % 2 == 0 else reversed(order):
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            before = check_ring(rings)
            dist.barrier()
            torch.npu.synchronize()
            start.record()
            for _ in range(args.iters):
                operations[key]()
            end.record()
            end.synchronize()
            us = 1000 * start.elapsed_time(end) / (args.iters * args.chain)
            peak = torch.tensor([us], device=rings.ipc.device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            samples[key].append(peak.item())
            check_ring(rings, before, m, args.chain * args.iters)
    values = {k: median(v) for k, v in samples.items()}
    calls = sum(is_quant(layout, i) for i in range(args.chain))
    saved = (values["base"] - values["candidate"]) * args.chain / calls
    return {
        "samples_us": samples,
        "median_us": values,
        "quantized_calls": calls,
        "saved_us_per_quant_call": saved,
        "estimated_80_ms": 80 * saved / 1000,
    }


def trial(args, bound, m, layout):
    import torch_npu

    ring = bound.ring
    rings = ring.rings
    device = rings.ipc.device
    data = torch.empty((args.chain, m, H), dtype=torch.bfloat16, device=device)
    residual = torch.empty_like(data[0])
    gamma = torch.empty((args.chain, H), dtype=torch.bfloat16, device=device)
    gate = gate18_check(ring, m) if args.gate18 else None
    eps = 1e-6

    def refill(index):
        rng = torch.Generator().manual_seed(5290 + index)
        gamma.copy_(1 + torch.randn(gamma.shape, generator=rng) * 0.2)
        res = torch.randn(residual.shape, generator=rng)
        rng.manual_seed(9361 + index * 4 + ring.rank)
        x = torch.randn(data.shape, generator=rng)
        if index % 3 == 1:
            # A zero row in every owner's region, including all wire payloads.
            x[:, :: m // 4].zero_()
            res[:: m // 4].zero_()
        if index % 3 == 2:
            x[:, -1, ::3] = [2**20, 0.03125, -(2**20), 1][ring.rank]
            res[-1, ::3] = 0
        data.copy_(x)
        residual.copy_(res)

    def execute(mode):
        local = ring.local(residual)
        outputs = []
        for i in range(args.chain):
            q = s = h = None
            if mode == "base" or not is_quant(layout, i):
                hidden, local = ring.call(data[i], local, gamma[i], eps)
                if is_quant(layout, i):
                    q, s = torch_npu.npu_dynamic_quant(hidden, dst_type=torch.int8)
                    s = s.reshape(-1)
                    h = ring.local(hidden)
                else:
                    h = hidden
            else:
                q, s, local, *audit = bound.call(
                    data[i], local, gamma[i], eps, audit=mode == "audit"
                )
                if audit:
                    h = audit[0]
            outputs.append((h, local, q, s))
        return outputs

    refill(0)
    ops = {key: (lambda k=key: execute(k)) for key in ("base", "candidate")}
    maxima = {key: [0] * len(COLUMNS) for key in [*ops, "audit"]}

    def check(key, fn, ref):
        before = check_ring(rings)
        got = fn()
        check_ring(rings, before, m, args.chain)
        diff = verify(ref, got, gate)
        maxima[key] = list(map(max, maxima[key], diff))
        if any(diff):
            raise AssertionError(f"T={m} layout={layout} {key} mismatch {dict(zip(COLUMNS, diff))}")

    def check_all():
        ref = execute("base")
        check("audit", lambda: execute("audit"), ref)
        for key, fn in ops.items():
            check(key, fn, ref)

    check_all()
    if args.graph:
        ops = {key: capture(fn) for key, fn in ops.items()}
    for i in range(1, args.inputs + 1):
        refill(i)
        check_all()
    timings = measure(args, ops, rings, m, layout)
    refill(args.inputs + 1)
    check_all()
    if not ring.rank:
        print(
            json.dumps(
                {
                    "rows": m,
                    "graph": args.graph,
                    "chain": args.chain,
                    "mode": args.mode,
                    "layout": layout,
                    "gate18": args.gate18,
                    "diff_columns": COLUMNS,
                    "max_differences": maxima,
                    **timings,
                }
            ),
            flush=True,
        )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", type=int, default=[8, 16, 24, 32, 64, 96, 128])
    p.add_argument("--layout", nargs="+", choices=["pure", "mixed"], default=["pure", "mixed"])
    p.add_argument("--chain", type=int, default=8)
    p.add_argument("--inputs", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--gate18",
        action="store_true",
        help="Check the first MLP projection outside timing",
    )
    p.add_argument("--selection", type=Path, help="Selection JSON from select_mode.py")
    p.add_argument("--mode", help="Explicit device-validated arithmetic")
    args = p.parse_args(argv)
    if min(args.inputs, args.chain, args.iters, args.rounds) <= 0:
        p.error("All counts must be positive")
    if any(not 8 <= t <= (32 if args.gate18 else 128) or t % 4 for t in args.rows):
        p.error("Use T divisible by four and in [8,128], or [8,32] with --gate18")
    if "mixed" in args.layout and args.chain % 8:
        p.error("Mixed mode needs complete eight-step chains")
    if args.selection:
        valid = json.loads(args.selection.read_text(encoding="utf8"))["matched"]
        if not valid or (args.mode and args.mode not in valid):
            p.error("Mode did not pass single-device selection")
        args.mode = args.mode or valid[0]
    if args.mode not in p2p20.MODES:
        p.error("Pass --selection results.json from select_mode.py or a verified --mode")
    return args


@torch.inference_mode()
def main():
    args = parse()
    import p2p19
    import torch_npu  # noqa: F401

    from qwen_engine.p2p import _rings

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
        bound = p2p20.Bound(p2p19.Bound(rings), args.mode)
        torch.npu.synchronize()
        with torch.npu.stream(torch.npu.Stream()):
            for m in args.rows:
                for layout in args.layout:
                    trial(args, bound, m, layout)
            torch.npu.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
