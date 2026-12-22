# SPDX-License-Identifier: Apache-2.0
"""Rotate TP4 weights through a graph and require exact BF16 output."""

import argparse
import json
import os
import statistics

import mm22
import torch


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def equal(stage, ref, actual):
    if actual.shape != ref.shape or actual.dtype != ref.dtype or ref.dtype != torch.bfloat16:
        raise AssertionError((stage, actual.shape, ref.shape, actual.dtype, ref.dtype))
    a, b = (v.contiguous().cpu().view(torch.int16) for v in (ref, actual))
    mismatches = int((a != b).sum())
    if mismatches:
        raise AssertionError((stage, "BF16 bit mismatches", mismatches, "of", a.numel()))


def synthetic_weights(name, count, device):
    from infer_ops.ops.quant import pack_w8a8_weight

    n, k, _ = mm22.SHAPES[name]
    pool = []
    for _ in range(count):
        w = torch.randint(-128, 128, (n, k), dtype=torch.int8)
        w[0].fill_(-128)
        w[-1].fill_(127)
        scale = ((0.25 + torch.rand(n)) / 127).bfloat16()
        pool.append((pack_w8a8_weight(w.to(device)), scale.to(device)))
    return pool


def samples(m, k, edge):
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8)
    if edge:
        x[0].fill_(-128)
        if m > 1:
            x[-1].fill_(127)
    return x, (torch.rand(m) + 0.25) / 127


def cpu_spot(x, w, scale, token, output):
    # Validate packed block boundaries in addition to comparing every output
    # bit with infer_ops. Small tiled copies keep host memory bounded.
    blocks = [0, 1, w.size(0) // 2, w.size(0) - 1]
    cols = [0, 1, 63, 64, 127]
    idx = [b * 128 + c for b in blocks for c in cols]
    dense = torch.cat([w[b].cpu()[:, cols, :].transpose(0, 1).flatten(1) for b in blocks])
    acc = x.double() @ dense.double().t()
    ref = ((acc.float() * scale.cpu()[idx].float()) * token[:, None]).bfloat16()
    equal("cpu_spot", ref, output.cpu()[:, idx])


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        values = fn()

    def replay(_keepalive=fn):
        graph.replay()
        return values

    return replay


def timing(ops, args):
    values = {key: [] for key in ops}
    for op in ops.values():
        for _ in range(3):
            op()
    torch.npu.synchronize()
    keys = list(ops)
    for rnd in range(args.rounds):
        shift = rnd % len(keys)
        for key in keys[shift:] + keys[:shift]:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.iters):
                ops[key]()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / (args.iters * args.rotate)
            if not 0 < us < 1e6:
                raise RuntimeError("Bad event timing")
            values[key].append(round(us, 4))
    return values


def trial(name, pool, m, device, kernel, args):
    from infer_ops.ops.quant import w8a8_quant_matmul

    n, k, repeats = mm22.SHAPES[name]
    x, t = samples(m, k, True)
    a, step = x.to(device), t.to(device)
    ops = {"base": lambda: [w8a8_quant_matmul(a, w, s, step) for w, s in pool]}
    for mode in args.modes:
        ops[mode] = lambda code=mm22.MODES[mode]: [kernel(a, w, s, step, code) for w, s in pool]

    def check(label, group):
        expected = ops["base"]()
        cpu_spot(x, *pool[0], t, expected[0])
        for which, op in group.items():
            actual = op()
            if len(expected) != len(actual):
                raise AssertionError("Wrong pool length")
            for layer, (ref, y) in enumerate(zip(expected, actual)):
                equal((name, m, label, which, layer), ref, y)

    check("eager", ops)
    torch.npu.synchronize()
    replay = {key: capture(fn) for key, fn in ops.items()}
    # An old capture result must fail this check, even at M=1.
    x, t = samples(m, k, False)
    a.copy_(x)
    step.copy_(t)
    check("graph", replay)
    values = timing(replay, args)
    check("after", replay)
    med = {key: round(statistics.median(v), 4) for key, v in values.items()}
    emit(
        phase="pass",
        projection=name,
        m=m,
        rotate=args.rotate,
        weight_bytes=n * k,
        checked_bf16_per_variant=3 * m * n * args.rotate,
        bit_mismatches=0,
        median_us=med,
        samples_us=values,
        weight_GBs={key: round(n * k / (v * 1000), 2) for key, v in med.items()},
        estimated_target_us_saved={
            key: round(repeats * (med["base"] - v), 3) for key, v in med.items()
        },
    )


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=[8, 32])
    p.add_argument("--shapes", choices=mm22.SHAPES, nargs="+", default=list(mm22.SHAPES))
    p.add_argument("--modes", choices=mm22.MODES, nargs="+", default=list(mm22.MODES))
    p.add_argument("--rotate", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--model")
    a = p.parse_args(argv)
    if not (0 <= a.device and 1 <= a.rotate <= 16 and 1 <= a.rounds <= 50 and 1 <= a.iters <= 200):
        p.error("Need a valid device, rotate 1..16, rounds 1..50 and iters 1..200")
    if any(m < 1 or m > 32 for m in a.rows):
        p.error("Only M=1..32 supported")
    if any(len(set(v)) != len(v) for v in (a.rows, a.shapes, a.modes)):
        p.error("Duplicate cases")
    return a


@torch.inference_mode()
def main():
    args = options()
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    torch.manual_seed(22)
    kernel = mm22.prepare()
    reader = None
    if args.model:
        from qwen_engine.weights import Weights

        os.environ["QWEN_W8A8_PACKED"] = "1"
        os.environ["QWEN_GDN_FULL"] = "0"
        reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
    emit(
        phase="setup",
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        device=torch.npu.get_device_name(args.device),
        weights="real" if reader else "synthetic",
        activations="synthetic",
        rank=args.rank,
        graph=True,
        rounds=args.rounds,
        iters=args.iters,
    )
    with torch.npu.stream(torch.npu.Stream()):
        for name in args.shapes:
            pool = (
                mm22.real_weights(reader, name, args.rotate)
                if reader
                else synthetic_weights(name, args.rotate, device)
            )
            if len({w.data_ptr() for w, _ in pool}) != args.rotate:
                raise RuntimeError("Expected distinct live weights")
            for m in args.rows:
                trial(name, pool, m, device, kernel, args)
            torch.npu.synchronize()
            del pool
    emit(phase="done")


if __name__ == "__main__":
    main()
