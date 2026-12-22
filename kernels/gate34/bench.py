# SPDX-License-Identifier: Apache-2.0
"""Eager TP4-rank S4 Gate16, dynamic quantization, and optional original Down."""

import argparse
import json
import os
import signal
import time
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parent
MODES = ("base", "separate", "overlap")


def sizes(real):
    """RS gathers through the TP-aligned row. Gate16 also sees its existing tile pad."""
    padded = (real + 127) // 128 * 128
    if not 2560 <= padded <= 10240 or real <= 2432:
        raise ValueError("Expected 2433..10240 real rows")
    return (real + 3) // 4 * 4, padded


def weights(args, device):
    from infer_ops.ops.quant import pack_w8a8_weight

    def synthetic(n, k):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        scale = (0.001 + torch.rand(n) * 0.007).bfloat16()
        return pack_w8a8_weight(w.to(device)), scale.to(device)

    if args.model:
        from qwen_engine.weights import Weights

        os.environ["QWEN_W8A8_PACKED"] = "1"
        reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
    pool = []
    for i in range(args.rotate):
        if args.model:
            key = f"layers.{args.layer + i}.mlp."
            up = reader.project((key + "gate_proj", 0), (key + "up_proj", 0))
            down = reader.project((key + "down_proj", 1))
            if not (up.packed_mm and down.packed_mm):
                raise ValueError("Need TP4 packed W8A8")
            pool.append((up.weight, up.scale, down.weight, down.scale))
        else:
            pool.append((*synthetic(8704, 5120), *synthetic(5120, 4352)))
    for gate, gs, down, ds in pool:
        if tuple(gate.shape) != (68, 160, 128, 32) or tuple(down.shape) != (
            40,
            136,
            128,
            32,
        ):
            raise ValueError("Unexpected TP4 weights")
        if (
            gs.shape != (8704,)
            or ds.shape != (5120,)
            or gs.dtype != ds.dtype
            or gs.dtype != torch.bfloat16
        ):
            raise ValueError("Need BF16 scales")
    return pool


def inputs(real, seed, device):
    aligned, m = sizes(real)
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-127, 128, (m, 5120), dtype=torch.int8, generator=g)
    token = 0.0008 + torch.rand(m, generator=g) * 0.0055
    # The TP tail replicates the last real row. Gate-only rows get zero codes.
    x[0].zero_()
    x[real:aligned].copy_(x[real - 1 : real])
    token[real:aligned].copy_(token[real - 1 : real])
    x[aligned:].zero_()
    token[aligned:].fill_(1)
    return x.to(device), token.to(device)


def check(label, got, want):
    if got.shape != want.shape or got.dtype != want.dtype or not got.is_contiguous():
        raise AssertionError((label, got.shape, got.dtype, got.stride()))
    for offset, (a, b) in enumerate(zip(got.split(1024), want.split(1024), strict=True)):
        a, b = a.cpu().view(torch.uint8), b.cpu().view(torch.uint8)
        if not torch.equal(a, b):
            where = (a != b).nonzero()[0].tolist()
            raise AssertionError(f"{label}: byte mismatch in block {offset}, index {where}")


def methods(real):
    import torch_npu
    from infer_ops.ops.quant import w8a8_quant_matmul

    n, _ = sizes(real)
    original = torch.ops.qwen_gate16.run.default
    candidate = torch.ops.qwen_gate34.run.default

    def invoke(mode, data, pair, with_down, audit=False):
        x, token = data
        gw, gs, dw, ds = pair
        if mode == "base":
            y = original(x, gw, gs, token, 0)
            q, s = torch_npu.npu_dynamic_quant(y[:n], dst_type=torch.int8)
            s = s.reshape(-1)
        else:
            y, q, s = candidate(x, gw, gs, token, mode == "separate")
            q, s = q[:n], s[:n]
        if not with_down:
            return y, q, s
        out = w8a8_quant_matmul(q, dw, ds, s)
        if not audit and n > real:
            out[real:].copy_(out[real - 1 : real])
        return y, q, s, out

    return invoke


def audit(args, data, pool, invoke):
    for i, (x, w) in enumerate(zip(data, pool, strict=True)):
        # Check Down before the tail overwrite, so a bad dummy row cannot hide.
        ref = invoke("base", x, w, True, audit=True)
        for mode in args.modes:
            got = invoke(mode, x, w, True, audit=True)
            for label, a, b in zip(("bf16", "int8", "fp32", "down"), got, ref, strict=True):
                check(f"pair={i}/{mode}/{label}", a, b)
            del got
        del ref


def measure(args, data, pool, invoke, with_down):
    names = ("base", *args.modes)
    pairs = list(zip(data, pool, strict=True))
    values = {key: [] for key in names}
    wall = {key: [] for key in names}
    for mode in names:
        for _ in range(args.warmup):
            for x, w in pairs:
                invoke(mode, x, w, with_down)
    torch.npu.synchronize()
    for i in range(args.rounds):
        k = i % len(names)
        for mode in names[k:] + names[:k]:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            t0 = time.perf_counter()
            start.record()
            for _ in range(args.iters):
                for x, w in pairs:
                    invoke(mode, x, w, with_down)
            end.record()
            end.synchronize()
            count = len(pairs) * args.iters
            wall[mode].append(round(1e6 * (time.perf_counter() - t0) / count, 3))
            us = 1000 * start.elapsed_time(end) / count
            if not 0 < us < 1e6:
                raise RuntimeError("Invalid event timing")
            values[mode].append(round(us, 3))
    med = {k: round(median(v), 3) for k, v in values.items()}
    return {
        "median_us": med,
        "saved_us": {k: round(med["base"] - med[k], 3) for k in args.modes},
        "samples_us": values,
        "wall_us": {k: round(median(v), 3) for k, v in wall.items()},
    }


def trial(args, real, device, pool):
    aligned, m = sizes(real)
    invoke = methods(real)
    data = [inputs(real, 17 + i, device) for i in range(args.rotate)]
    audit(args, data, pool, invoke)
    result = {
        "rows": real,
        "down_rows": aligned,
        "gate_rows": m,
        "shared_tail": m % 2560,
    }
    if not args.end_only:
        result["gate_quant"] = measure(args, data, pool, invoke, False)
    result["gate_quant_down"] = measure(args, data, pool, invoke, True)
    audit(args, data, pool, invoke)
    fresh = [inputs(real, 383 + i, device) for i in range(args.rotate)]
    audit(args, fresh, pool, invoke)
    result["bitwise_checks_per_mode"] = 3 * len(pool)
    result["mismatches"] = 0
    return result


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--model", type=Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=[4935, 5120, 5376, 5760, 6033, 6272])
    p.add_argument("--rotate", type=int, choices=range(1, 5), default=2)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--end-only", action="store_true")
    p.add_argument("--modes", nargs="+", choices=MODES[1:], default=MODES[1:])
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    if min(a.rounds, a.warmup, a.iters, a.timeout) <= 0 or min(a.layer, a.device) < 0:
        p.error("Invalid iteration count, timeout, layer or device")
    if len(set(a.modes)) != len(a.modes):
        p.error("Duplicate modes")
    for m in a.rows:
        sizes(m)
    return a


@torch.inference_mode()
def main():
    args = options()
    import torch_npu

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(args.timeout)
    torch.set_num_threads(2)
    torch.manual_seed(341)
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    device = torch.device("npu", args.device)
    extensions = list(ROOT.glob("_gate34_op*.so"))
    if len(extensions) != 1:
        raise RuntimeError("Run bash build.sh in a clean directory first")
    torch.ops.load_library(str(extensions[0]))
    pool = weights(args, device)
    report = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(args.device),
        "weights": "real" if args.model else "synthetic",
        "inputs": "synthetic_int8",
        "rank": args.rank,
        "layer": args.layer,
        "rotate": args.rotate,
        "rounds": args.rounds,
        "iters": args.iters,
        "cases": [],
    }
    for m in args.rows:
        result = trial(args, m, device, pool)
        report["cases"].append(result)
        print(json.dumps(result), flush=True)
    torch.npu.synchronize()
    signal.alarm(0)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
