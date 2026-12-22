# SPDX-License-Identifier: Apache-2.0
"""Single-card graph benchmark of the four GDN pack copies, no model or collectives."""

import argparse
import json
from pathlib import Path
from statistics import median

import pack30
import torch

ROWS = tuple(range(8, 65, 8))
STRIDES = (24, 32)


def baseline(x, ab):
    # Preserve Delta.__call__ + _mega reshape order, ranks and strides at copy time.
    qkv, z = x[..., :2560], x[..., 2560:]
    a, b = ab.chunk(2, -1)
    z = z.reshape(-1, 12, 128).contiguous()
    qkv = qkv.reshape(-1, 2560).contiguous()
    a = a.reshape(-1, 12).contiguous()
    b = b.reshape(-1, 12).contiguous()
    return tuple(t.view(x.size(0), 8, -1) for t in (qkv, z, a, b))


def samples(m, stride, rotate, seed):
    gen = torch.Generator().manual_seed(seed)

    def bits(*shape):
        buf = torch.randint(-32768, 32768, shape, generator=gen, dtype=torch.int16)
        # Include signed zero and NaN payloads. The kernel may not convert to FP32.
        buf.view(-1)[:6] = torch.tensor([0, -32768, 32641, -1, -128, 32640], dtype=torch.int16)
        return buf.view(torch.bfloat16)

    return [(bits(m // 8, 8, 4096), bits(m // 8, 8, stride)) for _ in range(rotate)]


def check_tensor(key, ref, got):
    if got.shape != ref.shape or got.dtype != ref.dtype or not got.is_contiguous():
        raise AssertionError(
            f"{key} unexpected shape, dtype or stride {got.shape}, {got.dtype}, {got.stride()}"
        )
    diff = ref.view(torch.int16) != got.cpu().view(torch.int16)
    if diff.any():
        raise AssertionError(f"{key} {int(diff.sum())} differing BF16 words")


def check(label, cpu, data, fns):
    expected = [baseline(x, buf[..., :24]) for x, buf in cpu]
    for name, fn in fns.items():
        outputs = fn()
        torch.npu.synchronize()
        for i, (want, got) in enumerate(zip(expected, outputs, strict=True)):
            for kind, ref, result in zip(("qkv", "z", "a", "b"), want, got, strict=True):
                check_tensor((label, name, i, kind), ref, result)
    for i, (want, got) in enumerate(zip(cpu, data, strict=True)):
        for kind, ref, result in zip(("x", "ab_storage"), want, got, strict=True):
            check_tensor((label, i, kind), ref, result)


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        values = fn()

    def replay(_keep_alive=fn):
        graph.replay()
        return values

    return replay


def timing(ops, args):
    values = {name: [] for name in ops}
    for fn in ops.values():
        for _ in range(5):
            fn()
    torch.npu.synchronize()
    for i in range(args.rounds):
        for name in list(ops)[:: 1 if i % 2 == 0 else -1]:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.iters):
                ops[name]()
            end.record()
            end.synchronize()
            us = 1000 * start.elapsed_time(end) / (args.iters * args.rotate)
            if not (0 < us < 1e6):
                raise RuntimeError("Unexpected timing")
            values[name].append(round(us, 4))
    return values


def trial(m, stride, device, op, args):
    cpu = samples(m, stride, args.rotate, m + stride)
    data = [(x.to(device), ab.to(device)) for x, ab in cpu]
    inputs = [(x, ab[..., :24]) for x, ab in data]
    for x, ab in inputs:
        if not pack30.layout_ok(x, ab) or ab.stride(1) != stride:
            raise RuntimeError("Unexpected device strides")
    fns = {
        "base": lambda: [baseline(x, ab) for x, ab in inputs],
        "pack30": lambda: [op(x, ab) for x, ab in inputs],
    }
    check("eager", cpu, data, fns)
    torch.npu.synchronize()
    replay = {name: capture(fn) for name, fn in fns.items()}

    def refresh(seed):
        batch = samples(m, stride, args.rotate, seed)
        for (x, ab), (src_x, src_ab) in zip(data, batch, strict=True):
            x.copy_(src_x)
            ab.copy_(src_ab)
        return batch

    check("replay", refresh(1001), data, replay)
    values = timing(replay, args)
    check("changed_after_timing", refresh(1002), data, replay)
    med = {k: round(median(v), 4) for k, v in values.items()}
    saved = round(med["base"] - med["pack30"], 4)
    return {
        "rows": m,
        "ab_stride": stride,
        "mismatches": 0,
        "bf16_checked_per_path": 3 * m * (4096 + 24) * args.rotate,
        "median_us": med,
        "saved_us": saved,
        "estimated_48_layers_ms": round(saved * 48 / 1000, 4),
        "samples_us": values,
    }


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", choices=ROWS, default=ROWS)
    p.add_argument("--strides", type=int, nargs="+", choices=STRIDES, default=STRIDES)
    p.add_argument("--rotate", type=int, default=16)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    if not 1 <= a.rotate <= 64 or min(a.rounds, a.iters) < 1 or a.device < 0:
        p.error("Use a valid device, 1..64 input sets, positive rounds and iterations")
    return a


@torch.no_grad()
def main():
    args = options()
    import torch_npu

    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    op = pack30.load()
    result = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(args.device),
        "graph": True,
        "inputs": "synthetic_bf16_bits",
        "rotate": args.rotate,
        "rounds": args.rounds,
        "iters": args.iters,
        "trials": [],
    }
    with torch.npu.stream(torch.npu.Stream()):
        for stride in args.strides:
            for m in args.rows:
                row = trial(m, stride, device, op, args)
                result["trials"].append(row)
                print(json.dumps(row), flush=True)
    torch.npu.synchronize()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("pack30: passed", len(result["trials"]), "trials", flush=True)


if __name__ == "__main__":
    main()
