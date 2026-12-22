# SPDX-License-Identifier: Apache-2.0
"""Check kernel arithmetic against the installed packed W8A8 and npu_swiglu."""

import argparse
import json
import os
import statistics

import gate16
import torch
import torch_npu
from infer_ops.ops.quant import pack_w8a8_weight, w8a8_quant_matmul


def emit(**record):
    print(json.dumps(record, sort_keys=True), flush=True)


def weights(args, device):
    if args.model:
        from qwen_engine.weights import Weights

        os.environ["QWEN_W8A8_PACKED"] = "1"
        reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
        key = f"layers.{args.layer}.mlp."
        proj = reader.project((key + "gate_proj", 0), (key + "up_proj", 0))
        assert gate16.eligible(8192, proj), proj.weight.shape
        return proj.weight, proj.scale
    codes = torch.randint(-127, 128, (8704, 5120), dtype=torch.int8)
    scale = (0.001 + torch.rand(8704) * 0.007).bfloat16()
    return pack_w8a8_weight(codes.to(device)), scale.to(device)


def diff(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError((a.shape, b.shape, a.dtype, b.dtype))
    bad, peak = 0, 0.0
    for x, y in zip(a.split(1024), b.split(1024)):
        x = x.contiguous().cpu()
        y = y.contiguous().cpu()
        bad += int(
            (
                x.view(torch.uint8).reshape(-1, x.element_size())
                != y.view(torch.uint8).reshape(-1, y.element_size())
            )
            .any(-1)
            .sum()
        )
        if bad and a.dtype == torch.bfloat16:
            peak = max(peak, float((x.float() - y.float()).abs().amax()))
    return bad, peak


def graph_call(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        captured = fn()

    def replay():
        graph.replay()
        return captured

    return replay


def timed(ops, args):
    timings = {k: [] for k in ops}
    for fn in ops.values():
        for _ in range(args.warmup):
            fn()
    torch.npu.synchronize()
    keys = list(ops)
    for i in range(args.rounds):
        order = keys[i % len(keys) :] + keys[: i % len(keys)]
        for k in order:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.iters):
                ops[k]()
            end.record()
            end.synchronize()
            timings[k].append(1000.0 * start.elapsed_time(end) / args.iters)
    medians = {k: statistics.median(v) for k, v in timings.items()}
    return {
        "us": medians,
        "saved_us": {k: medians["original"] - v for k, v in medians.items() if k != "original"},
        "samples_us": timings,
    }


def trial(args, device, m, weight, scale):
    if m % args.batch or not (2560 <= m <= 32768 and m % 128 == 0):
        raise ValueError(f"Unsupported batch/rows {args.batch}/{m}")
    x = torch.empty((m, 5120), device=device, dtype=torch.int8)
    token = torch.empty((m,), device=device, dtype=torch.float32)

    def refill(index):
        # Exercise zero rows, the gate's positive and negative tails, and
        # different row/channel scales. Change inputs after graph capture.
        rows = torch.randint(-127, 128, (m, 5120), dtype=torch.int8)
        rows[0].zero_()
        steps = (0.0008 + torch.rand(m) * 0.0055) * (2 if index % 2 else 1)
        x.copy_(rows)
        token.copy_(steps)

    def raw():
        return w8a8_quant_matmul(x, weight, scale, token)

    def activate(y):
        return torch_npu.npu_swiglu(y.view(args.batch, -1, 8704)).view(m, 4352)

    def fused(formula):
        return lambda: gate16.run(x, weight, scale, token, formula)

    ops = {"original": lambda: activate(raw()), "debug": fused(-1)}
    ops.update({k: fused(gate16.FORMULAS[k]) for k in args.modes})
    refill(0)
    for fn in ops.values():
        fn()
    torch.npu.synchronize()
    if args.graph:
        ops = {k: graph_call(v) for k, v in ops.items()}
    matched = set(args.modes)
    for idx in range(args.inputs):
        refill(idx)
        ref = raw()
        count, peak = diff(ref, ops["debug"]())
        emit(rows=m, input=idx, check="dequant", bad=count, max_abs=peak)
        if count:
            raise AssertionError("Paired W8A8 does not match installed W8A8")
        expected = activate(ref)
        del ref
        if args.graph and diff(expected, ops["original"]())[0]:
            raise AssertionError("Baseline replay differs from eager")
        quant, steps = torch_npu.npu_dynamic_quant(expected, dst_type=torch.int8)
        for name in args.modes:
            y = ops[name]()
            cnt, peak = diff(expected, y)
            q, s = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
            qb, sb = diff(quant, q)[0], diff(steps, s)[0]
            if cnt or qb or sb:
                matched.discard(name)
            emit(
                rows=m,
                input=idx,
                mode=name,
                bf16_bad=cnt,
                max_abs=peak,
                downstream_int8_bad=qb,
                downstream_step_bad=sb,
            )
            del y, q, s
        del expected, quant, steps
    del ops["debug"]
    emit(rows=m, graph=args.graph, matched=sorted(matched), **timed(ops, args))
    return matched


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[2560, 2688, 4096, 8192, 16384])
    parser.add_argument(
        "--modes",
        choices=list(gate16.FORMULAS),
        nargs="+",
        default=list(gate16.FORMULAS),
    )
    parser.add_argument("--model")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--inputs", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if min(args.inputs, args.iters, args.rounds, args.batch, args.warmup) <= 0:
        parser.error("counts must be positive")
    torch.npu.set_device(args.device)
    torch.manual_seed(41716)
    torch.set_num_threads(4)
    device = torch.device(f"npu:{args.device}")
    emit(
        args=vars(args),
        device=torch.npu.get_device_name(args.device),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        backend=os.getenv("QWEN_GATE16_BACKEND", "queue"),
    )
    gate16.prepare()
    valid = set(args.modes)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        w, scale = weights(args, device)
        for rows in args.rows:
            valid &= trial(args, device, rows, w, scale)
    torch.npu.synchronize()
    emit(exact_all_rows=sorted(valid))
    if not valid:
        raise SystemExit("No formula matched every case. Leave QWEN_GATE16 disabled.")


if __name__ == "__main__":
    main()
