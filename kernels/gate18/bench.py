# SPDX-License-Identifier: Apache-2.0
"""Single-card parity and event timing for small-M TP4 GateUp + SwiGLU."""

import argparse
import json
import os
import statistics
from pathlib import Path

import gate18
import torch


def emit(**record):
    print(json.dumps(record, sort_keys=True), flush=True)


def load_weights(args, device):
    from infer_ops.ops.quant import pack_w8a8_weight

    layers = []
    if args.model:
        from qwen_engine.weights import Weights

        os.environ["QWEN_W8A8_PACKED"] = "1"
        reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
        for i in range(args.rotate):
            name = ("mtp." if args.mtp else "") + f"layers.{args.layer + i}.mlp."
            proj = reader.project((name + "gate_proj", 0), (name + "up_proj", 0))
            if not gate18.eligible(1, proj):
                raise ValueError("Expected TP4 packed W8A8 GateUp projection")
            layers.append((proj.weight, proj.scale))
    else:
        for _ in range(args.rotate):
            codes = torch.randint(-127, 128, (8704, 5120), dtype=torch.int8)
            scale = (0.001 + torch.rand(8704) * 0.007).bfloat16()
            layers.append((pack_w8a8_weight(codes.to(device)), scale.to(device)))
    if len({w.data_ptr() for w, _ in layers}) != args.rotate:
        raise RuntimeError("Weight rotation needs distinct live allocations")
    return layers


def differences(expected, value):
    if expected.shape != value.shape or expected.dtype != value.dtype:
        raise AssertionError((expected.shape, value.shape, expected.dtype, value.dtype))
    a, b = expected.contiguous().cpu(), value.contiguous().cpu()
    size = a.element_size()
    mismatch = a.view(torch.uint8).reshape(-1, size) != b.view(torch.uint8).reshape(-1, size)
    return int(mismatch.any(-1).sum())


def graph_call(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        values = fn()

    def replay():
        graph.replay()
        return values

    return replay


def timed(ops, args):
    timings = {k: [] for k in ops}
    for fn in ops.values():
        for _ in range(args.warmup):
            fn()
    torch.npu.synchronize()
    keys = list(ops)
    for i in range(args.rounds):
        offset = i % len(keys)
        for k in keys[offset:] + keys[:offset]:
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.iters):
                ops[k]()
            end.record()
            end.synchronize()
            timings[k].append(1000.0 * start.elapsed_time(end) / (args.iters * args.rotate))
    medians = {k: statistics.median(v) for k, v in timings.items()}
    return {
        "us": medians,
        "saved_us": {k: medians["original"] - v for k, v in medians.items() if k != "original"},
        "samples_us": timings,
    }


def trial(args, device, m, layers):
    import torch_npu
    from infer_ops.ops.quant import w8a8_quant_matmul

    batch = args.batch or (m if m <= 4 else m // 8 if m % 8 == 0 else 1)
    if m % batch:
        raise ValueError("rows must divide into complete batches")
    x = torch.empty((m, 5120), device=device, dtype=torch.int8)
    token = torch.empty((m,), device=device, dtype=torch.float32)
    for w, scale in layers:
        gate18.check(x, w, scale, token, 0, args.cores[0])

    def refill(index):
        # Always test ordinary nonzero singleton inputs. Odd-row splits
        # include a zero row and mixed positive/negative tails in later tests.
        rows = torch.randint(-127, 128, (m, 5120), dtype=torch.int8)
        steps = 0.0008 + torch.rand(m) * 0.0055
        if index % 3 == 1:
            rows[0].zero_()
        if index % 3 == 2:
            rows[-1, ::2] = -127
            rows[-1, 1::2] = 127
            steps.mul_(2.0)
        x.copy_(rows)
        token.copy_(steps)

    def raw():
        return [w8a8_quant_matmul(x, w, scale, token) for w, scale in layers]

    def activate(y):
        return torch_npu.npu_swiglu(y.view(batch, -1, 8704)).view(m, 4352)

    def baseline():
        return [activate(w8a8_quant_matmul(x, w, scale, token)) for w, scale in layers]

    def fused(cores, formula):
        return lambda: [gate18.run(x, w, scale, token, formula, cores) for w, scale in layers]

    ops = {"original": baseline}
    for cores in args.cores:
        ops[f"raw{cores}"] = fused(cores, -1)
        ops[f"div{cores}"] = fused(cores, 0)
    refill(0)
    for fn in ops.values():
        fn()
    torch.npu.synchronize()
    if args.graph:
        ops = {k: graph_call(fn) for k, fn in ops.items()}
    valid = set(args.cores)
    parity = {}
    for index in range(args.inputs):
        refill(index)
        ref = raw()
        expected = [activate(v) for v in ref]
        base = ops["original"]()
        if any(differences(a, b) for a, b in zip(expected, base, strict=True)):
            raise RuntimeError("Baseline replay differs from eager output")
        ref_quant = [torch_npu.npu_dynamic_quant(v, dst_type=torch.int8) for v in expected]
        for cores in args.cores:
            debug = ops[f"raw{cores}"]()
            values = ops[f"div{cores}"]()
            counts = {
                "dequant_bad": 0,
                "bf16_bad": 0,
                "downstream_int8_bad": 0,
                "downstream_step_bad": 0,
            }
            for j, y in enumerate(values):
                counts["dequant_bad"] += differences(ref[j], debug[j])
                counts["bf16_bad"] += differences(expected[j], y)
                q, s = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
                counts["downstream_int8_bad"] += differences(ref_quant[j][0], q)
                counts["downstream_step_bad"] += differences(ref_quant[j][1], s)
            if any(counts.values()):
                valid.discard(cores)
            parity[f"{cores}_{index}"] = counts
            emit(rows=m, batch=batch, input=index, cores=cores, check="bits", **counts)
    selected = {k: v for k, v in ops.items() if k == "original" or k in {f"div{c}" for c in valid}}
    report = {
        "rows": m,
        "batch": batch,
        "matched": sorted(valid),
        "timings": timed(selected, args) if valid else None,
    }
    emit(**report)
    return {**report, "parity": parity}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 24, 32])
    parser.add_argument("--cores", type=int, nargs="+", choices=gate18.CORES, default=[10, 17])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--batch", type=int, default=0, help="0 infers B from typical MTP7 shapes")
    parser.add_argument("--model")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rotate", type=int, default=4, help="Consecutive distinct weight shards")
    parser.add_argument("--mtp", action="store_true", help="Read the single MTP layer")
    parser.add_argument("--inputs", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args(argv)
    if min(a.inputs, a.iters, a.rounds, a.warmup, a.rotate) <= 0:
        parser.error("counts must be positive")
    if a.layer < 0 or a.batch < 0 or any(not 1 <= m <= 32 for m in a.rows):
        parser.error("expected nonnegative layer/batch and 1..32 rows")
    if a.batch and any(m % a.batch for m in a.rows):
        parser.error("every row count must be divisible by batch")
    if a.mtp and (not a.model or a.layer or a.rotate != 1):
        parser.error("MTP requires --model, --layer 0 and --rotate 1")
    if len(set(a.cores)) != len(a.cores) or len(set(a.rows)) != len(a.rows):
        parser.error("repeated row counts or core counts")
    return a


@torch.inference_mode()
def main():
    args = parse_args()
    import torch_npu

    torch.npu.set_device(args.device)
    torch.manual_seed(41818)
    torch.set_num_threads(4)
    device = torch.device(f"npu:{args.device}")
    meta = {
        "args": {k: v for k, v in vars(args).items() if k not in ("model", "output")},
        "weights": "model" if args.model else "synthetic",
        "device": torch.npu.get_device_name(args.device),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "backend": os.getenv("QWEN_GATE18_BACKEND", "queue"),
    }
    emit(**meta)
    gate18.prepare()
    valid = set(args.cores)
    reports = []
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        layers = load_weights(args, device)
        for m in args.rows:
            report = trial(args, device, m, layers)
            reports.append(report)
            valid.intersection_update(report["matched"])
    torch.npu.synchronize()
    emit(exact_all_rows=sorted(valid))
    if args.output:
        args.output.write_text(
            json.dumps({**meta, "trials": reports, "exact_all_rows": sorted(valid)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if not valid:
        raise SystemExit("No core count passed all requested shapes. Do not integrate.")


if __name__ == "__main__":
    main()
