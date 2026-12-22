# SPDX-License-Identifier: Apache-2.0
"""Check kernel arithmetic against the installed packed W8A8 and the original contiguous copies."""

import argparse
import json
import os
import statistics

import qkv17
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
        cfg = reader.cfg
        k = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        v = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        key = f"layers.{args.layer}.linear_attn."
        if cfg.layer_types[args.layer] != "linear_attention":
            raise ValueError("--layer must select a GDN layer")
        proj = reader.project((key + "in_proj_qkv", 0, (k, k, v)), (key + "in_proj_z", 0))
        qkv17.Projection(proj, (2 * k + v) // 4)
        return proj.weight, proj.scale
    codes = torch.randint(-127, 128, (4096, 5120), dtype=torch.int8)
    scale = (0.001 + torch.rand(4096) * 0.007).bfloat16()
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
    if m % args.batch or not qkv17.eligible(m):
        raise ValueError(f"Unsupported batch/rows {args.batch}/{m}")
    x = torch.empty((m, 5120), device=device, dtype=torch.int8)
    token = torch.empty((m,), device=device, dtype=torch.float32)

    def refill(index):
        # Exercise zero rows, both signs, and
        # different row/channel scales. Change inputs after graph capture.
        rows = torch.randint(-127, 128, (m, 5120), dtype=torch.int8)
        rows[0].zero_()
        steps = (0.0008 + torch.rand(m) * 0.0055) * (2 if index % 2 else 1)
        x.copy_(rows)
        token.copy_(steps)

    def raw():
        return w8a8_quant_matmul(x, weight, scale, token)

    def original():
        y = raw().view(args.batch, -1, 4096)
        # Mirror gdn._mega's order and shapes.
        z = y[..., 2560:].reshape(-1, 12, 128).contiguous()
        qkv = y[..., :2560].reshape(-1, 2560).contiguous()
        return qkv, z

    kernel = qkv17.prepare()

    def direct():
        qkv, z = kernel(x, weight, scale, token)
        return qkv, z.view(-1, 12, 128)

    ops = {"original": original, "qkv17": direct, "matmul_only": raw}
    refill(0)
    for fn in ops.values():
        fn()
    torch.npu.synchronize()
    if args.graph:
        ops = {k: graph_call(v) for k, v in ops.items()}
    matched = True
    for idx in range(args.inputs):
        refill(idx)
        ref = original()
        if args.graph and any(diff(a, b)[0] for a, b in zip(ref, ops["original"](), strict=True)):
            raise AssertionError("Baseline replay differs from eager")
        result = ops["qkv17"]()
        if any(not t.is_contiguous() for t in result):
            raise AssertionError("The consumer would still require a contiguous copy")
        qerr, qpeak = diff(ref[0], result[0])
        zerr, zpeak = diff(ref[1], result[1])
        finite = all(bool(torch.isfinite(t).all()) for t in result)
        emit(rows=m, input=idx, qkv_bad=qerr, z_bad=zerr, max_abs=max(qpeak, zpeak), finite=finite)
        matched &= qerr == zerr == 0 and finite
        del ref, result
    emit(rows=m, graph=args.graph, matched=matched, **timed(ops, args))
    return matched


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[2433, 2560, 4096, 8191, 8192, 10240]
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
    torch.manual_seed(41717)
    torch.set_num_threads(4)
    device = torch.device(f"npu:{args.device}")
    emit(
        args=vars(args),
        device=torch.npu.get_device_name(args.device),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        backend=os.getenv("QWEN_QKV17_BACKEND", "queue"),
    )
    qkv17.prepare()
    valid = True
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        w, scale = weights(args, device)
        for rows in args.rows:
            valid &= trial(args, device, rows, w, scale)
    torch.npu.synchronize()
    emit(exact_all_rows=valid)
    if not valid:
        raise SystemExit("QKV or Z differed. Leave QWEN_QKV17 disabled.")


if __name__ == "__main__":
    main()
