# SPDX-License-Identifier: Apache-2.0
"""Single-card TP4 packed projections, exactly 2048 real rows in all arms."""

import argparse
import json
import os
import statistics

import tail20
import torch


def weights(args, kind, device):
    from infer_ops.ops.quant import pack_w8a8_weight

    n = 8704 if kind == "gate16" else 4096
    if not args.model:
        codes = torch.randint(-127, 128, (n, 5120), dtype=torch.int8)
        scale = (0.001 + torch.rand(n) * 0.007).bfloat16()
        return pack_w8a8_weight(codes.to(device)), scale.to(device)
    from qwen_engine.weights import Weights

    os.environ["QWEN_W8A8_PACKED"] = "1"
    reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
    if kind == "gate16":
        key = f"layers.{args.layer}.mlp."
        proj = reader.project((key + "gate_proj", 0), (key + "up_proj", 0))
    else:
        key = f"layers.{args.layer}.linear_attn."
        cfg = reader.cfg
        if cfg.layer_types[args.layer] != "linear_attention":
            raise ValueError("--layer must select a GDN layer for the QKV17 benchmark")
        k = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        v = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        proj = reader.project((key + "in_proj_qkv", 0, (k, k, v)), (key + "in_proj_z", 0))
    if proj.packed_mm is None or tuple(proj.weight.shape) != (n // 128, 160, 128, 32):
        raise ValueError("Need packed W8A8 TP4 weights")
    return proj.weight, proj.scale


def emit(**record):
    print(json.dumps(record, sort_keys=True), flush=True)


def diff(a, b):
    if (a.shape, a.dtype) != (b.shape, b.dtype) or not b.is_contiguous():
        raise AssertionError((a.shape, b.shape, a.dtype, b.dtype, b.stride()))
    x, y = a.contiguous().cpu(), b.cpu()
    if x.is_floating_point() and not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise AssertionError("non-finite projection or scale")
    size = x.element_size()
    return int(
        (x.view(torch.uint8).view(-1, size) != y.view(torch.uint8).view(-1, size)).any(dim=-1).sum()
    )


def graph_call(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        captured = fn()

    def replay():
        graph.replay()
        return captured

    return replay


def timed(operations, args):
    # Each iteration visits every storage address to rotate the weight reads.
    samples = {k: [] for k in operations}
    for group in operations.values():
        for _ in range(args.warmup):
            for fn in group:
                fn()
    torch.npu.synchronize()
    keys = list(operations)
    for round_id in range(args.rounds):
        start = round_id % len(keys)
        for name in keys[start:] + keys[:start]:
            group = operations[name]
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            for _ in range(args.iters):
                for fn in group:
                    fn()
            end.record()
            end.synchronize()
            samples[name].append(1000.0 * begin.elapsed_time(end) / (args.iters * len(group)))
    med = {k: statistics.median(v) for k, v in samples.items()}
    return {
        "us": med,
        "saved_us": {k: med["original"] - v for k, v in med.items() if k.startswith("fused")},
        "samples_us": samples,
    }


def trial(args, kind, device):
    import torch_npu
    from infer_ops.ops.quant import w8a8_quant_matmul

    gate = kind == "gate16"
    plans = tail20.PLANS[kind]
    m = tail20.ROWS
    x = torch.empty((m, 5120), device=device, dtype=torch.int8)
    token = torch.empty(m, device=device, dtype=torch.float32)
    w, scale = weights(args, kind, device)
    pool = [(w, scale)] + [(w.clone(), scale.clone()) for _ in range(args.rotate - 1)]
    if len({p[0].data_ptr() for p in pool}) != args.rotate:
        raise AssertionError("Reused weight storage")

    def refill(index):
        rows = torch.randint(-127, 128, (m, 5120), dtype=torch.int8)
        rows[0].zero_()
        x.copy_(rows)
        token.copy_((0.0008 + torch.rand(m) * 0.0055) * (1 + index % 2))

    def finish(y):
        if gate:
            return torch_npu.npu_swiglu(y.view(args.batch, -1, 8704)).view(m, 4352)
        y = y.view(args.batch, -1, 4096)
        z = y[..., 2560:].reshape(-1, 12, 128).contiguous()
        qkv = y[..., :2560].reshape(-1, 2560).contiguous()
        return qkv, z

    def bind(weight, channel):
        def raw():
            return w8a8_quant_matmul(x, weight, channel, token)

        def fused(plan):
            if gate:
                return tail20.gate(x, weight, channel, token, plan)
            qkv, z = tail20.qkv(x, weight, channel, token, plan)
            return qkv, z.view(-1, 12, 128)

        ops = {"original": lambda: finish(raw()), "matmul_only": raw}
        for plan in plans:
            ops[f"fused{plan}"] = lambda plan=plan: fused(plan)
        return ops

    refill(0)
    arms = [bind(*pair) for pair in pool]
    for arm in arms:
        for fn in arm.values():
            fn()
    torch.npu.synchronize()
    if args.graph:
        arms = [{k: graph_call(v) for k, v in arm.items()} for arm in arms]
    matched = {plan: True for plan in plans}
    for idx in range(args.inputs):
        refill(idx)
        ref = w8a8_quant_matmul(x, w, scale, token)
        expected = finish(ref)
        if gate:
            quant, steps = torch_npu.npu_dynamic_quant(expected, dst_type=torch.int8)
        for slot, arm in enumerate(arms):
            # Check every replay after changing the static inputs.
            original = arm["original"]()
            if gate:
                bad = diff(expected, original)
            else:
                bad = sum(diff(a, b) for a, b in zip(expected, original, strict=True))
            if bad or diff(ref, arm["matmul_only"]()):
                raise AssertionError("Original replay differs from eager")
            for plan in plans:
                out = arm[f"fused{plan}"]()
                if gate:
                    debug = tail20.gate(x, *pool[slot], token, plan, debug=True)
                    codes, step = torch_npu.npu_dynamic_quant(out, dst_type=torch.int8)
                    errors = {
                        "dequant_bad": diff(ref, debug),
                        "bf16_bad": diff(expected, out),
                        "downstream_int8_bad": diff(quant, codes),
                        "downstream_step_bad": diff(steps, step),
                    }
                else:
                    errors = {
                        "qkv_bad": diff(expected[0], out[0]),
                        "z_bad": diff(expected[1], out[1]),
                    }
                emit(kind=kind, input=idx, slot=slot, plan=plan, **errors)
                matched[plan] &= not any(errors.values())
    operations = {k: [arm[k] for arm in arms] for k in arms[0]}
    summary = timed(operations, args)
    faster = [p for p in plans if matched[p] and summary["saved_us"][f"fused{p}"] > 0]
    best = max(faster, key=lambda p: summary["saved_us"][f"fused{p}"], default=0)
    emit(kind=kind, rows=m, matched=matched, fastest_exact_plan=best, **summary)
    return all(matched.values())


@torch.inference_mode()
def main():
    import torch_npu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind", nargs="+", choices=tuple(tail20.PLANS), default=tuple(tail20.PLANS)
    )
    parser.add_argument("--model")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rotate", type=int, default=4)
    parser.add_argument("--inputs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if min(args.inputs, args.warmup, args.iters, args.rounds, args.rotate) < 1:
        parser.error("counts must be positive")
    torch.npu.set_device(args.device)
    torch.manual_seed(41720)
    torch.set_num_threads(4)
    device = torch.device(f"npu:{args.device}")
    tail20.prepare()
    emit(
        options={**vars(args), "model": "checkpoint" if args.model else "synthetic"},
        torch_npu=str(torch_npu.__version__),
        torch=str(torch.__version__),
        device=torch.npu.get_device_name(args.device),
    )
    ok = True
    with torch.npu.stream(torch.npu.Stream()):
        for kind in args.kind:
            ok &= trial(args, kind, device)
    torch.npu.synchronize()
    if not ok:
        raise SystemExit("Some variants differed. Reject any plan with a nonzero error count.")


if __name__ == "__main__":
    main()
