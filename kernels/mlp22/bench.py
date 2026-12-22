# SPDX-License-Identifier: Apache-2.0
"""Single-card BF16 -> quantize -> packed TP4 Down. No communication."""

import argparse
import json
import os
import signal
from statistics import median

import mlp22 as op
import torch


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def check(label, actual, ref):
    if (actual.shape, actual.dtype) != (ref.shape, ref.dtype):
        raise AssertionError((label, actual.shape, actual.dtype, ref.shape, ref.dtype))
    view = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.int8: torch.int8}
    a, b = actual.contiguous().cpu(), ref.contiguous().cpu()
    if a.is_floating_point() and not bool(torch.isfinite(b).all()):
        raise AssertionError(f"{label}: nonfinite reference")
    bad = a.view(view[a.dtype]) != b.view(view[a.dtype])
    if bad.any():
        at = tuple(bad.nonzero()[0].tolist())
        emit(
            phase="mismatch",
            label=label,
            bad=int(bad.sum()),
            first=at,
            actual=float(a[at]),
            reference=float(b[at]),
        )
        raise AssertionError(f"{label}: bitwise mismatch")


def check_workspace(m, audit, out, q, s, ref):
    y, buf, steps = out
    check("audit_y" if audit else "ring_y", y, ref)
    q, s, buf, steps = q.cpu(), s.cpu(), buf.cpu(), steps.cpu()
    owners = set()
    for dst, src, n in op.retained(m, audit):
        check(f"codes[{src}:{src + n}] at {dst}", buf[dst : dst + n], q[src : src + n])
        check(f"scales[{src}:{src + n}] at {dst}", steps[dst : dst + n], s[src : src + n])
        owners.add(src // 128)
    if audit and owners != set(range((m + 127) // 128)):
        raise AssertionError("Unverified input tiles")


def adversarial():
    # All normal BF16 significands at each maximum. Include signed values
    # near quantizer ties plus zeros, tiny values and maxima in the tail.
    v = torch.arange(128, 256, dtype=torch.float32) / 128
    pos = torch.minimum(v[:, None], (v / (2.0 ** torch.arange(10)[:, None])).flatten())
    out = torch.zeros(266, op.K)
    out[:128, :1280] = pos
    out[:128, 1280:2560] = -pos
    out[:128, -1] = -v
    out[128:256] = out[:128].flip(1) * (2.0 ** (torch.arange(128) % 33 - 16))[:, None]
    out[256:264, -1] = torch.tensor([0, 1e-37, 1e-32, 1e-28, 1e-20, 1e-12, 1e-7, 1])
    out[-2].fill_(1)
    out[-1, 0] = -0.0
    return out.bfloat16()


def load_weights(args, device):
    from infer_ops.ops.quant import pack_w8a8_weight

    if args.model:
        from qwen_engine.weights import Weights

        os.environ["QWEN_W8A8_PACKED"] = "1"
        reader = Weights(args.model, device, torch.bfloat16, rank=args.rank, tp=4)
    pool = []
    for i in range(args.rotate):
        if args.model:
            root = f"layers.{args.layer + i}.mlp."
            down = reader.project((root + "down_proj", 1))
            gate = reader.project((root + "gate_proj", 0), (root + "up_proj", 0))
            if not (gate.packed_mm and down.packed_mm):
                raise ValueError("Need TP4 packed W8A8")
            pool.append((down.weight, down.scale, gate))
        else:
            w = torch.randint(-127, 128, (op.N, op.K), dtype=torch.int8)
            scale = (0.001 + torch.rand(op.N) * 0.007).bfloat16()
            pool.append((pack_w8a8_weight(w.to(device)), scale.to(device), None))
    if len({a.data_ptr() for a, _, _ in pool}) != len(pool):
        raise AssertionError("Non-distinct weights in rotation")
    return pool


def swiglu(m, gate, device):
    import torch_npu

    if gate is None:
        y = torch.randn(m, 2 * op.K).bfloat16().to(device)
    else:
        q = torch.randint(-127, 128, (m, 5120), dtype=torch.int8).to(device)
        step = (0.0008 + torch.rand(m) * 0.0055).to(device)
        y = gate.from_quant(q, step, torch.bfloat16)
    return torch_npu.npu_swiglu(y).view(m, op.K).contiguous()


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        out = fn()

    def replay(_keepalive=fn):
        # Keep all captured input tensors alive, including the static
        # pre-quantized pair used only by the isolated Down timing.
        graph.replay()
        return out

    return replay


def measure(args, operations):
    samples = {name: [] for name in operations}
    keys = list(samples)
    for _ in range(args.warmup):
        for group in operations.values():
            for call in group:
                call()
    torch.npu.synchronize()
    for i in range(args.rounds):
        offset = i % len(keys)
        for name in keys[offset:] + keys[:offset]:
            group = operations[name]
            start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.iters):
                for call in group:
                    call()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1e3 / (args.iters * len(group)))
    return {k: median(v) for k, v in samples.items()}, samples


def reference(x):
    import torch_npu

    q, s = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    return q, s.reshape(-1)


def quant_gate(args, device, m, api):
    data = torch.randn(m, op.K).bfloat16()
    data[:266] = adversarial()
    x = data.to(device)
    ref = reference(x)
    test = api.quant(x)
    check("quant_q", test[0], ref[0])
    check("quant_s", test[1], ref[1])
    emit(phase="quant_pass", m=m, checked_int8=m * op.K, checked_scales=m)
    if args.quant_only:
        med, samples = measure(
            args, {"reference": [lambda: reference(x)], "new": [lambda: api.quant(x)]}
        )
        emit(phase="quant_time", m=m, us=med, samples=samples)


def trial(args, device, m, pool, api):
    from infer_ops.ops.quant import w8a8_quant_matmul

    def case(w, scale, gate):
        x = swiglu(m, gate, device)
        if args.edge_rows:
            x[:266].copy_(adversarial())
        q, s = reference(x)

        def packed(pair):
            return w8a8_quant_matmul(pair[0], w, scale, pair[1])

        def base():
            return packed(reference(x))

        def fused():
            return api.down(x, w, scale, False)

        ref = packed((q, s))
        check_workspace(m, True, api.down(x, w, scale, True), q, s, ref)
        check_workspace(m, False, fused(), q, s, ref)
        separate = lambda: packed(api.quant(x))
        check("separate", separate(), ref)
        group = {
            "base": base,
            "ring": fused,
            "split": separate,
            "stock_quant": lambda: reference(x),
            "new_quant": lambda: api.quant(x),
            "stock_down": lambda pair=(q, s): packed(pair),
        }
        if args.graph:
            group = {k: capture(fn) for k, fn in group.items()}
            # Exercise graph capture with changed input at the same addresses.
            x.copy_(swiglu(m, gate, device))
            q, s = reference(x)
            ref = packed((q, s))
            check("base_graph", group["base"](), ref)
            check("split_graph", group["split"](), ref)
            check_workspace(m, False, group["ring"](), q, s, ref)
        return group, ref

    cases = [case(*entry) for entry in pool]
    emit(
        phase="passed",
        m=m,
        weights=len(pool),
        graph=args.graph,
        checked_int8=m * op.K * len(pool),
        checked_scales=m * len(pool),
        checked_bf16=m * op.N * len(pool),
    )
    med, samples = measure(args, {name: [g[name] for g, _ in cases] for name in cases[0][0]})
    # Recheck after allocator reuse and repeated launches.
    for group, ref in cases:
        check("after_repeats_ring", group["ring"]()[0], ref)
        check("after_repeats_split", group["split"](), ref)
    kept = sum(n for _, _, n in op.retained(m, True))
    emit(
        phase="timing",
        m=m,
        quantized_rows_including_copies=kept,
        median_us=med,
        savings_at_64_calls_ms={k: 0.064 * (med["base"] - med[k]) for k in ("ring", "split")},
        speedup={k: med["base"] / med[k] for k in ("ring", "split")},
        samples_us=samples,
    )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", type=int, default=[8192, 10240, 4096, 2048, 8100])
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--model")
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--rotate", type=int, default=3)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--edge-rows", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--quant-only", action="store_true")
    args = p.parse_args(argv)
    if any(not 1280 <= m <= 10240 for m in args.rows):
        p.error("MLP22 supports 1280..10240 rows")
    if not 1 <= args.rotate <= 8 or not 0 <= args.layer <= 64 - args.rotate:
        p.error("Invalid rotation or layers")
    if not (1 <= args.iters <= 100 and 1 <= args.rounds <= 40 and 1 <= args.warmup <= 10):
        p.error("Bad repeat counts")
    if not 30 <= args.timeout <= 1800 or args.device < 0:
        p.error("Bad timeout or device")
    if args.quant_only and args.graph:
        p.error("--graph is only for projection tests")
    return args


@torch.inference_mode()
def main():
    args = parse()
    import torch_npu  # noqa: F401

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(args.timeout)
    torch.set_num_threads(2)
    torch.manual_seed(1035)
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    device = torch.device("npu", args.device)
    api = op.prepare()
    emit(phase="setup", real=bool(args.model), torch=str(torch.__version__), options=vars(args))
    for m in args.rows:
        quant_gate(args, device, m, api)
    if not args.quant_only:
        pool = load_weights(args, device)
        for m in args.rows:
            trial(args, device, m, pool, api)
    torch.npu.synchronize()
    signal.alarm(0)


if __name__ == "__main__":
    main()
