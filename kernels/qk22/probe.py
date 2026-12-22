# SPDX-License-Identifier: Apache-2.0
"""One-card BF16 prefill probe. Excludes unchanged FIA and the two projections."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

MODES = ("base", "pack", "rope", "both", "native")


def split(x):
    qg, k, v = x.split((3072, 256, 256), -1)
    q, gate = qg.unflatten(-1, (6, 512)).chunk(2, -1)
    return q, k.unsqueeze(2), v.unsqueeze(2), gate


def original(x, cos, sin):
    a, b = x[..., :64].chunk(2, -1)
    return torch.cat((x[..., :64] * cos + torch.cat((-b, a), -1) * sin, x[..., 64:]), -1)


def tables(cos, sin):
    # Order required by qk22_rope: all flattened Q heads, then all K heads.
    def one(x):
        rows = x.view(-1, 64)[:, :32].contiguous()
        result = rows.new_empty((rows.size(0) * 7, 32))
        result[: 6 * len(rows)].view(-1, 6, 32).copy_(rows[:, None])
        result[6 * len(rows) :].copy_(rows)
        return result

    return one(cos), one(sin)


def load_ops():
    libs = list(Path(__file__).resolve().parent.glob("_qk22_op*.so"))
    if len(libs) != 1:
        raise RuntimeError("Run bash build.sh first")
    torch.ops.load_library(str(libs[0]))
    return torch.ops.qwen_qk22


def checkpoint(folder, device, layer):
    if not folder:
        return None
    from qwen_engine.attention import RMS
    from qwen_engine.weights import Weights

    w = Weights(folder, device, torch.bfloat16, rank=0, tp=4)
    p = f"layers.{layer}.self_attn."
    qkv = w.project((p + "q_proj", 0), (p + "k_proj", 0, None, True), (p + "v_proj", 0, None, True))
    return (
        qkv,
        RMS(w, p + "q_norm").weight,
        RMS(w, p + "k_norm").weight,
        w.cfg.rms_norm_eps,
        w.cfg.theta,
    )


def case(n, device, params, seed):
    gen = torch.Generator().manual_seed(seed + n)

    def noise(*shape):
        return torch.randn(shape, generator=gen).bfloat16().to(device)

    if params is None:
        qkv = noise(1, n, 3584)
        wq, wk = [(1 + 0.25 * noise(256).float()).bfloat16() for _ in range(2)]
        eps, theta = 1e-6, 10_000_000.0
    else:
        proj, wq, wk, eps, theta = params
        qkv = proj(noise(1, n, 5120))
    if qkv.shape != (1, n, 3584) or qkv.dtype != torch.bfloat16:
        raise ValueError("Requires Qwen3.x TP4 BF16 Q/KV 6/1, dim 256")
    positions = torch.arange(n, device=device, dtype=torch.long)
    angles = (positions + 20480 - n).float()[:, None] * (
        theta ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64)
    )
    angles = angles.repeat(1, 2).view(1, n, 1, 64)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    pages = (n + 127) // 128 + 2
    offsets = (pages - 1 - positions // 128) * 128 + positions % 128
    cache = tuple(
        torch.empty((pages, 128, 1, 256), device=device, dtype=torch.bfloat16) for _ in range(2)
    )
    return qkv, wq, wk, eps, cos, sin, offsets, cache, noise(1, n, 6, 256)


def forward(inputs, native, ext, coeff, mode):
    x, wq, wk, eps, cos, sin, offsets, cache, attn = inputs
    if mode in ("pack", "both"):
        q, k, v, gate = [t.unsqueeze(0) for t in ext.pack(x.view(-1, 3584))]
    else:
        q, k, v, gate = split(x)
    qn = native.npu_rms_norm(q.contiguous(), wq, epsilon=eps)[0]
    if mode in ("rope", "both"):
        kn = native.npu_rms_norm(k.contiguous(), wk, epsilon=eps)[0]
        qr, kr = ext.rope(qn[0], kn[0], *coeff)
        qr, kr = qr.unsqueeze(0), kr.unsqueeze(0)
    else:

        def rotate(t):
            if mode == "native":
                u = native.npu_rotary_mul(t[..., :64], cos, sin)
                return torch.cat((u, t[..., 64:]), -1)
            return original(t, cos, sin)

        qr = rotate(qn)
        kn = native.npu_rms_norm(k.contiguous(), wk, epsilon=eps)[0]
        kr = rotate(kn)
    native.npu_scatter_pa_kv_cache(
        key=kr[0].contiguous(),
        value=v[0].contiguous(),
        key_cache=cache[0],
        value_cache=cache[1],
        slot_mapping=offsets,
        cache_mode="Norm",
    )
    # The actual FIA is unchanged. Supply one common BF16 output to isolate
    # the original sigmoid and multiply from its latency.
    gated = attn * gate.sigmoid()
    return q, k, v, gate, qn, kn, qr, kr, gated


def snapshot(inputs, fn):
    fields = (
        "q",
        "k",
        "v",
        "gate",
        "qn",
        "kn",
        "qr",
        "kr",
        "gated",
        "key_cache",
        "value_cache",
    )
    cache = inputs[-2]
    for t in cache:
        t.fill_(-0.75)
    out = fn()
    result = {}
    for name, value in zip(fields, (*out, *cache), strict=True):
        host = value.detach().contiguous().cpu()
        if host.dtype != torch.bfloat16 or not bool(torch.isfinite(host).all()):
            raise ValueError(f"Invalid {name}")
        result[name] = (host.clone() if value.device.type == "cpu" else host).view(torch.int16)
    return result


def timed(functions, rounds, iters):
    names = list(functions)
    samples = {name: [] for name in names}
    for i in range(rounds + 1):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(iters):
                functions[name]()
            b.record()
            b.synchronize()
            if i:
                samples[name].append(1000 * a.elapsed_time(b) / iters)
    return samples


def measure(n, args, device, params, native, ext):
    inputs = case(n, device, params, args.seed)

    def prepare():
        return tables(inputs[4], inputs[5])

    coeff = prepare()
    choices = dict.fromkeys(("base", *args.modes))
    good, stats = {}, {}
    for mode in choices:

        def fn(m=mode):
            return forward(inputs, native, ext, coeff, m)

        try:
            actual = snapshot(inputs, fn)
        except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
            if mode != "native":
                raise
            stats[mode] = {"error": str(exc)[:220]}
            torch.npu.synchronize()
            continue
        if mode == "base":
            ref = actual
        mismatches = {k: int((ref[k] != v).sum()) for k, v in actual.items()}
        stats[mode] = {"bad": mismatches}
        if not any(mismatches.values()):
            good[mode] = fn
        del actual
    values = timed({"tables": prepare, **good}, args.rounds, args.iters)
    prep = median(values["tables"])
    base = median(values["base"])
    for name, fn in good.items():
        replay = snapshot(inputs, fn)
        if any(not torch.equal(ref[k], v) for k, v in replay.items()):
            raise AssertionError(f"Unstable {name}")
        del replay
        elapsed = median(values[name])
        overhead = prep if name in ("rope", "both") else 0
        stats[name].update(
            median_us=elapsed,
            samples_us=values[name],
            saving_16_ms=(16 * (base - elapsed) - overhead) / 1000,
        )
    return {"rows": n, "tables_us": prep, "modes": stats}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model", type=Path, help="Optional QwenInfer checkpoint, rank 0")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--rows", nargs="+", type=int, default=[2048, 5120, 6912, 6913, 8192])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[:-1]))
    parser.add_argument("--seed", type=int, default=347)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rows + [args.rounds, args.iters]) <= 0 or max(args.rows) > 20480:
        parser.error("Invalid token widths or iteration counts")
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    import torch_npu

    torch.set_num_threads(2)
    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    ext = None if set(args.modes) <= {"base", "native"} else load_ops()
    params = checkpoint(args.model, device, args.layer)
    results = []
    for n in args.rows:
        result = measure(n, args, device, params, torch_npu, ext)
        print(json.dumps(result), flush=True)
        results.append(result)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump({"checkpoint": params is not None, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
