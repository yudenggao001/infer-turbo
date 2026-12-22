"""B1 incremental prefill on one TP4 shard. No model, custom op or process group."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median

import torch

MODES = ("paged", "g3", "g2", "g1", "band", "v2", "fusion")
BLOCK = 128
HEADS = 6
DIM = 256


def make_call(ops, mode, q, k, v, table, length, mask):
    width, heads, d = q.shape
    if mode not in MODES or width > length or length > table.shape[1] * BLOCK:
        raise ValueError((mode, width, length))
    if mode == "fusion":
        pages = table[0, : ceil(length / BLOCK)].long()

        def dense(x):
            return x.index_select(0, pages).view(-1, 1, d)[:length]

        def run_fusion():
            return ops.npu_fusion_attention(
                query=q,
                key=dense(k),
                value=dense(v),
                head_num=heads,
                input_layout="TND",
                scale=d**-0.5,
                atten_mask=mask,
                pre_tockens=2147483647,
                next_tockens=0,
                sparse_mode=3,
                actual_seq_qlen=[width],
                actual_seq_kvlen=[length],
            )[0]

        return run_fusion

    g = int(mode[1:]) if mode.startswith("g") else heads
    copies = heads // g
    # One table per prefill packet, reusable across layers. Only the Q heads
    # are split. Every row sees the same complete sequence with its own causal mask.
    table = table.expand(copies, -1).contiguous()
    common = {
        "input_layout": "TND",
        "block_size": BLOCK,
        "block_table": table,
        "sparse_mode": 4 if mode == "band" else 3,
        "atten_mask": mask,
        "num_key_value_heads": 1,
    }
    if mode in ("v2", "band"):
        common.update(pre_tokens=2147483647, next_tokens=0)
    ends = list(range(width, copies * width + 1, width))
    if mode == "v2":
        op = ops.npu_fused_infer_attention_score_v2
        common.update(
            num_query_heads=g,
            softmax_scale=d**-0.5,
            actual_seq_qlen=ends,
            actual_seq_kvlen=[length] * copies,
        )
    else:
        op = ops.npu_fused_infer_attention_score
        common.update(
            num_heads=g,
            scale=d**-0.5,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=[length] * copies,
        )

    def run():
        x = q
        if copies > 1:
            x = q.view(width, copies, g, d).transpose(0, 1).contiguous().view(-1, g, d)
        out = op(x, k, v, **common)[0]
        if copies > 1:
            out = out.view(copies, width, g, d).transpose(0, 1).contiguous().view_as(q)
        return out

    return run


def bits(t):
    t = t.detach().cpu().contiguous()
    if t.dtype != torch.bfloat16 or not bool(torch.isfinite(t).all()):
        raise ValueError("Expected finite BF16 output")
    return t.view(torch.int16)


def time_calls(active, rounds, iters):
    samples = {m: [] for m in active}
    for step in range(rounds + 1):
        order = list(active)
        start = step % len(order)
        for mode in order[start:] + order[:start]:
            first = torch.npu.Event(enable_timing=True)
            last = torch.npu.Event(enable_timing=True)
            first.record()
            for _ in range(iters):
                active[mode]()
            last.record()
            torch.npu.synchronize()
            if step:
                samples[mode].append(first.elapsed_time(last) / iters)
    return samples


@torch.inference_mode()
def bench(args, ops):
    device = f"npu:{args.device}"
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    mask = torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)
    n = max(168, ceil(args.length / BLOCK))
    table = torch.randperm(2 * n, generator=rng, dtype=torch.int32)[:n].view(1, -1).to(device)
    report = {"seed": args.seed, "length": args.length, "widths": {}}
    for width in args.widths:
        print("width", width, flush=True)
        modes = list(dict.fromkeys(("paged", *args.modes)))
        results = {m: {"bad": []} for m in modes}
        active = {}
        for seed in range(args.checks):

            def data(*shape):
                return torch.randn(shape, generator=rng).bfloat16().to(device)

            q = data(width, HEADS, DIM)
            k, v = data(2 * n, BLOCK, DIM), data(2 * n, BLOCK, DIM)
            if seed % 2:
                q.mul_(4.0)
            active = {}
            for mode in modes:
                result = results[mode]
                if "error" in result or any(result["bad"]):
                    continue
                try:
                    fn = make_call(ops, mode, q, k, v, table, args.length, mask)
                    actual = bits(fn())
                    if actual.shape != q.shape:
                        raise ValueError(f"Unexpected shape {actual.shape}")
                except (RuntimeError, AttributeError, ValueError, TypeError) as exc:
                    if mode == "paged":
                        raise
                    result["error"] = str(exc)[:320]
                    torch.npu.synchronize()
                    continue
                if mode == "paged":
                    ref = actual
                bad = int((actual != ref).sum())
                result["bad"].append(bad)
                if not bad:
                    active[mode] = fn
        samples = time_calls(active, args.rounds, args.iters)
        base = median(samples["paged"])
        for mode, values in samples.items():
            extra = int((bits(active[mode]()) != ref).sum())
            results[mode]["bad"].append(extra)
            if extra:
                if mode == "paged":
                    raise AssertionError("FIA reference was not repeatable")
                continue
            elapsed = median(values)
            results[mode].update(
                samples_ms=values,
                ms=elapsed,
                speedup=base / elapsed,
                delta_16_ms=(base - elapsed) * 16,
            )
        report["widths"][width] = results
        print(json.dumps(results), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--length", type=int, default=20480)
    p.add_argument("--widths", type=int, nargs="+", default=[2048, 5120, 8192, 10240])
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--checks", type=int, default=2)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (
        min(args.checks, args.rounds, args.iters) < 1
        or not 1 <= min(args.widths) <= max(args.widths) <= args.length <= 32768
    ):
        p.error("Invalid lengths or counts")
    if args.out and args.out.exists():
        p.error("Choose an unused output path")
    import torch_npu

    torch.set_num_threads(2)
    torch.npu.set_device(f"npu:{args.device}")
    report = bench(args, torch_npu)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
