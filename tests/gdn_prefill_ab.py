"""Measure one TP4 GDN shard on one NPU, with stale state and real layer weights."""

import argparse
import json
import os
from statistics import median

import torch

from qwen_engine.attention import Batch, Delta, Layout
from qwen_engine.weights import Weights


@torch.inference_mode()
def run(args):
    import torch_npu

    os.environ.update(QWEN_GDN_FRESH="1", QWEN_GDN_SPLIT="1", QWEN_W8A8_PACKED="1")
    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    w = Weights(args.model, device, torch.bfloat16, args.rank, 4, True)
    layout = Layout(w, 2, max(args.rows) + 128, 5, "infer_ops", torch.bfloat16, None)
    idx = w.cfg.layer_types.index("linear_attention")
    a = Delta(w, f"layers.{idx}.linear_attn.", layout)
    if a.proj.packed_mm is None:
        raise ValueError("The prefill comparison needs the packed 4096x5120 GDN projection")
    modes = ("merged", "fresh", "split", "both")
    compact = a.split_proj
    generator = torch.Generator().manual_seed(42)
    for n in args.rows:
        if n < 512:
            raise ValueError("Supply at least 512 rows per call")
        x = torch.randn(n, w.cfg.hidden_size, generator=generator).to(w.device, w.dtype)
        q, step = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        ids = torch.zeros((1, n), dtype=torch.long, device=device)
        b = Batch(layout, ids, [0], [0], prefill=True)
        reads = b.gdn_reads
        continuation = Batch(
            layout, ids[:, :6], [0], [n], torch.ones(1, dtype=torch.int32, device=device)
        )

        def project(b=b, q=q, step=step, dtype=x.dtype):
            y = a.input_projection(b).from_quant(q, step, dtype)
            if isinstance(y, tuple):
                return tuple(t.unsqueeze(0) for t in y)
            return y.unsqueeze(0)

        def invoke(x=x, b=b, project=project):
            return a(x.unsqueeze(0), b, qkvz=project())

        def select(mode, b=b, reads=reads):
            a.split_proj = compact if mode in ("split", "both") else None
            b.gdn_reads = reads if mode in ("fresh", "both") else None

        differences = {}
        for mode in modes:
            select(mode)
            a.history.fill_(0.25)
            a.state.fill_(-0.125)
            y = project()
            if isinstance(y, tuple):
                y = torch.cat(y, -1)
            out = invoke()
            values = [y, out, a.history[0, :3].clone(), a.state[0].clone()]
            values.append(a(x[None, :6], continuation))
            if mode == "merged":
                ref = values
            differences[mode] = [
                int((cur != old).sum()) for cur, old in zip(values, ref, strict=True)
            ]
        samples = {mode: [] for mode in modes}
        for repeat in range(args.repeat + 1):
            for mode in modes if repeat % 2 == 0 else reversed(modes):
                select(mode)
                start = torch.npu.Event(enable_timing=True)
                stop = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(args.iters):
                    invoke()
                stop.record()
                torch.npu.synchronize()
                if repeat:
                    samples[mode].append(start.elapsed_time(stop) / args.iters)
        print(
            json.dumps(
                {
                    "rows": n,
                    "modes": modes,
                    "fields": ["qkvz", "output", "conv", "ssm", "decode_after_prefill"],
                    "mismatches": differences,
                    "samples_ms": samples,
                    "median_ms": {mode: median(s) for mode, s in samples.items()},
                }
            ),
            flush=True,
        )
        if any(any(v) for v in differences.values()):
            raise AssertionError("GDN prefill or continuation changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=(2048, 4096, 8192))
    parser.add_argument("--repeat", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--iters", type=int, choices=range(1, 101), default=10)
    run(parser.parse_args())
