"""Compare GDN BF16 output projection layouts and tail stores on one NPU."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from qwen_engine.weights import Weights


def methods(x, w, nz, transposed):
    m = x.size(0)

    def direct():
        return F.linear(x, w)

    def split():
        y = x.new_empty(m, w.size(0))
        for src, dst in zip(x.split(2048), y.split(2048), strict=True):
            torch.mm(src, w.t(), out=dst)
        return y

    return {
        "nd": direct,
        "nz": lambda: F.linear(x, nz),
        "nt": lambda: torch.mm(x, transposed),
        "split": split,
    }


@torch.inference_mode()
def main():
    import torch_npu

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[8, 32, 128, 2048, 5120, 8192, 10240])
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    reader = Weights(a.model, device, torch.bfloat16, rank=0, tp=4)
    weights = []
    for i in [0, 1, 2, 4, 5, 6]:
        w = reader.project((f"layers.{i}.linear_attn.out_proj", 1)).weight
        assert w.shape == (5120, 1536) and w.dtype == torch.bfloat16
        weights.append((w, torch_npu.npu_format_cast(w.contiguous(), 29), w.t().contiguous()))
    rng = torch.Generator().manual_seed(601)
    for m in a.rows:
        choices = [methods(torch.randn(m, 1536, generator=rng).to(w), *args) for args in weights]
        diffs = {k: 0 for k in choices[0]}
        for c in choices:
            expected = c["nd"]().view(torch.int16)
            for k, fn in c.items():
                diffs[k] += int((fn().view(torch.int16) != expected).sum().item())
        samples = {k: [] for k in choices[0]}
        for _ in range(3):
            for c in choices:
                for fn in c.values():
                    fn()
        torch.npu.synchronize()
        for r in range(a.rounds):
            for key in list(samples)[:: 1 if r % 2 == 0 else -1]:
                b = torch.npu.Event(enable_timing=True)
                e = torch.npu.Event(enable_timing=True)
                b.record()
                for _ in range(3):
                    for c in choices:
                        c[key]()
                e.record()
                e.synchronize()
                samples[key].append(b.elapsed_time(e) * 1000 / (3 * len(choices)))
        print(
            json.dumps(
                {
                    "rows": m,
                    "weights": len(choices),
                    "diffs": diffs,
                    "median_us": {k: median(v) for k, v in samples.items()},
                    "samples": samples,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
