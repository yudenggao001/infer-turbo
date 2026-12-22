# SPDX-License-Identifier: Apache-2.0
"""Identify BF16 npu_dynamic_quant arithmetic without loading the model."""

import argparse
import json

import torch


def stimulus():
    # All 128 possible normal BF16 significands for row maxima and all
    # positive/negative BF16 values within ten powers of two of each maximum.
    high = torch.arange(128, 256, dtype=torch.float32)[:, None] / 128
    mant = torch.arange(128, 256, dtype=torch.float32)
    values = (mant[None] / 128 * 2.0 ** -torch.arange(10)[:, None]).flatten()
    pos = torch.minimum(high, values)
    return torch.cat([pos, -pos, -pos, pos], dim=1).bfloat16()


def analyze(x, q, s):
    h = x.float()
    vmax = h.abs().amax(-1, keepdim=True)
    scales = {
        "div": vmax / 127,
        "mul": vmax * (1 / 127),
        "rinv": (127 / vmax).reciprocal(),
    }
    codes = {"mul127": h * (127 / vmax), "divmax": (h / vmax) * 127}
    for key, scale in scales.items():
        codes["div_" + key] = h / scale
        codes["inv_" + key] = h * scale.reciprocal()
    return {
        "scale_bad": {k: int((v.flatten() != s.flatten()).sum()) for k, v in scales.items()},
        "int8_bad": {
            k + suffix: int((z.round().to(torch.int8) != q).sum())
            for k, y in codes.items()
            for suffix, z in (("_fp32", y), ("_half", y.half().float()))
        },
    }


def main():
    import torch_npu

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    torch.npu.set_device(a.device)
    torch.set_num_threads(2)

    def quant(x):
        q, s = torch_npu.npu_dynamic_quant(x.to(f"npu:{a.device}"), dst_type=torch.int8)
        return q.cpu(), s.cpu().flatten()

    x = stimulus()
    for m in [8, 32, 64, 96, 128]:
        pairs = [quant(v) for v in x.split(m)]
        q, s = [torch.cat(z) for z in zip(*pairs, strict=True)]
        print(json.dumps({"rows": m, **analyze(x, q, s)}), flush=True)
    x = torch.zeros((8, 5120), dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([0, 1e-37, 1e-32, 1e-28, 1e-20, 1e-12, 1e-7, 1])
    q, s = quant(x)
    print(
        json.dumps({"peak": x[:, 0].tolist(), "codes": q[:, :2].tolist(), "scales": s.tolist()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
