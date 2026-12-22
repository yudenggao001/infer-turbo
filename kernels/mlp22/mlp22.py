# SPDX-License-Identifier: Apache-2.0
"""Standalone opt-in single-NPU down projection for TP4 packed weights."""

from functools import lru_cache
from pathlib import Path

import torch

K = 4352
N = 5120
PACKED = (40, 136, 128, 32)
ROOT = Path(__file__).resolve().parent


def eligible(x, proj):
    return (
        x.ndim == 2
        and 1280 <= x.shape[0] <= 10240
        and x.shape[1] == K
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and getattr(proj, "packed_mm", None) is not None
        and tuple(proj.weight.shape) == PACKED
        and proj.weight.dtype == torch.int8
        and proj.scale.shape == (N,)
        and proj.scale.dtype == torch.bfloat16
    )


@lru_cache(maxsize=1)
def prepare():
    import torch_npu  # noqa: F401

    libs = list(ROOT.glob("_mlp22_op*.so"))
    if len(libs) != 1:
        raise RuntimeError("Build with bash build.sh before importing MLP22")
    torch.ops.load_library(str(libs[0]))
    return torch.ops.qwen_mlp22


def run(x, packed, scales):
    """Only after the device, shape and weights have passed bench.py."""
    return prepare().down(x, packed, scales, False)[0]


def segments(m, bid):
    """Reference segment mapping for CTA bid in infer-ops plan 83."""
    if not 1280 <= m <= 10240 or not 0 <= bid < 20:
        raise ValueError("Unsupported shape or block ID")
    height = (m + 127) // 128
    full, rem = divmod(height, 20)
    for r in range(full):
        yield (r * 20 + bid, 0, 40)
    pos = full * 800 + bid * 2 * rem
    end = pos + 2 * rem
    while pos < end:
        row, col = divmod(pos, 40)
        size = min(40 - col, end - pos)
        yield row, col, size
        pos += size


def retained(m, audit):
    """Every valid (destination, original row, count) left in quant storage."""
    banks = 5 if audit else 2
    last = {}
    for bid in range(20):
        for i, (row, _, _) in enumerate(segments(m, bid)):
            slot = bid * banks + i % banks
            last[slot] = row
    for slot, row in sorted(last.items()):
        yield slot * 128, row * 128, min(128, m - row * 128)
