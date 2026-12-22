# SPDX-License-Identifier: Apache-2.0
"""Optional width-eight Qwen3.x TP4 GDN input movement, no model or weight changes."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load():
    """Register the queue-aware op before graph capture, once per worker."""
    libs = list(Path(__file__).resolve().parent.glob("_pack30_op*.so"))
    if len(libs) != 1:
        raise RuntimeError("Expected exactly one _pack30_op*.so. Run bash build.sh first.")
    torch.ops.load_library(str(libs[0]))
    return torch.ops.qwen_pack30.pack


def layout_ok(x, ab):
    """Check physical strides without triggering a torch-npu contiguous conversion."""
    if not isinstance(x, torch.Tensor) or not isinstance(ab, torch.Tensor):
        return False
    if x.ndim != 3 or x.shape[1:] != (8, 4096) or not 1 <= x.size(0) <= 8:
        return False
    return (
        x.device == ab.device
        and x.dtype == ab.dtype == torch.bfloat16
        and x.is_contiguous()
        and ab.shape == (x.size(0), 8, 24)
        and ab.stride(2) == 1
        and ab.stride(1) in (24, 32)
        and (x.size(0) == 1 or ab.stride(0) == 8 * ab.stride(1))
        and x.data_ptr() % 32 == ab.data_ptr() % 32 == 0
    )


def verify_packet(batch):
    return (
        not batch.prefill
        and batch.accepted is not None
        and getattr(batch, "verify_pair", None) is None
        and batch.pages.ndim == 2
    )


class Packer:
    def __init__(self):
        self.op = load()

    def __call__(self, x, ab, batch):
        if verify_packet(batch) and layout_ok(x, ab) and x.device.type == "npu":
            return self.op(x, ab)
        return None
