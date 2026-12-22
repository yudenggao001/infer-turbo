# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen TP4 packed W8A8 QKVZ with two contiguous BF16 outputs."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PACKED = (32, 160, 128, 32)


def eligible(m):
    # The host selector uses plan 40 up to and including 2432 rows.
    return 2432 < m <= 32768


class Projection:
    """Provide both entry points used by Delta and the overlap path."""

    eligible = staticmethod(eligible)

    def __init__(self, source, channels):
        if (
            channels != 2560
            or source.packed_mm is None
            or tuple(source.weight.shape) != PACKED
            or source.scale is None
            or source.scale.shape != (4096,)
            or source.scale.dtype != torch.bfloat16
            or source.weight.dtype != torch.int8
        ):
            raise ValueError("QWEN_QKV17 needs TP4 packed QKVZ [4096,5120], QKV=2560")
        self.source = source
        self.op = prepare()

    def from_quant(self, q, step, dtype):
        if dtype != torch.bfloat16:
            raise ValueError("QKV17 requires BF16 output")
        return self.op(q, self.source.weight, self.source.scale, step.reshape(-1))

    def __call__(self, x):
        import torch_npu

        rows = x.reshape(-1, x.size(-1)).contiguous()
        q, step = torch_npu.npu_dynamic_quant(rows, dst_type=torch.int8)
        return tuple(y.view(*x.shape[:-1], -1) for y in self.from_quant(q, step, x.dtype))


def check(x, w, scale, token):
    if x.ndim != 2 or x.size(1) != 5120 or tuple(w.shape) != PACKED:
        raise ValueError("Expected [M,5120] and packed [32,160,128,32]")
    m = x.size(0)
    if not eligible(m):
        raise ValueError("Unsupported number of rows")
    if scale.shape != (4096,) or token.shape != (m,):
        raise ValueError("Expected [4096] and [M] scales")
    args = x, w, scale, token
    if tuple(t.dtype for t in args) != (
        torch.int8,
        torch.int8,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError("Expected int8/int8/bfloat16/float32")
    if x.device.type != "npu" or any(t.device != x.device or not t.is_contiguous() for t in args):
        raise ValueError("Expected dense inputs on one NPU")
    import torch_npu

    if any(t.data_ptr() % 32 or torch_npu.get_npu_format(t) not in (0, 2) for t in args):
        raise ValueError("Expected aligned ND tensors")
    if torch.npu.current_device() != x.device.index:
        raise ValueError("Qkv17 requires the input device to be current")


@lru_cache(maxsize=1)
def prepare():
    import torch_npu  # noqa: F401

    backend = os.getenv("QWEN_QKV17_BACKEND", "queue")
    if backend == "queue":
        paths = list(ROOT.glob("_qkv17_op*.so"))
        if len(paths) != 1:
            raise RuntimeError("Expected one _qkv17_op*.so. Run bash build.sh")
        torch.ops.load_library(str(paths[0]))
        return torch.ops.qwen_qkv17.run.default
    if backend != "raw" or os.getenv("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Raw Qkv17 needs TASK_QUEUE_ENABLE=0 at process startup")
    lib = ctypes.CDLL(str(ROOT / "libqkv17.so"))
    launch = lib.run_qkv17
    launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint32]
    launch.restype = None

    def dispatch(x, w, scale, token):
        check(x, w, scale, token)
        stream = torch.npu.current_stream(x.device).npu_stream
        qkv = x.new_empty((x.size(0), 2560), dtype=torch.bfloat16)
        z = x.new_empty((x.size(0), 1536), dtype=torch.bfloat16)
        scratch = x.new_empty((20, 3, 128, 128), dtype=torch.int32)
        args = (x, w, scale, token, qkv, z, scratch)
        launch(stream, *(t.data_ptr() for t in args), x.size(0))
        return qkv, z

    return dispatch
