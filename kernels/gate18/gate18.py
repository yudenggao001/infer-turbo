# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen TP4 packed GateUp plus BF16 SwiGLU. No implicit activation."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
CORES = (10, 17)
PACKED = (68, 160, 128, 32)


def eligible(m, proj):
    return (
        1 <= m <= 32
        and getattr(proj, "packed_mm", None) is not None
        and tuple(proj.weight.shape) == PACKED
    )


def check(x, w, scale, token, formula, cores):
    if type(cores) is not int or cores not in CORES:
        raise ValueError("Invalid core count")
    if type(formula) is not int or formula not in (-1, 0):
        raise ValueError("Invalid mode")
    if x.ndim != 2 or x.size(1) != 5120 or tuple(w.shape) != PACKED:
        raise ValueError("Expected [M,5120] and packed [68,160,128,32]")
    m = x.size(0)
    if not 1 <= m <= 32:
        raise ValueError("Unsupported number of rows")
    if scale.shape != (8704,) or token.shape != (m,):
        raise ValueError("Expected [8704] and [M] scales")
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
        raise ValueError("Gate18 requires the input device to be current")


@lru_cache(maxsize=1)
def prepare():
    import torch_npu  # noqa: F401

    backend = os.getenv("QWEN_GATE18_BACKEND", "queue")
    if backend == "queue":
        paths = list(ROOT.glob("_gate18_op*.so"))
        if len(paths) != 1:
            raise RuntimeError("Expected one _gate18_op*.so. Run bash build.sh")
        torch.ops.load_library(str(paths[0]))
        return torch.ops.qwen_gate18.run.default
    if backend != "raw" or os.getenv("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Raw Gate18 needs TASK_QUEUE_ENABLE=0 at process startup")
    lib = ctypes.CDLL(str(ROOT / "libgate18.so"))
    launch = lib.run_gate18
    launch.argtypes = [ctypes.c_void_p] * 7 + [
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint32,
    ]
    launch.restype = None

    def dispatch(x, w, scale, token, formula, cores):
        check(x, w, scale, token, formula, cores)
        stream = torch.npu.current_stream(x.device).npu_stream
        y = x.new_empty((x.size(0), 8704 if formula == -1 else 4352), dtype=torch.bfloat16)
        scratch = x.new_empty((cores, 3, 32, 128), dtype=torch.int32)
        args = (x, w, scale, token, y, scratch)
        launch(stream, *(t.data_ptr() for t in args), x.size(0), formula, cores)
        return y

    return dispatch


def run(x, w, scale, token, formula, cores):
    return prepare()(x, w, scale, token, formula, cores)
