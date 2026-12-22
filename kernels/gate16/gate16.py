# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen TP4 packed GateUp plus BF16 SwiGLU. No implicit activation."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
FORMULAS = {"div": 0, "sigmoid": 1, "product": 2}
PACKED = (68, 160, 128, 32)


def enabled():
    mode = os.getenv("QWEN_GATE16", "0")
    if mode == "0":
        return None
    if mode not in FORMULAS:
        raise ValueError("QWEN_GATE16 must be 0, div, sigmoid or product")
    prepare()
    return FORMULAS[mode]


def eligible(m, proj):
    return (
        2560 <= m <= 32768
        and m % 128 == 0
        and getattr(proj, "packed_mm", None) is not None
        and tuple(proj.weight.shape) == PACKED
    )


def check(x, w, scale, token, formula):
    if type(formula) is not int or formula not in (-1, 0, 1, 2):
        raise ValueError("Invalid mode")
    if x.ndim != 2 or x.size(1) != 5120 or tuple(w.shape) != PACKED:
        raise ValueError("Expected [M,5120] and packed [68,160,128,32]")
    m = x.size(0)
    if not (2560 <= m <= 32768 and m % 128 == 0):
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
        raise ValueError("Gate16 requires the input device to be current")


@lru_cache(maxsize=1)
def prepare():
    import torch_npu  # noqa: F401

    backend = os.getenv("QWEN_GATE16_BACKEND", "queue")
    if backend == "queue":
        paths = list(ROOT.glob("_gate16_op*.so"))
        if len(paths) != 1:
            raise RuntimeError("Expected one _gate16_op*.so. Run bash build.sh")
        torch.ops.load_library(str(paths[0]))
        return torch.ops.qwen_gate16.run.default
    if backend != "raw" or os.getenv("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Raw Gate16 needs TASK_QUEUE_ENABLE=0 at process startup")
    lib = ctypes.CDLL(str(ROOT / "libgate16.so"))
    launch = lib.run_gate16
    launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32, ctypes.c_int32]
    launch.restype = None

    def dispatch(x, w, scale, token, formula):
        check(x, w, scale, token, formula)
        stream = torch.npu.current_stream(x.device).npu_stream
        y = x.new_empty((x.size(0), 8704 if formula == -1 else 4352), dtype=torch.bfloat16)
        scratch = x.new_empty((20, 3, 128, 128), dtype=torch.int32)
        args = (x, w, scale, token, y, scratch)
        launch(stream, *(t.data_ptr() for t in args), x.size(0), formula)
        return y

    return dispatch


def run(x, w, scale, token, formula):
    return prepare()(x, w, scale, token, formula)
