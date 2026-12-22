# SPDX-License-Identifier: Apache-2.0
"""Explicit M=2048 TP4 prefill variants. This module performs no padding."""

import os
from functools import lru_cache
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
ROWS = 2048
PLANS = {"gate16": (19, 20), "qkv17": (40, 41)}


def selected(name):
    var = "QWEN_" + name.upper() + "_2048"
    choices = (0, *PLANS[name])
    value = os.getenv(var, "0")
    if value not in tuple(map(str, choices)):
        raise ValueError(f"{var} must be one of {choices}")
    return int(value)


def original(name, paths):
    """Load an existing gate16 or qkv17 from the supplied path, skipping our shim."""
    if name not in PLANS:
        raise ValueError(name)
    paths = [p for p in paths if Path(p).resolve() != ROOT / "overlay"]
    spec = PathFinder.find_spec(name, paths)
    if spec is None or spec.loader is None or not spec.origin:
        raise RuntimeError(f"Keep the original compiled {name} directory on PYTHONPATH")
    if Path(spec.origin).resolve().parent == ROOT / "overlay":
        raise RuntimeError(f"Found recursive {name} shim")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def prepare():
    import torch_npu  # noqa: F401

    paths = list(ROOT.glob("_tail20_op*.so"))
    if len(paths) != 1:
        raise RuntimeError("Build the Tail20 extension first with bash build.sh")
    torch.ops.load_library(str(paths[0]))
    return torch.ops.qwen_tail20.gate.default, torch.ops.qwen_tail20.qkv.default


def gate(x, weight, scale, token, plan, debug=False):
    return prepare()[0](x, weight, scale, token, plan, debug)


def qkv(x, weight, scale, token, plan):
    return prepare()[1](x, weight, scale, token, plan)
