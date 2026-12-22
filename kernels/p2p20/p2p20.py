# SPDX-License-Identifier: Apache-2.0
"""Quantized reduction sharing P2P19's live symmetric allocation and row layout."""

from functools import cache
from itertools import product
from pathlib import Path

import torch


def modes():
    parts = [
        ["div", "mul", "rinv"],
        ["div", "inv", "mul127", "divmax", "pre127", "invmax"],
        ["fp32", "half"],
        ["safe", "one", "raw"],
    ]
    return {
        ".".join(names): sum(
            p.index(n) << shift for p, n, shift in zip(parts, names, (0, 2, 5, 6), strict=True)
        )
        for names in product(*parts)
    }


MODES = modes()


@cache
def load():
    import torch_npu  # noqa: F401

    paths = list(Path(__file__).resolve().parent.glob("_p2p20_op*.so"))
    if len(paths) != 1:
        raise RuntimeError("Expected exactly one _p2p20_op*.so. Build P2P20 first.")
    torch.ops.load_library(str(paths[0]))
    return torch.ops.qwen_p2p20


def probe(x, mode):
    return load().probe.default(x, MODES[mode])


class Bound:
    """Wrap the already initialized p2p19.Bound. No second SHMEM allocation."""

    def __init__(self, ring, mode):
        if mode not in MODES:
            raise ValueError("Choose an explicit device-validated P2P20 mode")
        self.ring, self.mode = ring, MODES[mode]
        self.op = load().run.default

    def call(self, x, residual, gamma, eps, *, audit=False):
        ring = self.ring
        rings = ring.rings
        if rings.ops is None or rings.ipc.data_ptr() != ring.address:
            raise RuntimeError("Closed or changed P2P ring")
        values = self.op(
            x,
            residual,
            gamma,
            rings.ipc,
            rings.gen,
            ring.rank,
            *ring.peers,
            eps,
            self.mode,
            audit,
        )
        return values if audit else values[:3]
