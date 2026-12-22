# SPDX-License-Identifier: Apache-2.0
"""Optional overlay. All other sizes use the installed QKV17 implementation."""

import sys

import tail20
import torch

_base = tail20.original("qkv17", sys.path)
_plan = tail20.selected("qkv17")
PACKED, prepare, check = _base.PACKED, _base.prepare, _base.check


def eligible(m):
    return (m == tail20.ROWS and bool(_plan)) or _base.eligible(m)


class Projection(_base.Projection):
    eligible = staticmethod(eligible)

    def __init__(self, source, channels):
        super().__init__(source, channels)
        if _plan:
            tail20.prepare()

    def from_quant(self, q, step, dtype):
        if q.size(0) == tail20.ROWS and _plan:
            if dtype != torch.bfloat16:
                raise ValueError("QKV17 requires BF16 output")
            return tail20.qkv(q, self.source.weight, self.source.scale, step.reshape(-1), _plan)
        return super().from_quant(q, step, dtype)
