# SPDX-License-Identifier: Apache-2.0
"""Optional overlay. All other sizes use the installed Gate16 implementation."""

import sys

import tail20

_base = tail20.original("gate16", sys.path)
_plan = tail20.selected("gate16")
FORMULAS, PACKED = _base.FORMULAS, _base.PACKED
prepare, check = _base.prepare, _base.check


def enabled():
    mode = _base.enabled()
    if _plan and mode is not None:
        if mode != FORMULAS["div"]:
            raise ValueError("QWEN_GATE16_2048 requires QWEN_GATE16=div")
        tail20.prepare()
    return mode


def eligible(m, proj):
    if m == tail20.ROWS and _plan:
        return getattr(proj, "packed_mm", None) is not None and tuple(proj.weight.shape) == PACKED
    return _base.eligible(m, proj)


def run(x, w, scale, token, formula):
    if x.size(0) == tail20.ROWS and _plan:
        if formula != FORMULAS["div"]:
            raise ValueError("Tail20 only implements div")
        return tail20.gate(x, w, scale, token, _plan)
    return _base.run(x, w, scale, token, formula)
