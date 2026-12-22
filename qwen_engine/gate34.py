"""Optional TP4 Gate16+Quant22 prefill. Keep the original gate for other shapes."""

import os
from functools import lru_cache
from importlib.util import find_spec

import torch


def registered():
    return getattr(torch.ops.qwen_gate16, "run", None), getattr(torch.ops.qwen_gate34, "run", None)


@lru_cache(maxsize=1)
def load_pair():
    # The probe library already contains the unmodified Gate16 registration.
    control, candidate = registered()
    if control is None and candidate is None:
        spec = find_spec("_gate34_op")
        if spec is None or not spec.origin or not spec.origin.endswith(".so"):
            raise RuntimeError("Add the compiled _gate34_op*.so directory to PYTHONPATH")
        torch.ops.load_library(spec.origin)
        control, candidate = registered()
    if control is None or candidate is None:
        raise RuntimeError("Start a fresh worker without preloading the standalone Gate16 library")
    return control.default, candidate.default


class Combined:
    def __init__(self):
        if os.getenv("QWEN_GATE16", "div") != "div":
            raise ValueError("Start a new worker for a different Gate16 formula")
        self.control, self.candidate = load_pair()
        self.tail = None
        if os.getenv("QWEN_GATE16_2048", "0") != "0":
            import tail20

            plan = tail20.selected("gate16")
            tail20.prepare()
            self.tail = lambda *args: tail20.gate(*args, plan)

    def enabled(self):
        return 0  # Gate16 div

    def eligible(self, m, proj):
        return (
            (2560 <= m <= 32768 and m % 128 == 0 or m == 2048 and self.tail is not None)
            and getattr(proj, "packed_mm", None) is not None
            and tuple(proj.weight.shape) == (68, 160, 128, 32)
        )

    def run(self, x, w, scale, step, formula):
        if x.size(0) == 2048 and self.tail is not None:
            return self.tail(x, w, scale, step)
        return self.control(x, w, scale, step, formula)


def prepare(model, flag):
    if not (
        flag == "1"
        and model.tp == 4
        and not model.cfg.q4
        and not model.cfg.num_experts
        and model.prefill_quant == "1"
        and os.getenv("QWEN_RS_PREFILL") == "1"
        and os.getenv("QWEN_GATE16") == "div"
        and os.getenv("QWEN_GATE16_BACKEND", "queue") == "queue"
        and os.getenv("QWEN_RS_MLP", "0") == "0"
    ):
        raise ValueError(
            "QWEN_GATE34=1 needs dense TP4, RS_PREFILL=1, PREFILL_QUANT=1, "
            "GATE16=div, queue and RS_MLP=0"
        )
    for layer in model.layers:
        down = layer.mlp.out
        if not (
            getattr(down, "packed_mm", None) is not None
            and down.weight.shape == (40, 136, 128, 32)
            and down.weight.dtype == torch.int8
            and down.scale is not None
            and down.scale.dtype == torch.bfloat16
            and down.scale.shape == (5120,)
        ):
            raise ValueError("Gate34 needs packed W8A8 Down [5120,4352]")
    model.gate34_pair = Combined()
    model.rs_gate34 = model.gate34_pair.candidate


def project(op, q, step, gate, down, rows, aligned):
    """Use only the original Down M. Replicate its last real row before the same RS."""
    y, codes, scales = op(q, gate.weight, gate.scale, step, False)
    n = aligned if rows < aligned <= y.size(0) else rows
    result = down.from_quant(codes[:n], scales[:n], y.dtype)
    if n > rows:
        result[rows:].copy_(result[rows - 1 : rows])
    return result
