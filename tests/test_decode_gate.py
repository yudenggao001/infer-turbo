import sys
from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine.model import FeedForward


def mock_mlp(monkeypatch):
    monkeypatch.setenv("QWEN_GATE18", "17")

    class Packed:
        weight = object()
        scale = object()

        def __call__(self, x):
            return x.new_zeros((*x.shape[:-1], 8704))

    def quantize(x, *, dst_type):
        assert x.is_contiguous() and x.ndim == 2 and dst_type == torch.int8
        return x.to(dst_type), torch.ones(x.size(0), 1)

    def gate(q, weight, scale, step, mode, cores):
        assert mode == 0 and cores == 17 and weight is Packed.weight
        assert scale is Packed.scale and step.shape == (q.size(0),)
        return q[:, :4352].bfloat16()

    module = NS(eligible=lambda m, p: isinstance(p, Packed), prepare=lambda: gate)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_dynamic_quant=quantize))
    monkeypatch.setitem(sys.modules, "gate18", module)
    return NS(
        tp=4,
        cfg=NS(q4=False, num_experts=0),
        project=lambda *args: Packed() if len(args) == 2 else lambda x: x,
    )


@pytest.mark.parametrize("b,t", [(1, 1), (4, 1), (8, 4), (1, 32), (3, 11)])
def test_opt_in_decode(monkeypatch, b, t):
    layer = FeedForward(mock_mlp(monkeypatch), "model.layers.0.mlp.")
    x = torch.ones(b, t, 10240, dtype=torch.bfloat16)[..., ::2]
    y = layer(x)
    assert y.shape == (b, t, 4352)
    assert (y == int(b * t <= 32)).all()


def test_reject_unsupported_config(monkeypatch):
    w = mock_mlp(monkeypatch)
    w.tp = 2
    with pytest.raises(ValueError, match="TP4"):
        FeedForward(w, "mlp.")
    monkeypatch.delenv("QWEN_GATE18")
    assert FeedForward(w, "mlp.").decode_gate is None
