"""Validation for the optional TP4 W8A8 projection kernel."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.weights import Projection, packed_projection


@pytest.mark.parametrize(
    "name,shape,mlp",
    [
        ("mlp.gate_proj", (8704, 5120), True),
        ("mlp.down_proj", (5120, 4352), True),
        ("linear_attn.in_proj_qkv", (4096, 5120), False),
        ("self_attn.q_proj", (3584, 5120), False),
        ("self_attn.o_proj", (5120, 1536), False),
    ],
)
def test_tp4_shapes(name, shape, mlp):
    key = "layers.1." + name
    assert not packed_projection("0", shape, key, False)
    assert packed_projection("1", shape, key, False)
    assert packed_projection("mlp", shape, key, False) == mlp
    assert packed_projection("1", shape, key, True) == ("linear_attn" not in key)
    assert not packed_projection("1", (3072, 4096), key, False)
    assert not packed_projection("1", shape, "other", False)


def test_packed_api_preserves_token_and_scale_order(monkeypatch):
    w = torch.ones(128, 32, dtype=torch.int8)
    scale = torch.ones(128, dtype=torch.bfloat16)
    tiles = w.view(1, 1, 128, 32)
    q = torch.zeros(12, 32, dtype=torch.int8)
    steps = torch.arange(12, dtype=torch.float32).view(12, 1)
    api = SimpleNamespace(
        pack_w8a8_weight=Mock(return_value=tiles),
        w8a8_quant_matmul=Mock(return_value=torch.ones(12, 128, dtype=torch.bfloat16)),
    )
    npu = SimpleNamespace(npu_dynamic_quant=Mock(return_value=(q, steps)))
    monkeypatch.setitem(sys.modules, "infer_ops.ops.quant", api)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    proj = Projection(w, scale, packed=True)
    inp = torch.randn(6, 2, 32).bfloat16().transpose(0, 1)
    assert proj(inp).shape == (2, 6, 128)
    assert proj(inp).shape == (2, 6, 128)
    api.pack_w8a8_weight.assert_called_once_with(w)
    first, packed, scales, pertoken = api.w8a8_quant_matmul.call_args.args
    assert first is q and packed is tiles and scales is scale
    torch.testing.assert_close(pertoken, steps.view(-1))
    torch.testing.assert_close(npu.npu_dynamic_quant.call_args.args[0], inp.reshape(12, 32))
    with pytest.raises(ValueError, match="BF16"):
        proj.from_quant(q, steps, torch.float32)
