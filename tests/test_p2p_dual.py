"""W8A8 target attention from fused TP4 quantized projections."""

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from qwen_engine import p2p
from qwen_engine.model import Model, Runner
from qwen_engine.weights import Projection
from tests.test_p2p import _fused, _quantized, _rings
from tests.tiny import tiny
from tests.width_parity import compare


def _dual(*args):
    return *_quantized(*args), _fused(*args)[0]


def _from_quant(self, q, step, dtype):
    assert q.ndim == 2 and q.dtype == torch.int8 and step.shape == (len(q),)
    acc = q.int() @ self.weight.t().int()
    return (acc.float() * step[:, None] * self.scale).to(dtype)


def _tiny_model(tmp_path, monkeypatch, mode):
    for name in ("QWEN_P2P_DECODE", "QWEN_P2P_QUANT", "QWEN_GDN_FULL"):
        monkeypatch.delenv(name, raising=False)
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        draft=15,
        slots=8,
        max_length=96,
    )
    # Both attention kinds must consume a preceding MLP reduction.
    model.layers.append(copy.deepcopy(model.layers[0]))
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    ops.p2p_ar_rmsnorm_quant.side_effect = _quantized
    ops.p2p_ar_rmsnorm_quant_dual.side_effect = _dual
    model.p2p = _rings(ops)
    model.p2p_quant = True
    model.p2p_attn = mode
    monkeypatch.setattr(Projection, "from_quant", _from_quant)
    return model


@pytest.mark.parametrize("mode", ["attn", "dual"])
def test_attention_width_parity(tmp_path, monkeypatch, mode):
    model = _tiny_model(tmp_path, monkeypatch, mode)
    ids = torch.arange(8 * 24).reshape(8, 24) % 123 + 3
    # Same verified prefix must produce bitwise-identical hidden rows.
    assert compare(model, ids, 8, 16) == [0, 0, 0]


@pytest.mark.parametrize("mode", ["attn", "dual"])
def test_attention_projections_and_norm_order(tmp_path, monkeypatch, mode):
    model = _tiny_model(tmp_path, monkeypatch, mode)
    first, full, delta = model.layers
    rows = [1, 0]
    prompt = torch.tensor([[1, 7, 3, 2, 6], [4, 2, 9, 1, 1]])

    def run():
        runner = Runner(model)
        result = [runner.prefill(rows, prompt, [0, 0])]
        model.p2p.ops.p2p_ar_rmsnorm_quant.assert_not_called()
        model.p2p.ops.p2p_ar_rmsnorm_quant_dual.assert_not_called()
        for _ in range(3):
            result.append(runner.decode(rows))
        return result, runner.pending[rows], delta.attn.state[:32]

    model.p2p_attn = "1"
    ref = run()
    expected = ref[0], ref[1], ref[2].clone()
    ops = model.p2p.ops
    ops.reset_mock()
    model.p2p_attn = mode
    with (
        patch.object(first.attn.proj, "from_quant", wraps=first.attn.proj.from_quant) as first_q,
        patch.object(full.attn.qkv, "from_quant", wraps=full.attn.qkv.from_quant) as full_q,
        patch.object(delta.attn.proj, "from_quant", wraps=delta.attn.proj.from_quant) as delta_q,
    ):
        actual = run()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert first_q.call_count == 0
    assert full_q.call_count == 3
    assert delta_q.call_count == (3 if mode == "dual" else 0)
    assert ops.p2p_ar_rmsnorm.call_count == (3 if mode == "dual" else 6)
    assert ops.p2p_ar_rmsnorm_quant.call_count == 12
    assert ops.p2p_ar_rmsnorm_quant_dual.call_count == delta_q.call_count
    for call in ops.p2p_ar_rmsnorm_quant_dual.call_args_list:
        assert call.args[0].shape == (32, 16)
        assert call.args[2] is delta.pre.weight
        assert call.args[3] is model.p2p.ipc and call.args[4] is model.p2p.gen
        assert call.args[5:] == (delta.pre.eps, 0.0)


def test_dual_rejects_conflicting_modes(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_P2P_QUANT", "dual")
    monkeypatch.delenv("QWEN_P2P_DECODE", raising=False)
    with pytest.raises(ValueError, match="QWEN_P2P_DECODE"):
        Model(tmp_path)
    monkeypatch.setenv("QWEN_P2P_DECODE", "1")
    monkeypatch.setenv("QWEN_GDN_FULL", "1")
    with pytest.raises(ValueError, match="QWEN_GDN_FULL"):
        Model(tmp_path)


def test_dual_requirements_and_self_check(tmp_path, monkeypatch):
    model = _tiny_model(tmp_path, monkeypatch, "dual")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("QWEN_P2P_QUANT", "dual")
    model.device = SimpleNamespace(type="npu")
    model.tp = 4
    model.cfg.hidden_size = 5120
    _, full, delta = model.layers
    with patch.object(p2p, "_rings") as create:
        with patch.object(full.attn.qkv, "scale", None), pytest.raises(ValueError, match="QKV"):
            p2p.prepare(model)
        with (
            patch.object(delta.attn, "full", object()),
            pytest.raises(ValueError, match="GDN_FULL"),
        ):
            p2p.prepare(model)
        create.assert_not_called()
        rings = create.return_value
        rings.ops.provider_info.return_value = {"ar_rms_quant": "registered"}
        with (
            patch.object(rings.ops, "p2p_ar_rmsnorm_quant_dual", None),
            pytest.raises(RuntimeError, match="quant_dual"),
        ):
            p2p.prepare(model)
        assert p2p.prepare(model) is rings and model.p2p_attn == "dual"
        assert rings.check_quant.call_count == 2
        rings.check_quant.assert_called_with(0, delta.pre, 8, 16, dual=True)


@pytest.mark.parametrize("fault", ["rank", "width", "value", "code", "residual", "step", None])
def test_dual_probe_catches_mismatch(fault):
    def op(*args):
        q, step, r, h = _dual(args[0] * 10, *args[1:])
        if len(q) == 1 and fault == "value":
            h[0, 0] = float("nan")
        if len(q) == 12:  # B3 with four verified positions
            if fault == "width":
                h[0, 0] += 1
            if fault == "code":
                q[0, 0] += 1
            if fault == "step":
                step[0] += 1
            if fault == "residual":
                r[0, 0] += 1
        return q, step, r, h

    def broadcast(value, src):
        if fault == "rank" and value.dtype == torch.bfloat16:
            value[0, 0, 0] += 1

    norm = SimpleNamespace(weight=torch.ones(5120, dtype=torch.bfloat16), eps=1e-6)
    ops = MagicMock()
    ops.p2p_ar_rmsnorm_quant_dual.side_effect = op
    rings = _rings(ops)
    with patch.object(p2p.dist, "broadcast", broadcast), patch.object(p2p.dist, "all_reduce"):
        if fault:
            with pytest.raises(RuntimeError, match="verification width"):
                rings.check_quant(0, norm, 4, 4, dual=True)
        else:
            rings.check_quant(0, norm, 4, 4, dual=True)
