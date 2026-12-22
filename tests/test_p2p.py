"""P2P dispatch, fused residual order, and SHMEM lifetime without an NPU."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from qwen_engine import p2p
from qwen_engine.model import Model, Runner
from tests.tiny import tiny


def _fused(x, r, gamma, ipc, gen, eps, offset):
    assert x.ndim == r.ndim == 2
    assert gamma.shape == (x.size(-1),)
    assert offset == 0.0
    result = x + r
    return F.rms_norm(result, (result.size(-1),), gamma, eps), result


def _rings(ops):
    with patch.object(p2p, "_uid", return_value=b"test-group"):
        return p2p.DecodeRings(ops, [], 0, torch.device("cpu", 0))


@pytest.mark.parametrize("draft", [0, 5])
def test_fused_target_only(tmp_path, monkeypatch, draft):
    monkeypatch.delenv("QWEN_P2P_DECODE", raising=False)
    path = tiny(tmp_path, mtp=True)
    model = Model(path, dtype=torch.bfloat16, draft=draft, slots=2, max_length=96)
    assert model.p2p is None
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    rings = _rings(ops)
    rows = [1, 0]
    prompt = torch.tensor([[1, 7, 3, 2, 6], [4, 2, 9, 1, 1]])

    def run():
        runner = Runner(model)
        out = [runner.prefill(rows, prompt, [0, 0])]
        ops.p2p_ar_rmsnorm.assert_not_called()
        for _ in range(3):
            out.append(runner.decode(rows))
        return out

    expected = run()
    model.p2p = rings
    assert run() == expected
    assert ops.p2p_ar_rmsnorm.call_count == 3 * 2 * len(model.layers)
    for call in ops.p2p_ar_rmsnorm.call_args_list:
        assert call.args[0].shape == (len(rows) * (draft + 1), 16)
        assert call.args[3] is rings.ipc and call.args[4] is rings.gen
    norms = [model.layers[0].post, model.layers[1].pre, model.layers[1].post, model.norm]
    for call, norm in zip(ops.p2p_ar_rmsnorm.call_args_list[:4], norms, strict=True):
        assert call.args[2] is norm.weight
        assert call.args[5] == norm.eps


def test_setup_failure_and_shutdown():
    ops = MagicMock()
    ops.alloc_shmem_uint8.side_effect = RuntimeError("allocation failed")
    with pytest.raises(RuntimeError, match="allocation failed"):
        _rings(ops)
    ops.finalize_shmem.assert_called_once()
    ops = MagicMock()
    rings = _rings(ops)
    ops.init_shmem.assert_called_once_with(0, 4, 32 << 20, b"test-group")
    ops.alloc_shmem_uint8.assert_called_once_with(3 * 3956736, 0)
    assert rings.gen.dtype == torch.int64 and rings.gen.shape == (384,)
    assert not torch.count_nonzero(rings.gen)
    ops.shmem_barrier_all.assert_called_once()
    with patch.object(torch, "npu", create=True) as device:
        rings.close()
        rings.close()
    device.synchronize.assert_called_once()
    ops.finalize_shmem.assert_called_once()


def test_invalid_config_before_loading_extension(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_P2P_QUANT", raising=False)
    monkeypatch.setenv("QWEN_P2P_DECODE", "1")
    with pytest.raises(ValueError, match="QWEN_P2P_DECODE"):
        Model(tiny(tmp_path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    model = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        embed=SimpleNamespace(dtype=torch.bfloat16),
        cfg=SimpleNamespace(hidden_size=5120, q4=False, num_experts=0),
        layout=SimpleNamespace(slots=10),
        tp=4,
        draft=16,
        rank=0,
        norm=MagicMock(),
    )
    with patch.object(p2p, "_rings") as rings:
        with pytest.raises(ValueError, match="160"):
            p2p.prepare(model)
        rings.assert_not_called()
        model.layout.slots = 8
        p2p.prepare(model)
        rings.return_value.check.assert_called_once_with(0, model.norm)


@pytest.mark.parametrize("fault", ["rank", "width", "value", None])
def test_probe_rejects_different_norm_or_residual(fault):
    def op(*args):
        if args[0].size(0) == 1 and fault != "value":
            return _fused(args[0] * 10, *args[1:])
        y, r = _fused(*args)
        if fault == "width" and y.size(0) == 8:
            y[0, 0] += 1
        return y, r

    def broadcast(t, src):
        if fault == "rank":
            t[0, 0, 0] += 1

    norm = SimpleNamespace(weight=torch.ones(5120, dtype=torch.bfloat16), eps=1e-6)
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = op
    rings = _rings(ops)
    with patch.object(p2p.dist, "broadcast", broadcast), patch.object(p2p.dist, "all_reduce"):
        if fault:
            with pytest.raises(RuntimeError, match="verification width"):
                rings.check(0, norm)
        else:
            rings.check(0, norm)


def _quantized(*args):
    y, residual = _fused(*args)
    step = y.float().abs().amax(dim=-1) / 127
    step = torch.where(step == 0, 1.0, step)
    codes = (y.float() / step[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, step, residual


@pytest.mark.parametrize("draft", [0, 5])
def test_quantized_target_bypasses_requantization(tmp_path, monkeypatch, draft):
    monkeypatch.delenv("QWEN_P2P_DECODE", raising=False)
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        dtype=torch.bfloat16,
        draft=draft,
        slots=2,
        max_length=96,
    )
    rows = [1, 0]
    prompt = torch.tensor([[1, 7, 3, 2, 6], [4, 2, 9, 1, 1]])
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    rings = _rings(ops)
    model.p2p = rings

    def run():
        runner = Runner(model)
        result = [runner.prefill(rows, prompt, [0, 0])]
        ops.p2p_ar_rmsnorm_quant.assert_not_called()
        for _ in range(3):
            result.append(runner.decode(rows))
        return result

    expected = run()
    ops.reset_mock()
    packets = []

    def produce(*args):
        q, step, r = _quantized(*args)
        packets.append((q, step))
        return q, step, r

    def prepare_projection(proj):
        def consume(q, step, dtype):
            saved_q, saved_step = packets.pop()
            assert q is saved_q and step is saved_step
            assert q.shape == (2 * (1 + draft), 16) and step.shape == (q.size(0),)
            assert dtype == torch.bfloat16
            out = q.int() @ proj.weight.int().t()
            return (out.float() * step[:, None] * proj.scale.float()).to(dtype)

        monkeypatch.setattr(proj, "from_quant", MagicMock(side_effect=consume), raising=False)

    for layer in model.layers:
        prepare_projection(layer.mlp.gate_up)
    ops.p2p_ar_rmsnorm_quant.side_effect = produce
    model.p2p_quant = True
    assert run() == expected
    assert not packets
    assert ops.p2p_ar_rmsnorm_quant.call_count == ops.p2p_ar_rmsnorm.call_count == 6
    for i, call in enumerate(ops.p2p_ar_rmsnorm_quant.call_args_list):
        layer = model.layers[i % len(model.layers)]
        assert layer.mlp.gate_up.from_quant.call_count == 3
        assert call.args[2] is layer.post.weight
        assert call.args[3] is rings.ipc and call.args[4] is rings.gen
        assert call.args[5:] == (layer.post.eps, 0.0)
    for call in ops.p2p_ar_rmsnorm.call_args_list:
        assert call.args[1].dtype == torch.bfloat16
        assert call.args[1].shape == (2 * (1 + draft), 16)


def test_quant_requirements_and_checks(monkeypatch):
    monkeypatch.setenv("QWEN_P2P_QUANT", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    proj = SimpleNamespace(scale=None, from_quant=MagicMock())
    model = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        embed=SimpleNamespace(dtype=torch.bfloat16),
        cfg=SimpleNamespace(hidden_size=5120, q4=False, num_experts=0),
        layout=SimpleNamespace(slots=8),
        tp=4,
        draft=5,
        rank=0,
        norm=MagicMock(),
        layers=[SimpleNamespace(mlp=SimpleNamespace(gate_up=proj), post=MagicMock())],
    )
    with patch.object(p2p, "_rings") as create:
        with pytest.raises(ValueError, match="W8A8"):
            p2p.prepare(model)
        create.assert_not_called()
        proj.scale = torch.ones(1)
        rings = create.return_value
        rings.ops.provider_info.return_value = {}
        with pytest.raises(RuntimeError, match="XllmP2p"):
            p2p.prepare(model)
        rings.ops.provider_info.return_value = {"ar_rms_quant": "registered"}
        assert p2p.prepare(model) is rings and model.p2p_quant
        rings.check.assert_called_once_with(0, model.norm)
        rings.check_quant.assert_called_once_with(0, model.layers[0].post, 8, 6)


@pytest.mark.parametrize("fault", ["rank", "code", "step", "residual", "value", None])
def test_quant_probe_checks_partial_batches(fault):
    def op(*args):
        q, step, r = _quantized(args[0] * 10, *args[1:])
        if q.shape[0] == 1 and fault == "value":
            step.fill_(float("nan"))
        # Only B4 x 6 switches to the faulty tiling in this stub.
        if q.shape[0] == 24:
            if fault == "code":
                q[0, 0] += 1
            if fault == "step":
                step[0] += 1
            if fault == "residual":
                r[0, 0] += 1
        return q, step, r

    def broadcast(value, src):
        if fault == "rank" and value.dtype == torch.float32:
            value[0, 0] += 1

    norm = SimpleNamespace(weight=torch.ones(5120, dtype=torch.bfloat16), eps=1e-6)
    ops = MagicMock()
    ops.p2p_ar_rmsnorm_quant.side_effect = op
    rings = _rings(ops)
    with patch.object(p2p.dist, "broadcast", broadcast), patch.object(p2p.dist, "all_reduce"):
        if fault:
            with pytest.raises(RuntimeError, match="verification width"):
                rings.check_quant(0, norm, 8, 6)
        else:
            rings.check_quant(0, norm, 8, 6)
