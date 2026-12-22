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
