"""FullDecode metadata, cache ownership and BF16 verification on Ascend."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from qwen_engine.gdn_full import FullDecode, prepare_full
from qwen_engine.model import Model, Runner
from qwen_engine.weights import Projection
from tests.tiny import tiny


def _layer(device):
    # Local TP4 geometry. Emulate the NZ view on CPU only for argument tests.
    dev = torch.device(device)
    k = 64 if dev.type == "cpu" else 5120
    rng = torch.Generator().manual_seed(132)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.05).to(dev, torch.bfloat16)

    weight = torch.randint(-20, 21, (k, 4096), generator=rng, dtype=torch.int8).to(dev)
    scales = torch.linspace(0.001, 0.006, 4096).to(dev, torch.bfloat16)
    return SimpleNamespace(
        layout=SimpleNamespace(draft=5, device=dev, backend="infer_ops"),
        channels=2560,
        proj=Projection(weight.t(), scales),
        ab=Projection(rand(24, k)),
        conv=rand(2560, 1, 4),
        history=rand(12, 8, 2560),
        state=rand(12, 12, 128, 128),
        a_log=rand(12).float(),
        dt=rand(12).float(),
        norm=1 + rand(128),
        eps=1e-6,
        gate="silu",
    )


def test_explicit_full_requires_valid_backend(tmp_path, monkeypatch):
    path = tiny(tmp_path, quant=True)
    monkeypatch.delenv("QWEN_GDN_FULL", raising=False)
    assert Model(path).layers[0].attn.full is None
    monkeypatch.setenv("QWEN_GDN_FULL", "1")
    with pytest.raises(ValueError, match="QWEN_GDN_FULL"):
        Model(path)


def test_full_excludes_prefill_even_for_one_token_tails(tmp_path, monkeypatch):
    monkeypatch.delenv("QWEN_GDN_FULL", raising=False)
    model = Model(tiny(tmp_path, mtp=True), draft=5)
    runner = Runner(model)
    delta = model.layers[0].attn
    delta.full = MagicMock(return_value=torch.zeros(1, 6, 16))
    runner.prefill([0], torch.tensor([[5, 6]]), [0], torch.tensor([[7]]))
    runner.prefill([0], torch.tensor([[7]]), [2])
    delta.full.assert_not_called()
    runner.decode([0])
    delta.full.assert_called_once()
    _, pages, accepted = delta.full.call_args.args
    assert pages.tolist() == [[0, 1, 2, 3, 4, 5]]
    assert accepted.tolist() == [1]


def test_full_weight_layout_and_stable_addresses():
    layer, npu, ops = _layer("cpu"), MagicMock(), MagicMock()
    npu.get_npu_format.return_value = 2
    with pytest.raises(ValueError, match="NZ"):
        FullDecode(layer, ops, npu)
    npu.get_npu_format.return_value = 29
    full = FullDecode(layer, ops, npu)
    nz, sq, z, sz, ba = full.weights
    assert nz is z and nz.data_ptr() == layer.proj.weight.data_ptr()
    assert nz.shape == (64, 4096) and nz.is_contiguous()
    torch.testing.assert_close(sq, layer.proj.scale[:2560].float())
    torch.testing.assert_close(sz, layer.proj.scale[2560:].float())
    torch.testing.assert_close(ba, layer.ab.weight.roll(12, 0))
    torch.testing.assert_close(full.conv, layer.conv[:, 0].t())
    pages = torch.arange(12, dtype=torch.int32).view(2, 6).flip(0)
    accepted = torch.tensor([3, 6], dtype=torch.int32)
    npu.npu_dynamic_quant.side_effect = lambda x, dst_type: (x.to(dst_type), torch.ones(len(x)))
    with patch.object(torch, "npu", create=True) as backend:
        backend.current_stream.return_value.npu_stream = 23
        x = torch.randn(2, 6, 64, dtype=torch.bfloat16)
        out = full(x, pages, accepted)
        full(x, pages, accepted)
        full(x[:, :1], pages[:, 0].contiguous(), None)
    first, again, single = ops.mega_gdn_full_decode.call_args_list
    assert out.shape == (2, 6, 1536) and out.data_ptr() == first.kwargs["out"].data_ptr()
    assert first.kwargs["global_null"] is False
    assert first.args[9] is layer.history and first.args[12] is layer.state
    assert first.args[13].data_ptr() == pages.data_ptr() and first.args[15] is accepted
    assert first.args[14].tolist() == [0, 6, 12]
    assert all(first.args[i].data_ptr() == again.args[i].data_ptr() for i in range(3, 17))
    assert single.args[13].tolist() == [[6], [0]] and single.args[15] is None
    assert single.args[14].tolist() == [0, 1, 2]


def test_full_ascend_rechecks_rejected_suffix(monkeypatch):
    pytest.importorskip("torch_npu")
    pytest.importorskip("infer_ops")
    if not torch.npu.is_available():
        pytest.skip("No Ascend device")
    # The NPU option is write-only in torch_npu 2.10. Use the engine setting.
    torch.npu.config.allow_internal_format = True
    monkeypatch.setenv("QWEN_GDN_FULL", "1")
    layer = _layer("npu")
    full = prepare_full(layer)
    conv, state = layer.history.clone(), layer.state.clone()
    pages = torch.tensor(
        [[0, 4, 2, 5, 3, 1], [8, 11, 7, 9, 6, 10]], dtype=torch.int32, device="npu"
    )
    x = torch.randn(2, 7, 5120, generator=torch.Generator().manual_seed(17)).bfloat16().npu()
    multi = full(x[:, :6], pages, torch.ones(2, dtype=torch.int32, device="npu"))
    counts = [2, 5]
    last = full(x[:, 6:], pages, torch.tensor(counts, dtype=torch.int32, device="npu"))
    base = pages[:, 0].contiguous()
    expected = layer.state.index_select(0, base.long()).cpu()
    layer.history.copy_(conv)
    layer.state.copy_(state)
    for i, count in enumerate(counts):
        for j in range(count):
            actual = full(x[i : i + 1, j : j + 1], base[i : i + 1], None)
            torch.testing.assert_close(
                actual.cpu(), multi[i : i + 1, j : j + 1].cpu(), rtol=0, atol=0
            )
        actual = full(x[i : i + 1, 6:], base[i : i + 1], None)
        torch.testing.assert_close(actual.cpu(), last[i : i + 1].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(
        layer.state.index_select(0, base.long()).cpu(), expected, rtol=0, atol=0
    )
