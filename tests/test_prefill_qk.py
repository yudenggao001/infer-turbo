"""Prove packing and table reuse against the engine rotary reference."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine import prefill_qk
from qwen_engine.attention import Attention, Batch
from qwen_engine.prefill_qk import load_qk, project
from tests import prefill_qk_ab as ab


class Reference:
    @staticmethod
    def pack(x):
        qg, k, v = x.split([3072, 256, 256], dim=1)
        q, g = qg.view(-1, 6, 512).chunk(2, -1)
        return (
            q.contiguous(),
            k.unsqueeze(1).contiguous(),
            v.unsqueeze(1).contiguous(),
            g.contiguous(),
        )

    @staticmethod
    def rope(q, k, cos, sin):
        merged = torch.cat((q.flatten(0, 1), k.flatten(0, 1)))
        a, b = merged[:, :64].chunk(2, -1)
        y = torch.cat((a * cos + (-b) * sin, b * cos + a * sin, merged[:, 64:]), -1)
        j = q.size(0) * 6
        return y[:j].view_as(q), y[j:].view_as(k)


@pytest.mark.parametrize("batch,seq", [(1, 7), (2, 4), (4, 12)])
def test_bf16_rotation(batch, seq, monkeypatch):
    monkeypatch.setattr(prefill_qk, "_supported", lambda x, d: x.is_contiguous())
    gen = torch.Generator().manual_seed(388)

    def data(n):
        return torch.randn(batch, seq, n, generator=gen).bfloat16()

    op = Reference()
    b = NS(ids=torch.empty((batch, seq), dtype=torch.long))

    def norm(x):
        return x.contiguous()

    attn = NS(qnorm=norm, knorm=norm)
    angle = data(32).float().unsqueeze(2).repeat(1, 1, 1, 2)
    b.cos, b.sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    for layer in range(2):
        x = data(3584)
        actual = project(attn, op, x, b)
        if not layer:
            tables = b._qk_tables
        assert b._qk_tables is tables
        qg, k, v = x.split([3072, 256, 256], dim=-1)
        q, gate = qg.view(batch, seq, 6, 512).chunk(2, -1)
        expected = (Batch.rope(b, q), Batch.rope(b, k.unsqueeze(2)), v.unsqueeze(2), gate)
        for a, y in zip(actual, expected, strict=True):
            assert torch.equal(a.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


def test_validate(monkeypatch):
    a = NS(heads=6, kv=1, d=256)
    w = NS(device=NS(type="npu"), dtype=torch.bfloat16, tp=4, cfg=NS(q4=False))
    monkeypatch.setenv("QWEN_QK_ROPE", "decode")
    monkeypatch.setenv("QWEN_PREFILL_QK", "1")
    with patch("qwen_engine.prefill_qk._ops", return_value=Reference) as ops:
        assert load_qk(a, w) is Reference
        w.tp = 8
        with pytest.raises(ValueError):
            load_qk(a, w)
        w.tp = 4
        monkeypatch.setenv("QWEN_QK_ROPE", "all")
        with pytest.raises(ValueError):
            load_qk(a, w)
        ops.assert_called_once()


def test_loader(monkeypatch):
    prefill_qk._ops.cache_clear()
    locate = Mock(return_value=None)
    loader, op = Mock(), Mock()
    monkeypatch.setattr(prefill_qk, "find_spec", locate)
    monkeypatch.setattr(torch, "ops", NS(load_library=loader, qwen_qk22=op))
    try:
        with pytest.raises(RuntimeError, match="kernels/qk22"):
            prefill_qk._ops()
        loader.assert_not_called()
        path = "/work/kernels/qk22/_qk22_op.abi.so"
        locate.return_value = NS(origin=path)
        assert prefill_qk._ops() is prefill_qk._ops() is op
        locate.assert_called_with("_qk22_op")
        loader.assert_called_once_with(path)
    finally:
        prefill_qk._ops.cache_clear()


def test_device_guard(monkeypatch):
    device = NS(type="npu", index=0)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(get_npu_format=lambda t: t.fmt))
    t = NS(
        dtype=torch.bfloat16, device=device, is_contiguous=lambda: True, data_ptr=lambda: 64, fmt=2
    )
    assert prefill_qk._supported(t, device)
    for field, value in [
        ("device", NS(type="cpu")),
        ("device", NS(type="npu", index=1)),
        ("is_contiguous", lambda: False),
        ("dtype", torch.float16),
        ("data_ptr", lambda: 0),
        ("data_ptr", lambda: 34),
        ("fmt", 29),
    ]:
        with patch.object(t, field, value):
            assert not prefill_qk._supported(t, device)


@pytest.mark.parametrize("stage", ["input", "cos", "sin", "cache", "norm"])
def test_fallback_writes_kv_once(stage, monkeypatch):
    # Exercise the full dispatch on CPU with the device check mocked. A
    # contiguous slice can still be misaligned by one BF16 element.
    monkeypatch.setattr(
        prefill_qk, "_supported", lambda t, d: t.is_contiguous() and t.data_ptr() % 32 == 0
    )
    x = torch.zeros((1, 2048, 3584), dtype=torch.bfloat16)
    table = torch.ones((1, 2048, 1, 64), dtype=x.dtype)
    b = NS(prefill=True, ids=torch.zeros((1, 2048)), cos=table, sin=table)
    if stage == "input":
        x = torch.zeros(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
    if stage == "cos":
        b.cos = table.expand(2, -1, -1, -1)
    if stage == "sin":
        b.sin = torch.ones((1, 2048, 1, 128), dtype=x.dtype)[..., ::2]
    if stage == "cache":
        b._qk_tables = (torch.empty((2048 * 7, 64), dtype=x.dtype)[:, ::2],) * 2
    ops = NS(pack=Mock(side_effect=Reference.pack), rope=Mock())

    def norm(t):
        if stage == "norm" and t.size(-2) == 6 and t.ndim == 3:
            return t.transpose(0, 1).contiguous().transpose(0, 1)
        return t

    b.rope = lambda x: x
    attn = NS(
        prefill_qk=ops,
        heads=6,
        kv=1,
        d=256,
        qnorm=norm,
        knorm=norm,
        write_kv=Mock(),
        store_kv=Mock(),
        indexer=None,
        reference=lambda q, b: q,
        o=lambda x: x,
    )
    result = Attention.projected(attn, x, b)
    assert result.shape == (1, 2048, 1536)
    assert ops.pack.call_count == int(stage == "norm")
    ops.rope.assert_not_called()
    attn.store_kv.assert_not_called()
    attn.write_kv.assert_called_once()


@pytest.mark.parametrize("prefill,n", [(True, 2047), (True, 32769), (False, 2048)])
def test_decode_and_size_guard(prefill, n):
    b = NS(prefill=prefill, ids=torch.empty(1, n), rope=lambda t: t)
    x = torch.zeros(1, 1, 3584).expand(1, n, -1)
    attn = NS(
        prefill_qk=Reference,
        heads=6,
        kv=1,
        d=256,
        qnorm=lambda x: x,
        write_kv=Mock(side_effect=StopIteration),
    )
    with patch.object(prefill_qk, "project") as candidate:
        with pytest.raises(StopIteration):
            Attention.projected(attn, x, b)
        candidate.assert_not_called()
    attn.write_kv.assert_called_once()


@pytest.mark.parametrize("failure", [None, "fallback", "mismatch"])
def test_ab_restores_backend_between_cases(monkeypatch, failure):
    original = object()
    attn = Attention.__new__(Attention)
    attn.prefill_qk = original
    monkeypatch.setattr(ab, "_ops", lambda: original)
    monkeypatch.setattr(ab, "project", lambda *_: None if failure == "fallback" else object())
    monkeypatch.setattr(ab.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(ab.dist, "barrier", lambda: None)
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(ab, "Batch", lambda layout, ids, rows, starts, **kw: NS(ids=ids, **kw))

    def forward(b):
        hidden = b.ids.unsqueeze(-1).expand(-1, -1, 4).bfloat16()
        if getattr(b, "prefill", False) and attn.prefill_qk is not None:
            prefill_qk.project(attn, original, hidden, b)
            if failure == "mismatch":
                return hidden + 1
        return hidden

    model = NS(
        layers=[NS(attn=attn)],
        layout=None,
        device="cpu",
        forward=forward,
        top1=lambda h: h.argmax(-1),
    )
    if failure:
        with pytest.raises(AssertionError):
            ab.compare(model, [[1, 2, 3]], 1)
    else:
        for prompts in ([[1, 2, 3]], [[7, 8], [1, 2, 3]]):
            result = ab.compare(model, prompts, 1)
            assert result["kernel_calls"] == 1
            assert all(result["bitwise_match"].values())
    assert attn.prefill_qk is original
