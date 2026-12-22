"""CPU TP4 tail checks for GDN's BF16 output projection."""

from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs
from qwen_engine.attention import Delta
from qwen_engine.weights import Projection


@pytest.mark.parametrize("n", [1, 2, 3, 125, 129, 254, 255, 2561, 8191])
def test_projection_store_uses_original_gemm_size_and_repeats_last_row(n, monkeypatch):
    rng = torch.Generator().manual_seed(n)
    y = torch.randn((1, n, 16), generator=rng).bfloat16()
    layer = object.__new__(Delta)
    layer.output = Projection(torch.randn(32, 16, generator=rng).bfloat16())
    reference = layer.output(y).flatten(0, 1)
    pad = -n % 4
    mm = torch.mm
    calls = []

    def checked_mm(a, b, *, out):
        calls.append((a.shape, b.shape, out.shape, out.data_ptr()))
        return mm(a, b, out=out)

    monkeypatch.setattr(torch, "mm", checked_mm)
    target = layer._rs_output(y, pad)
    assert calls == [((n, 16), (16, 32), (n, 32), target.data_ptr())]
    assert target.is_contiguous()
    assert torch.equal(target[:n].view(torch.int16), reference.view(torch.int16))
    assert torch.equal(
        target[n:].view(torch.int16), reference[-1:].expand(pad, -1).view(torch.int16)
    )


@pytest.mark.parametrize("pad", [0, -1, 1, 2, 4, 7])
def test_invalid_tail(pad):
    with pytest.raises(ValueError, match="TP4 tail"):
        object.__new__(Delta)._rs_output(torch.empty(1, 5, 7), pad)


def test_quantized_fallback():
    layer = object.__new__(Delta)
    layer.output = Projection(torch.arange(24).to(torch.int8).view(8, 3), torch.ones(8))
    y = torch.randn(1, 13, 3).bfloat16()
    assert torch.equal(layer.output(y), layer._rs_output(y, 3))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("n", [129, 254, 255, 256])
def test_initial_and_subsequent_attention(n, enabled, down, monkeypatch):
    class Simulated(Delta):
        def __init__(self):
            self.output = Projection(torch.eye(8).bfloat16())

        def input_projection(self, b):
            return NS(from_quant=lambda q, step, dtype: q.to(dtype))

        def __call__(self, x, b, *, qkvz=None, ab=None, rs_pad=0):
            if x is None:
                assert ab.shape == (1, n, 2)
                x = qkvz
            assert x.shape == (1, n, 8)
            return self._rs_output(x, rs_pad) if rs_pad else self.output(x)

    batch = NS(ids=torch.zeros(1, n, dtype=torch.long))
    model = NS(tp=4, rank=2, rs_parallel=False, rs_down_pad=down, rs_gdn_pad=enabled)
    layer = NS(pre=lambda x: x, attn=Simulated())
    x = (torch.arange(8 * n) % 73).reshape(1, n, 8).bfloat16()
    half = rs._Half(model, x, batch, None, None)
    monkeypatch.setattr(half, "_normalize", lambda *_: (half.partial,))
    for i in range(2):
        if i:
            half.pending = (x[0].to(torch.int8), torch.ones(n), torch.ones(n, 8))
        out = half.attention(layer)
        half.submit(out, None)
        assert half.partial.shape == (n + (-n % 4), 8)
        assert (out.data_ptr() == half.partial.data_ptr()) == (enabled or n % 4 == 0)
        assert torch.equal(half.partial[n:], x[0, -1:].expand(-n % 4, 8))
        assert torch.equal(half.take()[0], x[0])


def test_option_validation(monkeypatch):
    m = NS(rs_prefill="1", tp=4, prefill_quant="1", overlap_serial=False, layers=[])
    monkeypatch.setattr(torch, "npu", NS(Stream=object), raising=False)
    for option in ("QWEN_RS_GATE_PAD", "QWEN_RS_DOWN_PAD", "QWEN_GATE16", "QWEN_RS_GDN_PAD"):
        monkeypatch.delenv(option, raising=False)
    rs.prepare(m)
    assert not m.rs_gdn_pad
    monkeypatch.setenv("QWEN_RS_GDN_PAD", "1")
    rs.prepare(m)
    assert m.rs_gdn_pad
    monkeypatch.setenv("QWEN_RS_GDN_PAD", "2")
    with pytest.raises(ValueError, match="QWEN_RS_GDN_PAD"):
        rs.prepare(m)


def test_probe_uses_aggregates(monkeypatch):
    from tests import gdn_pad_ab as ab

    prompts = [range(n) for n in (2901, 5607, 5702, 11003)]
    single, pair = ab.cases(prompts)
    assert len(single[1]) == 1 and len(pair[1]) == 2

    class Simulated(Delta):
        def __init__(self):
            self.output = Projection(torch.eye(8).bfloat16())

        def __call__(self, x, batch, *, rs_pad=0):
            return self._rs_output(x, rs_pad) if rs_pad else self.output(x)

    layer = NS(attn=Simulated(), pre=lambda x: x, post=object())
    model = NS(layers=[layer], tp=4, rank=0, device="cpu", layout=None, rs_parallel=False)

    def batch(layout, ids, rows, starts, **kwargs):
        return NS(ids=ids, prefill=kwargs.get("prefill", False))

    def forward(b):
        x = b.ids.unsqueeze(-1).expand(-1, -1, 8).bfloat16()
        if not b.prefill:
            return x
        h = rs._Half(model, x, b, None, None)
        h._normalize = lambda *_: (h.partial,)
        h.submit(h.attention(layer), layer.post)
        return h.take()[0].view_as(x)

    model.forward = forward
    model.top1 = lambda h: h[..., 0].long()
    monkeypatch.setattr(ab, "Batch", batch)
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(ab.dist, "barrier", lambda: None)
    monkeypatch.setattr(ab.dist, "all_reduce", lambda *args, **kwargs: None)
    result = ab.compare(model, [range(5), range(10)], 1)
    assert result["eliminated_cats"] == 1
    assert "lengths" not in result
    assert all(result["bitwise_match"].values())
