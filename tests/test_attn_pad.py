from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs
from qwen_engine.attention import Attention


@pytest.mark.parametrize("n", [5, 6, 7, 2433, 6142, 6911])
def test_mul_duplicate_raw_input(n):
    torch.manual_seed(n)
    # Non-contiguous input represents the unfused gate view.
    out = torch.randn(1, n, 6, 256, dtype=torch.bfloat16)
    gate = torch.randn(1, n, 6, 512, dtype=torch.bfloat16)[..., 256:]
    gate[..., :3] = torch.tensor([-100.0, 100.0, 0.0])
    pad = -n % 4
    result = rs._attention_partial(lambda x: x, out, gate, pad)
    expected = (out * gate.sigmoid()).reshape(n, 1536)
    expected = torch.cat([expected, expected[-1:].expand(pad, -1)])
    assert result.shape == (n + pad, 1536)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("pad", [0, 1, 2, 4, -1])
def test_invalid_pad(pad):
    out = torch.zeros(1, 5, 6, 256)
    with pytest.raises(ValueError):
        rs._attention_partial(None, out, out, pad)


def test_eligibility():
    attn = object.__new__(Attention)
    attn.indexer = None
    attn.heads, attn.kv, attn.d = 6, 1, 256
    attn.o = NS(
        packed_mm=True,
        weight=NS(shape=(40, 48, 128, 32), dtype=torch.int8),
        scale=NS(shape=(5120,), dtype=torch.bfloat16),
    )
    x = NS(
        size=lambda _: 5120,
        numel=lambda: 5120 * 6191,
        dtype=torch.bfloat16,
        device=NS(type="npu"),
    )
    assert rs._can_pad_attention(attn, x)
    attn.o.scale = None
    assert not rs._can_pad_attention(attn, x)
    attn.indexer = object()
    assert not rs._can_pad_attention(attn, x)


@pytest.mark.parametrize("enabled,n", [(True, 5), (False, 5), (True, 8)])
def test_full_attention_route(monkeypatch, enabled, n):
    model = NS(tp=4, rank=0, rs_attn_pad=enabled)
    b = NS(ids=torch.zeros(1, n, dtype=torch.long))
    x = torch.randn(1, n, 5120, dtype=torch.bfloat16)
    h = rs._Half(model, x, b, None, None)
    h.pending = (torch.ones(n, 5120, dtype=torch.int8), torch.ones(n))
    calls = []

    class Stub(Attention):
        def __init__(self):
            self.qkv = NS(from_quant=lambda q, step, dtype: x[..., :3584].contiguous())

        def projected(self, qkv, batch, *, after_kv=None):
            assert batch is b
            calls.append("kv")
            query = qkv[..., :1536].view(1, n, 6, 256)
            gate = qkv[..., 1536:3072].view_as(query)
            if after_kv is not None:
                return after_kv(query, gate)
            return self.o((self.ascend(query, batch) * gate.sigmoid()).flatten(-2))

        def ascend(self, q, batch):
            assert batch is b and q.size(1) == n
            calls.append("fia")
            return q

        def o(self, value):
            calls.append("o")
            return torch.nn.functional.pad(value, (0, 5120 - 1536))

    monkeypatch.setattr(rs, "_can_pad_attention", lambda a, x: True)
    layer = NS(attn=Stub())
    h._normalize = lambda *_: (h.partial,)
    data = h.attention(layer)
    h.submit(data, None)
    assert calls == ["kv", "fia", "o"]
    assert h.partial.shape == h.initial.shape
    if n % 4:
        assert (h.partial.data_ptr() == data.data_ptr()) == enabled
        assert torch.equal(h.partial[n:], h.partial[n - 1 : n].expand(-n % 4, -1))
    expected = torch.nn.functional.pad(x[..., :1536] * x[..., 1536:3072].sigmoid(), (0, 3584))
    assert torch.equal(h.take()[0].view_as(x).view(torch.int16), expected.view(torch.int16))
