"""Exercise the post-Gate16 Down output, including poisoned dummy lanes."""

from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs


@pytest.mark.parametrize("n", [2033, 2432, 2433, 2557, 2558, 2559, 2560, 8015, 8081, 8192])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_down_pad(n, active, fused, monkeypatch):
    align = n + (-n % 4)
    gate = rs._gate_rows(n)
    eligible = fused and gate >= 2560
    fast = active and eligible and n < align
    model = NS(
        tp=4,
        rank=3,
        rs_gate_pad=True,
        rs_down_pad=active,
        rs_gate16=(NS(eligible=lambda m, proj: eligible, run=lambda q, *_: q.bfloat16()), 0),
    )
    x = torch.zeros((1, n, 8), dtype=torch.bfloat16)
    h = rs._Half(model, x, NS(ids=torch.zeros((1, n))), None, None)
    calls = []
    captured = []

    def down(y):
        calls.append(len(y))
        # Distinct data on every valid channel and NaN poison in the
        # sacrificial 1..3 output rows, which must be overwritten.
        z = y.clone().square()
        z[n:] = torch.nan
        return z

    def rs_input(norm, following):
        captured.append(h.partial)
        return (h.partial,)

    monkeypatch.setattr(h, "_normalize", rs_input)
    monkeypatch.setattr(rs, "swiglu", lambda x: x)
    layer = NS(
        mlp=NS(gate_up=NS(weight=None, scale=None, from_quant=lambda q, *_: q.bfloat16()), out=down)
    )
    for generation in range(2):
        # Attention still contributes only the true rows. Padding stays
        # local to the collective. There is no persistent extra hidden state.
        h.submit(x + generation, None)
        assert h.take()[0].shape == (n, 8)
        assert captured[-1].shape == (align, 8)
        rows = max(align, gate)
        q = ((torch.arange(rows * 8) + generation) % 113).view(rows, 8).to(torch.int8)
        scale = torch.ones(rows)
        h.pending = (q, scale)
        result = h.mlp(layer)
        expected = q[:n].bfloat16().square()
        assert calls[-1] == (align if fast else n)
        assert torch.equal(result[:n], expected)
        h.submit(result, None)
        buf = captured[-1]
        assert buf.shape == (align, 8) and buf.is_contiguous()
        assert torch.equal(buf[n:], expected[-1:].expand(align - n, -1))
        assert (buf.data_ptr() == result.data_ptr()) == (fast or n == align)
        assert torch.equal(h.take()[0], expected)
        assert h.partial is None


@pytest.mark.parametrize("gate,down", [("0", "1"), ("0", "wrong"), ("0", "-1")])
def test_requires_gate_padding(gate, down, monkeypatch):
    monkeypatch.setenv("QWEN_GATE16", "0")
    monkeypatch.setenv("QWEN_RS_GATE_PAD", gate)
    monkeypatch.setenv("QWEN_RS_DOWN_PAD", down)
    model = NS(rs_prefill="1", tp=4, prefill_quant="1", overlap_serial=False)
    with pytest.raises(ValueError, match="QWEN_RS_DOWN_PAD"):
        rs.prepare(model)


def test_off_by_default(monkeypatch):
    monkeypatch.setenv("QWEN_GATE16", "0")
    monkeypatch.setenv("QWEN_RS_GATE_PAD", "0")
    monkeypatch.delenv("QWEN_RS_DOWN_PAD", raising=False)
    monkeypatch.setattr(torch, "npu", NS(Stream=object), raising=False)
    model = NS(layers=[], rs_prefill="1", tp=4, prefill_quant="1", overlap_serial=False)
    rs.prepare(model)
    assert model.rs_down_pad is False
