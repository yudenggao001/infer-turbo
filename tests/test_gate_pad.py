"""RS collectives keep their original row counts, only the local MLP is padded."""

from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs


@pytest.mark.parametrize("n", [127, 2432, 2433, 2559, 2560, 4093, 8105, 32768, 32769])
@pytest.mark.parametrize("active", [False, True])
def test_gate_padding(n, active, monkeypatch):
    tp = 4
    aligned = (n + tp - 1) // tp * tp
    expected = (n + 127) // 128 * 128 if active and 2432 < n <= 32768 else n
    calls = []

    def scatter(dst, src, **kw):
        assert len(src) == aligned
        dst.copy_(src.chunk(tp)[0])
        return NS(wait=lambda: None)

    def gather(dst, src, **kw):
        assert dst.is_contiguous() and len(dst) == aligned
        dst.copy_(torch.cat([src] * tp))
        return NS(wait=lambda: None)

    def fused(q, w, scale, step, mode):
        calls.append(len(q))
        assert len(q) == expected == len(step)
        assert not q[aligned:].count_nonzero() and (step[aligned:] == 1).all()
        return q.float() * step[:, None]

    monkeypatch.setattr(rs.dist, "reduce_scatter_tensor", scatter)
    monkeypatch.setattr(rs.dist, "all_gather_into_tensor", gather)
    hook = NS(eligible=lambda m, p: 2560 <= m <= 32768 and m % 128 == 0, run=fused)
    model = NS(
        rs_gate_pad=active,
        rs_gate16=(hook, 0),
        tp=tp,
        rank=0,
        norm=object(),
        prefill_ops=NS(gamma_add_rmsnorm_quant=lambda x, r, *_: (x.to(torch.int8), x[:, 0], r)),
    )
    norm = NS(weight=None, eps=1e-6)
    proj = NS(weight=None, scale=None, from_quant=lambda q, s, _: q.float() * s[:, None])
    monkeypatch.setattr(rs, "swiglu", lambda x: x)
    layer = NS(mlp=NS(gate_up=proj, out=lambda x: x))
    b = NS(ids=torch.empty((1, n)))
    x = torch.zeros(1, n, 2)
    half = rs._Half(model, x, b, None, None)
    for i in (1, 2):
        half.submit(x + i, norm)
        out = half.mlp(layer)
        assert out.shape == (n, 2) and (out == i * i).all()
        if i == 1:
            saved = half.gate_buffers
        else:
            assert half.gate_buffers is saved
    assert bool(half.gate_buffers) == (expected > aligned)
    assert calls == ([expected, expected] if hook.eligible(expected, proj) else [])
