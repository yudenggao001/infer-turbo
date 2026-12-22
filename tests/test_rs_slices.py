from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs
from tests.prefill_stream_ab import Plan


@pytest.mark.parametrize("stride", [4096, 5120, 6912, 7168, 7680, 8192])
def test_contiguous(stride, monkeypatch):
    model = NS(layout=None, rs_slice=stride)
    data = torch.arange(20480)[None, :]
    src = data.unsqueeze(-1)
    monkeypatch.setattr(
        rs,
        "Batch",
        lambda layout, ids, rows, starts, prefill: NS(ids=ids, starts=starts, rows=rows),
    )
    monkeypatch.setattr(rs, "_Half", lambda model, x, b, main, side: NS(data=x, b=b, side=side))
    batch = NS(rows=[3], starts=[640], sizes=None, ids=data)
    dim, parts = rs._parts(model, src, batch, None, "even", "odd")
    assert dim == 1
    assert torch.equal(torch.cat([x.data for x in parts], dim), src)
    for i, part in enumerate(parts):
        assert part.b.rows == [3] and part.b.starts == [640 + stride * i]
        assert torch.equal(part.b.ids, part.data.squeeze(-1))
        assert part.side == ("odd" if i % 2 else "even")
    for order in ["wave", "stagger"]:
        jobs = rs._schedule(len(parts), 64, order)
        assert len(jobs) == 128 * len(parts)
        for layer in range(128):
            assert [lane for stage, lane in jobs if stage == layer] == list(range(len(parts)))
        for index in range(len(parts)):
            assert [stage for stage, lane in jobs if lane == index] == list(range(128))


def test_plan():
    assert Plan.parse("20480/16384/4096/1/0/8192/1").stride == 8192
    with pytest.raises(ValueError):
        Plan.parse("20480/16384/4096/1/0/8191/0")


@pytest.mark.parametrize("stride", [6144, 6656, 6784])
def test_short_tail_uses_original(stride, monkeypatch):
    m = NS(rs_slice=stride, rs_window=16384)
    b = NS(ids=torch.empty(1, 20480), sizes=None, rows=[0])

    def old(batch, window):
        assert batch is b and window == 16384
        raise ValueError("original")

    monkeypatch.setattr(rs, "_windows", old)
    with pytest.raises(ValueError, match="original"):
        rs._parts(m, None, b, None, None, None)
