"""Three-way variable prefill slices preserve every request and its history."""

import random
from itertools import pairwise
from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import rs_prefill as rs
from tests.prefill_stream_ab import Plan


def verify(sizes, tolerance=128):
    slices = rs._thirds(sizes, tolerance)
    assert len(slices) == 3
    covered = [0] * len(sizes)
    prev = -1
    for group in slices:
        assert 2560 <= sum(t[2] for t in group) <= 10240
        assert len({t[0] for t in group}) == len(group)
        for i, start, count in group:
            assert prev <= i and start == covered[i] and start % 128 == 0
            assert count > 0 and start + count <= sizes[i]
            prev = i
            covered[i] += count
    assert covered == sizes


@pytest.mark.parametrize("tolerance", [128, 256, 512, 768, 1024, 1536, 2048])
def test_bounds(tolerance):
    rng = random.Random(41)
    for n in [9216, 9217, 20480, 29951, 29952]:
        for k in range(8):
            for _ in range(50):
                cuts = [0, *sorted(rng.sample(range(1, n), k)), n]
                verify([b - a for a, b in pairwise(cuts)], tolerance)
    with pytest.raises(ValueError):
        rs._thirds([512, 872, 2])


def test_snap_avoids_ragged_tiles_but_respects_kernel_limits():
    sizes = [5010, 5700, 5600]
    assert sum(map(len, rs._thirds(sizes))) > 3
    assert sum(map(len, rs._thirds(sizes, 512))) == 3
    sizes = [10900, 9510, 9542]
    assert rs._thirds(sizes, 2048) == rs._thirds(sizes)


@pytest.mark.parametrize(
    "sizes", [[11000], [3073, 3107, 3129], [1, 17843, 766], [347, 10021, 17, 52]]
)
def test_mixed(sizes, monkeypatch):
    rows = [5, 0, 2, 4][: len(sizes)]
    starts = [0, 128, 1152, 2][: len(sizes)]
    ids = torch.arange(sum(sizes)).view(1, -1)
    src = ids.unsqueeze(-1)
    batch = NS(rows=rows, starts=starts, ids=ids, sizes=sizes if len(sizes) > 1 else None)

    def make(layout, ids, rows, starts, *, prefill, lengths):
        assert prefill
        assert len(rows) > 1 if lengths is not None else len(rows) == 1
        return NS(ids=ids, rows=rows, starts=starts, sizes=lengths)

    monkeypatch.setattr(rs, "Batch", make)
    monkeypatch.setattr(
        rs, "_Half", lambda model, x, b, main, side: NS(x=x, b=b, side=side, take=lambda: (x,))
    )
    model = NS(rs_three_min=9216, layout=None)
    dim, parts = rs._parts(model, src, batch, None, "first", "second")
    assert [p.side for p in parts] == ["first", "second", "first"]
    assert torch.equal(rs._join(dim, parts), src)
    at = dict(zip(rows, starts, strict=True))
    for part in parts:
        b = part.b
        for r, s, count in zip(b.rows, b.starts, b.sizes or [b.ids.numel()], strict=True):
            assert s == at[r]
            at[r] += count
    assert list(at.values()) == [s + n for s, n in zip(starts, sizes, strict=True)]


def test_rectangular_fallback(monkeypatch):
    model = NS(rs_three_min=9216, rs_window=10240)
    batch = NS(ids=torch.empty(2, 10000), sizes=None, rows=[3, 1])

    def regular(b, w):
        assert b is batch and w == 10240
        raise ValueError("ordinary")

    monkeypatch.setattr(rs, "_windows", regular)
    with pytest.raises(ValueError, match="ordinary"):
        rs._parts(model, None, batch, None, None, None)


def test_plan_metadata(monkeypatch):
    import os

    m = NS(layers=[NS(attn=NS(fused_qk=NS(prefill=True))) for _ in range(16)])
    monkeypatch.setenv("QWEN_DECODE_BURST", "0")
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "4096")
    Plan.parse("20480/16384/1/0/0/0/1/12288/2").apply(m)
    assert m.rs_three_min == 12288 and os.getenv("QWEN_DECODE_BURST") == "2"
    for opts in ("0/1/12/0", "0/1/12288/-1"):
        with pytest.raises(ValueError):
            Plan.parse("20480/16384/1/0/0/" + opts)
