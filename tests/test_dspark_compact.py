"""Validate packed DSpark memory traffic independently from timings."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.draft_window import DraftWindow
from qwen_engine.dspark import DSpark
from qwen_engine.rs_prefill import _compact_spans, _draft_context, _Half


@pytest.mark.parametrize(
    "sizes,starts,cuts",
    [
        ([20480], [0], [6912, 6912, 6656]),
        ([173, 9001, 16, 8195], [125, 0, 0, 250], [191, 6776, 10418]),
        ([609, 1, 2049], [0, 20, 0], [1, 1025, 1633]),
        ([77, 102, 23], [128, 0, 0], [91, 111]),
    ],
)
def test_sliced_projection(sizes, starts, cuts):
    w = DraftWindow(NS(steps=torch.arange(600), block=128, blocks=torch.empty(4, 200)), 512)
    n = sum(sizes)
    offsets = torch.randperm(n)
    positions = torch.cat([torch.arange(i, i + l) for i, l in zip(starts, sizes, strict=True)])
    batch = NS(
        ids=torch.zeros(n),
        sizes=sizes if len(sizes) > 1 else None,
        starts=starts,
        positions=positions,
        offsets=offsets,
        prefill=True,
    )
    assert sum(cuts) == n
    lanes = [NS(batch=NS(ids=torch.zeros(k))) for k in cuts]
    spans = _compact_spans(batch, lanes, w, 4)
    expected = []
    base = 0
    for start, size in zip(starts, sizes, strict=True):
        for i, j in w.history_segments([start], size):
            expected.extend(range(base + i, base + j))
        base += size
    all_rows = torch.arange(n).reshape(-1, 1)
    base = 0
    for h, size in zip(lanes, cuts, strict=True):
        inputs = []
        gathers = []
        h.group = None
        h.taps = []

        def gather(dst, part, inputs=inputs, gathers=gathers, **kwargs):
            inputs.append(part)
            gathers.append(dst)
            return NS(wait=lambda: None)

        shard = (size + 3) // 4
        y = torch.nn.functional.pad(
            all_rows[base : base + size], (0, 0, 0, shard * 4 - size), value=-100
        )
        for rank, chunk in enumerate(y.chunk(4)):
            h.model = NS(rank=rank, tp=4)
            spark = NS(taps=[1, 3], project=lambda taps: taps[0] + taps[1])
            with patch("qwen_engine.rs_prefill.dist.all_gather_into_tensor", gather):
                _Half._capture_compact(h, spark, chunk)
                _Half._capture_compact(h, spark, chunk * 2)
        for dst in gathers:
            dst.copy_(torch.cat(inputs))
        base += size
    batch.ds_context = _draft_context(1, lanes, spans)
    check = NS()

    def write(view, hidden, x, left, right):
        assert left == 0 and right == len(expected)
        assert torch.equal(view.offsets, offsets[expected])
        assert torch.equal(view.positions, positions[expected])
        assert torch.equal(x, all_rows[expected] * 3)
        check.done = True

    check._write_span = write
    DSpark.write_context(check, [], batch)
    assert check.done
