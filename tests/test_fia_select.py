"""Selective grouping applies only to the selected verification graph shapes."""

from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.model import Model
from tests.tiny import tiny


@pytest.mark.parametrize("name,option", [("QWEN_FIA_WIDE", "8"), ("QWEN_FIA_NARROW", "4")])
def test_invalid_grouping(tmp_path, monkeypatch, name, option):
    monkeypatch.setenv(name, option)
    with pytest.raises(ValueError, match=name):
        Model(tiny(tmp_path))


@pytest.mark.parametrize("n", (1, 2, 3, 4, 5, 8))
@pytest.mark.parametrize("width", (1, 8, 16, 32))
@pytest.mark.parametrize("group,narrow", ((0, 0), (8, 0), (0, 4), (8, 4)))
def test_grouped_visibility(n, width, group, narrow):
    m = Model.__new__(Model)
    m.fia_rows, m.fia_step, m.fia_wide = 20, 2, group
    m.fia_narrow = narrow
    m.embed = torch.ones((2, 4))
    m.p2p = NS(forward=lambda m, x, b: x)
    b = Batch.__new__(Batch)
    b.ids = torch.ones(n, width, dtype=torch.long)
    b.prefill, b.sizes, b.accepted = False, None, object() if width > 1 else None
    b.rows = list(range(n))
    b.starts = [1031 + 107 * i for i in b.rows]
    b.block_table = torch.arange(n * 24, dtype=torch.int32).view(n, -1)
    m._forward(b)
    expected = group if group and n in (3, 4) and width == 32 else min(2, width)
    if narrow and n in (3, 4) and width == 8:
        expected = narrow
    assert b.fia_step == expected
    count = n * width // expected
    assert b.fia_lengths[:count] == [
        a + offset for a in b.starts for offset in range(expected, width + 1, expected)
    ]
    assert all(v == 0 for v in b.fia_lengths[count:])
    assert torch.equal(
        b.fia_table[:count], b.block_table.repeat_interleave(width // expected, dim=0)
    )
    b.accepted = None
    m._forward(b)
    assert b.fia_step == min(2, width)


@pytest.mark.parametrize("group", ("wide", "narrow", "both"))
def test_comparison(group):
    from tests.wide41_ab import configure, parse_args

    opts = parse_args(["--model", "m", "--inputs", "i", "--group", group])
    model = NS()
    configure(model, opts.group)
    assert model.fia_wide == (0 if group == "narrow" else 8)
    assert model.fia_narrow == (0 if group == "wide" else 4)
    configure(model, "control")
    assert not model.fia_wide and not model.fia_narrow
