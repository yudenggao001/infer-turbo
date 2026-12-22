from unittest.mock import Mock

import pytest
import torch

from tests.long_parity import run_prefill


def test_rectangular_audit_matches_lookahead():
    ids = torch.arange(1024).view(2, 512)
    runner = Mock()
    runner.prefill.side_effect = [None, None, None, [[100], [200]]]
    assert run_prefill(runner, ids.split(1), 256) == [[100], [200]]
    for i, call in enumerate(runner.prefill.call_args_list):
        rows, src, pos, extra = call.args
        start = i * 128
        assert pos == [start, start] and rows == [0, 1]
        assert torch.equal(src, ids[:, start : start + 128]) and src.is_contiguous()
        if i < 3:
            assert torch.equal(extra, ids[:, start + 128 : start + 129]) and extra.is_contiguous()
        else:
            assert extra is None


def test_audit_keeps_singletons():
    runner = Mock()
    runner.prefill.side_effect = [[[1]], [[2]]]
    inputs = torch.arange(1024).view(2, 512).split(1)
    assert run_prefill(runner, inputs, 0) == [[1], [2]]
    assert runner.prefill.call_count == 2


@pytest.mark.parametrize("budget", [-2, 1, 254, 257, 384, 768])
def test_audit_rejects_ragged_or_unaligned(budget):
    with pytest.raises(ValueError, match="equal prompts"):
        run_prefill(Mock(), torch.arange(1024).view(2, 512).split(1), budget)


def test_audit_groups(monkeypatch):
    from types import SimpleNamespace as NS

    from tests import long_parity

    args = NS(offset=1, batch=2, groups=3)
    monkeypatch.setattr(long_parity, "cases", lambda a: list(range(a.offset, a.offset + a.batch)))
    assert long_parity.slices(args) == [[1, 2], [3, 4], [5, 6]]
    assert args.offset == 1
    for n in (0, 33):
        args.groups = n
        with pytest.raises(ValueError):
            long_parity.slices(args)
