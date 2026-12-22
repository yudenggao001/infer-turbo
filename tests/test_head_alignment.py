"""Target vocabulary padding must not affect real positions or the draft projection."""

from types import SimpleNamespace

import pytest
import torch

from qwen_engine.greedy import align_rows
from qwen_engine.model import Model


@pytest.mark.parametrize("n", [1, 4, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128])
def test_align(n):
    h = torch.randn(n, 1, 7)
    x, size = align_rows(h)
    assert size == n and x.shape[0] in (32, 48, 64, 80, 96, 112, 128)
    assert torch.equal(x[:size], h[:, 0])
    assert not x[size:].count_nonzero()
    calls = []

    def head(hidden):
        calls.append(tuple(hidden.shape))
        # Identical maxima check the greedy tie rule at every position.
        return torch.cat((hidden, hidden), -1)

    m = SimpleNamespace(tp=1, head=head, draft_head=head, align_head=True)
    assert torch.equal(Model.top1(m, h), h.argmax(-1))
    assert torch.equal(Model.top1(m, h, proposal=True), h.argmax(-1))
    assert calls == [tuple(x.shape), tuple(h.shape)]


def test_head_bounds():
    for n in (0, 129):
        with pytest.raises(ValueError, match="128"):
            align_rows(torch.ones(n, 1, 4))
