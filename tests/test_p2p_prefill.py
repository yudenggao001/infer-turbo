from types import SimpleNamespace

import pytest
import torch

from qwen_engine.p2p import DecodeRings


@pytest.mark.parametrize(
    "rows,width,starts,ok",
    [
        (1, 160, [0], True),
        (1, 161, [0], False),
        (1, 120, [0, 0, 0], True),
        (2, 81, [0, 0], False),
        (8, 20, [0] * 8, True),
        (2, 32, [0, 128], False),
    ],
)
def test_prompt_budget(rows, width, starts, ok):
    batch = SimpleNamespace(
        prefill=True, accepted=None, starts=starts, ids=torch.empty(rows, width)
    )
    assert DecodeRings.fits_prompt(batch) is ok
    batch.accepted = torch.ones(rows)
    assert not DecodeRings.fits_prompt(batch)
