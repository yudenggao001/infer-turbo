from types import SimpleNamespace

import pytest
import torch

from qwen_engine.draft_window import DraftWindow


@pytest.mark.parametrize("starts", [[0], [2048], [101], [0, 30, 1024], [150, 1874]])
@pytest.mark.parametrize("length", [128, 1024, 1025, 1059, 1151, 1152, 1153, 4096, 4967])
def test_visible_and_future_rows(starts, length):
    window = DraftWindow(
        SimpleNamespace(block=128, steps=torch.arange(12288), blocks=torch.empty(3, 96)), 1024
    )
    ranges = window.history_segments(starts, length)
    kept = {i for begin, end in ranges for i in range(begin, end)}
    assert len(kept) <= 1152 and length - 1 in kept and all(0 <= x < length for x in kept)
    for start in starts:
        for extra in (0, 1, 30, 127, 128, 1024, 2048):
            n = start + length + extra
            valid = window.lengths([n])[0]
            visible = set(range(min(128, n))) | set(range(128 + n - valid, n))
            assert {i - start for i in visible if start <= i < start + length} <= kept
