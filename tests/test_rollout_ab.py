from types import SimpleNamespace as NS

import pytest

from tests import rollout_ab as sweep


def test_capture_plan_independent_of_rank_local_outputs():
    configs = [(7, 16384), (7, 10240), (7, 16384), (5, 16384), (7, 16384)]
    for _ in range(4):
        assert [capture for _, _, capture in sweep.capture_plan(configs)] == [
            True,
            False,
            False,
            True,
            True,
        ]


def test_compare_only_reports_locations_and_counts():
    data = sweep.compare([[200, 100], [300, 400]], [[200, 100], [300, 100]])
    assert data == {
        "positions": 4,
        "matching_requests": 1,
        "first_differences": [None, 1],
        "max_token_share": 0.5,
    }
    with pytest.raises(ValueError):
        sweep.compare([[1]], [[1], [2]])
    with pytest.raises(ValueError):
        sweep.compare([[1]], [[1, 2]])


def test_interleaved_observer(monkeypatch):
    rows = [{"prompt": [11], "max_tokens": 3} for _ in range(3)]
    jobs = [NS(prompt=row["prompt"], generated=0) for row in rows]
    scheduler = NS(live={1: jobs[0], 0: jobs[1]})

    def advance(owner, slots, packets):
        for slot, output in zip(slots, packets, strict=True):
            job = owner.live[slot]
            job.generated = min(job.generated + len(output), 3)
            if job.generated == 3:
                del owner.live[slot]

    def stream(*args):
        sweep.StreamStats._emit(scheduler, [0, 1], [[4], [1, 2, 3, 90]])
        scheduler.live[1] = jobs[2]
        sweep.StreamStats._emit(scheduler, [1, 0], [[7, 8, 9, 80], [5, 6, 70]])
        return {"elapsed": 2}

    monkeypatch.setattr(sweep, "continuous", stream)
    monkeypatch.setattr(sweep.StreamStats, "_emit", advance)
    out, stats = sweep.observed(None, rows, 32, 2)
    assert out == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert stats == {"elapsed": 2}
    assert sweep.StreamStats._emit is advance
