"""Bound delays between the first token and decode under mixed prompt lengths."""

from types import SimpleNamespace

import pytest

from qwen_engine.scheduler import Request, Scheduler


class Recorder:
    def __init__(self, slots=3):
        self.events = []
        self.model = SimpleNamespace(
            layout=SimpleNamespace(slots=slots, pooled=False),
            cfg=SimpleNamespace(stop_ids=set(), q4=False, num_experts=0),
            draft=0,
        )

    def prefill(self, rows, starts, ids, more):
        self.events.append(("p", list(rows)))
        return None if more else [[1] for row in rows]

    def decode(self, rows):
        self.events.append(("d", list(rows)))
        return [[2] for row in rows]


def scheduler(monkeypatch, burst, sizes):
    monkeypatch.setenv("QWEN_DECODE_BURST", str(burst))
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    s = Scheduler(Recorder(), 12)
    jobs = [Request([3] * n, limit, True) for n, limit in sizes]
    for job in jobs:
        s.incoming.put(job)
    return s, jobs


@pytest.mark.parametrize("burst", [0, 1, 3])
def test_prompt_progress_and_shared_decode(monkeypatch, burst):
    s, jobs = scheduler(monkeypatch, burst, [(3, 9), (7, 9), (24, 2)])
    s.step()
    for _ in range(burst):
        s.step()
    assert jobs[2].offset == 0
    assert s.dispatch.events == [("p", [0, 1])] + [("d", [0, 1])] * burst
    s.step()
    assert jobs[2].offset == 12
    assert s.dispatch.events[-2:] == [("p", [2]), ("d", [0, 1])]
    for _ in range(24):
        if not s.live:
            break
        s.step()
    assert not s.live and not s.recent
    assert [j.generated for j in jobs] == [9, 9, 2]


def test_no_delay_after_finished_or_cancelled_rows(monkeypatch):
    s, jobs = scheduler(monkeypatch, 5, [(3, 1), (7, 9), (24, 2)])
    s.step()
    jobs[1].cancel.set()
    s.incoming.put(Request([4] * 24, 4, True))
    s.step()
    assert not s.recent
    assert jobs[2].offset > 0
    assert s.dispatch.events[-1][0] == "p"


def test_no_stale_budget_on_late_arrival(monkeypatch):
    s, _ = scheduler(monkeypatch, 2, [(2, 12)])
    for _ in range(3):
        s.step()
    assert not s.recent
    later = Request([5] * 20, 2, True)
    s.incoming.put(later)
    s.step()
    assert later.offset == 12


def test_negative_burst_is_invalid(monkeypatch):
    with pytest.raises(ValueError, match="nonnegative"):
        scheduler(monkeypatch, -1, [])
