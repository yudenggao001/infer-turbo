"""Prefer captured singleton prefill on fresh inputs without changing decode or stops."""

from types import SimpleNamespace

import pytest

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.test_prefill_balance import Capture
from tests.test_short_prefill import simulate
from tests.tiny import tiny


def make(monkeypatch, lengths, widths, chunk=20480, *, enabled="1", balance=True, limit=1):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", str(int(balance)))
    if enabled is None:
        monkeypatch.delenv("QWEN_SHORT_SINGLE", raising=False)
    else:
        monkeypatch.setenv("QWEN_SHORT_SINGLE", enabled)
    dispatch = Capture(len(lengths))
    dispatch.model.overlap_threshold = 4096
    dispatch.model.graphs = {("short", 1, n): object() for n in widths}
    s = Scheduler(dispatch, chunk)
    jobs = [Request(list(range(n)), limit, True) for n in lengths]
    for job in jobs:
        s.incoming.put(job)
    return s, jobs


def drain(s, steps=32):
    for _ in range(steps):
        s.step()
        if not s.live and s.incoming.empty():
            return s.dispatch.events
    pytest.fail("Scheduler did not drain")


@pytest.mark.parametrize("enabled", [None, "0", "1"])
@pytest.mark.parametrize("lengths", [[104, 104, 48, 159], [104, 104, 104]])
@pytest.mark.parametrize("balance", [False, True])
def test_selected_exact_calls(monkeypatch, lengths, enabled, balance):
    s, jobs = make(monkeypatch, lengths, lengths, enabled=enabled, balance=balance)
    events = drain(s)
    if enabled == "1":
        assert events == [([i], [0], [job.prompt], False) for i, job in enumerate(jobs)]
    else:
        assert len(events) == 1 and events[0][0] == list(range(len(lengths)))
    assert [job.events.get_nowait() for job in jobs] == [
        ([i + 1], "length") for i in range(len(jobs))
    ]


def test_fifo_prefix_and_missing_graph(monkeypatch):
    s, jobs = make(monkeypatch, [199, 162, 104, 29, 31], [104])
    s.dispatch.model.graphs["short", 1, 162] = None
    s.dispatch.model.graphs["target", 1, 199] = object()
    s.dispatch.model.graphs["short", 2, 29] = object()
    assert [rows for rows, _, _, _ in drain(s)] == [[0, 1], [2], [3, 4]]
    assert all(j.generated == 1 for j in jobs)


def test_continuation_does_not_enter_fresh_graph(monkeypatch):
    s, jobs = make(monkeypatch, [384, 39, 104], [128, 104], chunk=256)
    # Use the same size as a captured width at the final chunk, with one
    # uncaptured row that can share the next dispatch when the budget fits.
    s.step()
    assert s.dispatch.events == [([0], [0], [jobs[0].prompt[:257]], True)]
    assert [e[0] for e in drain(s)] == [[0], [0, 1], [2]]
    assert s.dispatch.events[1][1] == [256, 0]


def test_graph_wider_than_budget(monkeypatch):
    s, jobs = make(monkeypatch, [256], [256, 128], chunk=128)
    assert drain(s) == [
        ([0], [0], [jobs[0].prompt[:129]], True),
        ([0], [128], [jobs[0].prompt[128:]], False),
    ]


def test_fixed_tile_keeps_priority(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", "128")
    s, jobs = make(monkeypatch, [199, 98, 63], [199, 71, 98, 63])
    assert drain(s) == [
        ([0], [0], [jobs[0].prompt[:129]], True),
        ([0], [128], [jobs[0].prompt[128:]], False),
        ([1], [0], [jobs[1].prompt], False),
        ([2], [0], [jobs[2].prompt], False),
    ]


@pytest.mark.parametrize("join", [True, False])
def test_cancel_reuse_and_existing_decode(monkeypatch, join):
    monkeypatch.setenv("QWEN_JOIN_DECODE", str(int(join)))
    s, jobs = make(monkeypatch, [88, 84, 93], [88, 84, 93], limit=3)
    s.step()
    jobs[1].cancel.set()
    new = Request([7] * 84, 1)
    s.incoming.put(new)
    s.step()
    assert s.dispatch.events[1][0] == [2]
    assert s.dispatch.events[2] == ("d", [0, 2] if join else [0])
    drain(s)
    assert [j.generated for j in jobs] == [3, 0, 3]
    assert new.events.get_nowait() == ([2], "length")


def test_config(monkeypatch):
    with pytest.raises(ValueError, match="QWEN_SHORT_SINGLE"):
        make(monkeypatch, [10], [10], enabled="yes")


def test_cpu_exact_graph_with_paged_mtp(monkeypatch, tmp_path):
    monkeypatch.setenv("QWEN_SHORT_SINGLE", "1")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    m = Model(
        tiny(tmp_path, quant=True, mtp=True),
        slots=3,
        max_length=256,
        kv_tokens=768,
        draft=5,
        mtp_prefill_kv=True,
    )
    calls = []
    graphs = {width: simulate(m, width) for width in (64, 89)}

    def replay(b):
        calls.append((b.rows[0], b.ids.shape[-1]))
        return graphs[b.ids.shape[-1]].replay(b)

    for width in graphs:
        m.graphs["short", 1, width] = SimpleNamespace(replay=replay)
    s = Scheduler(Dispatch(Runner(m)), 256)
    jobs = [Request([j + 4] * width, 7, True) for j, width in enumerate((64, 89, 64))]
    for job in jobs:
        s.incoming.put(job)
    for _ in range(20):
        s.step()
        if not s.live:
            break
    assert calls == [(0, 64), (1, 89), (2, 64)]
    assert all(job.generated == 7 for job in jobs)
    assert len(s.pool.free) == m.layout.num_blocks and not s.live
