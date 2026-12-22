"""Deterministic admission deadlines, FIFO refill and anonymous replay accounting."""

from types import SimpleNamespace

import pytest
import torch

from qwen_engine import scheduler
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests import coalesce_ab as ab
from tests.test_burst import Recorder
from tests.tiny import tiny


class Clock:
    def __init__(self):
        self.now = 1.0
        self.waits = []

    def sleep(self, duration):
        assert duration > 0
        self.waits.append(duration)
        self.now += duration


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(scheduler, "monotonic", lambda: c.now)
    monkeypatch.setattr(ab, "monotonic", lambda: c.now)
    monkeypatch.setattr(ab, "sleep", c.sleep)
    monkeypatch.setenv("QWEN_COALESCE_MS", "15")
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "fifo")
    return c


def setup(clock, sizes, at, slots=3, budget=64):
    s = Scheduler(Recorder(slots), budget)
    jobs = [Request([i + 1] * size, 4) for i, size in enumerate(sizes)]
    for job, ms in zip(jobs, at, strict=True):
        job.created = clock.now + ms / 1000
    s.incoming = ab.Arrivals(jobs)
    return s, jobs


@pytest.mark.parametrize("bad", ["-5", "inf", "nan", "1e50", "bad"])
def test_bad_options(clock, monkeypatch, bad):
    monkeypatch.setenv("QWEN_COALESCE_MS", bad)
    with pytest.raises(ValueError, match="COALESCE_MS"):
        Scheduler(Recorder(), 32)
    monkeypatch.setenv("QWEN_COALESCE_MS", "0")
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "longest")
    with pytest.raises(ValueError, match="COALESCE_ORDER"):
        Scheduler(Recorder(), 32)


def test_one_deadline_including_backlog_and_timeout(clock):
    s, jobs = setup(clock, [2, 3, 4], [-5, 6, 12])
    s.step(block=True)
    assert clock.waits == pytest.approx([0.006, 0.004])
    assert list(s.live.values()) == jobs[:2] and list(s.incoming.pending) == jobs[2:]
    assert s.dispatch.events == [("p", [0])]
    s.step(block=True)
    assert clock.waits == pytest.approx([0.006, 0.004])
    assert s.dispatch.events[-2:] == [("p", [1]), ("d", [0])]
    late, _ = setup(clock, [2], [-30])
    late.step(block=True)
    assert clock.waits == pytest.approx([0.006, 0.004])


def test_full_stops_early_and_leaves_queue_fifo(clock):
    s, jobs = setup(clock, [3, 3, 3, 1], [0, 1, 4, 4])
    s.step(block=True)
    assert clock.waits == pytest.approx([0.001, 0.003])
    assert list(s.live.values()) == jobs[:3]
    assert list(s.incoming.pending) == jobs[3:]
    jobs[1].cancel.set()
    s.step(block=True)
    assert list(s.live.values()) == [jobs[0], jobs[2], jobs[3]]
    assert clock.waits == pytest.approx([0.001, 0.003])


@pytest.mark.parametrize("length", [2, 30])
def test_nonblocking_and_active_decode_or_prefill_never_wait(clock, length):
    s, jobs = setup(clock, [length, 3], [0, 3], budget=12)
    s.step()
    assert jobs[0].generated == int(length == 2)
    s.step(block=True)
    assert not clock.waits and list(s.incoming.pending) == [jobs[1]]
    assert jobs[0].offset == min(length, 24)


def test_default_poll_and_waiting_for_first_do_not_consume_cohort(clock, monkeypatch):
    monkeypatch.delenv("QWEN_COALESCE_MS")
    monkeypatch.delenv("QWEN_COALESCE_ORDER")
    s, jobs = setup(clock, [10, 1], [0, 2])
    s.step(block=True)
    assert list(s.live.values()) == jobs[:1] and not clock.waits
    monkeypatch.setenv("QWEN_COALESCE_MS", "15")
    empty, _ = setup(clock, [], [])
    empty.step(block=True)
    assert clock.waits == pytest.approx([0.2]) and not empty.live
    s, _ = setup(clock, [2], [20])
    s.step(block=True)
    assert clock.waits == pytest.approx([0.2, 0.020, 0.015])


def test_cancel_during_collection_is_released_before_dispatch(clock, monkeypatch):
    s, jobs = setup(clock, [10, 1], [0, 3])

    def cancel(duration):
        clock.sleep(duration)
        jobs[0].cancel.set()

    monkeypatch.setattr(ab, "sleep", cancel)
    s.step(block=True)
    assert clock.waits == pytest.approx([0.003, 0.012])
    assert list(s.live.values()) == [jobs[1]]
    assert s.dispatch.events == [("p", [1])] and jobs[0].events.empty()


def test_stable_first_wave_and_no_refill_starvation(clock, monkeypatch):
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "shortest")
    s, jobs = setup(clock, [30, 2, 2, 1, 1], [0] * 5, budget=12)
    jobs[1].limit = jobs[2].limit = 1
    s.step(block=True)
    assert s.dispatch.events == [("p", [1, 2])]
    assert list(s.live.values()) == jobs[:1]
    s.step(block=True)
    assert list(s.live.values()) == [jobs[0], jobs[3], jobs[4]]
    assert jobs[0].offset > 0
    for _ in range(12):
        s.step()
    assert all(j.generated == j.limit for j in jobs) and not s.live


def test_pages_reserved_fifo_and_deferred_head_never_waits(clock, monkeypatch):
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "shortest")
    d = Recorder()
    d.model.layout = SimpleNamespace(
        slots=3, pooled=True, num_blocks=3, block=8, blocks=torch.zeros(3, 3), draft=0
    )
    tables = []
    d.update_blocks = lambda table: tables.append(table.clone())
    s = Scheduler(d, 64)
    jobs = [Request([1] * length, 1) for length in [9, 16, 1]]
    s.incoming = ab.Arrivals(jobs)
    s.step(block=True)
    assert s.deferred is jobs[1] and list(s.incoming.pending) == [jobs[2]]
    assert jobs[0].generated == 1 and not s.pool.owned
    s.step(block=True)
    assert s.deferred is jobs[2] and jobs[1].generated == 1
    s.step(block=True)
    assert jobs[2].generated == 1 and len(tables) == 3
    assert not s.pool.owned and sorted(s.pool.free) == [0, 1, 2]
    assert not clock.waits


def test_page_pool_full_avoids_wait_and_canceled_requests_release_pages(clock):
    d = Recorder()
    d.model.layout = SimpleNamespace(
        slots=3, pooled=True, num_blocks=2, block=8, blocks=torch.zeros(3, 2), draft=0
    )
    d.update_blocks = lambda table: None
    s = Scheduler(d, 64)
    first = Request([1] * 11, 5)
    s.incoming = ab.Arrivals([first])
    s.step(block=True)
    assert not clock.waits and not s.pool.free
    first.cancel.set()
    later = Request([2], 1)
    s.incoming.put_nowait(later)
    s.step(block=True)
    assert later.generated == 1 and len(s.pool.free) == 2 and not clock.waits


def test_real_packed_admission_is_stable_under_reordered_first_wave(clock, tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "shortest")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    path = tiny(tmp_path, mtp=True, quant=True)

    def run(order):
        m = Model(path, slots=4, max_length=200, kv_tokens=1024, draft=7, mtp_prefill_kv=True)
        dispatch = Dispatch(Runner(m))
        s = Scheduler(dispatch, 48)
        jobs = [Request(list(range(n)), 5, True) for n in (31, 19, 7, 13)]
        for i in order:
            s.incoming.put_nowait(jobs[i])
        shapes = []
        prefill = dispatch.prefill

        def log(rows, starts, data, more):
            shapes.append([len(x) for x in data])
            return prefill(rows, starts, data, more)

        dispatch.prefill = log
        s.step(block=True)
        for _ in range(12):
            if not s.live:
                break
            s.step(block=True)
        assert not s.live and not s.pool.owned and len(s.pool.free) == m.layout.num_blocks
        outputs = []
        for job in jobs:
            tokens = []
            while not job.events.empty():
                packet, reason = job.events.get_nowait()
                tokens.extend(packet)
            assert len(tokens) == 5 and reason == "length"
            outputs.append(tokens)
        return shapes, outputs

    shapes, outputs = run(range(4))
    assert any(len(set(shape)) > 1 for shape in shapes)
    assert run(reversed(range(4))) == (shapes, outputs)


class FakeDispatch(Recorder):
    def __init__(self, clock):
        super().__init__(slots=8)
        self.model.max_length = 128
        self.model.graphs = {
            ("prefill_draft", n, 7): SimpleNamespace(replay=lambda: None) for n in range(1, 9)
        }
        self.clock = clock
        self.tokens = {}

    def prefill(self, rows, starts, ids, more):
        self.clock.now += 0.02
        assert not more
        self.model.graphs["prefill_draft", len(rows), 7].replay()
        self.tokens.update({r: seq[0] for r, seq in zip(rows, ids, strict=True)})
        return [[self.tokens[r]] for r in rows]

    def decode(self, rows):
        self.clock.now += 0.002
        return [[self.tokens[r]] for r in rows]


@pytest.mark.parametrize("order", ["original", "reverse", "shuffle"])
def test_replay_restores_order_and_scores_all_requests(clock, monkeypatch, order):
    rows = [
        {
            "prompt": [i] * (i + 1),
            "max_tokens": 3,
            "ignore_eos": False,
            "id": i,
            "task": "trec",
            "reference_answers": [str(i)],
        }
        for i in range(24)
    ]
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: str(ids[0]))
    ref = None
    for wait, policy, n in [(0, "fifo", 1), (15, "fifo", 8), (15, "shortest", 8)]:
        monkeypatch.setenv("QWEN_COALESCE_MS", str(wait))
        monkeypatch.setenv("QWEN_COALESCE_ORDER", policy)
        result = ab.checked_trial(FakeDispatch(clock), rows, 512, order, 1, 19)
        assert [s["ids"] for s in result[1]] == [[i] * 3 for i in range(24)]
        ref, stats = ab.report(rows, tokenizer, result, ref)
        assert stats["quality_pct"] == 100 and stats["matching_requests"] == 24
        assert stats["output_tokens"] == 72 and stats["initial_admitted"] == n
        assert stats["suffix_replays_by_batch"] == {1: 24}
        assert stats["first_dispatch_ms"] == pytest.approx(7 if wait else 0)
        assert stats["ttft_ms"] > 0 and stats["tpot_ms"] > 0 and stats["tok_s"] > 0
