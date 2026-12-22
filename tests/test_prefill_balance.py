"""Check FIFO progress, token accounting and parity for full-budget packed prefill."""

import pytest

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler, _prompt_width
from tests.test_burst import Recorder
from tests.tiny import tiny


class Capture(Recorder):
    def prefill(self, rows, starts, ids, more):
        self.events.append((rows, starts, ids, more))
        return None if more else [[row + 1] for row in rows]


def make(monkeypatch, sizes, budget, *, enabled=True):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", str(int(enabled)))
    dispatch = Capture(len(sizes))
    dispatch.model.overlap_threshold = 512
    scheduler = Scheduler(dispatch, budget)
    jobs = [Request(list(range(n)), 1) for n in sizes]
    for job in jobs:
        scheduler.incoming.put(job)
    return scheduler, jobs


def test_full_budget_and_balanced_cut(monkeypatch):
    sizes = [4500, 3900, 3700, 3100]
    baseline, _ = make(monkeypatch, sizes, 16384, enabled=False)
    baseline.step()
    assert sum(map(len, baseline.dispatch.events[0][2])) <= 8192
    s, jobs = make(monkeypatch, sizes, 16384)
    s.step()
    ((rows, starts, ids, more),) = s.dispatch.events
    assert not more and starts == [0] * 4 and rows == [0, 3, 1, 2]
    assert sum(map(len, ids[:2])) == sum(map(len, ids[2:])) == 7600
    assert [job.events.get_nowait() for job in jobs] == [([i + 1], "length") for i in range(4)]


def test_no_stranded_short_tail_when_everything_fits(monkeypatch):
    s, jobs = make(monkeypatch, [640, 640, 5], 1536)
    s.step()
    assert all(job.generated for job in jobs)


def test_continuation_shares_dispatch_with_next_whole_prompt(monkeypatch):
    s, jobs = make(monkeypatch, [1180, 570], 1024)
    s.step()
    assert jobs[0].offset == 768 and not any(job.generated for job in jobs)
    assert s.dispatch.events[0] == ([0], [0], [jobs[0].prompt[:769]], True)
    s.step()
    assert s.dispatch.events[1] == ([0, 1], [768, 0], [jobs[0].prompt[768:], jobs[1].prompt], False)
    assert not s.live


def test_oldest_first_despite_row_reuse_and_cancellation(monkeypatch):
    s, jobs = make(monkeypatch, [540, 3400, 1040], 1024)
    s.step()
    assert jobs[0].generated
    jobs[2].cancel.set()
    for _ in range(4):
        s.incoming.put(Request([7] * 33, 1))
        before = jobs[1].offset
        s.step()
        assert jobs[1].offset > before and s.dispatch.events[-1][0][0] == 1
    assert jobs[1].generated == 1 and not jobs[2].generated


def test_divisible_rectangular_work_preserved(monkeypatch):
    s, jobs = make(monkeypatch, [2560] * 4, 2048)
    for _ in range(5):
        s.step()
    assert all(job.generated for job in jobs)
    for rows, _, ids, more in s.dispatch.events:
        assert rows == list(range(4))
        assert [len(tokens) - int(more) for tokens in ids] == [512] * 4


@pytest.mark.parametrize("budget", [1, 17, 127, 128, 129, 511, 1024, 16384])
def test_aligned_width_never_adds_a_chunk(budget):
    for n in [budget + 1, 2 * budget - 1, 2 * budget, 3 * budget + 1]:
        if n <= budget:
            continue
        width = _prompt_width(n, budget)
        low = n - ((n - 1) // budget) * budget
        assert low <= width <= budget
        if low <= budget // 128 * 128:
            assert width % 128 == 0
        if budget >= 256 and budget % 128 == 0:
            assert abs(width - n / ((n + budget - 1) // budget)) <= 64


def test_reject_when_packed_disabled(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    monkeypatch.delenv("QWEN_PACKED_PREFILL", raising=False)
    with pytest.raises(ValueError, match="QWEN_PACKED_PREFILL"):
        Scheduler(Recorder(), 256)


@pytest.mark.parametrize("draft", [0, 5])
def test_tiny_outputs_match_unpacked_with_paged_kv(tmp_path, monkeypatch, draft):
    path = tiny(tmp_path, mtp=True, quant=True)

    def generate(balance):
        monkeypatch.setenv("QWEN_PACKED_PREFILL", str(int(balance)))
        monkeypatch.setenv("QWEN_PREFILL_BALANCE", str(int(balance)))
        m = Model(path, slots=4, max_length=360, kv_tokens=1536, draft=draft, mtp_prefill_kv=True)
        s = Scheduler(Dispatch(Runner(m)), 256)
        jobs = [
            Request([(i + j) % 120 + 3 for i in range(n)], 7, True)
            for j, n in enumerate([295, 217, 57, 76])
        ]
        for job in jobs:
            s.incoming.put(job)
        s.step()
        while s.live:
            s.step()
        result = []
        for job in jobs:
            tokens = []
            while not job.events.empty():
                packet, reason = job.events.get_nowait()
                tokens.extend(packet)
            assert reason == "length" and len(tokens) == 7
            result.append(tokens)
        return result

    assert generate(True) == generate(False)
