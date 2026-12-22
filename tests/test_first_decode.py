"""Prioritize an already planned first decode without adding dispatches."""

from types import SimpleNamespace

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.profile_ascend import wave
from tests.stream_profile import continuous
from tests.test_burst import Recorder
from tests.test_profile_ascend import Event
from tests.tiny import tiny


def scheduler(monkeypatch, minimum, burst=0):
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", str(minimum))
    monkeypatch.setenv("QWEN_DECODE_BURST", str(burst))
    return Scheduler(Recorder(), 16)


def test_invalid_minimum(monkeypatch):
    with pytest.raises(ValueError, match="FIRST_MIN_TOKENS"):
        scheduler(monkeypatch, -1)


@pytest.mark.parametrize(
    "minimum,remaining,fixed,swap",
    [(0, 32, False, False), (8, 7, False, False), (8, 8, False, True), (8, 32, True, False)],
)
def test_first_token_and_real_arrival(monkeypatch, minimum, remaining, fixed, swap):
    s = scheduler(monkeypatch, minimum)
    active = Request([3, 4], 8, fixed)
    s.incoming.put(active)
    s.step()
    assert s.dispatch.events == [("p", [0])] and active.generated == 1
    later = Request([5] * remaining, 8)
    s.incoming.put(later)
    s.step()
    calls = [("p", [1]), ("d", [0])]
    assert s.dispatch.events[1:] == (calls[::-1] if swap else calls)
    assert active.generated == 2 and later.offset == min(16, remaining)
    assert s.first_decode_swaps == int(swap)


def test_old_rows_share_decode_and_prefill_still_advances(monkeypatch):
    s = scheduler(monkeypatch, 8)
    older = Request([3, 4], 9, True)
    s.incoming.put(older)
    s.step()
    active = Request([5, 6], 2)
    s.incoming.put(active)
    s.step()
    assert older.generated == 2 and active.generated == 1
    later = Request([6] * 48, 2)
    s.incoming.put(later)
    s.step()
    assert s.dispatch.events[-2:] == [("d", [0, 1]), ("p", [2])]
    assert active.generated == 2 and older.generated == 3 and later.offset == 16
    s.step()
    assert s.dispatch.events[-2:] == [("p", [2]), ("d", [0])]
    assert later.offset == 32 and s.first_decode_swaps == 1


def test_no_reuse_before_both_dispatches_and_eos_truncates_packet(monkeypatch):
    s = scheduler(monkeypatch, 8)
    s.stop_ids = {99}
    previous = Request([4], 16)
    s.incoming.put(previous)
    s.step()
    later = Request([5] * 48, 2)
    new = Request([6] * 3, 3)
    s.incoming.put(later)
    decode = s.dispatch.decode

    def release_then_arrive(rows):
        decode(rows)
        s.incoming.put(new)
        return [[99, 1, 2]]

    s.dispatch.decode = release_then_arrive
    s.step()
    assert previous.events.get_nowait() == ([1], None)
    assert previous.events.get_nowait() == ([99], "stop")
    assert new.offset == 0 and list(s.live) == [1] and later.offset == 16
    s.dispatch.decode = decode
    s.step()
    assert s.live[0] is new


def test_cancelled_request_cannot_trigger_priority(monkeypatch):
    s = scheduler(monkeypatch, 8)
    job = Request([5], 4)
    s.incoming.put(job)
    s.step()
    job.cancel.set()
    s.incoming.put(Request([6] * 40, 4))
    s.step()
    assert s.first_decode_swaps == 0
    assert s.dispatch.events == [("p", [0]), ("p", [0])]


def test_no_extra_burst(monkeypatch):
    s = scheduler(monkeypatch, 4, burst=1)
    s.incoming.put(Request([2], 10))
    s.step()
    later = Request([3] * 20, 3)
    s.incoming.put(later)
    s.step()
    assert later.offset == 0
    s.step()
    assert s.first_decode_swaps == 0 and later.offset == 16
    assert s.dispatch.events[-2:] == [("p", [1]), ("d", [0])]


class Trace(Dispatch):
    def __init__(self, runner):
        super().__init__(runner)
        self.calls = []

    def prefill(self, rows, starts, ids, more):
        self.calls.append(("p", tuple(rows), tuple(starts), tuple(map(len, ids)), more))
        return super().prefill(rows, starts, ids, more)

    def decode(self, rows):
        self.calls.append(("d", tuple(rows)))
        return super().decode(rows)


@pytest.mark.parametrize("expand", [False, True])
def test_pooled_bf16_mtp_and_reuse_match_exact_packets(tmp_path, monkeypatch, expand):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", str(int(expand)))
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    path = tiny(tmp_path, mtp=True, quant=True)
    model = Model(
        path,
        slots=3,
        max_length=288,
        kv_tokens=1152,
        draft=7 if expand else 3,
        mtp_steps=3,
        mtp_prefill_kv=True,
        ssm_dtype=torch.bfloat16,
    )

    def run(minimum):
        monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", str(minimum))
        d = Trace(Runner(model))
        s = Scheduler(d, 128)
        jobs = [
            Request([(13 * i + j) % 117 + 3 for j in range(n)], limit)
            for i, (n, limit) in enumerate(((48, 2), (55, 17), (238, 10), (170, 9), (4, 4)))
        ]
        for turn in range(80):
            if turn == 0:
                for job in jobs[:3]:
                    s.incoming.put(job)
            if turn == 2:
                for job in jobs[3:]:
                    s.incoming.put(job)
            s.step()
            if turn >= 2 and not s.live:
                break
        assert not s.live and not s.pool.owned
        assert bool(s.first_decode_swaps) == bool(minimum)
        traces = [[call for call in d.calls if call[0] == kind] for kind in ("p", "d")]
        return traces, [list(job.events.queue) for job in jobs]

    assert run(0) == run(64)


def test_profile_first_gap_and_single_token_request(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "8")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    m = Model(tiny(tmp_path, mtp=True), slots=3, max_length=96, draft=3, mtp_prefill_kv=True)
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    rows = [
        {"prompt": [7] * n, "max_tokens": limit, "ignore_eos": False}
        for n, limit in ((5, 2), (4, 1), (37, 6))
    ]
    data = wave(Runner(m), rows, 16, 16)
    assert data["first_decode_swaps"] == 1 and data["emitted_tokens"] == [2, 1, 6]
    assert data["first_decode_gap_ms"][1] is None
    assert data["first_decode_gap_ms"][0] >= 0 and data["first_decode_gap_ms"][2] >= 0
    stats = continuous(Runner(m), rows, 16, 3)
    assert stats["first_decode_swaps"] == 1
    assert stats["outputs"]["all"]["first_decode_gap_ms"] >= 0
