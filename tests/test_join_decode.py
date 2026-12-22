"""Only an already scheduled post-prefill decode may absorb new live rows."""

import json
from io import StringIO
from types import SimpleNamespace

import pytest
import torch

from qwen_engine.http_trace import TracedScheduler
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Request, Scheduler
from tests.test_burst import Recorder
from tests.test_first_decode import Trace
from tests.tiny import tiny


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("QWEN_JOIN_DECODE", "1")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    for key in ("DECODE_BURST", "DECODE_FIRST_MIN_TOKENS", "PREFILL_PAIR", "PREFILL_REFILL"):
        monkeypatch.setenv("QWEN_" + key, "0")


@pytest.mark.parametrize("value", ["2", "-1", "01", "true", ""])
def test_join_flag_is_strict(monkeypatch, value):
    monkeypatch.setenv("QWEN_JOIN_DECODE", value)
    with pytest.raises(ValueError, match="QWEN_JOIN_DECODE"):
        Scheduler(Recorder(), 16)


def add(s, n=3, limit=10, *, fixed=False):
    job = Request([5] * n, limit, ignore_eos=fixed)
    s.incoming.put(job)
    return job


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_no_new_launch_and_reused_slot_follows_live_order(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("QWEN_JOIN_DECODE")
    else:
        monkeypatch.setenv("QWEN_JOIN_DECODE", flag)
    s = Scheduler(Recorder(3), 16)
    add(s, limit=1)
    add(s, 4)
    add(s, 5)
    s.step()
    assert s.dispatch.events == [("p", [0, 1, 2])]
    fresh = add(s)
    s.step()
    assert list(s.live) == [1, 2, 0]
    joined = flag == "1"
    assert s.dispatch.events[1:] == [("p", [0]), ("d", [1, 2, 0] if joined else [1, 2])]
    assert s.decode_rounds == [int(joined), 1, 1]
    assert fresh.generated == 1 + int(joined)
    s.step()
    assert s.dispatch.events[3:] == [("d", [1, 2, 0])]


def test_partial_fixed_tile_waits_for_final_chunk(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", "128")
    s = Scheduler(Recorder(), 128)
    add(s)
    s.step()
    fresh = add(s, 141)
    s.step()
    assert s.dispatch.events[-2:] == [("p", [1]), ("d", [0])]
    assert fresh.offset == 128 and fresh.generated == 0
    s.step()
    assert s.dispatch.events[-2:] == [("p", [1]), ("d", [0, 1])]
    assert fresh.offset == 141 and fresh.generated == 2


def test_filter_first_token_stop_limit_and_cancellation_during_prefill():
    s = Scheduler(Recorder(6), 32)
    s.stop_ids = {99}
    add(s)
    s.step()
    limited = add(s, 2, 1)
    stopped = add(s, 3)
    canceled = add(s, 4)
    normal = add(s, 5)
    fixed = add(s, 6, fixed=True)
    prefill = s.dispatch.prefill

    def finish(*args):
        prefill(*args)
        canceled.cancel.set()
        return [[1], [99], [1], [1], [99]]

    s.dispatch.prefill = finish
    s.step()
    assert s.dispatch.events[1:] == [("p", [1, 2, 3, 4, 5]), ("d", [0, 4, 5])]
    assert list(limited.events.queue) == [([1], "length")]
    assert list(stopped.events.queue) == [([99], "stop")]
    assert canceled.generated <= 1 and normal.generated == fixed.generated == 2
    assert list(fixed.events.queue) == [([99], None), ([2], None)]
    s.step()
    assert 3 not in s.live and s.decode_rounds[3] == 0


def test_first_decode_swap_never_launches_twice(monkeypatch):
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "1")
    s = Scheduler(Recorder(), 16)
    add(s, limit=2)
    s.step()
    fresh = add(s)
    s.step()
    assert s.dispatch.events == [("p", [0]), ("d", [0]), ("p", [1])]
    assert s.first_decode_swaps == 1 and fresh.generated == 1
    assert s.decode_rounds == [0, 0, 0]


def test_burst_defers_prefill_and_join(monkeypatch):
    monkeypatch.setenv("QWEN_DECODE_BURST", "1")
    s = Scheduler(Recorder(), 16)
    add(s)
    s.step()
    later = add(s)
    s.step()
    assert later.offset == 0 and s.dispatch.events == [("p", [0]), ("d", [0])]
    s.step()
    assert s.dispatch.events[2:] == [("p", [1]), ("d", [0, 1])]


def test_pair_protects_head_and_join_preserves_insertion_order(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_PAIR", "1")
    s = Scheduler(Recorder(), 12)
    add(s)
    s.step()
    head, large = add(s, 7, 3), add(s, 9, 12)
    s.step()
    assert s.dispatch.events[1:] == [("p", [2]), ("d", [0, 2])]
    assert s.protected_head and head.offset == 0 and large.generated == 2
    s.step()
    assert s.dispatch.events[3:] == [("p", [1]), ("d", [0, 1, 2])]
    assert not s.protected_head and head.generated == 2


def test_trace_uses_post_prefill_budget_and_one_real_dispatch(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_REFILL", "1")
    sink, budgets = StringIO(), []

    class Budget(Recorder):
        def decode(self, rows):
            budgets.append(self.runner.decode_budget.copy())
            super().decode(rows)
            return [[2, 3, 4] for _ in rows]

    d = Budget(4)
    d.runner = SimpleNamespace(last_width=8, decode_budget=None)
    d.model.lookup_streak = 7
    s = TracedScheduler(d, 12, sink, 3)
    s.reset_trace()
    add(s, 4, 6)
    add(s, 3, 1)
    s.step()
    fresh = add(s, 5, 2)
    s.step()
    assert fresh.offset == 0 and budgets == [{0: 5}]
    s.step()
    assert budgets == [{0: 5}, {0: 2, 1: 1}] and d.runner.decode_budget is None
    assert list(fresh.events.queue) == [([1], None), ([2], "length")]
    data = json.loads(sink.getvalue())
    summary, last = data["summary"], data["events"][-1]
    assert summary["complete"] and summary["refill_decodes"] == 1
    assert summary["decode_calls"] == 2 and summary["prefill_final_rows"] == 3
    assert summary["decode_calls_by_batch"] == {"1": 1, "2": 1}
    assert last["waiting_decode"] == 0 and last["positions"] == 16


@pytest.mark.parametrize("expand", [False, True])
def test_paged_mtp_exact_packets_with_reuse(tmp_path, monkeypatch, expand):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", str(int(expand)))
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        slots=3,
        max_length=288,
        kv_tokens=1152,
        draft=7 if expand else 3,
        mtp_steps=3,
        mtp_prefill_kv=True,
        ssm_dtype=torch.bfloat16,
    )

    def run(flag):
        monkeypatch.setenv("QWEN_JOIN_DECODE", flag)
        d = Trace(Runner(model))
        s = Scheduler(d, 128)
        jobs = [add(s, 23, 1, fixed=True), add(s, 27, 13, fixed=True)]
        s.step()
        jobs += [add(s, 13, 8, fixed=True), add(s, 19, 7, fixed=True)]
        for _ in range(30):
            s.step()
            if not s.live:
                break
        assert not s.live and not s.pool.owned and not any(s.decode_rounds)
        assert not s.deferred and s.incoming.empty()
        assert all(job.generated == job.limit for job in jobs)
        return d.calls[2], [list(job.events.queue) for job in jobs]

    old, expected = run("0")
    new, actual = run("1")
    assert actual == expected
    assert old == ("d", (1,)) and new == ("d", (1, 0, 2))
