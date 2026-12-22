"""A bounded opportunity to pair a full scheduler's only waiting prompt."""

import json
from types import SimpleNamespace

import pytest

from qwen_engine import server
from tests.s4pack_ab import check_env
from tests.s4pack_replay import env, joined_modes
from tests.test_burst import Recorder
from tests.test_http_trace import drain, reset
from tests.test_refill_order import make, submit


def configured(monkeypatch, **extra):
    defaults = {
        "slots": 3,
        "PREFILL_REFILL": 2,
        "BURST_MAX_TOKENS": 4,
        "REFILL_FULL_ROUNDS": 3,
        "REFILL_ORDER": "tier",
    }
    return make(monkeypatch, **{**defaults, **extra})


@pytest.mark.parametrize(
    "bad",
    [
        {"REFILL_FULL_ROUNDS": -1},
        {"REFILL_FULL_ROUNDS": 13},
        {"REFILL_FULL_ROUNDS": "1.5"},
        {"REFILL_FULL_ROUNDS": "bad"},
        {"PREFILL_REFILL": 0},
        {"BURST_MAX_TOKENS": 0},
        {"PREFILL_BALANCE": 0},
        {"chunk": 256, "PREFILL_FIXED_TILE": 128},
    ],
)
def test_config(monkeypatch, bad):
    with pytest.raises(ValueError):
        configured(monkeypatch, **bad)


@pytest.mark.parametrize("passes", [0, 1, 2, 3, 12])
def test_bound_with_no_release(monkeypatch, passes):
    s = configured(monkeypatch, REFILL_FULL_ROUNDS=passes, BURST_MAX_TOKENS=16)
    active = submit(s, (2, 42), (2, 17))
    s.step()
    (head,) = submit(s, (9, 4))
    for count in range(1, passes + 1):
        s.step()
        assert head.full_waits == count and not head.generated
        assert s.dispatch.events[-1] == ("d", [0, 1])
        assert all(job.generated == count + 1 for job in active)
    s.step()
    assert head.generated == 1 and head.full_waits == passes
    assert not s.refill_used


@pytest.mark.parametrize("join", [0, 1])
def test_one_fresh_partner_ends_the_wait(monkeypatch, join):
    s = configured(monkeypatch, JOIN_DECODE=join)
    a, b = submit(s, (2, 24), (2, 3))
    s.step()
    (head,) = submit(s, (7, 4))
    s.step()
    s.step()
    assert b.generated == 3 and head.full_waits == 2 and s.refill_pending
    # One late submission step for the replacement.
    s.step()
    assert s.refill_used == 1 and head.generated == 0
    (partner,) = submit(s, (5, 1))
    s.step()
    assert s.dispatch.events[-2:] == [("p", [2, 1]), ("d", [0, 2] if join else [0])]
    assert a.generated == 5 and head.generated == 1 + join and partner.generated == 1
    assert not s.refill_used


@pytest.mark.parametrize("policy", ["fifo", "tier", "pair"])
def test_incompatible_arrival_does_not_steal_slot(monkeypatch, policy):
    s = configured(
        monkeypatch,
        REFILL_ORDER="tier" if policy == "tier" else "fifo",
        PREFILL_PAIR=int(policy == "pair"),
    )
    submit(s, (2, 24), (2, 2))
    s.step()
    (head,) = submit(s, (9, 4))
    s.step()
    (arrival,) = submit(s, (4, 8 if policy == "pair" else 1))
    s.step()
    assert head.full_waits == 1 and head.generated == 1
    assert not arrival.generated


def test_no_extension_by_late_finishes(monkeypatch):
    s = configured(monkeypatch, slots=5, REFILL_FULL_ROUNDS=2)
    submit(s, (2, 24), (2, 3), (2, 4), (2, 5))
    s.step()
    (head,) = submit(s, (9, 4))
    for _ in range(4):
        s.step()
        assert not head.generated
    assert head.full_waits == 2 and s.refill_used == 2
    s.step()
    assert head.generated == 1


@pytest.mark.parametrize(
    "why",
    ["oversized", "long", "partial", "deferred", "guard", "protect", "small", "spare", "uniform"],
)
def test_only_mixed_eligible_cohorts_wait(monkeypatch, why):
    s = configured(monkeypatch, slots=4 if why == "spare" else 3)
    submit(s, (2, 7 if why == "small" else 16), (2, 8 if why == "uniform" else 3))
    s.step()
    (head,) = submit(s, (10 if why == "oversized" else 8, 8 if why == "long" else 4))
    if why == "partial":
        head.offset = 1
    if why == "guard":
        s.refill_guard = head
    if why == "protect":
        s.protected_head = True
    if why == "deferred":
        s.deferred = s.incoming.get_nowait()
    s.step()
    assert head.generated == 1 and not head.full_waits


def test_cancellation_and_reused_pages(monkeypatch):
    s = configured(monkeypatch, pooled=True)
    longest, _ = submit(s, (2, 24), (2, 4))
    s.step()
    (head,) = submit(s, (8, 3))
    s.step()
    assert head.full_waits == 1 and s.live[2] is head
    head.cancel.set()
    (replacement,) = submit(s, (8, 3))
    s.step()
    assert head.events.empty() and s.live[2] is replacement and replacement.full_waits == 1
    longest.cancel.set()
    s.step()
    assert replacement.generated == 1
    drain(s)
    assert not s.pool.owned and sorted(s.pool.free) == list(range(12))


def test_trace_distinguishes_full_and_free_slot_holds(tmp_path, monkeypatch):
    path = tmp_path / "full.jsonl"
    configured(monkeypatch)
    monkeypatch.setenv("QWEN_HTTP_TRACE", str(path))
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "4")
    recorder = Recorder()
    recorder.runner = SimpleNamespace(last_width=1)
    with server.http_scheduler(recorder, 12) as s:
        reset(s)
        submit(s, (2, 24), (2, 3))
        s.step()
        submit(s, (7, 4))
        for _ in range(3):
            s.step()
        submit(s, (5, 1))
        drain(s)
    summary = json.loads(path.read_text())["summary"]
    assert summary["complete"]
    assert summary["full_refill_decodes"] == 2
    assert summary["refill_decodes"] == 1
    assert summary["prefill_calls"] == 2


def test_replay_changes_only_the_full_hold(monkeypatch):
    modes = joined_modes(10)
    assert modes["full"] == {**modes["joined"], "QWEN_REFILL_FULL_ROUNDS": "10"}
    for k, v in {**env(), **modes["joined"]}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("QWEN_GRAPH_PREFILL_SUFFIX", "1")
    monkeypatch.setenv("QWEN_MTP_WINDOW", "16384")
    check_env(ordered=True)
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "0")
    with pytest.raises(ValueError, match="QWEN_PREFILL_BALANCE"):
        check_env(ordered=True)
