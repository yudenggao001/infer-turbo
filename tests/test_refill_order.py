"""Exercise admission order, one-shot priority and refill progress on CPU."""

from types import SimpleNamespace

import pytest
import torch

from qwen_engine.scheduler import Request, Scheduler
from tests.test_burst import Recorder


def make(monkeypatch, *, slots=4, chunk=12, pooled=False, **settings):
    options = {
        "PACKED_PREFILL": 1,
        "PREFILL_BALANCE": 1,
        "PREFILL_FIXED_TILE": 0,
        "COALESCE_ORDER": "fifo",
        "REFILL_ORDER": "fifo",
        "PREFILL_PAIR": 0,
        "DECODE_BURST": 0,
        "BURST_MAX_TOKENS": 0,
        "PREFILL_REFILL": 0,
        "DECODE_FIRST_MIN_TOKENS": 0,
    }
    for name, value in {**options, **settings}.items():
        monkeypatch.setenv("QWEN_" + name, str(value))
    d = Recorder(slots)
    if pooled:
        d.model.layout = SimpleNamespace(
            slots=slots, pooled=True, num_blocks=12, block=8, blocks=torch.zeros(slots, 4), draft=0
        )
        d.update_blocks = lambda table: d.model.layout.blocks.copy_(table)
    return Scheduler(d, chunk)


def submit(s, *specs):
    jobs = [Request([3] * size, limit, True) for size, limit in specs]
    for job in jobs:
        s.incoming.put(job)
    return jobs


@pytest.mark.parametrize(
    "bad",
    [
        {"COALESCE_ORDER": "longest"},
        {"REFILL_ORDER": ""},
        {"REFILL_ORDER": "Cost"},
        {"REFILL_ORDER": "tier", "PREFILL_PAIR": 1},
        {"REFILL_ORDER": "tier", "PREFILL_BALANCE": 0},
        {"REFILL_ORDER": "tier", "PREFILL_FIXED_TILE": 128},
        {"BURST_MAX_TOKENS": -1},
        {"BURST_MAX_TOKENS": "nan"},
        {"BURST_MAX_TOKENS": "1.5"},
    ],
)
def test_invalid_configuration(monkeypatch, bad):
    with pytest.raises(ValueError):
        make(monkeypatch, chunk=256, **bad)


@pytest.mark.parametrize(
    "policy,order",
    [
        ("fifo", [0, 1, 2, 3, 4]),
        ("shortest", [2, 4, 1, 3, 0]),
        ("tier", [4, 2, 1, 3, 0]),
    ],
)
def test_stable_first_wave_preserves_slot_assignments(monkeypatch, policy, order):
    # A third of a chunk is in the short tier. Rows 1 and 3 tie under every policy.
    s = make(monkeypatch, slots=5, chunk=24576, COALESCE_ORDER=policy)
    jobs = submit(s, (8193, 5), (8192, 7), (6500, 6), (8192, 7), (7000, 5))
    s.step()
    assert list(s.live) == order and s.dispatch.events[0][1][0] == order[0]
    assert all(s.live[i] is job for i, job in enumerate(jobs))


def test_refill_can_pass_a_head_only_once(monkeypatch):
    s = make(monkeypatch, REFILL_ORDER="tier")
    submit(s, (2, 16))
    s.step()
    head, preferred = submit(s, (10, 7), (8, 2))
    s.step()
    assert preferred.generated == 1 and head.offset == 0
    (late,) = submit(s, (5, 1))
    s.step()
    assert head.generated == 1 and late.offset == 0
    s.step()
    assert late.generated == 1


def test_cancel_protected_head_then_reuse_its_slot_and_pages(monkeypatch):
    s = make(monkeypatch, REFILL_ORDER="tier", pooled=True)
    submit(s, (2, 12))
    s.step()
    old, _ = submit(s, (10, 7), (8, 3))
    s.step()
    assert s.live[1] is old and old.offset == 0
    old.cancel.set()
    replacement, short = submit(s, (10, 7), (5, 1))
    s.step()
    # A different request in the same slot must not inherit protection.
    assert s.live[1] is replacement and replacement.offset == 0
    assert old.events.empty() and short.generated == 1
    assert len(s.pool.owned[1]) == 3
    (next_short,) = submit(s, (4, 1))
    s.step()
    assert replacement.generated == 1 and next_short.offset == 0
    for _ in range(16):
        s.step()
    assert not s.live and not s.pool.owned
    assert sorted(s.pool.free) == list(range(12))


def test_partial_prompt_cannot_be_displaced_or_held(monkeypatch):
    s = make(monkeypatch, REFILL_ORDER="tier", PREFILL_REFILL=2)
    submit(s, (2, 10), (3, 2))
    s.step()
    (head,) = submit(s, (15, 8))
    s.step()
    assert 0 < head.offset < len(head.prompt) and s.refill_pending
    (short,) = submit(s, (6, 1))
    s.step()
    assert head.generated == 1 and short.offset == 0
    assert not s.refill_used


def test_repeated_completions_do_not_renew_refill_budget(monkeypatch):
    s = make(monkeypatch, slots=6, REFILL_ORDER="tier", PREFILL_REFILL=2)
    active = submit(s, (1, 10), (1, 2), (1, 3), (1, 4), (1, 5))
    s.step()
    s.step()
    assert active[1].generated == 2
    (waiting,) = submit(s, (5, 4))
    for expected in (1, 2):
        s.step()
        assert waiting.offset == 0 and s.refill_used == expected and s.refill_pending
    s.step()
    assert waiting.generated == 1 and not s.refill_used and active[0].generated == 5


@pytest.mark.parametrize("cap,limit,expected", [(0, 9, 2), (4, 5, 0), (4, 4, 2)])
def test_burst_cap_and_exact_boundary(monkeypatch, cap, limit, expected):
    s = make(monkeypatch, BURST_MAX_TOKENS=cap, DECODE_BURST=2)
    first, waiting = submit(s, (8, limit), (7, 8))
    s.step()
    for _ in range(expected):
        s.step()
        assert waiting.offset == 0
    s.step()
    assert waiting.generated == 1 and first.generated == expected + 2


@pytest.mark.parametrize("chunk", [1, 7, 128, 256])
def test_nonempty_batches_and_eventual_progress(monkeypatch, chunk):
    s = make(
        monkeypatch,
        chunk=chunk,
        COALESCE_ORDER="tier",
        REFILL_ORDER="tier",
        DECODE_BURST=2,
        BURST_MAX_TOKENS=3,
        PREFILL_REFILL=2,
    )
    jobs = submit(s, (chunk + 1, 2), (chunk, 3), (1, 1), (chunk, 2), (2, 4), (1, 6))
    for _ in range(64):
        if not s.live and s.incoming.empty():
            break
        before = len(s.dispatch.events)
        s.step()
        assert len(s.dispatch.events) > before
    assert all(rows and len(set(rows)) == len(rows) for _, rows in s.dispatch.events)
    assert all(j.offset == len(j.prompt) and j.generated == j.limit for j in jobs)
    assert not s.live


@pytest.mark.parametrize("cancel", [False, True])
def test_no_burst_after_only_eligible_row_leaves(monkeypatch, cancel):
    s = make(monkeypatch, BURST_MAX_TOKENS=2, DECODE_BURST=2)
    eligible, long, pending = submit(s, (3, 2 if cancel else 1), (4, 8), (11, 8))
    s.step()
    assert long.generated == eligible.generated == 1 and pending.offset == 0
    if cancel:
        eligible.cancel.set()
    s.step()
    assert pending.generated == 1 and long.generated == 2


def test_no_refill_hold_for_a_protected_request(monkeypatch):
    s = make(monkeypatch, REFILL_ORDER="tier", PREFILL_REFILL=2)
    submit(s, (2, 15))
    s.step()
    head, preferred = submit(s, (8, 4), (6, 1))
    s.step()
    assert preferred.generated == 1 and not head.generated
    s.step()
    assert head.generated == 1 and not s.refill_used


def test_empty_emission_is_a_no_op_even_with_a_cap(monkeypatch):
    s = make(monkeypatch, BURST_MAX_TOKENS=2, DECODE_BURST=2)
    s._emit([], [])
    assert not s.live and not s.recent and not s.burst_left


def test_initial_order_takes_precedence(monkeypatch):
    s = make(monkeypatch, COALESCE_ORDER="fifo", REFILL_ORDER="tier")
    head, smaller = submit(s, (9, 12), (6, 3))
    s.step()
    assert head.generated == 1 and not smaller.generated


def test_page_deferred_head_gets_first_dispatch(monkeypatch):
    s = make(monkeypatch, REFILL_ORDER="tier", pooled=True)
    s.pool.free = [2, 1, 0]
    active, head, small = submit(s, (8, 2), (10, 2), (5, 1))
    s.step()
    assert s.deferred is head
    s.step()
    assert active.generated == 2 and not s.live and s.deferred is head
    s.step()
    assert head.generated == 1 and not small.generated
