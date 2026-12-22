"""Test confirmed-copy votes and the temporary scheduler budget on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.mid_ab import measure
from tests.streak_ab import Votes, policy
from tests.tiny import tiny


@pytest.fixture
def path(tmp_path, monkeypatch):
    for key, value in {
        "LOOKUP_EXPAND": 1,
        "LOOKUP_EXPAND_BATCH": 4,
        "LOOKUP_EXPAND_PERCENT": 50,
        "LOOKUP_ROW": 12,
        "LOOKUP_DIRECT": 12,
        "MTP_PREFILL_KV": 1,
        "LOOKUP_STREAK": 7,
    }.items():
        monkeypatch.setenv("QWEN_" + key, str(value))
    return tiny(tmp_path, mtp=True, quant=True)


def make(path, slots=4):
    model = Model(path, draft=31, mtp_steps=7, slots=slots, max_length=224, kv_tokens=384 * slots)
    model.layout.blocks.copy_(torch.arange(slots * 3).view(slots, 3))
    return model


def zeros(model):
    model.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    return Runner(model)


def test_options_and_default(path, monkeypatch):
    for key, value in [
        ("STREAK", -1),
        ("STREAK", 32),
        ("MID", 4),
        ("POST_LEAD", 6),
        ("ROW", 0),
    ]:
        with monkeypatch.context() as mp:
            mp.setenv("QWEN_LOOKUP_" + key, str(value))
            with pytest.raises(ValueError, match="LOOKUP_STREAK"):
                make(path)
    monkeypatch.delenv("QWEN_LOOKUP_STREAK")
    r = Runner(make(path))
    assert not r.model.lookup_streak
    r.lookup.prefill([0, 1, 2, 3], [0] * 4, [[0] * 16, [1] * 16, [3], [4]])
    assert r.decode_width([0, 1, 2, 3]) == 32
    assert policy("50/14") == (50, 14)
    for invalid in ["101/0", "75/-3", "50/32", "50/7/0"]:
        with pytest.raises(ValueError):
            policy(invalid)


def test_mixed_batch_new_hits_then_full_history_proof(path):
    r = zeros(make(path))
    rows = [2, 0, 1, 3]
    prompt = torch.stack([torch.zeros(16, dtype=torch.long)] * 2 + [torch.arange(16)] * 2)
    r.prefill(rows, prompt, [0] * 4)
    with patch.object(r, "_read_pending", side_effect=AssertionError):
        assert r.decode_width(rows) == 8
        assert list(map(len, r.decode(rows))) == [8] * 4
        assert r.history_streak == [7, 0, 7, 0]
        assert r.decode_width(rows) == 32
        assert list(map(len, r.decode(rows))) == [32] * 4
        # A real MTP lead and its lookup extension never earn copy credit.
        assert r.history_streak == [38, 0, 38, 0]
        assert all(r.direct_pending)
        r.pending[2, 4] = 51
        assert list(map(len, r.decode(rows, width=8))) == [4, 8, 8, 8]
        assert r.counts[2] == 20
        assert r.history_streak == [45, 7, 0, 7]
        r.prefill([0], torch.arange(17)[None], [0])
        assert r.history_streak == [0, 7, 0, 7]


def test_limit_scaling_and_mixed_hit_quality(path):
    r = Runner(make(path))
    rows = [3, 0, 2, 1]
    r.lookup.prefill(rows, [0] * 4, [[0] * 16, [1] * 16, [3] * 16, [4]])
    assert r.decode_width(rows) == 8  # three unproven matches together give 1.5 votes
    r.history_streak[2] = 7
    assert r.decode_width(rows) == 32
    assert r.decode_width(list(reversed(rows))) == 32
    r.decode_budget = {3: 8, 0: 32, 2: 32, 1: 99}
    assert r.decode_width(rows) == 8
    r.history_streak[0] = 7
    assert r.decode_width(rows) == 32
    r.decode_budget[0] = 20
    assert r.decode_width(rows) == 8
    assert r.decode_width([0]) == 32
    assert r.decode_width([3]) == 8
    r.decode_budget = None
    r.model.lookup_streak = 14
    assert r.decode_width(rows) == 8
    r.history_streak[0] = 14
    assert r.decode_width(rows) == 32
    r.model.expand_batch = 2
    assert r.decode_width(rows) == 8


def test_prior_gdn_bank_or_mtp_partial_hits_are_not_votes(path):
    r = zeros(make(path))
    r.prefill([1, 3], torch.zeros((2, 16), dtype=torch.long), [0, 0])
    assert r.decode([1, 3]) == [[0] * 32, [0] * 32]
    r.pending[1, 31] = 14
    assert list(map(len, r.decode([1, 3]))) == [31, 32]
    assert r.history_streak[1] == 0 and r.history_streak[3] == 62
    r.prefill([0, 2], torch.arange(32).view(2, 16), [0, 0])
    assert r.decode_width([1, 0, 3, 2]) == 8


def test_only_owner_sends_chosen_width_and_clears_limits(path):
    r = Runner(make(path))
    rows = [2, 0, 3, 1]
    r.lookup.prefill(rows, [0] * 4, [[0] * 16, [1] * 16, [3], [4]])
    r.history_streak[0] = r.history_streak[2] = 14
    d = Dispatch(r)
    s = Scheduler(d, 128)
    s.live = {i: Request([1], 64, generated=1) for i in rows}
    r.model.tp = 4
    with patch.object(d, "_header") as send, patch.object(r, "decode") as decode:
        s._decode(rows)
        send.assert_called_once_with([2, 4, 32, 0, *rows])
        decode.assert_called_once_with(rows, width=32)
        s.live[0].generated = 60
        s._decode(rows)
        send.assert_called_with([2, 4, 8, 0, *rows])
        decode.assert_called_with(rows, width=8)
        assert r.decode_budget is None
        decode.side_effect = RuntimeError("failed decode")
        with pytest.raises(RuntimeError, match="failed decode"):
            s._decode(rows)
        assert r.decode_budget is None
    # Followers consume exactly that command, without a local vote or budget.
    r.model.tp = 1
    r = zeros(r.model)
    r.prefill(rows, torch.zeros((4, 16), dtype=torch.long), [0] * 4)
    with patch.object(r, "decode_width", side_effect=AssertionError):
        assert r.decode(rows, width=8) == [[0] * 8] * 4


def test_cancellation_and_slot_reuse_clear_credit(path):
    r = zeros(make(path, slots=1))
    sched = Scheduler(Dispatch(r), 64)
    old = Request([0] * 16, 80, True)
    sched.incoming.put(old)
    sched.step()
    sched.step()
    assert r.history_streak == [31] and old.generated == 33
    old.cancel.set()
    new = Request([8, 5, 6, 4], 7, True)
    sched.incoming.put(new)
    sched.step()
    assert r.history_streak == [0] and r.decode_budget is None
    assert not r.direct_pending[0]
    sched.step()
    assert new.generated == 7 and old.generated == 33 and not sched.pool.owned


def test_ab_counts_real_emission_and_suppressed_packets(path, monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    m = make(path)
    m.top1 = Mock(side_effect=lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long))
    rows = [{"prompt": [0] * 16, "max_tokens": n, "ignore_eos": True} for n in (4, 5, 6, 7)]
    m.lookup_streak = 0
    base = Votes(m)
    ref, _ = measure(base, rows, 128, 4, None)
    assert base.votes[4]["wide"] == 1
    m.lookup_streak = 7
    candidate = Votes(m)
    out, metrics = measure(candidate, rows, 128, 4, ref)
    assert ref == out and metrics["parity"]["positions"] == 22
    assert candidate.votes[4]["suppressed"] == 1 and not candidate.votes[4]["wide"]
    assert metrics["mid_leader_copies"] == 0 and metrics["decode_emitted_per_call"] == 18
