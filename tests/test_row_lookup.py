"""Verify a private committed-history copy among untouched MTP rows."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.ascend_parity import switch_parity
from tests.profile_ascend import summarize, wave
from tests.test_direct import TargetReplay
from tests.test_graph_inputs import CPUReplay
from tests.test_profile_ascend import Event
from tests.tiny import tiny


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_BATCH", "4")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_PERCENT", "50")
    monkeypatch.setenv("QWEN_LOOKUP_ROW", "12")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    return tiny(tmp_path, mtp=True, quant=True)


def make(path, slots=4, draft=15, **kwargs):
    return Model(path, slots=slots, max_length=224, draft=draft, mtp_steps=7, **kwargs)


def zeros(model):
    model.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    return Runner(model)


def test_options(path, monkeypatch):
    for value in ("-1", "7", "17"):
        monkeypatch.setenv("QWEN_LOOKUP_ROW", value)
        with pytest.raises(ValueError, match="LOOKUP_ROW"):
            make(path)
    monkeypatch.setenv("QWEN_LOOKUP_ROW", "16")
    assert make(path).row_lookup == 16
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "0")
    with pytest.raises(ValueError, match="LOOKUP_ROW"):
        make(path)
    monkeypatch.setenv("QWEN_LOOKUP_ROW", "0")
    assert not make(path).row_lookup


@pytest.mark.parametrize("draft", [15, 31])
def test_two_votes_and_single_narrow_row(path, draft):
    r = Runner(make(path, draft=draft))
    rows = [2, 0, 3, 1]
    r.lookup.prefill(rows, [0] * 4, [list(range(56)) + list(range(n)) for n in [12, 11, 8, 3]])
    r.pending.copy_(torch.arange(4)[:, None] + torch.full_like(r.pending, 70))
    saved = r.pending.clone()
    assert r.decode_width(rows) == 8
    r._extend(rows, 8)
    assert r.row_replaced == [False, False, True, False]
    assert r.pending[2, 1:8].tolist() == list(range(12, 19))
    assert torch.equal(r.pending[:, 0], saved[:, 0])
    assert torch.equal(r.pending[:, 8:], saved[:, 8:])
    assert torch.equal(r.pending[[0, 1, 3]], saved[[0, 1, 3]])
    assert r.lookup.leads == [7, 7, 0, 7] and r.lookup.lengths == [7] * 4
    # The previously weak match now qualifies. The remaining rows retain
    # their MTP leads, including the one with an ordinary expansion tail.
    r.lookup.commit([0], [[11, 99]], [1])
    assert r.decode_width(rows) == draft + 1
    r._extend(rows, draft + 1)
    assert r.row_replaced == [True, False, True, False]
    assert r.lookup.leads == [0, 7, 0, 7] and r.lookup.lengths == [draft, 7, draft, draft]
    assert r.pending[0, 1:].tolist() == list(range(12, 12 + draft))
    assert torch.equal(r.pending[[1, 3], :8], saved[[1, 3], :8])
    assert torch.equal(r.pending[:, 0], saved[:, 0])
    assert not any(r.direct_pending)


def test_wrong_copy_stops_at_first_target_mismatch(path):
    m = make(path)
    r = zeros(m)
    # The verified first token ends a repeated context whose continuation
    # is 0,0,1. Zero target decisions must stop at the third position.
    prefix = list(range(1, 12)) + [0, 0, 0, 1, 55] + list(range(1, 12))
    r.prefill([3], torch.tensor([prefix]), [0])
    assert r.decode_width([3]) == 16
    assert r.decode([3]) == [[0] * 3]
    assert r.row_replaced[3] and not r.direct_pending[3] and not r.last_skipped
    assert list(map(ord, r.lookup.prefix[3])) == prefix + [0] * 4
    assert r.counts[3] == 3


def test_direct_skip_is_unanimous_even_after_row_substitution(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    m = make(path)
    r = zeros(m)
    r.prefill([2, 0], torch.tensor([[0] * 16, list(range(16))]), [0, 0])
    with (
        patch.object(m, "propose", wraps=m.propose) as propose,
        patch.object(m, "refresh", wraps=m.refresh) as refresh,
    ):
        assert r.decode([2, 0]) == [[0] * 16, [0] * 8]
        assert r.row_replaced[2] and not r.row_replaced[0]
        assert not r.last_skipped and not any(r.direct_pending)
        assert propose.call_count == 1 and refresh.call_count == 0
        assert r.decode([2]) == [[0] * 16]
        assert r.last_skipped and r.direct_pending[2]
        assert propose.call_count == 1 and refresh.call_count == 1
        r.prefill([3, 1], torch.tensor([[0] * 16, list(range(16))]), [0, 0])
        assert r.decode([3, 2, 1]) == [[0] * 16, [0] * 16, [0] * 8]
        assert r.row_replaced[3] and not r.row_replaced[2]
        assert r.lookup.leads[1:] == [7, 0, 0]
        assert not any(r.direct_pending) and refresh.call_count == 1


def test_cancellation_and_reuse_clear_row_flags(path):
    r = zeros(make(path, slots=1, kv_tokens=256))
    sched = Scheduler(Dispatch(r), 64)
    old = Request([0] * 16, 48, True)
    sched.incoming.put(old)
    sched.step()
    sched.step()
    assert r.row_replaced == [True] and old.generated == 17
    old.cancel.set()
    new = Request([8, 5, 6, 4], 7, True)
    sched.incoming.put(new)
    sched.step()
    assert r.row_replaced == [False] and r.decode_width([0]) == 8
    assert list(map(ord, r.lookup.prefix[0])) == [8, 5, 6, 4, 0]
    sched.step()
    assert new.generated == 7 and old.generated == 17 and not sched.pool.owned


def test_graph_chain_packet_unchanged_on_row_copy(path):
    m = make(path)
    r = zeros(m)
    r.prefill([1], torch.zeros((1, 16), dtype=torch.long), [0])
    packet = torch.tensor([[0, *range(1, 8)] + [0] * 8])
    original = packet.clone()
    graph = SimpleNamespace(next_packet=packet)
    with (
        patch.object(m, "propose", return_value=packet[:, 1:8]),
        patch.dict(m.graphs, {("draft", 1, 16): graph}),
    ):
        assert r.decode([1]) == [[0] * 16]
        assert torch.equal(r.pending[1], packet[0])
        assert r.decode([1]) == [[0] * 16]
    assert r.row_replaced[1] and torch.equal(packet, original)


def test_rolled_kv_and_variable_width_greedy_parity(path, monkeypatch):
    fake = SimpleNamespace(
        stream=lambda _: nullcontext(), current_stream=lambda: None, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    m = make(path, slots=2, kv_tokens=512, ssm_dtype=torch.bfloat16)
    m.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))
    for width in m.decode_widths(2):
        m.graphs["target", 2, width] = TargetReplay(m, True, width)
        m.graphs["draft", 2, width] = CPUReplay(m, False, width)
    switch_parity(m, torch.arange(248).reshape(2, 124) % 114)


def test_mixed_profile_direct_row_and_mtp_are_disjoint(path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    r = zeros(make(path))
    data = wave(r, [{"prompt": [0] * 16, "max_tokens": 21, "ignore_eos": True}], 64, 3)
    d = data["summary"]["decode"]
    assert d["row_packets"] == d["row_wide_packets"] == d["direct_packets"] == 1
    assert d["computed_mtp"] == d["discarded_mtp"] == 7
    assert d["accepted_row"] == d["accepted_direct"] == 15
    assert d["proposed_mtp"] == d["accepted_mtp"] == 0
    assert d["accepted_lookup"] == 30 and data["emitted_tokens"] == [21]
    narrow = {
        "phase": "decode",
        "batch": 3,
        "width": 8,
        "dispatch_ms": 1,
        "verified_lengths": [7, 3, 2],
        "proposed_lengths": [7, 7, 7],
        "lead_lengths": [0, 7, 0],
        "skipped_chain": False,
        "row_replaced": [True, False, False],
    }
    d = summarize([narrow], 15, 7)["decode"]
    assert d["computed_mtp"] == 14 and d["discarded_mtp"] == 7
    assert d["row_narrow_packets"] == d["direct_packets"] == 1
    assert d["accepted_row"] == 6 and d["accepted_direct"] == 1 and d["accepted_mtp"] == 2
