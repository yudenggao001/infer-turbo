"""Three verification widths with row-private MTP suffixes."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.ascend_parity import switch_parity
from tests.mid_ab import Counted, measure, parse_policy
from tests.test_direct import TargetReplay
from tests.test_graph_inputs import CPUReplay
from tests.tiny import tiny


@pytest.fixture
def path(tmp_path, monkeypatch):
    for name, value in [
        ("LOOKUP_MID", "4"),
        ("LOOKUP_EXPAND", "1"),
        ("LOOKUP_EXPAND_BATCH", "4"),
        ("LOOKUP_EXPAND_PERCENT", "50"),
        ("LOOKUP_DIRECT", "12"),
        ("MTP_PREFILL_KV", "1"),
    ]:
        monkeypatch.setenv("QWEN_" + name, value)
    return tiny(tmp_path, mtp=True, quant=True)


def make(path, slots=4, draft=31, steps=7, **kwargs):
    return Model(path, slots=slots, max_length=224, draft=draft, mtp_steps=steps, **kwargs)


def zeros(m):
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    return Runner(m)


def test_options(path, monkeypatch):
    m = make(path)
    assert m.decode_widths(4) == (8, 16, 32)
    assert m.decode_widths(5) == (8,)
    for kw in ({"draft": 15}, {"steps": 6}):
        with pytest.raises(ValueError, match="LOOKUP_MID"):
            make(path, **kw)
    for name, value in [
        ("MID", "17"),
        ("MID", "-1"),
        ("POST_LEAD", "5"),
        ("MID_AFTER", "8"),
        ("MID_AFTER", "-1"),
        ("EXPAND", "0"),
    ]:
        with monkeypatch.context() as mp:
            mp.setenv("QWEN_LOOKUP_" + name, value)
            with pytest.raises(ValueError, match="LOOKUP_MID"):
                make(path)
    monkeypatch.delenv("QWEN_LOOKUP_MID")
    m = make(path)
    assert m.decode_widths(2) == (8, 32)
    r = zeros(m)
    r.prefill([1], torch.arange(16)[None], [0])
    with patch.object(r, "_read_pending", side_effect=AssertionError):
        assert r.decode([1]) == [[0] * 8]
    monkeypatch.setenv("QWEN_LOOKUP_MID_AFTER", "3")
    with pytest.raises(ValueError, match="MID_AFTER"):
        make(path)


def test_only_real_lead_once_and_no_extra_writes(path):
    r = Runner(make(path))
    rows = [2, 0, 3, 1]
    r.lookup.prefill(rows, [0] * 4, [list(range(25)) for _ in rows])
    r.pending.fill_(70)
    r.pending[:, 0] = 24
    r.pending[:, 1:8] = torch.arange(7) + 80
    r.pending[2, 4:8] = torch.arange(4)
    # A single matching row is insufficient. Poison all graph padding.
    r.pending[:, 8:] = 0
    r.pending[:, -4:] = torch.arange(4)
    assert r.decode_width(rows) == 8
    r._extend(rows, 8)
    r.pending[0, 4:8] = torch.arange(4) + 1
    before = r.pending.clone()
    with patch.object(r, "_read_pending", wraps=r._read_pending) as fetch:
        assert r.decode_width(rows) == 16
        assert r.decode_width(rows) == 16
        r._extend(rows, 16)
        assert fetch.call_count == 1
    assert torch.equal(r.pending[:, :8], before[:, :8])
    assert torch.equal(r.pending[:, 16:], before[:, 16:])
    assert torch.equal(r.pending[[1, 3]], before[[1, 3]])
    assert r.pending[2, 8:16].tolist() == list(range(4, 12))
    assert r.pending[0, 8:16].tolist() == list(range(5, 13))
    assert r.lookup.lengths == [15, 7, 15, 7] and r.lookup.leads == [7] * 4
    assert r.lookup.prefix == ["".join(map(chr, range(25)))] * 4
    assert r.lookup.post == [None] * 4 and r.mid_packet is None


def test_tentative_suffix_can_never_skip_mtp_or_enter_history(path):
    m = make(path)
    r = zeros(m)
    r.prefill([1], torch.arange(16)[None], [0])
    r.pending[1, 3] = 41
    r.pending[1, 4:8] = torch.arange(4)
    assert r.decode_width([1]) == 16
    assert r.decode([1]) == [[0] * 3]
    assert r.mid_previous[1] == 2
    assert list(map(ord, r.lookup.prefix[1])) == [*range(16), 0, 0, 0, 0]
    assert not r.last_skipped and not any(r.direct_pending)
    assert r.decode_width([1]) == 16
    assert r.decode([1]) == [[0] * 16]
    assert r.direct_pending[1]
    with patch.object(r, "_read_pending", side_effect=AssertionError):
        assert r.decode_width([1]) == 32
        assert r.decode([1]) == [[0] * 32]
    assert r.mid_previous[1] == 31


def test_missing_tail_never_accepts_zero_padding_and_forced_width_matches(path):
    # Both ranks start with the same pending IDs. Only rank zero votes.
    a, b = zeros(make(path)), zeros(make(path))
    rows = [2, 0]
    for r in (a, b):
        r.prefill(rows, torch.stack([torch.arange(20), torch.arange(20)]), [0, 0])
        r.model.mid_after = 3
        r.mid_previous[2] = 3
    with patch.object(b, "decode_width", side_effect=AssertionError):
        assert a.decode_width(rows) == 16
        assert a.decode(rows) == b.decode(rows, width=16) == [[0] * 16, [0] * 8]
    assert a.lookup.lengths == b.lookup.lengths == [7, 0, 15, 0]
    assert a.positions == b.positions and a.lookup.prefix == b.lookup.prefix
    for row in rows:
        assert torch.equal(a.pending[row], b.pending[row])


def test_reject_in_second_bank_uses_real_previous_count(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_MID_AFTER", "4")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "0")
    r = zeros(make(path))
    r.prefill([1], torch.zeros((1, 20), dtype=torch.long), [0])
    assert r.decode([1]) == [[0] * 32]
    r.pending[1, 2] = 12
    assert r.decode([1], width=8) == [[0] * 2]
    assert r.counts[1] == 18 and r.mid_previous[1] == 1
    # Remove the strong vote. The encoded GDN cursor must not trigger a read.
    with (
        patch.object(r.lookup, "matches", return_value=False),
        patch.object(r, "_read_pending", side_effect=AssertionError),
    ):
        assert r.decode_width([1]) == 8


def test_direct_row_and_mtp_row_share_middle(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_ROW", "12")
    r = zeros(make(path))
    r.model.mid_after = 1
    r.prefill([2], torch.zeros((1, 16), dtype=torch.long), [0])
    assert r.decode([2]) == [[0] * 32] and r.direct_pending[2]
    r.prefill([0, 1, 3], torch.arange(12).repeat(3, 1), [0, 0, 0])
    r.mid_previous[1] = 1
    rows = [3, 1, 2, 0]
    assert r.decode_width(rows) == 16
    assert r.decode(rows) == [[0] * 8, [0] * 16, [0] * 16, [0] * 8]
    assert r.lookup.lengths == [7, 15, 15, 7]
    assert r.lookup.leads == [7, 7, 0, 7] and not r.last_skipped


def test_scheduler_cancellation_replaces_unconsumed_vote(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_MID_AFTER", "2")
    r = zeros(make(path, slots=1, kv_tokens=384))
    sched = Scheduler(Dispatch(r), 64)
    old = Request(list(range(12)), 50, True)
    sched.incoming.put(old)
    sched.step()
    sched.step()
    assert old.generated == 9 and r.decode_width([0]) == 16
    old.cancel.set()
    new = Request([8, 5, 6, 4], 6, True)
    sched.incoming.put(new)
    sched.step()
    assert r.mid_packet is None and r.mid_previous[0] == 0
    assert list(map(ord, r.lookup.prefix[0])) == [8, 5, 6, 4, 0]
    assert r.decode_width([0]) == 8
    sched.step()
    assert new.generated == 6 and old.generated == 9 and not sched.pool.owned


def test_chained_packet_padding_is_unobservable(path):
    m = make(path)
    r = zeros(m)
    r.prefill([1], torch.arange(20)[None], [0])
    packet = torch.tensor([[0, 69, 70, 71, 4, 5, 6, 7] + [99] * 24])
    original = packet.clone()
    graph = SimpleNamespace(next_packet=packet)
    with (
        patch.object(m, "propose", return_value=packet[:, 1:8]),
        patch.dict(m.graphs, {("draft", 1, 8): graph}),
    ):
        r.decode([1], width=8)
    assert r.decode_width([1]) == 16
    r._extend([1], 16)
    assert torch.equal(original, packet)
    assert r.pending[1, 8:16].tolist() == list(range(8, 16))
    assert (r.pending[1, 16:] == 99).all()


def test_stream_replay_measures_valid_output_and_splits_proposals(path, monkeypatch):
    assert parse_policy("4/2") == (4, 2)
    for spec in ["0/2", "4/8", "4/-1", "4/1/0"]:
        with pytest.raises(ValueError):
            parse_policy(spec)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    m = make(path, slots=2, kv_tokens=768)
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    rows = [{"prompt": list(range(16)), "max_tokens": 20, "ignore_eos": True}]
    m.mid_min = 0
    baseline, info = measure(Counted(m), rows, 64, 1, None)
    assert not info["mid_leader_copies"] and 16 not in info["by_width"]
    m.mid_min = 4
    outputs, info = measure(Counted(m), rows, 64, 1, baseline)
    assert baseline == outputs and info["parity"]["matching_requests"] == 1
    assert info["calls"] == 2 and info["parity"]["positions"] == 20
    assert info["decode_emitted_per_call"] == 9.5 and info["mid_leader_copies"] == 1
    assert info["by_width"][16]["accepted_tail"] == 8
    assert info["by_width"][32]["accepted_direct"] == 31
    bad = [outputs[0][:]]
    bad[0][4] = 8
    _, info = measure(Counted(m), rows, 64, 1, bad)
    assert info["parity"]["first_differences"] == [4]


@pytest.mark.parametrize("row_lookup", ["0", "12"])
def test_switch_32_16_32_8_graph_mtp_refresh_kv_and_greedy(path, monkeypatch, row_lookup):
    fake = SimpleNamespace(
        stream=lambda _: nullcontext(), current_stream=lambda: None, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_LOOKUP_ROW", row_lookup)
    m = make(path, slots=2, kv_tokens=768, ssm_dtype=torch.bfloat16)
    m.layout.blocks.copy_(torch.tensor([[2, 0, 5], [1, 3, 4]], dtype=torch.int32))
    for width in m.decode_widths(2):
        m.graphs["target", 2, width] = TargetReplay(m, True, width)
        m.graphs["draft", 2, width] = CPUReplay(m, False, width)
    switch_parity(m, torch.arange(248).reshape(2, 124) % 114)
