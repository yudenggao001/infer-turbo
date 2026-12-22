"""Post-lead lookup on the real CPU runner with synthetic target decisions."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_engine.lookup import Lookup
from qwen_engine.model import Model, Runner
from tests.ascend_parity import switch_parity
from tests.profile_ascend import wave
from tests.test_direct import TargetReplay
from tests.test_graph_inputs import CPUReplay
from tests.test_profile_ascend import Event
from tests.tiny import tiny


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_POST_LEAD", "4")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    return tiny(tmp_path, mtp=True, quant=True)


def make(path, **kwargs):
    return Model(path, slots=3, max_length=208, draft=15, mtp_steps=7, **kwargs)


def test_options(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "0")
    with pytest.raises(ValueError, match="POST_LEAD"):
        make(path)
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_POST_LEAD", "17")
    with pytest.raises(ValueError, match="POST_LEAD"):
        make(path)
    monkeypatch.setenv("QWEN_LOOKUP_POST_LEAD", "4")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT_FULL", "1")
    with pytest.raises(ValueError, match="DIRECT_FULL"):
        make(path)


def test_ignored_padding_and_no_unverified_prefix():
    lookup = Lookup(2, 15)
    p = list(range(20)) + [51, 40, 39]
    lookup.prefill([1, 0], [0, 0], [p, p])
    old = lookup.prefix.copy()
    packets = [
        [39, 69, 70, 71, 4, 5, 6, 7] + [0] * 8,
        [39, 69, 70, 71, 10, 99, 55, 92] + [4, 5, 6, 7] * 2,
    ]
    lookup.stage_post([1, 0], packets, 7, 4)
    assert lookup.prefix == old and lookup.direct([1], 8) is None
    assert lookup.repeated(1) and lookup.tail(1, 7) == list(range(8, 16))
    assert not lookup.repeated(0) and lookup.tail(0, 7) == []
    lookup.commit([1], [[68, 42]], [1])
    assert lookup.prefix[1] == old[1] + chr(68) and lookup.post[1] is None
    lookup.prefill([0], [0], [[1]])
    assert lookup.post[0] is None


def test_mixed_hits_early_mismatch_reuse_and_narrowing(path):
    m = make(path)
    m.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    r = Runner(m)
    with patch.object(m, "propose", return_value=torch.tensor([[41, 23, 21, 4, 5, 6, 7]])):
        r.prefill([2], torch.arange(20)[None], [0])
    with patch.object(m, "propose", return_value=torch.arange(61, 68)[None]):
        r.prefill([0], torch.arange(20)[None], [0])
    assert r.decode_width([2, 0]) == 16 and r.decode_width([0]) == 8
    with patch.object(m, "forward", wraps=m.forward) as target:
        assert r.decode([2, 0]) == [[0], [0]]
        assert target.call_args.args[0].ids[0].tolist() == [0, 41, 23, 21, *range(4, 16)]
    assert r.lookup.lengths == [7, 0, 15] and r.lookup.leads == [7, 0, 7]
    assert list(map(ord, r.lookup.prefix[2])) == [*range(20), 0, 0]
    r.prefill([1], torch.zeros((1, 5), dtype=torch.long), [0])
    assert r.decode_width([2, 1, 0]) == 8
    assert r.decode([2, 1, 0]) == [[0] * 8] * 3
    # No D2H when this batch cannot expand. On shrink, fall back to the
    # committed lookup for the already generated packet.
    assert r.lookup.post == [None] * 3 and r.decode_width([1]) == 16
    with patch.object(m, "propose", return_value=torch.arange(61, 68)[None]):
        r.prefill([1], torch.tensor([[9, 7]]), [0])
    assert r.decode_width([1]) == 8 and r.lookup.post[1] == []


def test_chained_packet_only_reads_real_lead(path):
    m = make(path)
    m.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    r = Runner(m)
    r.prefill([1], torch.arange(20)[None], [0])
    # A chained graph exposes a view into next_packet including a padding
    # region. The runner must leave that graph-owned packet unchanged.
    packet = torch.tensor([[0, 69, 70, 71, 4, 5, 6, 7] + [0] * 8])
    graph = SimpleNamespace(next_packet=packet)
    with (
        patch.object(m, "propose", return_value=packet[:, 1:8]),
        patch.dict(m.graphs, {("draft", 1, 16): graph}),
    ):
        r.decode([1], width=16)
    assert r.lookup.post[1] == list(range(8, 16))
    assert r.decode_width([1]) == 16
    r.decode([1])
    assert not packet[:, 8:].any()
    assert r.lookup.lengths[1] == 15 and r.lookup.leads[1] == 7


def test_full_gate_and_resume_only_on_confirmed_match(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "8")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT_FULL", "1")
    m = make(path)
    m.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    r = Runner(m)
    r.prefill([0], torch.zeros((1, 12), dtype=torch.long), [0])
    with patch.object(m, "refresh", wraps=m.refresh) as refresh:
        # A narrow hit is not a fully verified extended tail.
        assert r.decode([0], width=8) == [[0] * 8]
        assert not r.last_skipped and r.lookup.post[0] == [0] * 8
        assert r.decode([0]) == [[0] * 16]
        assert r.last_skipped and r.lookup.post[0] is None and r.direct_pending[0]
        assert refresh.call_count == 1
        # Reject the last direct candidate. The prefix still repeats, but
        # the new proposal has to resume MTP and stage a fresh tail.
        r.pending[0, 15] = 12
        assert r.decode([0]) == [[0] * 15]
        assert not r.last_skipped and not r.direct_pending[0]
        assert refresh.call_count == 1 and r.lookup.post[0] == [0] * 8


def test_refresh_graph_resumed_kv_equals_eager_and_greedy(path, monkeypatch):
    fake = SimpleNamespace(
        stream=lambda _: nullcontext(), current_stream=lambda: None, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT_FULL", "1")
    m = make(path, kv_tokens=768, ssm_dtype=torch.bfloat16)
    m.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3], [4, 5]], dtype=torch.int32))
    for width in m.decode_widths(2):
        m.graphs["target", 2, width] = TargetReplay(m, True, width)
        m.graphs["draft", 2, width] = CPUReplay(m, False, width)
    switch_parity(m, torch.arange(248).reshape(2, 124) % 114)


def test_profile_actual_accepts_separate_from_next_hits(path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT_FULL", "1")
    m = make(path)
    m.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    rows = [{"prompt": list(range(1, 10)), "max_tokens": 23, "ignore_eos": True}]
    data = wave(Runner(m), rows, 128, 3)
    p, d = data["summary"]["prefill"], data["summary"]["decode"]
    assert p["post_hits"] == p["post_rows"] == 1 and p["post_lead_ms"] > 0
    assert d["width_calls"] == {16: 2} and d["skipped_chains"] == 2
    assert d["direct_packets"] == 1 and d["accepted_mtp"] == 7
    assert d["accepted_lookup"] == 23 and d["accepted_direct"] == 15
    assert d["refresh_ms"] > 0 and "post_lead_ms" not in d
    assert data["emitted_tokens"] == [23]
