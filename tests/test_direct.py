"""Skip full MTP rollouts only for a unanimous committed repetition."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.graphs import RefreshGraph
from qwen_engine.lookup import Lookup
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.ascend_parity import switch_parity
from tests.profile_ascend import wave
from tests.test_graph_inputs import CPUReplay
from tests.test_profile_ascend import Event
from tests.tiny import tiny


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    return tiny(tmp_path, mtp=True, quant=True)


def make(path, slots=2, **kwargs):
    return Model(path, slots=slots, draft=15, mtp_steps=7, max_length=208, **kwargs)


def zeros(model):
    model.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    return Runner(model)


def test_options(path, monkeypatch):
    with pytest.raises(ValueError, match="QWEN_LOOKUP_DIRECT"):
        make(path, mtp_prefill_kv=False)
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "1")
    assert make(path).direct == 16
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "7")
    with pytest.raises(ValueError, match="QWEN_LOOKUP_DIRECT"):
        make(path)
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "0")
    with pytest.raises(ValueError, match="QWEN_LOOKUP_DIRECT"):
        make(path)


def test_all_rows_must_hit_committed_history():
    lookup = Lookup(2, 15)
    lookup.prefill([0, 1], [0, 0], [list(range(32)) + list(range(11)), [44] * 17])
    assert lookup.direct([1, 0], 12) is None
    lookup.commit([0], [[11, 99, 100]], [1])
    assert lookup.direct([1, 0], 12) == [[44] * 16, list(range(11, 27))]
    assert lookup.direct([1, 0], 16) is None
    assert lookup.direct([1], 16) == [[44] * 16]
    lookup.prefill([1], [0], [[9, 1, 2]])
    assert lookup.direct([1], 12) is None


def test_full_batch_vote_then_mixed_pending_and_slot_reuse(path):
    m = make(path, slots=3)
    r = zeros(m)
    with (
        patch.object(m, "propose", wraps=m.propose) as draft,
        patch.object(m, "refresh", wraps=m.refresh) as refresh,
    ):
        r.prefill([2], torch.zeros((1, 14), dtype=torch.long), [0])
        assert draft.call_count == 1 and not r.direct_pending[2]
        assert r.decode([2]) == [[0] * 16]
        assert r.last_skipped and r.direct_pending[2]
        assert draft.call_count == 1 and refresh.call_count == 1
        r.prefill([1, 0], torch.tensor([[4, 5], [7, 8]]), [0, 0])
        assert r.direct_pending == [False, False, True]
        assert r.decode([1, 2, 0]) == [[0] * 8] * 3
        assert not r.last_skipped and not any(r.direct_pending)
        assert r.lookup.leads == [7, 7, 0] and r.lookup.lengths == [7, 7, 7]
        assert draft.call_count == 3 and refresh.call_count == 1
        r.decode([2])
        assert r.direct_pending[2]
        r.prefill([2], torch.tensor([[1, 23, 45]]), [0])
        assert not r.direct_pending[2]
        assert r.decode_width([2]) == 8
        assert list(map(ord, r.lookup.prefix[2])) == [1, 23, 45, 0]


def test_cancel_and_reuse_with_direct_packet(path):
    r = zeros(make(path, slots=1, kv_tokens=256))
    scheduler = Scheduler(Dispatch(r), 16)
    old = Request([0] * 14, 30, True)
    scheduler.incoming.put(old)
    scheduler.step()
    scheduler.step()
    assert r.direct_pending == [True]
    old.cancel.set()
    new = Request([91, 13], 4, True)
    scheduler.incoming.put(new)
    scheduler.step()
    assert r.direct_pending == [False]
    scheduler.step()
    assert old.generated == 17 and new.generated == 4 and not scheduler.pool.owned


def test_refresh_graph_borrows_target_and_checks_identity(path, monkeypatch):
    m = make(path)
    ids = torch.arange(16).view(2, 8)
    b = Batch(m.layout, ids, [1, 0], [10, 20], torch.tensor([16, 1], dtype=torch.int32))
    hidden = torch.randn(2, 8, 16)
    shifted = ids + 5
    target = SimpleNamespace(b=b, replay=Mock(return_value=(hidden, shifted)))
    fake = SimpleNamespace(
        graph=lambda *a, **k: nullcontext(), NPUGraph=Mock, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    m.predict_step = Mock()
    graph = RefreshGraph(m, target, None)
    assert m.predict_step.call_count == 2
    first = m.predict_step.call_args
    assert first.args[0] is hidden and first.args[1].ids is shifted
    assert first.args[1].offsets is b.offsets and first.args[1].accepted is None
    assert first.args[2] is None and first.kwargs["kv_prefill"]
    assert b.ids is ids and b.accepted.tolist() == [16, 1]
    m.graphs["refresh", 2, 8] = graph
    m.refresh(hidden, shifted, b, target)
    graph.graph.replay.assert_called_once()
    assert m.predict_step.call_count == 2
    m.refresh(hidden, shifted, b, None)
    assert m.predict_step.call_count == 3


class TargetReplay(CPUReplay):
    def run(self):
        # The real captured graph replaces these arrays in place each replay.
        meta = self.inputs.build(self.model.layout)
        for key in ("cos", "sin", "offsets"):
            setattr(self.b, key, getattr(meta, key))
        super().run()


@pytest.mark.parametrize("tail", [False, True])
def test_forced_refresh_and_resumed_parity(path, monkeypatch, tail):
    fake = SimpleNamespace(
        stream=lambda _: nullcontext(), current_stream=lambda: None, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv("QWEN_MTP_TAIL", str(int(tail)))
    m = make(path, kv_tokens=512, ssm_dtype=torch.bfloat16)
    m.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))
    for width in m.decode_widths(2):
        m.graphs["target", 2, width] = TargetReplay(m, True, width)
        m.graphs["draft", 2, width] = CPUReplay(m, False, width)
    switch_parity(m, torch.arange(248).reshape(2, 124) % 114)


def test_profile_distinguishes_rollouts_from_verified_packets(path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    runner = zeros(make(path))
    rows = [{"prompt": [0] * 15, "max_tokens": 23, "ignore_eos": True}]
    data = wave(runner, rows, 128, 3)
    d = data["summary"]["decode"]
    assert d["skipped_chains"] == d["skipped_rows"] == 2
    assert d["direct_packets"] == 1
    assert d["accepted_direct"] == d["proposed_direct"] == 15
    assert d["accepted_mtp"] == d["computed_mtp"] == 7
    assert d["accepted_lookup"] == 23
    assert d["refresh_ms"] > 0 and d["mtp_ms"] == 0 and data["emitted_tokens"] == [23]
