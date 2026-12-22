"""The early write uses target positions. Accepted-end selection happens later."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import EarlyDraft, capture_early
from qwen_engine.model import Model, Runner
from tests.draft_overlap_ab import Timeline
from tests.test_direct import TargetReplay
from tests.test_prefill_suffix import enable
from tests.tiny import tiny


@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("index", [True, False])
def test_full_width_rewrite_then_ragged_tail(tmp_path, monkeypatch, dynamic, index):
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_DRAFT_INDEX", str(int(index)))
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", str(int(dynamic)))
    path = tiny(tmp_path, mtp=True, quant=True)
    m = Model(
        path,
        slots=4,
        max_length=600,
        draft=31 if dynamic else 7,
        mtp_steps=7,
        mtp_prefill_kv=True,
        kv_tokens=3072,
    )
    m.draft_window = DraftWindow(m.layout, 256)
    m.layout.blocks.copy_(torch.arange(m.layout.blocks.numel(), dtype=torch.int32).view(-1, 4).T)
    m.predictor.attn.k.zero_()
    m.predictor.attn.v.zero_()
    rows, starts = [3, 1, 0, 2], [122, 125, 378, 510]
    h = torch.randn(4, 8, m.cfg.hidden_size)
    ids = torch.randint(0, 100, (4, 8))
    b = Batch(m.layout, ids, rows, starts)
    counts = [8, 1, 6, 3]
    last = torch.tensor(counts) - 1
    ref = m.predict_step(h, b, last, tail_counts=counts)
    key, value = m.predictor.attn.k, m.predictor.attn.v
    snapshot = key.clone(), value.clone()
    key.zero_()
    value.zero_()
    projected = m._refresh_tail(h, b)
    actual = m.predict_step(projected, b, last, tail_counts=counts, refreshed=True)
    for a, z in zip((*actual, key, value), (*ref, *snapshot), strict=True):
        assert torch.equal(a, z)
    with pytest.raises(ValueError, match="refreshed"):
        m.predict_step(projected, b, last, refreshed=True)


def test_capture_and_wait_boundaries(monkeypatch, tmp_path):
    enable(monkeypatch)
    monkeypatch.setenv("QWEN_DRAFT_OVERLAP", "1")
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setattr(torch.npu, "NPUGraph", Mock)
    monkeypatch.setattr(torch.npu, "Event", Mock, raising=False)
    for name in ["empty_like", "tensor"]:
        op = getattr(torch, name)

        def without_pin(*args, fn=op, **kw):
            kw.pop("pin_memory", None)
            return fn(*args, **kw)

        monkeypatch.setattr(torch, name, without_pin)
    m = Model(tiny(tmp_path, mtp=True), slots=2, draft=7, mtp_prefill_kv=True)
    m.predictor.attn.k.zero_()
    m.predictor.attn.v.zero_()
    target = TargetReplay(m, True, 8)
    m.graphs["target", 2, 8] = target
    target.verification = torch.arange(32).view(2, 2, 8)
    capture_early(m, [1, 2], None, Mock())
    assert ("early", 1, 8) not in m.graphs
    p = m.graphs["early", 2, 8]
    assert p.draft.bound_target is target and p.batch.accepted is None
    assert p.batch.offsets is target.b.offsets and p.batch.cos is target.b.cos
    assert p.batch.ids is target.result[1] and p.draft.hidden is p.projected
    assert p.draft.positions.data_ptr() == target.inputs.meta[1].data_ptr()
    order = []
    p.ready.record.side_effect = lambda: order.append("packet")
    p.ready.synchronize.side_effect = lambda: order.append("wait")
    p.graph.replay.side_effect = lambda: order.append("refresh")
    assert torch.equal(p.begin(), target.verification)
    assert order == ["packet", "refresh", "wait"]
    p.draft.replay(target.b, counts=[1, 8])
    assert p.draft.last.tolist() == [0, 7]
    with pytest.raises(ValueError, match="bound tail"):
        p.draft.replay(p.batch, counts=[1, 8])


@pytest.mark.parametrize("direct,stale", [(False, False), (True, False), (True, True)])
def test_runner_branches(monkeypatch, tmp_path, direct, stale):
    enable(monkeypatch)
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    m = Model(tiny(tmp_path, mtp=True), slots=2, draft=15, mtp_steps=7, mtp_prefill_kv=True)
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    r = Runner(m)
    rows = [1, 0]
    prompt = torch.zeros(2, 17, dtype=torch.long)
    r.prefill(rows, prompt, [0, 0])
    target = TargetReplay(m, True, 8)
    m.graphs["target", 2, 8] = target
    p = Mock(spec=EarlyDraft)
    p.target = object() if stale else target
    p.begin.return_value = torch.zeros(2, 2, 8, dtype=torch.long)
    p.draft = Mock(next_packet=torch.ones(2, 16, dtype=torch.long))
    m.graphs["early", 2, 8] = p
    m.refresh = Mock()
    if not direct:
        r.lookup.direct = Mock(return_value=None)
    assert r.decode(rows, width=8) == [[0] * 8] * 2
    assert p.begin.call_count == int(not stale)
    assert m.refresh.call_count == int(direct and stale)
    assert p.draft.replay.call_count == int(not direct)
    assert r.last_skipped == direct
    if not direct:
        assert torch.equal(r.pending, p.draft.next_packet)
        p.draft.replay.assert_called_once_with(target.b, counts=[8, 8])


def test_guard_and_event_arithmetic(monkeypatch):
    monkeypatch.delenv("QWEN_DRAFT_OVERLAP", raising=False)
    capture_early(None, None, None, None)
    monkeypatch.setenv("QWEN_DRAFT_OVERLAP", "2")
    with pytest.raises(ValueError, match="QWEN_DRAFT_OVERLAP"):
        capture_early(None, None, None, None)

    def stamp(t):
        return NS(time=t, elapsed_time=lambda end: end.time - t)

    timeline = Timeline()
    timeline.records = [
        {
            "shape": "4x8",
            "target": (stamp(0), stamp(25)),
            "early": (stamp(26), stamp(27)),
            "draft": (stamp(29), stamp(33)),
        }
    ]
    report = timeline.resolve()["4x8"]
    assert report["uncovered"]["mean_ms"] == 3
    assert report["post_target"]["mean_ms"] == 8
