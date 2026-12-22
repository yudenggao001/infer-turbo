"""Dynamic MTP width including mixed hits, changes in active rows and replay."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.graphs import DecodeGraph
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
    return tiny(tmp_path, mtp=True, quant=True)


def test_options(path, monkeypatch):
    for options in ({"draft": 5}, {"draft": 0}, {"draft": 5, "lookup": True}):
        with pytest.raises(ValueError, match="QWEN_LOOKUP_EXPAND"):
            Model(path, **options)
    monkeypatch.setenv("QWEN_LOOKUP_ANCHOR", "12")
    with pytest.raises(ValueError, match="ANCHOR"):
        Model(path, draft=15, mtp_steps=7)
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "0")
    assert Model(path, draft=15, mtp_steps=7).decode_widths(1) == (16,)


def test_committed_minimum_and_alignment():
    history = Lookup(2, 15)
    history.prefill([0, 1], [0, 0], [list(range(32)) + list(range(n)) for n in (7, 8)])
    assert not history.repeated(0) and history.tail(0, 7) == []
    assert history.repeated(1) and history.tail(1, 7) == list(range(15, 23))
    history.commit([0], [[7, 99, 88]], [1])
    assert history.prefix[0] == history.prefix[1]
    assert history.tail(0, 7) == history.tail(1, 7)
    history.prefill([1], [0], [[3]])
    assert not history.repeated(1)


def test_mixed_padding_batch_change_cancel(path):
    m = Model(path, slots=3, max_length=144, draft=15, mtp_steps=7)
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    runner = Runner(m)
    assert m.decode_widths(1) == m.decode_widths(2) == (8, 16)
    assert m.decode_widths(3) == (8,)
    assert runner.pending.shape == m.layout.pages.shape == (3, 16)
    runner.prefill([2, 0], torch.tensor([[0] * 9, list(range(9))]), [0, 0])
    assert runner.decode_width([0]) == 8
    assert runner.decode_width([0, 2]) == 16
    assert runner.decode([0, 2]) == [[0] * 8, [0] * 16]
    assert runner.lookup.lengths == [7, 0, 15]
    runner.prefill([1], torch.tensor([[1, 2, 3]]), [0])
    with pytest.raises(ValueError, match="width"):
        runner.decode([2, 1, 0], width=16)
    with patch.object(m, "forward", wraps=m.forward) as target:
        assert runner.decode([2, 1, 0]) == [[0] * 8] * 3
        batch = target.call_args.args[0]
        assert batch.ids.shape == (3, 8) and batch.pages.shape == (3, 16)
        assert batch.accepted.tolist() == [16, 1, 8]
        assert batch.lengths == [33, 11, 25]
    assert runner.decode([2]) == [[0] * 16]
    sched = Scheduler(Dispatch(runner), 128)
    job = Request([0] * 10, 48, True)
    sched.incoming.put(job)
    sched.step()
    sched.step()
    assert job.generated == 17
    job.cancel.set()
    new = Request([5, 6, 7], 6, True)
    sched.incoming.put(new)
    sched.step()
    assert list(map(ord, runner.lookup.prefix[0])) == [5, 6, 7, 0]
    sched.step()
    assert new.generated == 6 and not sched.live and job.generated == 17


def test_rank_zero_width_in_existing_frame(path):
    m = Model(path, slots=2, max_length=96, draft=15, mtp_steps=7)
    m.tp = 2
    leader = Dispatch(SimpleNamespace(model=m, decode_width=Mock(return_value=16), decode=Mock()))
    leader._header = Mock()
    leader.decode([1, 0])
    leader._header.assert_called_once_with([2, 2, 16, 0, 1, 0])
    leader.runner.decode.assert_called_once_with([1, 0], width=16)
    follower = Dispatch(SimpleNamespace(model=m, decode=Mock()))
    follower._header = Mock(
        side_effect=[torch.tensor([2, 2, 16, 0, 1, 0]), torch.zeros(4, dtype=torch.int32)]
    )
    follower.follow()
    follower.runner.decode.assert_called_once_with([1, 0], width=16)


@pytest.mark.parametrize("chain", [True, False])
@pytest.mark.parametrize("draft,lead", [(15, 7), (16, 2)])
def test_switch_parity_crosses_pool_page(path, monkeypatch, chain, draft, lead):
    fake = SimpleNamespace(
        stream=lambda _: nullcontext(),
        current_stream=lambda: None,
        graph=lambda *a, **k: nullcontext(),
        NPUGraph=object,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv("QWEN_GRAPH_INPUTS", "1")
    monkeypatch.setenv("QWEN_GRAPH_CHAIN", str(int(chain)))
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    m = Model(
        path,
        slots=2,
        max_length=208,
        draft=draft,
        mtp_steps=lead,
        kv_tokens=512,
        mtp_prefill_kv=True,
        ssm_dtype=torch.bfloat16,
    )
    m.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))
    prompts = torch.arange(248).reshape(2, 124) % 114
    Runner(m).prefill([1, 0], prompts, [0, 0])
    for width in m.decode_widths(2):
        for kind in ("target", "draft"):
            captured = DecodeGraph(m, kind, 2, width, None, None)
            if kind == "target":
                assert captured.b.pages.shape == (2, draft + 1)
                assert captured.b.ids.shape == (2, width)
                assert (captured.verification is not None) == chain
            elif chain:
                assert captured.next_packet.shape == (2, draft + 1)
                assert not captured.next_packet[:, lead + 1 :].any()
                assert torch.equal(captured.result, captured.next_packet[:, 1 : lead + 1])
            m.graphs[kind, 2, width] = CPUReplay(m, kind == "target", width)
    switch_parity(m, prompts)


def test_profile_actual_width_and_truncation(path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    m = Model(path, slots=2, max_length=128, draft=15, mtp_steps=7)
    m.top1 = lambda h, **kw: torch.zeros(h.shape[:2], dtype=torch.long)
    rows = [
        {"prompt": [0] * 10, "max_tokens": 9, "ignore_eos": True},
        {"prompt": list(range(10)), "max_tokens": 6, "ignore_eos": True},
    ]
    data = wave(Runner(m), rows, 128, 2)
    summary = data["summary"]["decode"]
    assert summary["width_calls"] == {16: 1}
    assert summary["accepted_mtp"] == 14 and summary["accepted_lookup"] == 8
    assert summary["padded_drafts"] == 8 and data["emitted_tokens"] == [9, 6]
    data = wave(Runner(m), rows[1:], 128, 2)
    summary = data["summary"]["decode"]
    assert summary["width_calls"] == {8: 1} and summary["padded_drafts"] == 0


def test_percent_gate_for_partial_and_full_batch(path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_BATCH", "4")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_PERCENT", "50")
    m = Model(path, slots=5, max_length=160, draft=15, mtp_steps=7)
    r = Runner(m)
    r.lookup.prefill(list(range(5)), [0] * 5, [[1] * 12, [2] * 9, list(range(10)), [3], [4]])
    assert m.decode_widths(4) == (8, 16)
    assert r.decode_width([1, 3, 4]) == 8
    assert r.decode_width([1, 3, 4, 0]) == 16
    assert r.decode_width([0, 1, 2, 3, 4]) == 8
    assert r.decode_width([1]) == 16
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_PERCENT", "101")
    with pytest.raises(ValueError, match="PERCENT"):
        Model(path, slots=5, max_length=160, draft=15, mtp_steps=7)
