"""Request-local suffix extension following a short MTP rollout."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.graphs import DecodeGraph
from qwen_engine.lookup import Lookup
from qwen_engine.model import Model, Runner
from tests.tiny import tiny


def test_options(tmp_path, monkeypatch):
    path = tiny(tmp_path, mtp=True)
    for v in ("0", "-1", "9"):
        monkeypatch.setenv("QWEN_MTP_STEPS", v)
        with pytest.raises(ValueError, match="QWEN_MTP_STEPS"):
            Model(path, draft=8)
    monkeypatch.setenv("QWEN_MTP_STEPS", "8")
    ordinary = Model(path, draft=8)
    assert ordinary.mtp_steps == 8 and not ordinary.lookup
    monkeypatch.setenv("QWEN_MTP_STEPS", "2")
    hybrid = Model(path, draft=8)
    assert hybrid.mtp_steps == 2 and hybrid.lookup and hasattr(hybrid, "predictor")
    monkeypatch.setenv("QWEN_LOOKUP", "1")
    direct = Model(path, draft=8)
    assert direct.mtp_steps == 0 and direct.lookup and not hasattr(direct, "predictor")


def test_lead_is_temporary_and_tail_can_miss():
    history = Lookup(2, 5)
    history.prefill([1, 0], [0, 0], [[8, 1, 2, 6, 7], [9, 12, 3]])
    packets = history.propose([1, 0], [[8, 17], [8, 23]], [1, 1], [[1, 2], [4, 5]])
    assert packets == [[8, 1, 2, 6, 7, 8], [8, 4, 5, 0, 0, 0]]
    assert history.lengths == [2, 5]
    assert list(map(ord, history.prefix[1])) == [8, 1, 2, 6, 7, 8]
    assert list(map(ord, history.prefix[0])) == [9, 12, 3, 8]
    history.propose([1], [[1, 99, 6]], [2], [[17, 10]])
    assert list(map(ord, history.prefix[1])) == [8, 1, 2, 6, 7, 8, 1, 99]


def test_graph_replay_counts_clamped_before_refresh(tmp_path):
    m = Model(tiny(tmp_path, mtp=True), slots=1, max_length=80, draft=5, mtp_steps=2)
    r = Runner(m)
    r.prefill([0], torch.tensor([[3, 4]]), [0])
    r.lookup.prefix[0] = "".join(map(chr, [3, 4, 8]))
    r.lookup.lengths[0] = 2
    r.pending[0] = torch.tensor([8, 1, 2, 0, 0, 0])
    # An MTP match and a real target correction 0. Other zeros are pads.
    h = torch.zeros(1, 6, 16)
    predictions = torch.tensor([[1, 2, 0, 0, 0, 0]])
    target = SimpleNamespace(replay=Mock(return_value=(h, predictions)))
    lead = SimpleNamespace(replay=Mock(return_value=torch.tensor([[1, 2]])))
    m.graphs = {("target", 1, 6): target, ("draft", 1, 6): lead}
    assert r.decode([0]) == [[1, 2, 0]]
    b, hidden, last, counts = lead.replay.call_args.args
    assert b.ids is predictions and hidden is h
    assert last.tolist() == [2] and counts == [3] and r.positions == [5]
    assert list(map(ord, r.lookup.prefix[0])) == [3, 4, 8, 1, 2, 0]
    assert r.pending.tolist() == [[0, 1, 2, 0, 1, 2]]
    assert r.lookup.lengths == [5]
    # Accept beyond the two MTP positions, then reject the final lookup token.
    target.replay.return_value = (h, torch.tensor([[1, 2, 0, 1, 54, 67]]))
    assert r.decode([0]) == [[1, 2, 0, 1, 54]]
    assert lead.replay.call_args.args[-1] == [5]
    assert target.replay.call_args.args[0].accepted.tolist() == [3]
    assert list(map(ord, r.lookup.prefix[0])) == [3, 4, 8, 1, 2, 0, 1, 2, 0, 1, 54]


@pytest.mark.parametrize("steps", [1, 2, 8])
def test_graph_captures_only_lead(tmp_path, monkeypatch, steps):
    m = Model(tiny(tmp_path, mtp=True), slots=2, max_length=80, draft=8, mtp_steps=steps)
    m.predictor.attn.k.zero_()
    m.predictor.attn.v.zero_()
    m.predict_step = Mock(wraps=m.predict_step)
    fake = SimpleNamespace(
        graph=lambda *a, **k: nullcontext(), NPUGraph=object, synchronize=lambda: None
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    graph = DecodeGraph(m, "draft", 2, 9, None, None)
    assert graph.result.shape == (2, steps)
    assert m.predict_step.call_count == steps * 2  # initial run and capture
    calls = m.predict_step.call_args_list[-steps:]
    assert [c.args[1].ids.size(1) for c in calls] == [9] + [1] * (steps - 1)


@pytest.mark.parametrize("kv", [False, True])
def test_committed_kv_matches_fresh_prompt_after_rejection(tmp_path, kv):
    path = tiny(tmp_path, mtp=True)
    prompt = [3, 5, 16, 2, 34, 15, 5]
    plain = Runner(Model(path, max_length=128))
    truth = plain.prefill([0], torch.tensor([prompt]), [0])[0]
    for _ in range(10):
        truth.extend(plain.decode([0])[0])

    def create():
        return Runner(Model(path, max_length=128, draft=8, mtp_steps=2, mtp_prefill_kv=kv))

    actual = create()
    first = actual.prefill([0], torch.tensor([prompt]), [0])[0]
    assert first == truth[:1]
    # Cover rejection inside the MTP lead, inside the lookup suffix and
    # acceptance of the entire packet. Only inspect the visible KV prefix.
    for count in (1, 2, 6, 9):
        actual.prefill([0], torch.tensor([prompt]), [0])
        packet = truth[:9]
        if count < 9:
            packet[count:] = [(t + 7) % 128 for t in packet[count:]]
        actual.pending[0] = torch.tensor(packet)
        actual.lookup.lengths[0] = 8
        out = actual.decode([0])[0]
        assert out == truth[1 : count + 1]
        committed = prompt + truth[:count]
        fresh = create()
        assert fresh.prefill([0], torch.tensor([committed]), [0]) == [[out[-1]]]
        assert actual.lookup.prefix == fresh.lookup.prefix
        torch.testing.assert_close(actual.pending, fresh.pending)
        for attr in ("k", "v"):
            x = getattr(actual.model.predictor.attn, attr)
            ref = getattr(fresh.model.predictor.attn, attr)
            torch.testing.assert_close(x[0, : len(committed)], ref[0, : len(committed)])
