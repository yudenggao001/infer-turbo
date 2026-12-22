"""Use a real tiny CPU runner and synthetic event times to check the profiler."""

import json
from types import SimpleNamespace

import pytest
import torch

from qwen_engine import model
from tests.profile_ascend import capture_batches, summarize, wave
from tests.tiny import tiny


def test_profile_service_slots():
    assert capture_batches(4, ["S2", "S5"]) == [1, 2, 3, 4]
    assert capture_batches(2, ["S5"]) == [1, 2]
    assert capture_batches(8, ["S1", "S4"]) == list(range(1, 9))
    with pytest.raises(ValueError, match="S4 needs"):
        capture_batches(4, ["S2", "S4"])
    for slots in (0, 9):
        with pytest.raises(ValueError, match="service slots"):
            capture_batches(slots, ["S5"])


class Event:
    def __init__(self, enable_timing):
        assert enable_timing

    def record(self):
        pass

    def elapsed_time(self, other):
        assert isinstance(other, Event)
        return 0.75


@pytest.mark.parametrize("draft", [0, 3])
def test_ragged_profile(tmp_path, monkeypatch, draft):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    m = model.Model(tiny(tmp_path, mtp=True), slots=2, max_length=64, draft=draft, kv_tokens=256)
    verify = model.verify
    prompts = [
        {"prompt": [4, 5], "max_tokens": 10, "ignore_eos": True},
        {"prompt": [3, 6, 7, 8, 9, 10, 11], "max_tokens": 3, "ignore_eos": True},
    ]
    data = wave(model.Runner(m), prompts, chunk=4, steps=10)
    assert model.verify is verify
    assert "forward" not in vars(m)
    assert data["emitted_tokens"] == [10, 3]
    assert data["first_token_wall_ms"][0] < data["first_token_wall_ms"][1]
    assert data["summary"]["prefill"]["prompt_tokens"] == 9
    decode = data["summary"]["decode"]
    assert decode["calls"] > 1
    assert decode["target_ms"] == decode["dispatch_ms"] == decode["calls"] * 0.75
    if draft:
        assert decode["draft_ms"] == decode["verify_ms"] == decode["dispatch_ms"]
        assert 0 <= decode["accepted_fraction"] <= 1
    else:
        assert decode["accepted_fraction"] is None
        assert decode["draft_ms"] == decode["verify_ms"] == 0
    json.dumps(data)


def test_count_mandatory_token_separately():
    packets = [
        {"phase": "decode", "dispatch_ms": 4, "verified_lengths": [6, 2]},
        {"phase": "decode", "dispatch_ms": 2, "verified_lengths": [1]},
    ]
    summary = summarize(packets, 5)["decode"]
    assert summary["first_dispatch_ms"] == 4
    assert summary["mean_dispatch_ms"] == 3
    assert summary["mean_verified_tokens_per_row"] == 3
    assert summary["accepted_drafts"] == 6
    assert summary["proposed_drafts"] == 15
    assert summary["accepted_fraction"] == 6 / 15


def test_lookup_profile_does_not_count_padding_as_proposals(tmp_path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    m = model.Model(tiny(tmp_path), slots=2, max_length=64, draft=4, lookup=True)
    m.top1 = lambda h: torch.zeros(h.shape[:2], dtype=torch.long)
    prompts = [
        {"prompt": [0, 0], "max_tokens": 10, "ignore_eos": True},
        {"prompt": [3, 4, 5], "max_tokens": 10, "ignore_eos": True},
    ]
    data = wave(model.Runner(m), prompts, chunk=8, steps=1)
    assert data["summary"]["prefill"]["calls"] == 1
    assert data["calls"][-1]["proposed_lengths"] == [4, 0]
    decode = data["summary"]["decode"]
    assert decode["draft_ms"] == decode["verify_ms"] == decode["dispatch_ms"]
    assert decode["proposed_drafts"] == 4 and decode["padded_drafts"] == 4
    assert decode["accepted_drafts"] == 4 and decode["accepted_fraction"] == 1


def test_hybrid_measures_both_proposers(tmp_path, monkeypatch):
    fake = SimpleNamespace(Event=Event, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setenv("QWEN_MTP_STEPS", "2")
    m = model.Model(tiny(tmp_path, mtp=True), slots=1, max_length=64, draft=8)
    m.top1 = lambda h, **kwargs: torch.zeros(h.shape[:2], dtype=torch.long)
    data = wave(
        model.Runner(m),
        [{"prompt": [0, 0], "max_tokens": 18, "ignore_eos": True}],
        chunk=8,
        steps=1,
    )
    d = data["summary"]["decode"]
    assert d["mtp_ms"] == d["lookup_ms"] == 0.75 and d["draft_ms"] == 1.5
    assert d["proposed_mtp"] == d["accepted_mtp"] == 2
    assert d["proposed_lookup"] == d["accepted_lookup"] == 6
    assert d["padded_drafts"] == 0 and d["accepted_fraction"] == 1
