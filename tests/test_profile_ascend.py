"""Use a real tiny CPU runner and synthetic event times to check the profiler."""

import json
from types import SimpleNamespace

import pytest
import torch

from qwen_engine import model
from tests.profile_ascend import summarize, wave
from tests.tiny import tiny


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
