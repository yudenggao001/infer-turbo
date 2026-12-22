"""Test exact-width graph routing and mutable page metadata without Ascend."""

from types import SimpleNamespace

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.model import Model, Runner
from qwen_engine.short_prefill import ShortGraph, configured_widths
from tests.ascend_parity import verify_path
from tests.tiny import tiny


def test_parse_short_range(monkeypatch):
    monkeypatch.delenv("QWEN_SHORT_RANGE", raising=False)
    assert not configured_widths()
    for invalid in ("1-64", "129-128", "70", "32:96", "128-257", "2-3-4"):
        monkeypatch.setenv("QWEN_SHORT_RANGE", invalid)
        with pytest.raises(ValueError, match="QWEN_SHORT_RANGE"):
            configured_widths()
    monkeypatch.setenv("QWEN_SHORT_RANGE", "64-127")
    assert list(configured_widths()) == list(range(64, 128))


def simulate(model, width):
    # Simulate replay by rerunning the same forward on the captured tensor
    # objects. Changing Python metadata here would hide stale pointer bugs.
    graph = ShortGraph.__new__(ShortGraph)
    graph.b = Batch(model.layout, torch.zeros(1, width, dtype=torch.long), [0], [0], prefill=True)

    def replay():
        graph.result = model.forward(graph.b)

    graph.graph = SimpleNamespace(replay=replay)
    return graph


def snapshots(model):
    for layer in model.layers:
        attn = layer.attn
        if hasattr(attn, "k"):
            yield attn.k
            yield attn.v
        else:
            yield attn.history
            yield attn.state


@pytest.mark.parametrize("width", [63, 98, 128, 129, 199])
def test_replay_preserves_freshness_and_isolated_state(tmp_path, width):
    m = Model(tiny(tmp_path, quant=True, mtp=True), slots=2, max_length=300, draft=5, kv_tokens=768)
    graph = simulate(m, width)
    m.layout.blocks.copy_(torch.tensor([[5, 1, 3], [2, 4, 0]]))
    for row in (1, 0, 1):
        ids = (torch.arange(width) + 13 * row)[None] % 127
        b = Batch(m.layout, ids, [row], [0], prefill=True)
        for t in snapshots(m):
            t.fill_(0.125)
        expected = m.forward(b)
        cache = [t.clone() for t in snapshots(m)]
        for t in snapshots(m):
            t.fill_(0.125)
        assert torch.equal(graph.replay(b), expected)
        assert all(torch.equal(t, s) for t, s in zip(snapshots(m), cache, strict=True))
    reference = verify_path(m, ids, 4, {})
    assert verify_path(m, ids, 4, {("short", 1, width): graph}) == reference
    with pytest.raises(ValueError, match="Exact prefill"):
        graph.replay(Batch(m.layout, ids, [0], [1], prefill=True))


def test_only_fresh_singleton_prompts_use_graph(tmp_path):
    m = Model(tiny(tmp_path), slots=2, max_length=256, kv_tokens=512)
    run = Runner(m)
    graph = simulate(m, 8)
    calls = []

    def activate(b):
        calls.append(b)
        return graph.replay(b)

    m.graphs["short", 1, 8] = SimpleNamespace(replay=activate)
    prompt = torch.arange(8)[None]
    run.prefill([0], prompt, [0], prompt[:, :1])
    run.prefill([0], prompt, [8])
    run.prefill([1], prompt[:, :7], [0])
    run.prefill([0, 1], prompt, [0, 0], lengths=[5, 3])
    run.prefill([0, 1], prompt.repeat(2, 1), [0, 0])
    assert not calls
    run.prefill([1], prompt, [0])
    assert len(calls) == 1
    assert calls[0].rows == [1]
