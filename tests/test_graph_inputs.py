"""Exercise the host-side graph interface and captured metadata arithmetic on CPU."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.graphs import DecodeGraph, DecodeInputs
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.tiny import tiny


@pytest.mark.parametrize("target", [True, False])
@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("width", [1, 16])
def test_metadata_matches_eager(tmp_path, width, pooled, target):
    model = Model(
        tiny(tmp_path, mtp=True),
        slots=3,
        max_length=189,
        draft=width - 1,
        kv_tokens=768 if pooled else None,
    )
    layout = model.layout
    stage = DecodeInputs(layout, 2, width, target)
    stage.build(layout)
    for rows, starts, counts in [([2, 0], [123, 16], [1, width]), ([0, 1], [135, 118], [width, 1])]:
        if pooled:
            layout.blocks.copy_(torch.tensor([[3, 1], [2, 5], [4, 0]], dtype=torch.int32))
        packets = torch.arange(stage.tokens.numel()).view_as(stage.tokens)
        b = stage.stage(packets, rows, starts, counts)
        assert b.lengths == [s + width for s in starts]
        assert b.rows == rows and b.starts == starts
        actual = stage.build(layout)
        ids = packets[rows] if target else packets
        accepted = torch.tensor(counts, dtype=torch.int32) if target and width > 1 else None
        expected = Batch(layout, ids, rows, starts, accepted)
        for name in ("ids", "slots", "offsets", "block_table", "pages", "cos", "sin", "accepted"):
            torch.testing.assert_close(
                getattr(actual, name), getattr(expected, name), rtol=0, atol=0
            )
        if not target:
            assert stage.meta[2].tolist() == [n - 1 for n in counts]
        if pooled:
            layout.blocks.zero_()


class CPUReplay(DecodeGraph):
    """Re-evaluate only the graph body, using the real transfer and replay methods."""

    def __init__(self, model, target, width=None):
        self.model = model
        width = width or 1 + model.draft
        self.inputs = DecodeInputs(model.layout, 2, width, target)
        self.b = self.inputs.build(model.layout)
        self.graph = SimpleNamespace(replay=self.run)
        self.update, self.tasks = Mock(), []
        self.last = self.inputs.meta[2]
        self.hidden = model.embed.new_empty((2, width, model.cfg.hidden_size))

    def run(self):
        b = self.inputs.build(self.model.layout)
        self.inputs.batch = self.b
        b.rows, b.starts, b.lengths = self.b.rows, self.b.starts, self.b.lengths
        if self.inputs.target:
            self.b.ids.copy_(b.ids)
            hidden = self.model.forward(b)
            self.result = hidden, self.model.top1(hidden)
        else:
            with patch.dict(self.model.graphs, clear=True):
                self.result = self.model.propose(
                    self.hidden, b.ids, b.rows, b.starts, (self.last + 1).tolist()
                )


@pytest.mark.parametrize("draft,lead", [(0, None), (5, 5), (8, 2)])
def test_deferred_input_gathers_across_slot_reuse(tmp_path, monkeypatch, draft, lead):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(stream=lambda _: nullcontext(), current_stream=lambda: None),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    path = tiny(tmp_path, mtp=True, quant=True)

    def create():
        model = Model(path, slots=3, max_length=189, kv_tokens=768, draft=draft, mtp_steps=lead)
        model.layout.blocks.copy_(torch.tensor([[3, 1], [2, 5], [4, 0]], dtype=torch.int32))
        return Runner(model)

    base, fast = create(), create()
    fast.model.graphs["target", 2, draft + 1] = CPUReplay(fast.model, True)
    if draft:
        fast.model.graphs["draft", 2, draft + 1] = CPUReplay(fast.model, False)
    for runner in (base, fast):
        runner.prefill([0, 2], torch.arange(250).reshape(2, 125) % 114, [0, 0])
        runner.prefill([1], torch.tensor([[3, 5, 6, 7]]), [0])
    for rows in ([2, 0], [2], [0, 2], [1, 2], [2, 1], [2, 0], [0, 1]):
        if rows == [2, 1]:
            for runner in (base, fast):
                runner.prefill([2], torch.tensor([[5, 9, 7, 8, 3]]), [0])
        assert fast.decode(rows) == base.decode(rows)
        assert fast.counts == base.counts and fast.positions == base.positions
        assert torch.equal(fast.pending, base.pending)


def test_header_storage_is_reused_and_cleared(monkeypatch):
    monkeypatch.setenv("QWEN_GRAPH_INPUTS", "1")
    model = SimpleNamespace(device="cpu", tp=4, layout=SimpleNamespace(slots=8))
    dispatch = Dispatch(SimpleNamespace(model=model))
    monkeypatch.setattr(torch.distributed, "broadcast", lambda data, src: None)
    first = dispatch._header([2, 3, 0, 0, 2, 7, 1])
    assert first[:7].tolist() == [2, 3, 0, 0, 2, 7, 1]
    second = dispatch._header([0])
    assert first is second and not second.any()
