"""Full-vocabulary tie rules, startup checks and draft position parity."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from qwen_engine.attention import Batch
from qwen_engine.graphs import rollout
from qwen_engine.greedy import FlatTop1, TiledHead, matches, prepare
from qwen_engine.model import Model
from qwen_engine.weights import Projection
from tests.ascend_parity import verify_path
from tests.tiny import tiny


@pytest.mark.parametrize("batch,width", [(1, 1), (1, 6), (4, 6), (8, 6), (8, 17)])
@pytest.mark.parametrize("stride", [24576, 62080])
def test_flat_rank_selection(batch, width, stride):
    rng = torch.Generator().manual_seed(102)
    values = torch.randint(-3, 3, (4, batch, width), generator=rng).bfloat16()
    local = torch.randint(stride, (4, batch, width), generator=rng)
    # A late token in the earlier shard beats an equal score at local ID zero.
    values[:, 0, 0] = torch.tensor([-2, -1, 2, 2])
    local[2:, 0, 0] = torch.tensor([stride - 1, 0])
    if width > 1:
        values[:, 0, 1] = float("-inf")
        values[:, 0, 2] = torch.tensor([0.0, float("nan"), 1.0, float("nan")])
    ranks = values.float().argmax(0, keepdim=True)
    expected = (local.gather(0, ranks) + ranks * stride).squeeze(0)
    wire = torch.stack((values.flatten(1).float(), local.flatten(1).float()), 1)

    def gather(out, pair):
        torch.testing.assert_close(pair, wire[0], equal_nan=True)
        out.copy_(wire.flatten(0, 1))

    with patch("qwen_engine.greedy.dist.all_gather_into_tensor", gather):
        actual = FlatTop1(4, 48, "cpu")(values[0], local[0], stride)
    assert torch.equal(actual, expected) and actual.dtype == torch.long


@pytest.mark.parametrize("tile", [1, 7, 16, 37, 128])
def test_tiled_full_vocabulary(tile):
    x = torch.eye(16).view(4, 4, 16)
    w = torch.zeros(128, 16)
    w[5, 1] = w[90, 1] = 5
    w[-1, 2] = 30
    head = TiledHead(w.split(tile))
    assert torch.equal(head(x), F.linear(x, w))
    vals, ids = head.top1(x)
    expected = F.linear(x, w).max(-1)
    assert torch.equal(vals, expected.values) and torch.equal(ids, expected.indices)
    assert ids[0].tolist() == [0, 5, 127, 0]
    w[35, 0] = w[96, 1] = float("nan")
    assert torch.equal(head.top1(x)[1], F.linear(x, w).max(-1).indices)


def test_probe_and_incomplete_tile():
    w = torch.randn(64, 32).bfloat16()
    assert matches(w, w.split(16), 3, 6, 1)
    with pytest.raises(ValueError, match="full vocabulary"):
        matches(w, [w[:-1]], 2, 6, 1)


@pytest.mark.parametrize("failure", ["local", "remote", None])
def test_all_ranks_fall_back_together(failure, monkeypatch):
    original = torch.randn(64, 32).bfloat16()
    projection = Projection(original)
    model = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        tp=4,
        rank=0,
        layout=SimpleNamespace(slots=2),
        draft=5,
        head=projection,
        draft_head=projection,
    )
    monkeypatch.setenv("QWEN_BF16_NZ", "head")
    monkeypatch.setenv("QWEN_HEAD_TILE", "16")

    def cast(w, fmt):
        assert fmt == 29 and w.shape == (16, 32)
        return w + 1 if failure == "local" else w.clone()

    def agree(invalid):
        if failure == "remote":
            invalid.add_(1)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    with patch("qwen_engine.greedy.dist.all_reduce", agree):
        if failure:
            with pytest.warns(UserWarning, match="original projection"):
                prepare(model, True)
            assert model.head is projection and model.head.weight is original
        else:
            prepare(model, True)
            assert isinstance(model.head, TiledHead) and len(model.head.parts) == 4
    assert model.head is model.draft_head


@pytest.mark.parametrize("pooled", [True, False])
def test_rollout_page_boundaries_and_reordered_rows(tmp_path, pooled):
    model = Model(
        tiny(tmp_path, mtp=True),
        slots=3,
        max_length=256,
        draft=10,
        kv_tokens=1152 if pooled else None,
    )
    layout = model.layout
    layout.blocks.copy_(torch.tensor([[3, 1, 7], [2, 5, 8], [4, 0, 6]], dtype=torch.int32))
    rows = [2, 0, 1]
    starts = torch.tensor([122, 117, 124])
    last = torch.tensor([3, 10, 0])
    b = Batch(layout, torch.ones(3, 11, dtype=torch.long), rows, starts.tolist())
    offsets, cos, sin = rollout(layout, b, starts, last, 10)
    for i in range(9):
        pos = starts + last + i + 1
        ref = Batch(layout, b.ids[:, :1], rows, pos.tolist())
        for got, expected in [(offsets[i], ref.offsets), (cos[i], ref.cos), (sin[i], ref.sin)]:
            assert torch.equal(got, expected)


@pytest.mark.parametrize("lead", [1, 3, 5])
def test_flat_tail_keeps_draft_packets(tmp_path, monkeypatch, lead):
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_DRAFT_INDEX", "1")
    path = tiny(tmp_path, mtp=True, quant=True)
    m = Model(path, slots=3, max_length=100, draft=5, mtp_steps=lead, mtp_prefill_kv=True)
    ids = torch.arange(24)[None] + 3
    fast = verify_path(m, ids, 6, {}, [8, 14, 2])
    m.draft_index = False
    assert fast == verify_path(m, ids, 6, {}, [8, 14, 2])
