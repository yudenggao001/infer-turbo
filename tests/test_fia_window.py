"""The first sixteen queries must not see the final key of a wide packet."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from qwen_engine.attention import Attention, Batch
from qwen_engine.graphs import DecodeGraph


@pytest.mark.parametrize("width,verify", [(17, True), (16, True), (17, False)])
def test_fia_trim(monkeypatch, width, verify):
    calls = []

    def op(**kwargs):
        calls.append(kwargs)
        return kwargs["query"], None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=op)
    )
    a = Attention.__new__(Attention)
    a.layout = SimpleNamespace(block=128, mask=object(), capture=None)
    a.k = a.v = torch.zeros(2, 128, 1, 4)
    a.kv = 1
    a.d = 4
    a.heads = 2
    q = torch.randn(2, width, 2, 4)
    b = SimpleNamespace(
        accepted=object() if verify else None,
        sizes=None,
        cumulative=[width, 2 * width],
        lengths=[301, 8201],
        block_table=object(),
    )
    out = a.ascend(q, b)
    torch.testing.assert_close(q, out)
    if verify and width == 17:
        assert [c["actual_seq_lengths"] for c in calls] == [[16, 32], [1, 2]]
        assert [c["actual_seq_lengths_kv"] for c in calls] == [[300, 8200], [301, 8201]]
        assert [c["sparse_mode"] for c in calls] == [3, 0]
        assert calls[0]["atten_mask"] is a.layout.mask
        assert calls[1]["atten_mask"] is None
    else:
        assert len(calls) == 1
        assert calls[0]["actual_seq_lengths_kv"] == [301, 8201]
    assert b.lengths == [301, 8201]


def test_replay_rebinds_each_query_window(monkeypatch):
    npu = MagicMock()
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    g = DecodeGraph.__new__(DecodeGraph)
    g.inputs = None
    g.b = MagicMock()
    g.update = MagicMock()
    g.graph = MagicMock()
    g.result = object()
    g.tasks = [(object(), MagicMock(), {}, trim) for trim in (1, 0, 1, 0)]
    batch = MagicMock()
    batch.lengths = [2063, 4097]
    assert g.replay(batch) is g.result
    assert [
        call.kwargs["actual_seq_lengths_kv"]
        for call in npu.npu_fused_infer_attention_score.out.call_args_list
    ] == [[2062, 4096], [2063, 4097]] * 2


@pytest.mark.parametrize("width", [1, 8, 16, 17, 32])
def test_empty_fia_rows_do_not_add_queries_or_visible_kv(monkeypatch, width):
    calls = []

    def op(**kwargs):
        calls.append(kwargs)
        return kwargs["query"], None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=op)
    )
    a = Attention.__new__(Attention)
    a.layout = SimpleNamespace(block=128, mask=object(), capture=None)
    a.k = a.v = torch.zeros(2, 128, 1, 4)
    a.kv, a.d, a.heads, a.target_fia = 1, 4, 2, True
    q = torch.randn(4, width, 2, 4)
    b = Batch.__new__(Batch)
    b.accepted = object() if width > 1 else None
    b.sizes, b.prefill = None, False
    b.cumulative = [i * width for i in range(1, 5)]
    starts = [8235, 8296, 8239, 8279]
    b.lengths = [s + width for s in starts]
    b.block_table = torch.arange(4 * 593, dtype=torch.int32).view(4, 593)
    b.fia_table = b.decode_table(20)
    assert b.decode_table(4) is b.block_table
    assert torch.equal(a.ascend(q, b), q)
    assert len(calls) == 1 + (width > 16)
    for i, kw in enumerate(calls):
        count = min(16, width - i * 16)
        assert kw["query"].shape[0] == count * 4
        assert kw["block_table"].shape == (20, 593)
        assert torch.equal(kw["block_table"][:4], b.block_table)
        ends = [count * j for j in range(1, 5)]
        assert kw["actual_seq_lengths"] == ends + [ends[-1]] * 16
        assert kw["actual_seq_lengths_kv"] == [s + count + 16 * i for s in starts] + [0] * 16
    assert b.lengths == [s + width for s in starts]
    a.target_fia = False
    a.ascend(q, b)
    assert calls[-1]["block_table"] is b.block_table


def test_padded_graph_preserves_empty_rows_on_update(monkeypatch):
    npu = MagicMock()
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    g = DecodeGraph.__new__(DecodeGraph)
    g.b = SimpleNamespace(lengths=[8310, 8344])
    g.inputs = g.update = g.graph = MagicMock()
    g.result = object()
    g.tasks = [
        (object(), MagicMock(), {"actual_seq_lengths": [16, 32] + [32] * 18}, trim)
        for trim in (16, 0)
    ]
    for ends in ([8310, 8344], [9455, 16340]):
        g.b.lengths = ends
        assert g.replay(g.b) is g.result
        assert [kw["actual_seq_lengths_kv"] for _, _, kw, _ in g.tasks] == [
            [v - trim for v in ends] + [0] * 18 for trim in (16, 0)
        ]


@pytest.mark.parametrize("n", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "width,step", [(1, 1), (8, 1), (16, 1), (16, 4), (17, 4), (32, 1), (32, 8)]
)
def test_fia_groups_preserve_prefix_and_order(n, width, step, monkeypatch):
    a = Attention.__new__(Attention)
    a.layout = SimpleNamespace(block=128, mask=object(), capture=None)
    a.k = a.v = torch.zeros(2, 128, 1, 4)
    a.kv, a.d, a.heads, a.target_fia = 1, 4, 2, True
    q = torch.randn(n, width, 2, 4)
    b = Batch.__new__(Batch)
    b.ids = torch.zeros(n, width, dtype=torch.long)
    b.rows = list(range(n))
    b.starts = [8192 + 11 * i for i in b.rows]
    b.prefill = False
    b.sizes = None
    b.lengths = [start + width for start in b.starts]
    b.cumulative = [(i + 1) * width for i in b.rows]
    b.accepted = object() if width > 1 else None
    b.block_table = torch.arange(n * 593, dtype=torch.int32).reshape(n, 593)
    b.prepare_fia(20, step)
    size = step if width % step == 0 else 1
    calls = []

    def op(**kwargs):
        calls.append(kwargs)
        return kwargs["query"], None

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=op)
    )
    assert torch.equal(q, a.ascend(q, b))
    assert len(calls) == 1
    kw = calls[0]
    count = n * width // size
    pad = max(20 - count, 0)
    assert kw["query"].numel() == q.numel()
    assert kw["block_table"].is_contiguous()
    assert torch.equal(
        kw["block_table"][:count], b.block_table.repeat_interleave(width // size, dim=0)
    )
    assert kw["actual_seq_lengths"] == list(range(size, n * width + 1, size)) + [n * width] * pad
    assert kw["sparse_mode"] == (0 if size == 1 else 3)
    assert (
        kw["actual_seq_lengths_kv"]
        == [v + j for v in b.starts for j in range(size, width + 1, size)] + [0] * pad
    )
    b.starts = [s + 7 for s in b.starts]
    assert (
        b.visible_lengths()
        == [v + j for v in b.starts for j in range(size, width + 1, size)] + [0] * pad
    )


def test_group_updates_rebind_all_target_queries(monkeypatch):
    npu = MagicMock()
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    g = DecodeGraph.__new__(DecodeGraph)
    b = g.b = Batch.__new__(Batch)
    b.ids = torch.zeros(2, 8, dtype=torch.long)
    b.rows = [0, 1]
    b.starts = [100, 130]
    b.lengths = [108, 138]
    b.block_table = torch.arange(2 * 5).reshape(2, 5)
    b.prepare_fia(20, 1)
    g.inputs = g.update = g.graph = MagicMock()
    g.result = object()
    g.tasks = [(object(), MagicMock(), {"actual_seq_lengths": b.fia_ends}, None)]
    for starts in ([100, 130], [103, 138]):
        b.starts = starts
        b.lengths = [s + 8 for s in starts]
        assert g.replay(b) is g.result
        assert (
            g.tasks[0][2]["actual_seq_lengths_kv"]
            == [s + j + 1 for s in starts for j in range(8)] + [0] * 4
        )
