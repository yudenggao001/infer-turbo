"""The first sixteen queries must not see the final key of a wide packet."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from qwen_engine.attention import Attention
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
