"""Check the two draft page windows and the exposure of each captured query."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch

from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import DecodeGraph
from qwen_engine.model import Model, Runner
from tests.late_window_ab import Audit, Trial, compare
from tests.test_draft_window import layout
from tests.test_prefill_suffix import enable
from tests.tiny import tiny


@pytest.mark.parametrize(
    "invalid", ["0/2048", "7/2048", "2/8192", "3/128", "3/513", "123", "/", "1/2/3"]
)
def test_parameter_rejection(invalid):
    with pytest.raises(ValueError, match="LATE_WINDOW"):
        DraftWindow(layout(), 8192, late=invalid, steps=7)
    with pytest.raises(ValueError):
        Trial.parse("8192/" + invalid)


@pytest.mark.parametrize("batch", [1, 2, 3, 8])
@pytest.mark.parametrize("after", [1, 2, 4, 6])
def test_graph_matches_physical_kv_and_exact_visibility(batch, after):
    base = layout(width=200)
    wide = DraftWindow(base, 8192, late=f"{after}/2048", steps=7)
    pos = torch.tensor([12413, 127, 2046, 8317, 12799, 14351, 10239, 6087])[:batch]
    table = torch.arange(200 * batch, dtype=torch.int32).reshape(-1, batch).T.contiguous()
    stages = wide.split_rollout(table, pos, 7)
    assert len(stages) == 7
    for i, page in enumerate(stages):
        assert page.data_ptr() % 32 == 0 and page.is_contiguous()
        expected = DraftWindow(base, 8192 if i < after else 2048)
        assert wide.for_step(i).tokens == expected.tokens
        row = NS(
            block_table=table,
            starts=(pos + i).tolist(),
            lengths=(pos + i + 1).tolist(),
            ids=torch.empty(batch, 1),
            sizes=None,
        )
        direct = expected.bind(row, None)
        view = wide.for_step(i).bind(row, None, table_view=page)
        assert view.lengths == direct.lengths
        assert torch.equal(view.block_table[:, : expected.width], direct.block_table)
        assert torch.equal(page[:, 0], table[:, 0])
        for j, end in enumerate(view.lengths):
            assert page[j, (end - 1) // 128] == table[j, (pos[j] + i) // 128]
    assert wide.history_segments([0], 20000) == DraftWindow(base, 8192).history_segments([0], 20000)


@pytest.mark.parametrize("split", [False, True])
def test_replay_rebinds_each_actual_length(monkeypatch, split):
    monkeypatch.setitem(sys.modules, "torch_npu", MagicMock())
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    graph = DecodeGraph.__new__(DecodeGraph)
    graph.inputs = graph.graph = graph.update = MagicMock()
    graph.window = DraftWindow(layout(width=160), 8192, late="3/2048", steps=7)
    graph.tail, graph.split = True, split
    graph.result = object()
    graph.tasks = [(object(), MagicMock(), {}, None) for _ in range(7)]
    graph.b = NS(starts=[125, 8178, 18101], lengths=[133, 8186, 18109])
    for counts in ([1, 8, 3], [5, 2, 1]):
        assert graph.replay(graph.b, counts=counts) == graph.result
        for step, (_, _, kwargs, _) in enumerate(graph.tasks):
            w = DraftWindow(layout(width=160), 2048 if split and step >= 3 else 8192)
            logical = [x + n + step for x, n in zip(graph.b.starts, counts, strict=True)]
            assert kwargs["actual_seq_lengths_kv"] == w.lengths(logical)


def test_decode_only_capture_eager_and_prompt(monkeypatch, tmp_path):
    enable(monkeypatch)
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        draft=7,
        mtp_prefill_kv=True,
        slots=2,
        kv_tokens=2048,
        max_length=900,
    )
    model.mtp_tail = model.trim_history = True
    model.draft_window = DraftWindow(model.layout, 512, late="2/256", steps=7)
    model.layout.blocks.copy_(torch.arange(16).view(8, 2).T)
    runner = Runner(model)
    seen = []
    orig = DraftWindow.bind

    def record(window, batch, positions, **kwargs):
        seen.append(window.tokens)
        return orig(window, batch, positions, **kwargs)

    monkeypatch.setattr(DraftWindow, "bind", record)
    runner.prefill([1, 0], torch.arange(67)[None, :] % 119, [0, 0], lengths=[33, 34])
    assert seen == [512] * 7
    seen.clear()
    runner.decode([1, 0])
    assert seen == [512, 512] + [256] * 5
    for width in (1, 8):
        seen.clear()
        graph = DecodeGraph(model, "draft", 2, width, None, Mock())
        assert graph.split == (width == 8)
        expected = [512] * 7 if width == 1 else [512, 512] + [256] * 5
        assert seen == 2 * expected


@pytest.mark.parametrize("waves", [True, False])
def test_actual_pipeline_and_proper_packet_counts(monkeypatch, tmp_path, waves):
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        draft=7,
        mtp_prefill_kv=True,
        slots=3,
        max_length=480,
        kv_tokens=1536,
    )
    model.mtp_tail = True
    rows = [
        {"prompt": list(range(3, 37 + i)), "max_tokens": n, "ignore_eos": True}
        for i, n in enumerate([2, 11, 8, 16, 6, 4, 3])
    ]
    audit = Audit(waves)
    for late in ("0", "4/256"):
        model.draft_window = DraftWindow(model.layout, 512, late=late, steps=7)
        output, summary = audit.observe(Runner(model), rows, 128, 3)
        assert list(map(len, output)) == [r["max_tokens"] for r in rows]
        a = summary["draft_audit"]
        assert a["same_shape_check_passed"] and not audit.failed
        assert a["vs_first"]["unchanged_prefill"]["all_outputs_match"] == len(rows)
        assert a["verified_before_stop"] == sum(a["accepted_before_stop"]) + a["row_calls"]
        assert a["emitted_after_stop"] == sum(map(len, output)) - len(rows)
        assert a["slowest_request_calls"] <= a["calls"]
        if waves:
            assert summary["prefill"]["calls"] == 3


def test_group_comparison_and_params():
    assert Trial.parse("2048") == Trial(2048)
    assert Trial.parse("8192/3/2048") == Trial(8192, "3/2048")
    prior = [([1], [2, 3]), ([2], [3, 4])]
    groups = compare(prior, [([1], [2, 3]), ([3], [3, 5])])
    assert groups["unchanged_prefill"]["all_outputs_match"] == 1
    assert groups["changed_prefill"]["first_token_matches"] == 1
    assert groups["changed_prefill"]["all_outputs_match"] == 0


def test_recapture_keeps_target_and_suffix_full(monkeypatch, tmp_path):
    enable(monkeypatch)
    monkeypatch.setattr(torch.npu, "Stream", Mock, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", Mock())
    model = Model(
        tiny(tmp_path, mtp=True, quant=True),
        draft=7,
        mtp_prefill_kv=True,
        slots=2,
        kv_tokens=2048,
        max_length=900,
    )
    model.mtp_tail = model.trim_history = True
    model.draft_window = DraftWindow(model.layout, 512)
    target = {("target", n, 8): object() for n in [1, 2]}
    model.graphs = {**target, ("draft", 1, 8): object()}
    for late in ("2/256", "0"):
        Trial(512, late).apply(model)
        assert all(model.graphs[key] is obj for key, obj in target.items())
        for n in (1, 2):
            d = model.graphs["draft", n, 8]
            s = model.graphs["prefill_draft", n, 7]
            assert d.split == (late != "0") and not s.split
            assert d.window is s.window is model.draft_window
        assert model.layout.blocks[:, 0].tolist() == [0, 1]
