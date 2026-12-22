"""Fresh RS bindings, isolated annotations and CPU TP4 parity."""

import json
from copy import copy
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

from qwen_engine.attention import Batch, Layout
from qwen_engine.model import Model, Runner
from qwen_engine.rs_prefill import RSPlan, prepare
from tests import test_rs_prefill as base
from tests.tiny import tiny


def test_opt_in(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    monkeypatch.delenv("QWEN_RS_REPLAY", raising=False)
    assert Model(path).rs_plan is None
    for invalid in ("1", "graph:20480", "plan:", "plan:20480"):
        monkeypatch.setenv("QWEN_RS_REPLAY", invalid)
        with pytest.raises(ValueError, match="QWEN_RS_REPLAY"):
            Model(path)


@pytest.mark.parametrize("width", [20480, 20481])
@pytest.mark.parametrize("fresh", [False, True])
def test_plan_matches_fresh_batches(width, fresh):
    w = NS(
        cfg=NS(q4=False, theta=1e6, rotary_dim=64), device=torch.device("cpu"), dtype=torch.bfloat16
    )
    layout = Layout(w, 4, 24576, 31, "infer_ops", torch.bfloat16, 98816)
    layout.gdn_fresh = fresh
    m = NS(
        layout=layout,
        tp=4,
        max_length=24576,
        rs_prefill="1",
        rs_slice=6912,
        rs_three_min=0,
        overlap_threshold=4096,
    )
    plan = RSPlan(m, f"plan:{width}")
    assert [b.starts[0] for b in plan.template.rs_segments] == [0, 6912, 13824]
    for i, row in enumerate((3, 0, 3, 3)):
        table = torch.arange(layout.blocks.numel(), dtype=torch.int32).view(-1, 4).T.roll(i, 1)
        layout.blocks.copy_(table)
        ids = (layout.steps[:width] + i)[None]
        assert plan.matches(m, ids, [row], [0], None, None)
        b = copy(plan.template)
        plan.stage(b, row, ids)
        assert torch.equal(layout.blocks, table)
        for lane in (b, *b.rs_segments):
            start, end = lane.starts[0], lane.lengths[0]
            ref = Batch(layout, ids[:, start:end], [row], [start], prefill=True)
            for name in (
                "ids",
                "slots",
                "pages",
                "fresh",
                "gdn_reads",
                "offsets",
                "block_table",
                "positions",
                "cos",
                "sin",
            ):
                x, y = getattr(lane, name), getattr(ref, name)
                assert x is None if y is None else torch.equal(x, y), name
            assert lane.rows == [row] and lane.cumulative == [end - start]
    assert not plan.matches(m, ids, [0], [1], None, None)
    assert not plan.matches(m, ids, [0], [0], ids[:, :1], None)
    assert not plan.matches(m, ids, [0, 1], [0, 0], None, [10, width - 10])
    assert not plan.matches(m, ids[:, :-1], [0], [0], None, None)
    for obj, key, value in [
        (layout, "capture", object()),
        (m, "rs_three_min", 12288),
        (m, "rs_slice", 5120),
    ]:
        with patch.object(obj, key, value):
            assert not plan.matches(m, ids, [0], [0], None, None)


@torch.no_grad()
def _worker(path):
    model = Model(path, slots=2, max_length=2048, kv_tokens=4096, dtype=torch.bfloat16)
    model.overlap_threshold = 1
    model.prefill_quant, model.rs_prefill = "1", "1"
    model.prefill_ops = NS(
        gamma_add_rmsnorm_quant=lambda *args: base._quant_bf16(*args)[:3],
        gamma_add_rmsnorm_quant_dual=base._quant_bf16,
    )
    prepare(model)
    # Exercise the same aligned three-way cut with a small CPU model.
    model.rs_slice = 512
    with patch.object(model.layout, "backend", "infer_ops"):
        plan = RSPlan(model, "plan:1536")
    delta, full = (layer.attn for layer in model.layers)
    tensors = delta.history, delta.state, full.k, full.v
    forward = model.forward

    def run(slot, ids, active):
        for t in tensors:
            t.fill_(-13)
        model.rs_plan = active
        runner = Runner(model)
        outputs = []

        def inspect(b):
            assert hasattr(b, "rs_segments") == bool(active)
            assert not hasattr(b, "private_marker")
            b.private_marker = True
            outputs.append(forward(b))
            return outputs[-1]

        with patch.object(model, "forward", inspect):
            runner.prefill([slot], ids, [0])
        after = Batch(model.layout, runner.pending[slot : slot + 1], [slot], [ids.size(1)])
        return [*outputs, runner.pending[slot], *[t.clone() for t in tensors], forward(after)]

    for i, order in enumerate(("wave", "stagger")):
        model.rs_order = order
        model.layout.blocks.copy_(torch.arange(32, dtype=torch.int32).view(-1, 2).T.roll(i, 1))
        ids = (torch.arange(1536)[None] * 7 + i) % 123 + 3
        expected = run(i, ids, None)
        actual = run(i, ids, plan)
        for a, b in zip(expected, actual, strict=True):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _threaded(rank, rendezvous, path):
    with patch.object(base, "_worker", _worker):
        base._threaded(rank, rendezvous, path)


def test_tp4_plan_hidden_kv_gdn_and_continuation(tmp_path):
    path = tiny(tmp_path, quant=True)
    cfg = path / "config.json"
    data = json.loads(cfg.read_text(encoding="utf8"))
    data["text_config"].update(linear_num_key_heads=4, linear_key_head_dim=2)
    cfg.write_text(json.dumps(data), encoding="utf8")
    mp.spawn(_threaded, args=((tmp_path / "pg").as_uri(), path), nprocs=1)
