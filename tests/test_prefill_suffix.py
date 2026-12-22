"""CPU parity for the graph of one-query MTP steps after prompt priming."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.graphs import DecodeGraph, capture_prefill_suffix
from qwen_engine.model import Model, Runner
from tests.ascend_parity import switch_parity
from tests.prefill_suffix_ab import Audit, Trial
from tests.test_direct import TargetReplay
from tests.test_graph_inputs import CPUReplay
from tests.tiny import tiny


def enable(monkeypatch):
    for name in ("QWEN_GRAPH_INPUTS", "QWEN_GRAPH_CHAIN", "QWEN_GRAPH_PREFILL_SUFFIX"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            graph=lambda *a, **k: nullcontext(),
            synchronize=lambda: None,
            NPUGraph=object,
            current_stream=lambda: None,
            stream=lambda _: nullcontext(),
        ),
        raising=False,
    )


@pytest.mark.parametrize(
    "name", ["QWEN_GRAPH_INPUTS", "QWEN_GRAPH_CHAIN", "QWEN_GRAPH_PREFILL_SUFFIX", "steps", "kv"]
)
def test_requires_compatible_capture(monkeypatch, name):
    monkeypatch.delenv("QWEN_GRAPH_PREFILL_SUFFIX", raising=False)
    capture_prefill_suffix(None, None, None, None)
    enable(monkeypatch)
    m = NS(mtp_steps=1 if name == "steps" else 7, mtp_kv=None if name == "kv" else object())
    if name.startswith("QWEN"):
        monkeypatch.setenv(name, "2")
    with pytest.raises(ValueError, match="PREFILL_SUFFIX"):
        capture_prefill_suffix(m, [1, 2], None, None)


@pytest.mark.parametrize("steps", [2, 7])
def test_real_capture_body_and_counts(tmp_path, monkeypatch, steps):
    enable(monkeypatch)
    m = Model(tiny(tmp_path, mtp=True), slots=3, max_length=180, draft=steps, mtp_prefill_kv=True)
    Runner(m).prefill([0, 1, 2], torch.tensor([[3, 4], [6, 0], [2, 1]]), [0, 0, 0])
    capture_prefill_suffix(m, [2, 1, 2], None, Mock())
    assert m.mtp_steps == steps
    assert list(m.graphs) == [("prefill_draft", n, steps) for n in (2, 1)]
    for key, g in m.graphs.items():
        assert isinstance(g, DecodeGraph)
        assert g.result.shape == (key[1], steps - 1)
        assert g.next_packet.shape == (key[1], steps)
        assert g.inputs.width == 1 and not g.inputs.target
        assert torch.equal(g.result, g.next_packet[:, 1:])


@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("steps,width", [(2, 2), (7, 7), (7, 15)])
def test_replay_matches_prompt_kv_pending_and_continuation(
    tmp_path, monkeypatch, pooled, steps, width
):
    enable(monkeypatch)
    path = tiny(tmp_path, mtp=True, quant=True)

    def create():
        m = Model(
            path,
            slots=3,
            max_length=400,
            draft=width,
            mtp_steps=steps,
            mtp_prefill_kv=True,
            kv_tokens=1536 if pooled else None,
        )
        if pooled:
            m.layout.blocks.copy_(torch.arange(12, dtype=torch.int32).view(4, 3).T)
        m.predictor.attn.k.zero_()
        m.predictor.attn.v.zero_()
        runner = Runner(m)
        runner.pending.zero_()
        return runner

    slow, fast = create(), create()
    seen = []

    def capture(m, kind, count, n, *args):
        assert m is not fast.model and m.layout is fast.model.layout
        assert m.mtp_steps == steps - 1 and (kind, count, n) == ("draft", 2, 1)
        replay = CPUReplay(m, False, width=n)
        original = replay.replay

        def record(b, h, *, counts):
            assert b.ids.shape == (2, 1) and h.shape[:2] == (2, 1) and counts == [1, 1]
            assert b.lengths == [s + 1 for s in b.starts]
            seen.append((b.rows, b.starts))
            return original(b, h, counts=counts)

        replay.replay = record
        return replay

    with patch("qwen_engine.graphs.DecodeGraph", capture):
        capture_prefill_suffix(fast.model, [2], None, None)
    prompts = (torch.arange(3 * 260).view(3, -1) % 113) + 3

    def check():
        for name in ("k", "v"):
            assert torch.equal(
                getattr(slow.model.predictor.attn, name),
                getattr(fast.model.predictor.attn, name),
            )
        assert torch.equal(fast.pending, slow.pending)
        assert slow.positions == fast.positions and slow.counts == fast.counts

    def prefill(*args, **kwargs):
        assert slow.prefill(*args, **kwargs) == fast.prefill(*args, **kwargs)
        check()

    prefill([2, 0], prompts[:2, :120], [0, 0], prompts[:2, 120:121])
    assert seen == []
    prefill([2, 0], prompts[:2, 120:126], [120, 120])
    prefill([1], prompts[2:, :83], [0])  # Uncaptured batch falls back to eager.
    assert seen == [([2, 0], [126, 126])]
    for rows in ([1, 2], [0], [2, 0]):
        assert slow.decode(rows) == fast.decode(rows)
        check()
    prefill([1, 0], prompts[:1, :252], [0, 0], lengths=[1, 251])
    assert seen == [([2, 0], [126, 126]), ([1, 0], [1, 251])]
    for rows in ([0, 1], [2, 0, 1]):
        assert slow.decode(rows) == fast.decode(rows)
        check()


def test_diagnostic_preserves_graphs_and_rejects_hidden_proposal_mismatch(monkeypatch):
    enable(monkeypatch)
    key = ("prefill_draft", 2, 7)
    value = torch.ones((2, 7), dtype=torch.long)
    graph = NS(replay=lambda: value.clone())
    target = ("target", 2, 8)
    calls = 0
    model = NS(graphs={key: graph, target: object()})

    def issue(*args, **kwargs):
        if kwargs.get("prime_only"):
            return
        return model.graphs[key].replay() if key in model.graphs else torch.ones_like(value)

    def run(runner, rows, chunk, n):
        nonlocal calls
        calls += 1
        runner.model.propose(prefill=True, prime_only=True)
        runner.model.propose(None, None, [2, 0], [8, 118], [1, 1], prefill=True)
        return [[1], [2]], {"synchronized_wall_ms": 1, "decode_by_batch": {}}

    monkeypatch.setattr(
        torch.npu,
        "Event",
        lambda **_: NS(record=lambda: None, elapsed_time=lambda _: 2),
        raising=False,
    )
    model.propose = issue
    audit = Audit()
    audit.run = run
    for i in (0, 1, 0):
        Trial(512, i).apply(model)
        _, summary = audit.observe(NS(model=model), [{}, {}], 512, 2)
        info = summary["prefill_suffix"]
        assert info["calls"] == 1 and info["proposal_ms"] == 2 and info["passed"]
        assert info["replays_by_batch"] == ({2: 1} if i else {})
        assert target in model.graphs and (key in model.graphs) == bool(i)
    value[0, 1] = 17
    Trial(512, 1).apply(model)
    _, summary = audit.observe(NS(model=model), [{}, {}], 512, 2)
    assert calls == 4 and audit.failed
    assert summary["prefill_suffix"]["matching_outputs"] == 2
    assert not summary["prefill_suffix"]["same_prefill_rows_and_all_drafts"]


@pytest.mark.parametrize("draft", [7, 31])
def test_suffix_with_mm22_and_verification_graphs(tmp_path, monkeypatch, draft):
    """Static S4 and dynamic 32->16->32->8 share the same six-query graph."""
    enable(monkeypatch)
    target = NS(active=False)
    monkeypatch.setitem(sys.modules, "mm22", NS(prepare_target=lambda model: target))
    monkeypatch.setenv("QWEN_MM22", "stream")
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    dynamic = draft == 31
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", str(int(dynamic)))
    monkeypatch.setenv("QWEN_LOOKUP_MID", "4" if dynamic else "0")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12" if dynamic else "0")
    m = Model(
        tiny(tmp_path, mtp=True, quant=True),
        slots=2,
        max_length=224,
        kv_tokens=768,
        draft=draft,
        mtp_steps=7,
        ssm_dtype=torch.bfloat16,
    )
    pages = m.layout.blocks
    pages.copy_(torch.arange(pages.numel(), dtype=torch.int32).view(-1, 2).T)
    forward, predict = m._forward, m.predict_step
    seen = set()

    def checked_forward(b):
        assert target.active == (not b.prefill and b.ids.numel() <= 32)
        seen.add((b.prefill, b.ids.size(1), target.active))
        return forward(b)

    def checked_draft(*args, **kw):
        assert not target.active
        return predict(*args, **kw)

    m._forward = checked_forward
    m.predict_step = checked_draft
    ids = torch.arange(248).reshape(2, 124) % 114
    Runner(m).prefill([1, 0], ids, [0, 0])
    key = ("prefill_draft", 2, 7)
    capture_prefill_suffix(m, [2], None, Mock())
    captured = m.graphs[key]
    # A dynamic graph's chain has more room, but only six real draft IDs
    # may be exposed. The caller prepends the first ID and pads separately.
    assert captured.result.shape == (2, 6)
    assert captured.next_packet.shape == (2, 32 if dynamic else 7)
    assert torch.equal(captured.result, captured.next_packet[:, 1:7])
    for width in m.decode_widths(2):
        m.graphs["target", 2, width] = TargetReplay(m, True, width)
        m.graphs["draft", 2, width] = CPUReplay(m, False, width)
    with patch("qwen_engine.graphs.DecodeGraph", lambda s, *a: CPUReplay(s, False, 1)):
        capture_prefill_suffix(m, [2], None, None)
    graph = m.graphs[key]
    with patch.object(graph, "replay", wraps=graph.replay) as replay:
        if dynamic:
            switch_parity(m, ids)
            assert {(False, 16, True), (False, 32, False)} <= seen
        else:

            def run():
                r = Runner(m)
                out = r.prefill([1, 0], ids[:1, :17], [0, 0], lengths=[1, 16])
                return out, r.pending.tolist(), r.decode([0, 1]), r.pending.tolist()

            with patch.dict(m.graphs, clear=True):
                eager = run()
            assert run() == eager
            assert (True, 17, False) in seen
        assert replay.called
    assert (False, 8, True) in seen and not target.active
