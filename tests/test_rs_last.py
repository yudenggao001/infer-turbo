"""Exercise last-layer projection trimming and physical TP4 row ownership."""

import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

from qwen_engine.attention import Attention, Batch
from qwen_engine.draft_window import DraftWindow
from qwen_engine.model import Model
from qwen_engine.rs_last import mark, plan, validate
from qwen_engine.rs_prefill import prepare
from tests import test_rs_prefill as base
from tests.last_ab import verify
from tests.tiny import tiny


def test_disabled_by_default_and_rejects_unverified_geometry(tmp_path, monkeypatch):
    m = Model(tiny(tmp_path, mtp=True, quant=True))
    assert not m.rs_last
    with pytest.raises(ValueError, match="QWEN_RS_LAST"):
        validate(m)
    for flag in ("1", "wrong"):
        monkeypatch.setenv("QWEN_RS_LAST", flag)
        with pytest.raises(ValueError, match="QWEN_RS_LAST"):
            Model(tmp_path)


def test_audit_checks_signed_zero_and_route(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda x, op: None)
    m = NS(device="cpu")
    ref = {"retained": torch.zeros(4, dtype=torch.bfloat16)}
    verify(m, ref.items(), ref, False)
    with pytest.raises(AssertionError, match="route_or_output"):
        verify(m, ref.items(), ref, True)
    with pytest.raises(AssertionError, match="retained"):
        verify(m, [("retained", -ref["retained"])], ref, False)


def test_exact_whole_runner_only():
    layout = NS(block=128, blocks=torch.zeros(3, 200), steps=torch.arange(20500), capture=None)
    m = NS(
        layout=layout, draft_window=DraftWindow(layout, 4096), trim_history=True, mtp_kv=object()
    )
    settings = {
        "prefill": True,
        "sizes": None,
        "accepted": None,
        "ids": torch.empty(1, 20480),
        "rows": [2],
        "starts": [0],
    }
    for attr, value in [
        ("prefill", False),
        ("sizes", [20480]),
        ("accepted", True),
        ("ids", torch.empty(1, 20479)),
        ("rows", [0, 1]),
        ("starts", [1]),
    ]:
        b = NS(**{**settings, attr: value})
        mark(m, b, None)
        assert not hasattr(b, "rs_last")
    for obj, attr, value in [
        (m, "trim_history", False),
        (layout, "capture", object()),
        (m.draft_window, "tokens", 2048),
        (m, "mtp_kv", None),
    ]:
        with patch.object(obj, attr, value):
            b = NS(**settings)
            mark(m, b, None)
            assert not hasattr(b, "rs_last")
    b = NS(**settings)
    mark(m, b, torch.tensor([1]))
    assert not hasattr(b, "rs_last")
    mark(m, b, None)
    assert b.rs_last == (128, 4096)


def test_rank_zero_ownership_and_safe_fallback():
    m = NS(tp=4, layers=[NS(attn=Attention.__new__(Attention))])
    b = NS(rs_last=(128, 4096), ids=torch.empty(1, 20480), rows=[3])
    parts = [
        NS(pad=0, batch=NS(sizes=None, rows=[3], starts=[i], ids=torch.empty(1, n)))
        for i, n in [(0, 6912), (6912, 6912), (13824, 6656)]
    ]
    last = plan(m, b, 1, parts)
    x = torch.arange(4224)[:, None]
    y = last.expand(x)
    assert y.size(0) == 6656 and torch.equal(last.compact(y), x)
    assert torch.equal(y[:128], x[:128]) and torch.equal(y[2560:], x[128:])
    assert plan(m, b, 0, parts) is None
    assert plan(m, b, 1, parts[:2]) is None
    with patch.object(b, "rs_last", (128, 5120)):
        assert plan(m, b, 1, parts) is None
    with patch.object(parts[1], "pad", 1):
        assert plan(m, b, 1, parts) is None
    with patch.object(m.layers[0], "attn", object()):
        assert plan(m, b, 1, parts) is None


@torch.no_grad()
def _worker(path):
    m = Model(path, slots=2, max_length=2048, kv_tokens=4096, dtype=torch.bfloat16)
    m.layout.blocks.copy_(torch.arange(32, dtype=torch.int32).view(-1, 2).T)
    m.overlap_threshold = 1
    m.prefill_quant, m.rs_prefill = "1", "1"
    m.prefill_ops = NS(
        gamma_add_rmsnorm_quant=lambda *args: base._quant_bf16(*args)[:3],
        gamma_add_rmsnorm_quant_dual=base._quant_bf16,
    )
    prepare(m)
    # Smaller dimensions exercise the same prefix and suffix placement on CPU.
    m.rs_slice = 512
    ids = (torch.arange(1536)[None] * 7) % 123 + 3
    full_attention = m.layers[-1].attn
    delta = m.layers[0].attn
    after = Batch(m.layout, ids[:, :1], [1], [1536])

    def run(trim):
        for t in (full_attention.k, full_attention.v, delta.history, delta.state):
            t.fill_(-13)
        b = Batch(m.layout, ids, [1], [0], prefill=True)
        if trim:
            b.rs_last = (128, 256)
        with patch.object(full_attention, "reference", wraps=full_attention.reference) as fia:
            y = m.forward(b)
            assert fia.call_count == (2 if trim else 3)
        snapshots = [
            t.clone() for t in (full_attention.k, full_attention.v, delta.history, delta.state)
        ]
        return y, snapshots, m.forward(after)

    for order in ("wave", "stagger"):
        m.rs_order = order
        expected, base_state, continuation = run(False)
        actual, state, next_out = run(True)
        for a, b in zip(
            [actual[:, :128], actual[:, -256:], *state, next_out],
            [expected[:, :128], expected[:, -256:], *base_state, continuation],
            strict=True,
        ):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        assert not actual[:, 128:-256].count_nonzero()


def _threaded(rank, rendezvous, path):
    with patch.object(base, "_worker", _worker):
        base._threaded(rank, rendezvous, path)


def test_tp4_pruned_projection_kv_ssm_and_continuation(tmp_path):
    path = tiny(tmp_path, quant=True)
    cfg = path / "config.json"
    config = json.loads(cfg.read_text(encoding="utf8"))
    config["text_config"].update(linear_num_key_heads=4, linear_key_head_dim=2)
    cfg.write_text(json.dumps(config), encoding="utf8")
    mp.spawn(_threaded, args=((tmp_path / "pg").as_uri(), path), nprocs=1)
