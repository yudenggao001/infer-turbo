"""CPU checks for singleton refill, forced packet replay and exact HTTP coverage."""

import hashlib
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.attention import Layout
from qwen_engine.graphs import DecodeInputs
from qwen_engine.model import Model
from tests import s3trace30 as tr
from tests.tiny import tiny


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    monkeypatch.setenv("QWEN_SHORT_SINGLE", "1")
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "4096")


def inputs(n=24):
    return [
        {
            "prompt": [i + 3] * (5 + i % 4),
            "max_tokens": 1 + (i * 11) % 16,
            "ignore_eos": False,
            "reference_answer": "#### 4",
        }
        for i in range(n)
    ]


def fake_model():
    w = NS(
        cfg=NS(q4=False, theta=10_000, rotary_dim=4),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    return NS(
        layout=Layout(w, 8, 512, 7, "torch", torch.float32, 8192),
        cfg=NS(stop_ids={2}, vocab_size=256, q4=False, num_experts=0),
        tp=1,
        rank=0,
        draft=7,
        device="cpu",
        mtp_kv=object(),
        mtp_steps=7,
        graphs={("short", 1, n): object() for n in (5, 6, 7, 8)},
    )


class Feed:
    def __init__(self, m):
        self.model = m
        self.owner = {}
        self.seen = []
        self.prev = {}

    def update_blocks(self, table):
        self.model.layout.blocks.copy_(table)

    def prefill(self, slots, starts, data, more=False):
        (s,) = slots
        self.owner[s] = data[0][0]
        self.prev[s] = self.owner[s] + 10
        self.seen.append(s)
        return [[2 if self.owner[s] % 11 == 0 else self.prev[s]]]

    def decode(self, slots):
        out = []
        for s in slots:
            n = 1 + (self.owner[s] + self.prev[s]) % 8
            out.append(list(range(self.prev[s] + 1, self.prev[s] + n + 1)))
            self.prev[s] += n
        return out


@pytest.mark.parametrize("join", ["0", "1"])
@pytest.mark.parametrize("damage", ["none", "prefill", "decode", "log"])
def test_refill(monkeypatch, damage, join):
    monkeypatch.setenv("QWEN_JOIN_DECODE", join)
    rows = inputs()
    model = fake_model()
    base = Feed(model)
    outputs, calls = tr.serve(base, rows)
    sequences, counts = tr.decode(rows, model.cfg, tr.encode(outputs))
    assert base.seen[:8] == list(range(8))
    assert len(base.seen) == 24
    assert any(c[0] == "decode" and list(c[1]) != sorted(c[1]) for c in calls)
    assert sum(kind == "pages" for kind, _ in calls) > 1
    assert any(len(y) < r["max_tokens"] for r, y in zip(rows, sequences, strict=True))

    owner = {}
    seen = []

    class Fresh:
        def __init__(self, m):
            pass

        def prefill(self, slots, ids, starts):
            (s,) = slots
            i = ids[0, 0].item() - 3
            owner[s] = i
            return [[sequences[i][0] + int(damage == "prefill" and i == 1)]]

    monkeypatch.setattr(tr, "Runner", Fresh)

    def graph(n):
        def stage(ids, active, starts, accepted):
            assert list(ids.shape) == [8, 1] and len(active) == n
            assert accepted == [1] * n
            pred = []
            for s, start in zip(active, starts, strict=True):
                i = owner[s]
                p = start - len(rows[i]["prompt"]) + 1
                assert ids[s, 0].item() == sequences[i][p - 1]
                seen.append((i, p))
                pred.append([sequences[i][p] + int(damage == "decode" and i == 1 and p == 1)])
            return torch.tensor(pred)

        return NS(inputs=NS(stage=stage), replay=lambda b: (None, b))

    graphs = {i: graph(i) for i in range(1, 9)}
    if damage == "log":
        with pytest.raises(ValueError, match="dispatch order"):
            tr.inspect_replay(model, rows, sequences, counts, calls[1:], graphs)
        return
    bad, stats = tr.inspect_replay(model, rows, sequences, counts, calls, graphs)
    assert int(bad.sum()) == int(damage != "none")
    assert int(bad[:, 0].sum()) == int(damage == "prefill")
    assert sorted(seen) == [(i, p) for i, y in enumerate(sequences) for p in range(1, len(y))]
    assert stats["prefill_calls"] == len(rows) and stats["single_steps"] >= stats["decode_calls"]
    assert sum(stats["decode_batches"].values()) == stats["decode_calls"]


def test_guard(monkeypatch):
    m = fake_model()
    monkeypatch.setenv("QWEN_SHORT_SINGLE", "0")
    with pytest.raises(ValueError, match="SHORT_SINGLE"):
        tr.serve(Feed(m), inputs())
    monkeypatch.setenv("QWEN_SHORT_SINGLE", "1")
    m.graphs.clear()
    with pytest.raises(ValueError, match="singleton"):
        tr.serve(Feed(m), inputs())


def test_invalid_records():
    r = inputs(2)
    cfg = fake_model().cfg
    for y in [[], [[4, 3]], [[4], [7] * 9]]:
        with pytest.raises(ValueError):
            tr.encode([y])
    for y in [[[4], [2, 5]], [[4], [999, 2]], [[4], [7, 8]]]:
        with pytest.raises(ValueError):
            tr.decode(r, cfg, tr.encode([[[8]], y]))
    packet = tr.encode([[[8]], [[3], [4, 2]]])
    assert tr.decode(r, cfg, packet) == ([[8], [3, 4, 2]], [[1], [1, 2]])
    for col in (0, 1, 2 + tr.LIMIT, 3 + tr.LIMIT):
        z = packet.clone()
        z[1, col] = 0
        with pytest.raises(ValueError):
            tr.decode(r, cfg, z)


def test_joint_coverage():
    m = fake_model()
    rows = inputs(4)
    ys = [[3], [4, 2], [7, 8, 2], [6, 7, 8, 2]]

    def sample(y):
        return {
            "output_sha256": hashlib.sha256(json.dumps(y).encode()).hexdigest(),
            "output_tokens": len(y),
            "finish": "stop" if y[-1] == 2 else "length",
            "score": 1,
        }

    measured = [sample(v) for v in (ys[0], [5, 2], ys[2], ys[3])]
    tok = NS(decode=lambda *a, **kw: "#### 4")
    bad = torch.zeros(4, 5, dtype=torch.int32)
    bad[1, 1] = bad[2, 0] = 1
    out = tr.report(m, rows, ys, measured, tok, bad)
    assert out["http_matches"] == 3 and out["http_match_pct"] == 75
    assert out["http_matched_positions"] == 8 and out["http_matched_mismatches"] == 1
    assert out["http_verified_requests"] == 2 and out["http_verified_positions"] == 5
    assert out["http_verified_position_pct"] == 50 and out["http_verified_request_pct"] == 50
    assert out["score_equal"] == 4 and out["matching_requests"] == 2 and out["mismatches"] == 2
    assert all(x not in json.dumps(out) for x in ("sha256", "prompt", "####", "reference_answer"))
    measured[0]["output_tokens"] = 2
    with pytest.raises(ValueError, match="digest"):
        tr.report(m, rows, ys, measured, tok, bad)


@torch.inference_mode()
def test_tiny_refill(tmp_path):
    m = Model(
        tiny(tmp_path, mtp=True),
        slots=8,
        max_length=256,
        kv_tokens=3072,
        draft=7,
        mtp_prefill_kv=True,
    )
    for n in (5, 6, 7, 8):
        m.graphs["short", 1, n] = NS(replay=m.forward)

    def graph(n):
        with patch.object(m.layout, "draft", 0):
            stage = DecodeInputs(m.layout, n, 1, True)
            stage.build(m.layout)

        def replay(b):
            with patch.object(m.layout, "draft", 0):
                bound = stage.build(m.layout)
            bound.rows, bound.starts, bound.lengths = b.rows, b.starts, b.lengths
            assert bound.accepted is None
            h = m.forward(bound)
            return h, m.top1(h)

        return NS(inputs=stage, replay=replay)

    graphs = {n: graph(n) for n in range(1, 9)}
    rows = inputs()
    rows[15]["prompt"] = [19] * 127
    ys, counts, calls = tr.generate(m, rows)
    bad, stats = tr.inspect_replay(m, rows, ys, counts, calls, graphs)
    assert stats["block_updates"] > 1 and stats["prefill_calls"] == len(rows)
    assert not bad.any()
    assert sum(map(len, ys)) == sum(map(sum, counts))
