"""CPU tests for S3 stopping, scorer, slot mappings and teacher input selection."""

import hashlib
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.bench import read_inputs, summarize
from qwen_engine.graphs import DecodeInputs
from qwen_engine.model import Model
from tests import s3check29 as audit
from tests.tiny import tiny


def row(i, cap=6):
    return {
        "id": f"private_{i}",
        "prompt": [3 + i] * (5 + i),
        "max_tokens": cap,
        "ignore_eos": False,
        "reference_answer": "#### 41",
    }


def digest(seq):
    return hashlib.sha256(json.dumps(seq).encode()).hexdigest()


def test_active_and_stops():
    order = []

    class Driver:
        model = NS(cfg=NS(stop_ids={2, 13}))

        def prefill(self, slots, starts, prompts, more):
            assert len(slots) == 1 and starts == [0] and not more
            assert prompts == [row(slots[0])["prompt"]]
            return [[2 if slots == [0] else 4]]

        def decode(self, slots):
            order.append(slots.copy())
            return [[7, 13, 9], [9, 10, 11], [3, 4]] if len(order) == 1 else [[5, 6, 2, 4]]

    selected = [row(i, n) for i, n in enumerate([2, 4, 3, 1, 6])]
    assert audit.generate(Driver(), selected) == [
        [2],
        [4, 7, 13],
        [4, 9, 10],
        [4],
        [4, 3, 4, 5, 6, 2],
    ]
    assert order == [[1, 2, 4], [4]]


def test_ragged_forcing(monkeypatch):
    rows = [row(i) for i in range(4)]
    seq = [[2], [10, 11, 2], [12, 13, 14, 2], [15, 2]]
    wrong = {(0, 0), (1, 1), (2, 2), (2, 3)}
    shapes = []

    class Fresh:
        def __init__(self, model):
            pass

        def prefill(self, slots, prompt, starts):
            (i,) = slots
            assert prompt.tolist() == [rows[i]["prompt"]] and starts == [0]
            return [[seq[i][0] + int((i, 0) in wrong)]]

    monkeypatch.setattr(audit, "Runner", Fresh)

    def graph(n):
        def stage(table, active, starts, counts):
            assert len(active) == n
            assert list(table.shape) == [8, 1] and counts == [1] * n
            shapes.append(tuple(active))
            out = []
            for i, start in zip(active, starts, strict=True):
                p = start - len(rows[i]["prompt"]) + 1
                assert table[i, 0].item() == seq[i][p - 1]
                out.append([seq[i][p] + int((i, p) in wrong)])
            return torch.tensor(out)

        return NS(inputs=NS(stage=stage), replay=lambda x: (None, x))

    model = NS(layout=NS(slots=8), device="cpu", tp=1)
    graphs = {n: graph(n) for n in range(1, 4)}
    assert audit.check(model, rows, seq, graphs) == {
        "positions": 10,
        "single_steps": 3,
        "matching_requests": 1,
        "mismatches": 4,
        "first_token_mismatches": 1,
    }
    assert shapes == [(1, 2, 3), (1, 2), (2,)]


def test_ranks_and_boundary(monkeypatch):
    class Fake:
        def __init__(self, runner):
            pass

        def follow(self):
            pass

    m = NS(layout=NS(slots=8), device="cpu", rank=1, tp=4, cfg=NS(stop_ids={2}, vocab_size=128))
    monkeypatch.setattr(audit, "Dispatch", Fake)
    monkeypatch.setattr(audit, "Runner", lambda x: x)
    x = [5, 2]

    def send(packet, src):
        assert src == 0 and packet.shape == (1, 2049)
        packet[0, : len(x) + 1] = torch.tensor([len(x), *x])

    monkeypatch.setattr(audit.dist, "broadcast", send)
    assert audit.speculate(m, [row(0)]) == [[5, 2]]
    for invalid in ([], [5], [5, 2, 5, 2], [4] * 7, [128, 2], [-1, 2]):
        x = invalid
        with pytest.raises(ValueError, match="stop boundary"):
            audit.speculate(m, [row(0)])


def test_score():
    rows = [row(0), row(1, 2)]
    seq = [[4, 2], [8, 9]]
    m = NS(cfg=NS(stop_ids={2}))
    tok = NS(decode=lambda ids, skip_special_tokens: "#### 41" if ids[0] == 4 else "#### 42")
    ref = [
        {"score": 1, "output_sha256": digest(seq[0]), "finish": "stop", "output_tokens": 2},
        {"score": 1, "output_sha256": digest([4, 3, 2]), "finish": "stop", "output_tokens": 3},
    ]
    info = audit.quality(m, rows, seq, ref, tok)
    assert info == {
        "http_matches": 1,
        "http_matched_positions": 2,
        "http_tokens": 5,
        "http_correct": 2,
        "score_equal": 1,
        "finish_equal": 1,
        "correct": 1,
        "repetitive": 0,
        "capped": 1,
    }
    assert seq == [[4, 2], [8, 9]]
    assert not any(s in json.dumps(info) for s in ("private_", "####", "sha256", digest(seq[0])))


@pytest.mark.parametrize(
    "problem",
    ["none", "digest", "tokenizer", "checkpoint", "sample", "order", "groups", "start", "summary"],
)
def test_load(tmp_path, problem):
    args = NS(model=tmp_path, inputs=tmp_path, candidate=tmp_path / "http.json", start=2, groups=6)
    rows = [row(i, 2048) for i in range(64)]
    (tmp_path / "gsm8k64.jsonl").write_text("\n".join(map(json.dumps, rows)))
    sha, _ = read_inputs(tmp_path, "S3")
    (tmp_path / "tokenizer.json").write_bytes(b"x")
    samples = [
        {
            "id": r["id"],
            "output_tokens": 2,
            "output_sha256": digest([3, 2]),
            "score": 1.0,
            "finish": "stop",
            "ttft_ms": 1,
            "last_ms": 2,
            "repetitive": False,
        }
        for r in rows
    ]
    rounds = [{"wall_s": 1.2, "samples": samples}]
    case = {"data_sha256": sha, "rounds": rounds, "summary": summarize("S3", rounds)}
    cfg = {
        "checkpoint": "Qwen3.6-27B-W8A8",
        "rounds": 1,
        "tp": 4,
        "hardware": "910B4",
        "tokenizer_sha256": hashlib.sha256(b"x").hexdigest(),
    }
    if problem == "digest":
        case["data_sha256"] = ""
    if problem == "tokenizer":
        cfg["tokenizer_sha256"] = ""
    if problem == "checkpoint":
        cfg["checkpoint"] = "other"
    if problem == "sample":
        samples[-1]["output_sha256"] = ""
    if problem == "order":
        samples.reverse()
    if problem == "groups":
        args.groups = 7
    if problem == "start":
        args.start = -1
    if problem == "summary":
        case["summary"]["quality_pct"] = 0
    args.candidate.write_text(json.dumps({"config": cfg, "cases": {"S3": case}}))
    if problem != "none":
        with pytest.raises(ValueError):
            audit.load(args)
    else:
        groups = audit.load(args)
        assert len(groups) == 6 and groups[0][0][0] == rows[16] and groups[-1][1][-1] == samples[-1]


@torch.inference_mode()
def test_tiny(tmp_path):
    model = Model(
        tiny(tmp_path, mtp=True),
        slots=8,
        max_length=256,
        kv_tokens=3072,
        draft=7,
        mtp_prefill_kv=True,
    )

    def graph(n):
        with patch.object(model.layout, "draft", 0):
            stage = DecodeInputs(model.layout, n, 1, True)
            stage.build(model.layout)

        def replay(b):
            with patch.object(model.layout, "draft", 0):
                bound = stage.build(model.layout)
            bound.rows, bound.starts, bound.lengths = b.rows, b.starts, b.lengths
            assert bound.accepted is None
            hidden = model.forward(bound)
            return hidden, model.top1(hidden)

        return NS(inputs=stage, replay=replay)

    graphs = {n: graph(n) for n in range(1, 9)}
    rows = [row(i, 1 + i % 6) for i in range(8)]
    for group in (rows, rows[::-1]):
        audit.reserve(model, group)
        seq = audit.speculate(model, group)
        assert all(len(y) <= r["max_tokens"] for y, r in zip(seq, group, strict=True))
        result = audit.check(model, group, seq, graphs)
        assert result["mismatches"] == 0 and result["matching_requests"] == 8
        assert result["positions"] == sum(map(len, seq))
    model.layout.num_blocks = 1
    with pytest.raises(ValueError, match="KV"):
        audit.reserve(model, rows)


@pytest.mark.parametrize(
    "arg,env,ok",
    [
        ((), "2", True),
        ((), "1", False),
        (("--fia-step", "1"), "1", True),
        (("--fia-step", "1"), "2", False),
        (("--fia-step", "4"), "4", False),
    ],
)
def test_expected_step(monkeypatch, arg, env, ok):
    import sys

    class EnterWorker(Exception):
        pass

    def ready():
        raise EnterWorker

    for k, v in {
        "QWEN_SHORT_RANGE": "48-159",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_MTP_WINDOW": "2048",
        "QWEN_FIA_ROWS": "20",
        "QWEN_FIA_STEP": env,
        "HCCL_DETERMINISTIC": "strict",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(
        sys, "argv", ["s3check29", "--model", "m", "--inputs", "i", "--candidate", "c", *arg]
    )
    monkeypatch.setattr(audit, "worker_cpus", ready)
    with pytest.raises(EnterWorker if ok else SystemExit):
        audit.main()
