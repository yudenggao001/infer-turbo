"""CPU checks for grouped S4 teacher forcing and collective error handling."""

import json
from itertools import chain
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.graphs import DecodeInputs
from qwen_engine.model import Model, Runner
from tests import s4_teacher as teacher
from tests.tiny import tiny


def inputs():
    # Distinct lengths, shuffled submission order, partly filled waves and EOS.
    rows = []
    samples = []
    for i in range(24):
        row = {
            "id": f"private_{i}",
            "prompt": [i + 3] * (i + 5),
            "max_tokens": 6,
            "ignore_eos": False,
        }
        rows.append(row)
        samples.append({"id": row["id"], "ids": [30000 + i] * (i % 6) + [2]})
    order = list(range(0, 24, 2)) + list(range(1, 24, 2))
    groups = [order[i:j] for i, j in ((0, 1), (1, 8), (8, 10), (10, 15), (15, 18), (18, 24))]
    shapes = [(False, tuple(len(rows[i]["prompt"]) for i in group)) for group in groups]
    return rows, shapes, samples


def setup(monkeypatch):
    monkeypatch.setattr(teacher.dist, "broadcast", lambda t, src: None)
    monkeypatch.setattr(teacher.dist, "all_reduce", lambda t, op: None)
    blocks = torch.full((8, 4), 17, dtype=torch.int32)
    layout = NS(blocks=blocks, num_blocks=32, block=16, slots=8, pooled=True, draft=7)
    cfg = NS(stop_ids={2}, vocab_size=32768)
    return NS(layout=layout, rank=0, device="cpu", max_length=48, cfg=cfg)


def test_original_order_shrinking_slots_and_failures(monkeypatch, capsys):
    m = setup(monkeypatch)
    rows, shapes, samples = inputs()
    calls = []
    captured = []
    current = {}
    observed = []
    wrong = {(0, 0), (8, 1), (11, 3)}
    before = m.layout.blocks.clone()

    class FakeRunner:
        def __init__(self, model):
            current.clear()

        def prefill(self, slots, ids, starts, *, lengths):
            sizes = lengths or [ids.numel()]
            assert starts == [0] * len(slots)
            assert lengths is None if len(slots) == 1 else len(lengths) == len(slots)
            calls.append((False, tuple(sizes)))
            flat = []
            out = []
            for s, size in zip(slots, sizes, strict=True):
                i = size - 5
                current[s] = i
                flat.extend(rows[i]["prompt"])
                out.append([samples[i]["ids"][0] + int((i, 0) in wrong)])
            assert ids.tolist() == [flat]
            return out

    def graph(model, n):
        assert not calls and n not in captured
        assert model.layout.blocks[:, 0].tolist() == list(range(8))
        captured.append(n)

        def stage(table, active, starts, counts):
            assert len(active) == n and counts == [1] * n
            assert tuple(table.shape) == (8, 1)
            observed.append(tuple(active))
            out = []
            for s, t in zip(active, starts, strict=True):
                i = current[s]
                p = t - len(rows[i]["prompt"]) + 1
                ids = samples[i]["ids"]
                assert table[s, 0].item() == ids[p - 1]  # always the candidate, even after an error
                out.append([ids[p] + int((i, p) in wrong)])
            return torch.tensor(out)

        return NS(inputs=NS(stage=stage), replay=lambda x: (None, x))

    monkeypatch.setattr(teacher, "Runner", FakeRunner)
    monkeypatch.setattr(teacher, "single", graph)
    with pytest.raises(AssertionError, match="same-prefix"):
        teacher.audit(m, rows, shapes, samples)
    assert calls == shapes
    assert any(a[0] != 0 for a in observed)
    assert torch.equal(m.layout.blocks, before)
    output = capsys.readouterr().out
    assert "private" not in output and "30000" not in output
    report = json.loads(output)
    assert report["waves"] == 4 and report["matching_requests"] == 21
    assert report["positions"] == sum(len(r["ids"]) for r in samples)
    assert report["mismatches"] == 3 and report["first_token_mismatches"] == 1
    for i, p in wrong:
        assert report["first_indices"][i] == [p]


@pytest.mark.parametrize(
    "error", ["partial", "repeated", "missing", "limit", "finish", "order", "range", "owner"]
)
def test_collective_invalid_owner(monkeypatch, error):
    m = setup(monkeypatch)
    rows, shapes, samples = inputs()
    if error == "partial":
        shapes[0] = (1, shapes[0][1])
    if error == "repeated":
        shapes[0] = (0, (shapes[1][1][0],))
    if error == "missing":
        shapes.pop()
    if error == "limit":
        samples[0]["ids"] = [4] * 7
    if error == "finish":
        samples[0]["ids"] = [2, 3]
    if error == "order":
        samples.reverse()
    if error == "range":
        samples[0]["ids"] = [32768, 2]
    if error == "owner":
        shapes = samples = None
    packet = []

    def broadcast(data, src):
        assert data.dtype == torch.int32
        if m.rank == 0:
            packet.append(data.clone())
        else:
            data.copy_(packet[0])

    monkeypatch.setattr(teacher.dist, "broadcast", broadcast)
    for rank in (0, 1):
        m.rank = rank
        with pytest.raises(ValueError, match="S4 audit requires"):
            teacher.audit(m, rows, shapes if not rank else None, samples if not rank else None)


def test_capacity_keeps_whole_groups(monkeypatch):
    m = setup(monkeypatch)
    rows, shapes, samples = inputs()
    records = teacher._encode(rows, shapes, samples)
    m.layout.num_blocks = 18
    waves = teacher._waves(m, rows, records)
    groups = list(chain.from_iterable(waves))
    assert len(groups) == len(shapes)
    assert all(sum(map(len, w)) <= 8 for w in waves)
    m.layout.num_blocks = 5
    with pytest.raises(ValueError, match="fit"):
        teacher._waves(m, rows, records)


@torch.inference_mode()
def test_real_model_all_positions_and_follower(tmp_path, monkeypatch, capsys):
    setup(monkeypatch)
    rows, shapes, _ = inputs()
    m = Model(
        tiny(tmp_path, mtp=True),
        slots=8,
        max_length=256,
        kv_tokens=3072,
        draft=7,
        mtp_prefill_kv=True,
    )
    # Build an independent one-request-at-a-time non-speculative oracle.
    samples = []
    m.layout.blocks[0].copy_(torch.arange(m.layout.blocks.size(1)))
    for i, row in enumerate(rows):
        row["ignore_eos"] = True
        row["max_tokens"] = 1 + i % 5
        prompt = torch.tensor([row["prompt"]])
        y = m.forward(Batch(m.layout, prompt, [0], [0], prefill=True))
        ids = [m.top1(y[:, -1:]).item()]
        while len(ids) < row["max_tokens"]:
            pos = prompt.size(1) + len(ids) - 1
            x = torch.tensor([[ids[-1]]])
            ids.append(m.top1(m.forward(Batch(m.layout, x, [0], [pos]))).item())
        samples.append({"ids": ids})

    # Simulate the graph with its actual one-step input staging and page lookup.
    def graph(model, n):
        with patch.object(model.layout, "draft", 0):
            stage = DecodeInputs(model.layout, n, 1, True)
            stage.build(model.layout)

        def replay(b):
            with patch.object(model.layout, "draft", 0):
                bound = stage.build(model.layout)
            bound.rows, bound.starts, bound.lengths = b.rows, b.starts, b.lengths
            assert bound.accepted is None
            y = model.forward(bound)
            return y, model.top1(y)

        return NS(inputs=stage, replay=replay)

    packets = []

    def broadcast(t, src):
        if m.rank == 0:
            packets.append(t.clone())
        else:
            t.copy_(packets[0])

    monkeypatch.setattr(teacher.dist, "broadcast", broadcast)
    monkeypatch.setattr(teacher, "single", graph)
    monkeypatch.setattr(Runner, "decode", lambda *a: pytest.fail("verify path used"))
    before = m.layout.blocks.clone()
    report = teacher.audit(m, rows, shapes, samples)
    assert report["matching_requests"] == 24 and report["mismatches"] == 0
    assert report["positions"] == sum(len(s["ids"]) for s in samples)
    assert torch.equal(before, m.layout.blocks)
    capsys.readouterr()
    m.rank = 1
    assert teacher.audit(m, rows, None, None) == report
    assert not capsys.readouterr().out
