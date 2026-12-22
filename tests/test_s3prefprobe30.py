"""CPU control tests for the S3 prefill diagnostics."""

import json
from types import SimpleNamespace as NS

import pytest
import torch

from tests import s3prefprobe30 as probe


def test_plans():
    data = [0] * 5
    assert probe.plans(data, 2) == [[0, 1], [2, 3], [4]]
    assert probe.plans(data, 5) == [[0, 1, 2, 3, 4]]
    for n in [0, 6]:
        with pytest.raises(ValueError):
            probe.plans(data, n)


@pytest.mark.parametrize(
    ("lengths", "label"),
    [
        ([48], "singleton_p2p"),
        ([161], "singleton_hccl"),
        ([70, 90], "packed_p2p"),
        ([70, 91], "packed_hccl"),
        ([80, 80], "rectangular_p2p"),
        ([81, 81], "rectangular_hccl"),
    ],
)
def test_thresholds(lengths, label):
    indices = list(range(len(lengths)))
    assert probe.classify(lengths, indices) == label
    assert probe.schedule(lengths, indices) == (lengths if len(set(lengths)) > 1 else None)


def cpu_model():
    ids = torch.arange(32)
    layout = NS(
        device="cpu",
        q4=False,
        pooled=False,
        slots=4,
        draft=7,
        capacity=32,
        steps=ids,
        max_length=32,
        pages=torch.arange(32).reshape(4, 8),
        gdn_fresh=True,
        cos=ids[:, None].float(),
        sin=ids[:, None].float(),
        blocks=ids.reshape(4, 8),
    )

    def f(b):
        return b.ids.unsqueeze(-1).to(torch.bfloat16)

    return NS(
        device="cpu",
        layout=layout,
        rank=0,
        p2p_prefill=True,
        cfg=NS(stop_ids={10}, vocab_size=128),
        graphs={("short", 1, 3): NS(replay=f)},
        forward=f,
        top1=lambda x: x[..., 0].long(),
    )


def dataset():
    return [
        {"prompt": list(range(a, b)), "max_tokens": 4} for a, b in [(0, 3), (1, 4), (0, 5), (3, 9)]
    ]


def test_extract_hidden():
    rows = dataset()
    m = cpu_model()
    x, p = probe.prefill_batches(m, rows, probe.plans(rows, 1))
    y, q = probe.prefill_batches(m, rows, probe.plans(rows, 2))
    assert p == q == [2, 3, 4, 8]
    assert all(
        a.dtype == torch.int16 and a.shape == (len(row["prompt"]), 1) and torch.equal(a, b)
        for a, b, row in zip(x, y, rows, strict=True)
    )
    with pytest.raises(ValueError):
        probe.prefill_batches(m, rows, [[0, 2]])


def test_early_stop_and_cap():
    order = []

    class Driver:
        model = cpu_model()

        def prefill(self, indices, starts, prompts, more):
            assert not any(starts) and not more
            return [[10 if i == 1 else i] for i in indices]

        def decode(self, active):
            order.append(active)
            if len(order) == 1:
                return [[10, 2], [1, 2, 3, 4], [5]]
            return [[1, 10, 3]]

    rows = dataset()
    assert probe.natural(Driver(), rows, probe.plans(rows, 2)) == [
        [0, 10],
        [10],
        [2, 1, 2, 3],
        [3, 5, 1, 10],
    ]
    assert order == [[0, 2, 3], [3]]


def test_word_and_prediction_counts():
    p = [torch.zeros(n, 2, dtype=torch.int16) for n in (2, 3)]
    pred = torch.zeros(2, 4, dtype=torch.long)
    decode = torch.zeros(2, 3, 2, dtype=torch.int16)
    q = [x.clone() for x in p]
    q[0][0, 0] = -32768
    q[0][-1, 1] = -32768
    y = pred.clone()
    y[1, 0] = 2
    y[0, 1:] = 9
    h = decode.clone()
    h[1, 0, 0] = 1
    diff = probe.differences((p, pred, decode), (q, y, h))
    assert diff.tolist() == [[2, 1, 0, 3, 0], [0, 0, 1, 0, 1]]
    totals = probe.aggregate(diff, ["a", "b"], 4)
    assert totals["a"]["next_diff"] == 3
    assert totals["a"]["next_changed_requests"] == 1
    assert totals["all"]["positions"] == 8
    assert totals["all"]["prompt_words_diff"] == 2
    assert totals["all"]["first_diff"] == 1
    with pytest.raises(ValueError):
        probe.differences((p, pred, decode), (q, y[:1], h))


@pytest.mark.parametrize("failure", ["none", "stale", "teacher", "eager", "group_shift"])
def test_group(monkeypatch, failure):
    m = cpu_model()
    rows = dataset()
    seen = []
    expected = [2, 3, 4, 8]

    def seed(m, rows, value):
        m.poison = value
        seen.append(value)

    monkeypatch.setattr(probe, "seed", seed)
    monkeypatch.setattr(probe, "reserve", lambda *args: None)

    def produce(m, rows, plan):
        seq = [[x, x + 1, x + 2] for x in expected]
        if failure == "teacher":
            seq[0][1] += 1
        if failure == "group_shift" and len(plan) == 2:
            seq[0] = [3, 4, 5, 6]
        return seq

    monkeypatch.setattr(probe, "produce", produce)
    monkeypatch.setattr(probe, "quality", lambda *args: {"http_correct": 3})
    before = m.forward

    def forward(b):
        h = before(b).clone()
        if failure == "eager" or failure == "stale" and m.poison < 0:
            h[0, 0, 0] += 1
        if failure == "group_shift" and len(b.rows) > 1 and b.rows[0] == 0:
            h[0, -1, 0] += 1
        return h

    m.forward = forward

    def stage(t, active, starts, counts):
        assert t.shape == (4, 1)
        assert active == list(range(4)) and counts == [1] * 4
        assert [start - starts[0] for start in starts] == [0, 0, 2, 3]
        return t + 1

    graph = NS(inputs=NS(stage=stage), replay=lambda v: (v[..., None].bfloat16(), v))
    monkeypatch.setattr(probe.dist, "all_reduce", lambda *args, **kwargs: None)
    stats, failed = probe.group(m, rows, None, NS(depth=8, width=2), None, graph)
    assert failed == (failure not in ("none", "group_shift"))
    assert seen[:6] == [0.125, -0.125, 0.125, 0.125, 0.125, -0.125]
    assert len(seen) == (7 if failure == "group_shift" else 6)
    assert m.p2p_prefill
    summary = probe.merge([stats, stats])
    assert summary["requests"] == 8 and summary["positions"] == 24
    assert summary["short_graphs"] == 4
    assert summary["grouped"]["http_correct"] == 6
    assert summary["single_teacher_mismatches"] == (4 if failure == "teacher" else 0)
    if failure == "group_shift":
        assert summary["comparisons"]["group_vs_graph"]["all"]["first_diff"] == 2
        assert summary["changes"]["all"]["extra_tokens"] == 2
        assert summary["group_teacher_mismatches"] == 0
    assert 'prompt"' not in json.dumps(summary)


def test_seed_does_not_cross_reservations(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    attn = NS(k=torch.zeros(12, 4), v=torch.zeros(12, 4))
    gdn = NS(history=torch.zeros(4, 3), state=torch.zeros(4, 7))
    model = NS(
        layout=NS(block=128, draft=7, num_blocks=12), layers=[NS(attn=gdn)], predictor=NS(attn=attn)
    )
    probe.seed(model, dataset(), 0.125)
    assert torch.all(attn.k[:4] == 0.125) and torch.all(attn.v[4:] == 0)
    assert torch.all(gdn.history == 0.125) and torch.all(gdn.state == 0.125)
