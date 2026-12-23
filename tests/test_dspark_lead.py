"""Validate attribution before next-iteration packets take over the slot."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.dspark_lead import LeadAudit


def test_mixed_history_and_neural_leads():
    runner = SimpleNamespace(
        model=SimpleNamespace(expand=True, dspark=SimpleNamespace(ids=torch.tensor([5, 6]))),
        lookup=SimpleNamespace(leads=[7, 0, 0, 0]),
    )

    def stage(rows, width):
        runner.lookup.leads[:] = [0, 7, 7, 7]

    def decode(rows, width):
        runner._extend(rows, width)
        runner.lookup.leads[:] = [7, 0, 0, 0]
        return [[1], [6], [5, 1], [2]]

    runner._extend = stage
    runner.decode = decode
    audit = LeadAudit(runner)
    assert runner.decode([0, 1, 3, 2], width=8) == [[1], [6], [5, 1], [2]]
    assert audit.counts == {
        "calls": 1,
        "history_rows": 1,
        "history_miss": 1,
        "neural_rows": 3,
        "neural_miss": 2,
        "outside_vocabulary": 1,
    }


def test_fixed_neural_packet():
    runner = SimpleNamespace(
        model=SimpleNamespace(expand=False, dspark=SimpleNamespace(ids=torch.tensor([8]))),
        lookup=None,
        decode=lambda rows: [[8], [8, 17]],
    )
    audit = LeadAudit(runner)
    runner.decode([0, 1])
    assert audit.counts == {"calls": 1, "neural_rows": 2, "neural_miss": 1}


def test_replay_lead_accounting():
    results = Path(__file__).resolve().parents[1] / "results"
    http = json.loads((results / "0.1.34.json").read_bytes())["cases"]
    replay = json.loads((results / "0.1.34-lead.json").read_bytes())["record"]
    assert sorted((r["case"], r["factor"]) for r in replay) == [
        ("S2", 1.0),
        ("S4", 1.0),
        ("S5", 0.8),
        ("S5", 1.0),
        ("S5", 1.2),
    ]
    for row in replay:
        ref = http[row["case"]]
        assert row["input_sha256"] == ref["data_sha256"]
        assert row["outputs"]["all"]["emitted"] == ref["candidate"]["output_tokens"]
        c = row["counts"]
        batches = row["decode_by_batch"]
        assert c["calls"] == sum(b["calls"] for b in batches.values())
        active = sum(int(k) * b["calls"] for k, b in batches.items())
        assert active == c["neural_rows"] + c.get("history_rows", 0)
        assert 0 <= c["outside_vocabulary"] <= c["neural_miss"] <= c["neural_rows"]
        assert 0 <= c.get("history_miss", 0) <= c.get("history_rows", 0)
