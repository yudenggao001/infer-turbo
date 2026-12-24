"""Reconcile the release profiles and synchronized trials with the frozen input set."""

import json
from collections import Counter
from pathlib import Path

import pytest

from tools.evaluation.profile_routes import select

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def test_route_controls_and_replay_arms():
    for k, threshold in {"S2": "7", "S4": "6", "S5": "8"}.items():
        pure, fixed, candidate = [
            select(ROOT, k, arm)["env"] for arm in ("pure", "fixed", "candidate")
        ]
        assert not {"QWEN_DSPARK_ROUTE", "QWEN_DSPARK_LEAD"}.intersection(pure)
        assert candidate.pop("QWEN_DSPARK_ROUTE") == threshold
        assert fixed.pop("QWEN_DSPARK_LEAD") == "2"
        assert candidate == fixed
        assert candidate["QWEN_MTP_PREFILL_KV"] == "1"
    for k in ("S1", "S3"):
        assert select(ROOT, k, "pure") == select(ROOT, k, "candidate")
        with pytest.raises(ValueError, match="calibration"):
            select(ROOT, k, "fixed")


def test_classify_all_trials_and_exclude_zero_dispatch():
    archive = read("0.1.31")["cases"]
    trials = read("0.1.35-trials")["results"]
    assert len({(x["case"], x["trial"]) for x in trials}) == len(trials)
    assert Counter(x["kind"] for x in trials) == {
        "pure": 14,
        "fixed": 22,
        "dynamic": 32,
        "no_dspark": 2,
    }
    for trial in trials:
        assert trial["input_sha256"] == archive[trial["case"]]["data_sha256"]
        assert trial["tok_s"] == pytest.approx(1000 * trial["emitted"] / trial["wall_ms"])
        assert 0 <= trial["miss"] <= trial["rows"] <= trial["verified"]
        assert 0 < trial["prefill_ms"] < trial["wall_ms"]
        dispatch = trial["dispatch"]
        if dispatch is not None:
            assert sum(dispatch.values()) == trial["calls"]
            assert trial["kind"] == ("dynamic" if dispatch["dspark"] else "no_dspark")
