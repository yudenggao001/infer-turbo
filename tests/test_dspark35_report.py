"""Reconcile the release profiles and synchronized trials with the frozen input set."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from tools.evaluation.profile_routes import select

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


def test_audits_and_gsm8k():
    checks = read("0.1.35-checks")
    path = ROOT / "docs/evaluation/profiles/910b4-tp4-dspark-0.1.35.json"
    profile = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(profile).hexdigest() == checks["profile_lf_sha256"]
    assert sum(row["positions"] for row in checks["same_prefix"].values()) == 7132
    assert all(row["mismatches"] == 0 for row in checks["same_prefix"].values())
    base = read("0.1.31-native-full-comparison")["native"]["gsm8k"]
    gsm = checks["gsm8k"]
    assert checks["gsm8k_profile"] == "S3"
    assert gsm["count"] == base["count"] == 1319
    assert gsm["truncated"] == base["truncated"] == 0
    assert gsm["data_sha256"] == base["data_sha256"]
    assert round(100 * gsm["correct"] / gsm["count"], 4) == gsm["accuracy_pct"]
    gap = round(100 * (gsm["correct"] - base["correct"]) / gsm["count"], 6)
    assert gap == checks["gsm8k_delta_pp"] and gap >= -0.5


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
