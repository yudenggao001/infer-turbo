"""Recheck the published aggregate metrics without access to private prompts."""

import json
from pathlib import Path

import pytest

from tools.evaluation.dspark_gate import evaluate

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_bytes())


@pytest.mark.parametrize("version", ["0.1.33", "0.1.34"])
def test_accuracy_precedes_timing(version):
    evidence = read(version + "-full-accuracy")
    history = read("0.1.31-native-full-comparison")
    measurements = evidence["dspark"]
    gate = evaluate(measurements["gsm8k"], measurements["longbench_v1"], history["native"])
    assert gate == evidence["gate"] and gate["passed"]
    assert evidence["reconstructed_inputs"] == history["checks"]["inputs"]
    assert evidence["scoring_sha256"] == history["checks"]["scoring_sha256"]
    prefix = evidence["same_prefix"]
    assert set(prefix) == {"S1", "S2", "S3", "S4", "S5"}
    assert sum(v["positions"] for v in prefix.values()) == 7132
    assert all(v["mismatches"] == 0 for v in prefix.values())


def test_unchanged_full_evaluation_inputs():
    original = read("0.1.33-full-accuracy")
    update = read("0.1.34-full-accuracy")
    reuse = update["accuracy_reuse"]
    assert reuse["source"] == original["version"]
    assert reuse["changed_profiles"] == ["S1", "S2", "S5"]
    assert set(reuse["unchanged_accuracy_profiles"]) == {"S3", "S4"}
    assert update["checkpoints"] == original["checkpoints"]
    assert update["dspark"] == original["dspark"]
    assert update["wheel_sha256"] != original["wheel_sha256"]


@pytest.mark.parametrize("version", ["0.1.33", "0.1.34"])
def test_latency_and_independent_scenarios(version):
    data = read(version)
    mtp = read("0.1.31")
    prev = read("0.1.32")
    assert data["baseline_rounds"] == 2 and data["candidate_config"]["rounds"] == 1
    assert data["candidate_config"] == prev["candidate_config"] == mtp["candidate_config"]
    assert [data["cases"][f"S{i}"]["candidate"]["requests"] for i in range(1, 6)] == [
        64,
        32,
        64,
        24,
        8,
    ]
    for k, c in data["cases"].items():
        old = mtp["cases"][k]
        assert c["baseline"] == old["baseline"]
        assert c["mtp_0_1_31"] == old["candidate"]
        assert c["dspark_0_1_32"] == prev["cases"][k]["candidate"]
        assert c["data_sha256"] == old["data_sha256"] == prev["cases"][k]["data_sha256"]
        new = c["candidate"]
        assert new["tok_s"] == pytest.approx(new["output_tokens"] / new["wall_s"])
        comparisons = [
            ("history", "baseline"),
            ("mtp", "mtp_0_1_31"),
            ("dspark32", "dspark_0_1_32"),
        ]
        if version == "0.1.34":
            assert c["dspark_0_1_33"] == read("0.1.33")["cases"][k]["candidate"]
            comparisons.append(("dspark33", "dspark_0_1_33"))
        for tag, key in comparisons:
            assert c["speedup_vs_" + tag] == pytest.approx(new["tok_s"] / c[key]["tok_s"])
            for metric in ["ttft_ms", "tpot_ms", "p95_ttft_ms", "p95_tpot_ms"]:
                expected = 100 * (1 - new[metric] / c[key][metric])
                assert c["latency_vs_" + tag][metric + "_reduction_pct"] == pytest.approx(expected)
