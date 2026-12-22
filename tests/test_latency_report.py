import json

import pytest

from tools.latency_report import METRICS, improvement, report, rows


def test_latency_ratios():
    assert improvement(40, 10) == (75, 4)
    assert improvement(10, 20) == (-100, 0.5)
    assert improvement(5, 0) == (100, None)
    for pair in ((None, 8), (0, 7), (8, None)):
        assert improvement(*pair) == (None, None)
    for x in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            improvement(2, x)


def test_reports(tmp_path):
    series = dict(
        requests=8,
        output_tokens=80,
        quality_pct=None,
        repetitive=0,
        tok_s=100,
        **dict.fromkeys(METRICS, 8),
    )
    doc = {
        "mode": "historical_reference_only",
        "baseline_rounds": 2,
        "baseline_config": {"checkpoint": "Qwen3.6-27B-W8A8", "tp": 4, "hardware": "910B4"},
        "suite_sha256": "s",
        "baseline_client_sha256": "x",
        "cases": {
            "S2": {
                "data_sha256": "inputs",
                "baseline": series,
                "candidate": dict(series, ttft_ms=4, p95_tpot_ms=10, tok_s=175),
            }
        },
    }
    for name in ("0.1.9", "0.1.10"):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    (tmp_path / "0.1.9-stream.json").write_text("{}")
    data = list(rows(tmp_path))
    assert [r["version"] for r in data] == ["0.1.10", "0.1.9"]
    assert data[0]["ttft_ms_speedup"] == 2
    assert data[0]["p95_tpot_ms_reduction_pct"] == -25
    assert data[0]["ttft_ms_saved"] == 4
    assert data[0]["p95_tpot_ms_saved"] == -2
    assert data[0]["throughput_speedup"] == 1.75
    text = report(data)
    assert "V2 执行器和 MTP 5 步" in text
    assert "`off` 表示关闭额外加速插件，两轮都启用了 MTP5" in text
    assert "8、4、8、8、1" in text
    assert text.count("| S2 | 8 | 100.00 | 8.00 | 8.00 | 8.00 | 8.00 |") == 1
    assert "100.00 → 175.00 | 1.750×" in text
    for raw, label in (
        (1.99995294468371, "1.999953×"),
        (1.99999999, "1.99999999×"),
        (2, "2.000×"),
        (2.000047, "2.000047×"),
    ):
        rendered = report([dict(data[0], throughput_speedup=raw)])
        assert f"100.00 → 175.00 | {label}" in rendered
    assert "-25.0%" in text and "50.0%" in text and "S1 |" not in text
    archive = tmp_path / "vllm-ascend-0.30.0-mtp5.json"
    frozen = json.loads(json.dumps(doc))
    frozen["baseline_config"]["vllm_ascend"] = "0.30.0"
    del frozen["cases"]["S2"]["candidate"]
    archive.write_text(json.dumps(frozen))
    assert list(rows(tmp_path)) == data
    series["ttft_ms"] = 4
    (tmp_path / "0.1.11.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="reference changed"):
        list(rows(tmp_path))
    # Catch the case where all compared versions drift in the same way.
    for name in ("0.1.9", "0.1.10"):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="reference changed"):
        list(rows(tmp_path))
