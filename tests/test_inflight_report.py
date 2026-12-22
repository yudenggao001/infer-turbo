import pytest

from tools.inflight_report import aggregate, reconcile


def sample(n, first, last):
    return {"output_tokens": n, "ttft_ms": first, "last_ms": last}


def test_weighted_tpot_and_inflight():
    rows = [sample(1, 50, 50), sample(2, 100, 200), sample(10, 110, 200)]
    out = aggregate([{"wall_s": 0.25, "samples": rows}])
    assert out["token_weighted_tpot_ms"] == pytest.approx(19)
    assert out["avg_inflight_to_last"] == pytest.approx(1.8)
    assert out["mean_to_last_s"] == pytest.approx(0.15)
    assert out["throughput"] == 52


def test_reconcile_ragged_different_rounds():
    old = [
        {"wall_s": 1.0, "samples": [sample(3, 250, 500), sample(7, 200, 800)]},
        {"wall_s": 2.0, "samples": [sample(5, 300, 600), sample(3, 500, 1400)]},
    ]
    new = [{"wall_s": 0.5, "samples": [sample(5, 75, 100), sample(2, 200, 400)]}]
    r = reconcile(old, new)
    assert r["baseline"]["wall_s_per_round"] == 1.5
    assert r["mean_to_last_speedup"] == pytest.approx(3.3)
    assert r["inflight_ratio"] == pytest.approx(1 / 1.1)
    assert r["output_length_ratio"] == pytest.approx(3.5 / 4.5)
    assert r["throughput_speedup"] == pytest.approx(14 / 6)
    assert "samples" not in r["candidate"]


def test_single_token_requests():
    out = aggregate([{"wall_s": 0.2, "samples": [sample(1, 40, 40)]}])
    assert out["token_weighted_tpot_ms"] is None
    assert out["mean_after_first_s"] == 0
