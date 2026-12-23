"""Check DSpark full-run accuracy before timing any workload."""

import argparse
import json
from pathlib import Path
from statistics import mean


def evaluate(gsm, lb, baseline):
    ref_g = baseline["gsm8k"]
    ref_l = baseline["longbench_v1"]
    if not (
        gsm["count"] == ref_g["count"] == 1319
        and gsm["data_sha256"] == ref_g["data_sha256"]
        and gsm["input_tokens"] == ref_g["input_tokens"]
        and gsm["truncated"] == ref_g["truncated"] == 0
        and 0 <= gsm["correct"] <= gsm["count"]
        and lb["count"] == ref_l["count"] == 4750
        and lb["sha256"] == ref_l["sha256"]
        and lb["extraction"] == ref_l["extraction"] == "leading-think-v1"
        and lb["input_tokens"] == ref_l["input_tokens"]
        and lb["truncated"] == ref_l["truncated"] == 0
        and lb["tasks"].keys() == ref_l["tasks"].keys()
        and len(lb["tasks"]) == 21
        and all(
            all(entry[f] == ref_l["tasks"][name][f] for f in ("count", "metric", "cap"))
            and 0 <= entry["score"] <= 100
            for name, entry in lb["tasks"].items()
        )
        and round(mean(entry["score"] for entry in lb["tasks"].values()), 4) == lb["macro"]
    ):
        raise ValueError("Incompatible GSM8K or LongBench results")
    minimum = ref_g["correct"] - gsm["count"] // 200
    required = round(ref_l["macro"] - 0.5, 4)
    return {
        "allowed_drop_gsm_pp": 0.5,
        "allowed_drop_lb_points": 0.5,
        "minimum_correct": minimum,
        "minimum_macro": required,
        "delta_gsm_pp": round(100 * (gsm["correct"] - ref_g["correct"]) / gsm["count"], 6),
        "delta_lb_points": round(lb["macro"] - ref_l["macro"], 4),
        "passed": gsm["correct"] >= minimum and lb["macro"] >= required,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gsm", type=Path)
    parser.add_argument("lb", type=Path)
    ref = Path(__file__).resolve().parents[2] / "results/0.1.31-native-full-comparison.json"
    parser.add_argument("--reference", type=Path, default=ref)
    args = parser.parse_args()
    result = evaluate(
        json.loads(args.gsm.read_bytes()),
        json.loads(args.lb.read_bytes()),
        json.loads(args.reference.read_bytes())["native"],
    )
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)
