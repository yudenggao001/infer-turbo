"""Reconcile HTTP latency and throughput offline. No model or client is started."""

import argparse
import json
import math
from pathlib import Path

from qwen_engine.bench import CASES, history, history_round, read_inputs, require, summarize


def aggregate(rounds):
    """Use pooled sums for every quantity, even when the two arms have different round counts."""
    rows = [s for r in rounds for s in r["samples"]]
    seconds = sum(r["wall_s"] for r in rounds)
    total = sum(s["output_tokens"] for s in rows)
    first = sum(s["ttft_ms"] for s in rows) / 1000
    last = sum(s["last_ms"] for s in rows) / 1000
    gaps = total - len(rows)
    # A one-token request has no post-first interval in the TPOT definition.
    post_ms = sum(s["last_ms"] - s["ttft_ms"] for s in rows if s["output_tokens"] > 1)
    require(rows and 0 < seconds < math.inf and 0 < last < math.inf, "Empty timing interval")
    return {
        "rounds": len(rounds),
        "requests": len(rows),
        "output_tokens": total,
        "mean_tokens_per_request": total / len(rows),
        "wall_s_per_round": seconds / len(rounds),
        "mean_ttft_s": first / len(rows),
        "mean_after_first_s": (last - first) / len(rows),
        "mean_to_last_s": last / len(rows),
        "avg_inflight_to_last": last / seconds,
        "token_weighted_tpot_ms": post_ms / gaps if gaps else None,
        "throughput": total / seconds,
    }


def reconcile(old, new):
    base, trial = aggregate(old), aggregate(new)
    elapsed = base["mean_to_last_s"] / trial["mean_to_last_s"]
    load = trial["avg_inflight_to_last"] / base["avg_inflight_to_last"]
    length = trial["mean_tokens_per_request"] / base["mean_tokens_per_request"]
    return {
        "baseline": base,
        "candidate": trial,
        "mean_to_last_speedup": elapsed,
        "inflight_ratio": load,
        "output_length_ratio": length,
        "throughput_speedup": elapsed * load * length,
    }


def report(root, inputs, candidate):
    # Run the same fingerprint, completeness, config and order checks as the official report.
    checked = history(root, inputs, candidate)
    out = {}
    for name, result in checked["cases"].items():
        digest, rows = read_inputs(inputs, name)
        old = [
            history_round(
                root / arm,
                name,
                digest,
                rows,
                checked["baseline_client_sha256"],
                checked["suite_sha256"],
            )
            for arm in ("off1", "off2")
        ]
        require(summarize(name, old) == result["baseline"], "History changed during analysis")
        d = reconcile(old, candidate["cases"][name]["rounds"])
        require(
            math.isclose(d["throughput_speedup"], result["speedup_vs_history"], rel_tol=1e-12),
            f"{name}: inconsistent throughput ratio",
        )
        out[name] = {"concurrency": CASES[name].concurrency, **d}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "inputs", "candidate", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    data = report(args.history, args.inputs, json.loads(args.candidate.read_bytes()))
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
