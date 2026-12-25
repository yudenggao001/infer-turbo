"""Export per-node comparisons, without mixing restarts with consecutive rounds."""

import argparse
import csv
from pathlib import Path

from qwen_engine.bench import CASES, require

from .policy import MTP, NATIVE, RESULTS, TIMES, archive, quality, read

PRIMARY = {"0.1.35": "131", "0.1.36": "131", "0.1.37": "125"}
SECONDARY = {"0.1.36": "125", "0.1.37": "131"}


def node_rows(v, document, identity):
    """Every workload contributes exactly once to each published panel."""
    first = {k: document["cases"][k]["candidate"] for k in CASES}
    yield PRIMARY[v], "first", first
    confirmation = RESULTS / f"{v}-confirmation.json"
    if confirmation.exists():
        extra = read(confirmation)
        require(extra["identity"] == identity, "primary rerun artifact differs")
        yield (
            PRIMARY[v],
            "with_restarts",
            {k: extra["cases"][k]["pooled"] if k in extra["cases"] else first[k] for k in CASES},
        )
    replica = RESULTS / f"{v}-replica.json"
    if replica.exists():
        other = read(replica)
        require(other["identity"] == identity, "secondary artifact differs")
        alt = {k: other["first"]["cases"][k]["metrics"] for k in CASES}
        yield SECONDARY[v], "first", alt
        yield (
            SECONDARY[v],
            "with_restarts",
            {
                k: other["confirmation"][k]["pooled"] if k in other["confirmation"] else alt[k]
                for k in CASES
            },
        )
    for validation in sorted(RESULTS.glob(f"{v}-validation-*.json")):
        fixed = read(validation)
        require(
            fixed["identity"] == dict(identity, rounds=3)
            and validation.stem == f"{v}-validation-{fixed['node']}",
            "fixed study artifact differs",
        )
        yield (
            fixed["node"],
            "fixed_three",
            {k: fixed["decision"]["cases"][k]["metrics"] for k in CASES},
        )


def rows():
    mtp = archive(MTP)
    for version in PRIMARY:
        if not (RESULTS / f"{version}.json").exists():
            continue
        document = read(RESULTS / f"{version}.json")
        profile = read(RESULTS / f"{version}-profiling.json")
        evidence = read(RESULTS / f"{version}-full-accuracy.json")
        q = quality(evidence["dspark"]["gsm8k"], evidence["dspark"]["longbench_v1"])
        require(
            q["passed"]
            and evidence["wheel_sha256"]
            == document["wheel_sha256"]
            == profile["identity"]["wheel_sha256"],
            "wrong wheel",
        )
        for node, panel, metrics in node_rows(version, document, profile["identity"]):
            for k in CASES:
                x = metrics[k]
                count = x["requests"] // CASES[k].requests
                expected = (
                    3
                    if panel == "fixed_three"
                    or (panel == "with_restarts" and k in ("S2", "S4", "S5"))
                    else 1
                )
                require(
                    count == expected and x["requests"] == count * CASES[k].requests,
                    "different sample counts",
                )
                row = {
                    "version": version,
                    "node": node,
                    "panel": panel,
                    "case": k,
                    "route": document["cases"][k]["route"],
                    "rounds": count,
                    "gsm8k_correct": q["correct"],
                    "gsm8k_pct": q["correct"] * 100 / 1319,
                    "longbench_macro": q["macro"],
                    "requests": x["requests"],
                    "tokens": x["output_tokens"],
                    "wall_s": x["wall_s"],
                    "tok_s": x["tok_s"],
                    **{t: x[t] for t in TIMES},
                }
                for label, ref in (("mtp", mtp[k]), ("native", NATIVE[k]["baseline"])):
                    row[label + "_tok_s"] = ref["tok_s"]
                    row[label + "_speedup"] = x["tok_s"] / ref["tok_s"]
                    row[label + "_gain_pct"] = (x["tok_s"] / ref["tok_s"] - 1) * 100
                    for t in TIMES:
                        row[label + "_" + t] = ref[t]
                        row[label + "_" + t + "_drop_pct"] = (1 - x[t] / ref[t]) * 100
                row["wheel_sha256"] = document["wheel_sha256"]
                yield row


def export(path):
    items = list(rows())
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RESULTS / "rsi-910b4.csv")
    export(p.parse_args().out)
