"""Development-only replay after a qualified parent. No HTTP or release verdict."""

import argparse
import os
import subprocess
from pathlib import Path

from qwen_engine.bench import CASES, require

from .candidate import prefix, start_run
from .device import command
from .policy import MTP, ROOT, archive, quality, read, save
from .publish import validate_trace


def proposals(k, parent, ref):
    """One change per edge, selected by phase timing and route observations."""
    validate_trace(k, ref)
    fraction = ref["prefill"]["ms"] / ref["synchronized_wall_ms"]
    require(parent["cases"][k]["gain_vs_best"] < 0.01, "no evidence of a narrow margin")
    result = {"compact": {}}
    if fraction > 0.65 and k == "S4":
        result["parallel"] = {"QWEN_RS_PARALLEL": "1"}
        result["dual"] = {"QWEN_RS_PARALLEL": "1", "QWEN_RS_THREE_MIN": "0"}
        result["late"] = {"QWEN_RS_PARALLEL": "1", "QWEN_MTP_LATE_WINDOW": "2/4096"}
        result["slice"] = {"QWEN_RS_PARALLEL": "1", "QWEN_RS_ORDER": "stagger"}
    if k == "S5" and ref["counts"].get("decode_mtp", 0) > ref["counts"]["calls"] / 2:
        result["wave"] = {"QWEN_RS_ORDER": "wave", "QWEN_RS_PERIOD": "4"}
        result["short"] = {**result["wave"], "QWEN_MTP_LATE_WINDOW": "2/1024"}
        result["fast"] = {**result["wave"], "QWEN_DSPARK_ROUTE": "-1"}
    return result


def rank(t):
    # Only a screening score. Use the parent's fixed token count to avoid
    # rewarding a longer answer. Always require fresh full accuracy on release.
    k = t["case"]
    return archive(MTP)[k]["output_tokens"] * 1000 / t["synchronized_wall_ms"]


def run(args):
    root = args.out.resolve()
    _, meta, _, _ = start_run(args, root)
    a = read(args.parent_evidence)
    d = read(args.parent / "decision.json")
    require(
        d["identity"]["wheel_sha256"] == a["wheel_sha256"]
        and d["quality"] == quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
        and d["quality"]["passed"]
        and set(d["cases"]) == set(CASES),
        "unqualified parent",
    )
    cfg = read(ROOT / "profiles/910b4-tp4-dspark.json")
    for k in args.cases:
        ref = read(args.parent / f"routecandidate{k}.1.0.json")
        audit = prefix(args, root, k)
        options = proposals(k, d, ref)
        results = {}
        for label, change in options.items():
            dst = root / k / label
            dst.mkdir(parents=True, exist_ok=True)
            require(
                cfg["scenarios"][k]["env"]["QWEN_DSPARK_COMPACT"] == "1",
                "missing compact projection",
            )
            save(dst / "change.json", change)
            file = dst / f"routecandidate{k}.1.0.json"
            if not file.exists():
                print("PROBE", k, label, change, flush=True)
                launch = [
                    str(ROOT / "tools/evaluation/profile_routes.py"),
                    "--arm",
                    "installed",
                    "--case",
                    k,
                    "--inputs",
                    str(args.inputs.resolve()),
                    "--model",
                    str(args.model.resolve()),
                    "--dspark",
                    str(args.dspark.resolve()),
                    "--output",
                    str(dst),
                    "--probe",
                    str(dst / "change.json"),
                ]
                try:
                    command(
                        launch,
                        dst / "profile.log",
                        dst,
                        dict(os.environ, PYTHONPATH=str(args.runtime)),
                        1200,
                    )
                except subprocess.CalledProcessError:
                    print("FAILED", k, label, flush=True)
                    continue
            t = read(file)
            route = validate_trace(k, t)
            n = t["outputs"]["all"]["emitted"]
            elapsed = t["synchronized_wall_ms"]
            results[label] = {
                "change": change,
                "route": route,
                "trace": t,
                "tok_s": 1000 * n / elapsed,
                "rank": rank(t),
            }
            print(
                "REPLAY",
                k,
                label,
                round(1000 * n / elapsed, 3),
                round(t["prefill"]["ms"], 2),
                t["counts"]["calls"],
                t["counts"]["decode_dspark"],
                n,
                flush=True,
            )
            save(
                root / (k + ".probes.json"),
                {
                    "prefix_base": audit,
                    "wheel": meta["wheel_sha256"],
                    "protocol": "development only; release requires new full accuracy",
                    "results": results,
                },
            )
        require(results, "no successful probe")
        selected = max(results, key=lambda s: results[s]["rank"])
        print("SELECT", k, selected, results[selected]["change"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "data", "dspark", "wheel", "out", "parent", "parent-evidence"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--cases", nargs="+", choices=("S4", "S5"), default=["S4", "S5"])
    run(p.parse_args())
