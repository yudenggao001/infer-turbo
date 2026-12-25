"""Choose an unqualified candidate from parent-controlled development replays."""

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median

from qwen_engine.bench import require

from .policy import RESULTS, ROOT, digest, read, save
from .publish import validate_trace
from .screen import proposals


def summarize(k, label, t, delta):
    validate_trace(k, t)
    out = t["outputs"]["all"]
    ms = t["synchronized_wall_ms"]
    c = t["counts"]
    return {
        "case": k,
        "trial": label,
        "env": delta,
        "input_sha256": t["input_sha256"],
        "wall_ms": ms,
        "prefill_ms": t["prefill"]["ms"],
        "emitted": out["emitted"],
        "tok_s": out["emitted"] * 1000 / ms,
        "ttft_ms": out["ttft_ms"],
        "tpot_ms": out["tpot_ms"],
        "dispatch": {name: c.get("decode_" + name, 0) for name in ("mtp", "dspark", "history")},
        "calls": c["calls"],
        "dspark_proposed": c["dspark_proposed"],
        "dspark_verified": c["dspark_verified"],
        "dspark_emitted": c["dspark_emitted"],
        "compact_dispatches": c.get("compact_dispatches"),
        "compact_context_rows": c.get("compact_context_rows"),
        "compact_target_rows": c.get("compact_target_rows"),
        "verification_widths": {
            str(width): {
                "calls": sum(
                    b.get(f"width_{width}_calls", 0) for b in t["decode_by_batch"].values()
                ),
                "ms": sum(b.get(f"width_{width}_ms", 0) for b in t["decode_by_batch"].values()),
            }
            for width in (8, 16, 32)
            if any(f"width_{width}_calls" in b for b in t["decode_by_batch"].values())
        },
        "rank0": t.get("rank0"),
    }


def choose(rows, expected):
    # Compare elapsed times at fixed output length. A changed natural stop
    # requires separate quality review and is retained in the experiment log.
    by_setting = {}
    for row in rows:
        if row["emitted"] == expected:
            key = tuple(sorted(row["env"].items()))
            by_setting.setdefault(key, []).append(row["wall_ms"])
    require(by_setting, "no matching token volume")
    best = min(by_setting, key=lambda k: median(by_setting[k]))
    return dict(best)


def select(pilot, pace, version, history=None):
    source = ROOT / "docs/evaluation/profiles/910b4-tp4-dspark-0.1.35.json"
    cfg = deepcopy(read(source))
    parent = read(RESULTS / "0.1.35.json")
    traces = read(RESULTS / "0.1.35-profiling.json")["cases"]
    require(
        parent["wheel_sha256"] == read(RESULTS / "0.1.35-full-accuracy.json")["wheel_sha256"],
        "parent evidence missing",
    )
    cfg["version"] = version
    results = []
    selected = {}
    files = {}
    for k in ("S4", "S5"):
        path = pilot / (k + ".probes.json")
        files[path.name] = digest(path)
        doc = read(path)
        require(
            doc["prefix_base"]["mismatches"] == 0 and doc["prefix_base"]["case"] == k,
            "candidate diverged",
        )
        options = proposals(
            k, {"cases": {k: {"gain_vs_best": parent["cases"][k]["speedup_vs_mtp"] - 1}}}, traces[k]
        )
        baseline = cfg["scenarios"][k]["env"]
        baseline["QWEN_DSPARK_COMPACT"] = "1"
        attempts = []
        for label, x in doc["results"].items():
            require(options[label] == x["change"], "proposal changed")
            attempts.append(summarize(k, label, x["trace"], x["change"]))
        if k == "S4":
            for path in sorted(pace.glob("routecandidateS4.*.json")):
                files[path.name] = digest(path)
                t = read(path)
                settings = t["settings"]
                require(
                    set(settings)
                    == {
                        "QWEN_DSPARK_ROUTE",
                        "QWEN_RS_PACKED_PERIOD",
                        "QWEN_RS_ORDER",
                        "QWEN_RS_THREE_MIN",
                    }
                    and settings["QWEN_DSPARK_ROUTE"] in ("6", "7")
                    and settings["QWEN_RS_PACKED_PERIOD"] in ("0", "4", "8")
                    and settings["QWEN_RS_ORDER"] in ("wave", "stagger")
                    and settings["QWEN_RS_THREE_MIN"] in ("10240", "12288"),
                    "unknown packed probe",
                )
                delta = {key: v for key, v in settings.items() if baseline.get(key, "0") != v}
                attempts.append(summarize(k, path.stem.split(".")[-1], t, delta))
            require(
                {"control", "repeat"} <= {x["trial"] for x in attempts},
                "missing bracketing controls",
            )
        if k == "S5" and history:
            for path in sorted(history.glob("routecandidateS5.*.json")):
                files[path.name] = digest(path)
                t = read(path)
                settings = t["settings"]
                require(
                    set(settings)
                    == {
                        "QWEN_LOOKUP_MID",
                        "QWEN_LOOKUP_MID_AFTER",
                        "QWEN_LOOKUP_DIRECT",
                        "QWEN_DSPARK_ROUTE",
                    }
                    and settings["QWEN_LOOKUP_MID"] in ("4", "6", "8")
                    and settings["QWEN_LOOKUP_MID_AFTER"] in ("1", "3")
                    and settings["QWEN_LOOKUP_DIRECT"] in ("8", "10")
                    and settings["QWEN_DSPARK_ROUTE"] in ("8", "-1"),
                    "unknown history probe",
                )
                delta = {key: v for key, v in settings.items() if baseline.get(key, "0") != v}
                attempts.append(summarize(k, path.stem.split(".")[-1], t, delta))
            require(
                {"control", "repeat"} <= {x["trial"] for x in attempts}, "missing history controls"
            )
        results.extend(attempts)
        selected[k] = choose(attempts, traces[k]["outputs"]["all"]["emitted"])
        baseline.update(selected[k])
        cfg["scenarios"][k]["env"] = dict(sorted(baseline.items()))
    return cfg, {
        "version": version,
        "parent": "0.1.35",
        "pilot_wheel_sha256": read(pilot / "run.json")["wheel_sha256"],
        "protocol": "development replay, diagnostic only, no HTTP or accuracy claim",
        "selection": "minimum median wall time for the same number of emitted tokens; compact on in S4/S5",
        "files": files,
        "selected": selected,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("pace", type=Path)
    p.add_argument("--history", type=Path)
    p.add_argument("--version", default="0.1.36")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    profile, record = select(args.pilot, args.pace, args.version, args.history)
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "910b4-tp4-dspark.json", profile)
    save(args.out / (args.version + "-trials.json"), record)
    print(record["selected"])
