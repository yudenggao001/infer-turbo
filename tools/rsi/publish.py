"""Publish a complete, precision-gated device run. No service is started here."""

import argparse
from pathlib import Path

from qwen_engine.bench import CASES, require, summarize

from .policy import (
    CONFIG,
    FULL,
    MTP,
    NATIVE,
    RESULTS,
    TIMES,
    archive,
    check_prefix,
    decide,
    digest,
    quality,
    read,
    save,
    verify,
)


def validate_trace(k, t):
    c = t["counts"]
    routes = ("mtp", "dspark", "history")
    require(
        t["case"] == k
        and t["input_sha256"] == NATIVE[k]["data_sha256"]
        and t["requests"] == CASES[k].requests
        and t["concurrency"] == CASES[k].concurrency
        and c["calls"] == sum(c.get("decode_" + p, 0) for p in routes)
        and c.get("decode_dspark", 0) > 0
        and c.get("dspark_emitted", 0) > 0,
        f"{k}: no DSpark traffic or invalid route counts",
    )
    emitted = sum(c.get(p + "_emitted", 0) for p in routes) + c["corrections"] + t["requests"]
    require(emitted == t["outputs"]["all"]["emitted"], f"{k}: inconsistent emissions")
    if "compact_dispatches" in c:
        require(
            0 < c["compact_context_rows"] <= c["compact_target_rows"] <= t["prefill"]["tokens"]
            and c["compact_dispatches"] <= t["prefill"]["calls"],
            f"{k}: invalid projection count",
        )
    for p in routes:
        require(
            0 <= c.get(p + "_emitted", 0) <= c.get(p + "_verified", 0) <= c.get(p + "_proposed", 0),
            f"{k}: invalid {p} production",
        )
    return "dynamic" if c.get("decode_mtp") else "dspark"


def publish(folder, version, out):
    evidence = RESULTS / f"{version}-full-accuracy.json"
    a = read(evidence)
    meta = read(folder / "identity.json")
    verdict = read(folder / "decision.json")
    require(
        meta == verdict["identity"]
        and a["version"] == version
        and meta["wheel_sha256"] == a["wheel_sha256"]
        and meta["evidence_sha256"] == digest(evidence),
        "wrong evidence, version or wheel",
    )
    check_prefix(a["same_prefix"])
    q = quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
    require(
        q["passed"]
        and q == verdict["quality"]
        and a["reconstructed_inputs"] == FULL["checks"]["inputs"],
        "missing matching accuracy",
    )
    cfg = dict(CONFIG, rounds=meta["rounds"], client_sha256=meta["client_sha256"])
    anchor = read(RESULTS / f"{MTP}.json")
    doc = {
        k: anchor[k]
        for k in (
            "mode",
            "baseline_config",
            "baseline_rounds",
            "baseline_client_sha256",
            "suite_sha256",
        )
    }
    doc.update(
        candidate_config=cfg,
        version=version,
        draft="dspark-step3660",
        accuracy=evidence.name,
        archive=MTP + ".json",
        archive_sha256=digest(RESULTS / (MTP + ".json")),
        wheel_sha256=meta["wheel_sha256"],
        speculative_tokens=dict.fromkeys(CASES, 7),
        cases={},
    )
    profiles = {}
    metrics = {}
    best = archive(MTP)
    for k in CASES:
        src = folder / f"{k}.json"
        raw = read(src)
        require(
            list(raw["cases"]) == [k]
            and raw["config"]["model"].startswith("qi-")
            and dict(raw["config"], model=CONFIG["model"]) == cfg,
            "wrong HTTP client or mixed cases",
        )
        case = raw["cases"][k]
        x = summarize(k, case["rounds"])
        metrics[k] = verify(k, dict(case, candidate=x), cfg)
        path = folder / f"routecandidate{k}.1.0.json"
        t = read(path)
        mode = validate_trace(k, t)
        profiles[k] = dict(t, route=mode, run_sha256=digest(path))
        base = NATIVE[k]["baseline"]
        row = {
            "baseline": base,
            "mtp_0_1_31": best[k],
            "candidate": x,
            "data_sha256": case["data_sha256"],
            "target_2x_tok_s": 2 * base["tok_s"],
            "run_sha256": digest(src),
            "route": mode,
        }
        for label, ref in (("history", base), ("mtp", best[k])):
            row["speedup_vs_" + label] = x["tok_s"] / ref["tok_s"]
            row["latency_vs_" + label] = {
                s + "_reduction_pct": 100 * (1 - x[s] / ref[s]) for s in TIMES
            }
        doc["cases"][k] = row
    decision = decide(q, lambda: metrics, best, "dspark")
    require(
        dict(decision, identity=meta) == verdict, "computed metrics differ from the device record"
    )
    doc["faster_than_mtp"] = decision["faster"]
    doc["throughput_goal_met"] = len(decision["faster"]) == len(CASES)
    doc["latency_regressions_vs_mtp"] = decision["latency_regressions"]
    doc["review"] = decision["guards"]
    out.mkdir(exist_ok=True, parents=True)
    save(
        out / f"{version}-profiling.json",
        {
            "version": version,
            "protocol": "synchronized replay only",
            "identity": meta,
            "cases": profiles,
        },
    )
    save(out / f"{version}.json", doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("version")
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    print(publish(args.folder, args.version, args.out)["faster_than_mtp"])
