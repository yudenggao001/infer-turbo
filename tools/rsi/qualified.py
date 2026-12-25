"""Profile and time the exact artifact whose accuracy and prefix audits passed."""

import argparse
import os
from pathlib import Path
from zipfile import ZipFile

from qwen_engine.bench import CASES, read_inputs, require

from .device import check_artifact, command, server
from .policy import (
    CONFIG,
    MTP,
    NATIVE,
    RESULTS,
    ROOT,
    archive,
    decide,
    digest,
    fresh_case,
    quality,
    read,
    save,
)
from .publish import validate_trace


def qualify(args):
    record = read(args.evidence)
    checked = read(
        args.evidence.with_name(record["version"] + "-checks.json")
        if record["version"] != "0.1.35"
        else RESULTS / "0.1.35-checks.json"
    )
    check_artifact(args.wheel, checked)
    for key in ("version", "engine_commit", "wheel_sha256", "same_prefix"):
        require(record[key] == checked[key], f"wrong {key}")
    require(
        record["reconstructed_inputs"]
        == read(RESULTS / "0.1.31-native-full-comparison.json")["checks"]["inputs"],
        "incorrect replay inputs",
    )
    require(record["dspark"]["gsm8k"] == checked["gsm8k"], "unmatched GSM8K")
    acc = quality(record["dspark"]["gsm8k"], record["dspark"]["longbench_v1"])
    require(acc["passed"] and acc == record["gate"], "accuracy gate failed")
    for path, key in (
        (args.model / "tokenizer.json", "tokenizer_sha256"),
        (args.model / "config.json", "target_config_sha256"),
        (args.model / "quant_model_weights.safetensors.index.json", "target_index_sha256"),
        (args.dspark / "model.safetensors", "draft_sha256"),
        (args.dspark / "config.json", "draft_config_sha256"),
    ):
        require(digest(path) == record["checkpoints"][key], f"wrong weight file {path.name}")
    with ZipFile(args.wheel) as z:
        for path in z.namelist():
            if path.startswith("qwen_engine/") and not path.endswith("/"):
                require(
                    z.read(path) == (args.runtime / path).read_bytes(), f"runtime mismatch {path}"
                )
    ids = {}
    for k in CASES:
        sha, rows = read_inputs(args.inputs, k)
        require(sha == NATIVE[k]["data_sha256"], f"{k} input mismatch")
        ids[k] = [r["id"] for r in rows]
    return acc, ids


def run(args):
    acc, ids = qualify(args)
    plan = {k: str(getattr(args, k).resolve()) for k in ("inputs", "model", "dspark")}
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    target = args.runtime.resolve()
    meta = {
        "wheel_sha256": digest(args.wheel),
        "evidence_sha256": digest(args.evidence),
        "client_sha256": digest(ROOT / "qwen_engine/bench.py"),
        "rounds": args.rounds,
    }
    if (root / "identity.json").exists():
        require(read(root / "identity.json") == meta, "use a new output directory")
    else:
        save(root / "identity.json", meta)
    print("QUALIFIED", acc, flush=True)
    for k in args.cases:
        if args.step == "profile":
            dst = root / f"routecandidate{k}.1.0.json"
            if not dst.exists():
                print("PROFILING", k, flush=True)
                command(
                    [
                        str(ROOT / "tools/evaluation/profile_routes.py"),
                        "--case",
                        k,
                        "--arm",
                        "candidate" if read(args.evidence)["version"] == "0.1.35" else "installed",
                        "--model",
                        plan["model"],
                        "--dspark",
                        plan["dspark"],
                        "--inputs",
                        plan["inputs"],
                        "--output",
                        str(root),
                    ],
                    root / f"{k}.profile.log",
                    root,
                    dict(os.environ, PYTHONPATH=str(target)),
                    5400,
                )
            trace = read(dst)
            validate_trace(k, trace)
            print("PROFILE", k, trace["counts"], flush=True)
            continue
        dest = root / f"{k}.json"
        if not dest.exists():
            print("START", k, flush=True)
            with server(plan, target, root, k, k) as env:
                print("TIMING", k, flush=True)
                command(
                    [
                        "-m",
                        "qwen_engine.bench",
                        "run",
                        "--inputs",
                        plan["inputs"],
                        "--url",
                        env["URL"],
                        "--model",
                        env["SERVED_NAME"],
                        "--hardware",
                        "910B4",
                        "--tp",
                        "4",
                        "--checkpoint",
                        CONFIG["checkpoint"],
                        "--tokenizer",
                        plan["model"],
                        "--rounds",
                        str(args.rounds),
                        "--cases",
                        k,
                        "--output",
                        str(dest),
                    ],
                    root / f"{k}.client.log",
                    ROOT,
                    env,
                    5400,
                )
                require(read(dest)["config"]["model"] == env["SERVED_NAME"], "stale result")
        print("HTTP", k, metric(k, dest, ids, meta), flush=True)
    if args.step == "http" and all((root / f"{k}.json").exists() for k in CASES):
        metrics = {k: metric(k, root / f"{k}.json", ids, meta) for k in CASES}
        result = decide(acc, lambda: metrics, archive(MTP), "dspark")
        save(root / "decision.json", dict(result, identity=meta))
        print(result["status"], result["next"])


def metric(k, dest, ids, meta):
    raw = read(dest)
    require(raw["config"]["model"].startswith("qi-"), "invalid service alias")
    raw["config"]["model"] = CONFIG["model"]
    return fresh_case(k, raw, ids[k], meta["client_sha256"], meta["rounds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("wheel", "evidence", "runtime", "inputs", "model", "dspark", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=["S5", "S2", "S4", "S3", "S1"])
    p.add_argument("--step", choices=["http", "profile"], required=True)
    p.add_argument("--rounds", type=int, default=1)
    options = p.parse_args()
    require(
        options.rounds > 0 and len(set(options.cases)) == len(options.cases), "bad cases or rounds"
    )
    run(options)
