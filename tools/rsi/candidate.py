"""Reproducible 910B4 gates and independent timings for a new DSpark wheel."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

from qwen_engine.bench import require

from . import partition, qualified
from .device import command, preflight, server
from .policy import FULL, RESULTS, ROOT, check_prefix, digest, quality, read, save
from .reconcile import records, verify_inputs


def prefix_line(log, k):
    rows = [
        json.loads(line[6:]) for line in log.read_text().splitlines() if line.startswith("AUDIT ")
    ]
    require(
        len(rows) == 1
        and rows[0]["case"] == k
        and rows[0]["mismatches"] == 0
        and rows[0]["positions"] > 0
        and rows[0]["offset"] == 0,
        f"prefix mismatch: {k}",
    )
    return rows[0]


def start_run(args, folder):
    folder.mkdir(exist_ok=True, parents=True)
    plan = {k: str(getattr(args, k).resolve()) for k in ("model", "data", "dspark", "inputs")}
    preflight(plan)
    args.runtime = folder / "runtime"
    meta = {
        "wheel_sha256": digest(args.wheel),
        "engine_commit": args.source,
        "plan": plan,
        "predict_sha256": digest(ROOT / "tools/evaluation/predict.py"),
        "score_sha256": digest(ROOT / "tools/evaluation/score.py"),
    }
    score = (ROOT / "tools/evaluation/score.py").read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(score).hexdigest() == FULL["checks"]["scoring_sha256"],
        "scorer differs from archived reference",
    )
    stamp = folder / "run.json"
    if stamp.exists():
        require(read(stamp) == meta, "use an empty folder for a new artifact")
    else:
        save(stamp, meta)
    if not args.runtime.exists():
        command(
            [
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--target",
                str(args.runtime),
                str(args.wheel.resolve()),
            ],
            folder / "install.log",
            folder,
            os.environ,
            600,
        )
    with ZipFile(args.wheel) as z:
        for path in z.namelist():
            if path.startswith("qwen_engine/") and not path.endswith("/"):
                require(
                    (args.runtime / path).read_bytes() == z.read(path),
                    "modified wheel installation",
                )
    cfg = args.runtime / "qwen_engine/_ascend/dspark.json"
    require(read(cfg) == read(ROOT / "profiles/910b4-tp4-dspark.json"), "profile mismatch")
    return plan, meta, read(cfg)["version"], digest(cfg)


def prefix(args, folder, k):
    log = folder / f"{k}.prefix.log"
    if not log.exists():
        print("PREFIX", k, flush=True)
        command(
            [
                str(ROOT / "tools/evaluation/profile_routes.py"),
                "--case",
                k,
                "--arm",
                "installed",
                "--prefix",
                "--inputs",
                str(args.inputs.resolve()),
                "--model",
                str(args.model.resolve()),
                "--dspark",
                str(args.dspark.resolve()),
                "--output",
                str(folder),
            ],
            log,
            folder,
            dict(os.environ, PYTHONPATH=str(args.runtime)),
            5400,
        )
    return prefix_line(log, k)


def full(plan, target, folder, mode):
    from tokenizers import Tokenizer

    case = "S3" if mode == "gsm" else "S4"
    path = folder / mode
    path.mkdir(exist_ok=True)
    for name in ["test.jsonl", *FULL["native"]["longbench_v1"]["sha256"]]:
        f = path / name
        source = Path(plan["data"]) / name
        if not f.exists():
            f.symlink_to(source)
        require(f.resolve() == source, "unexpected evaluation dataset")
    pred = path / (mode + ".pred.jsonl")
    expected = FULL["checks"]["inputs"][mode]["count"]
    if not pred.exists() or len(pred.read_bytes().splitlines()) < expected:
        n = len(list(folder.glob(mode + ".*.server.log")))
        print("ACCURACY", case, mode, "attempt", n, flush=True)
        with server(plan, target, folder, case, f"{mode}.{n}") as env:
            command(
                ["-u", str(ROOT / "tools/evaluation/predict.py"), mode],
                path / f"predict{n}.log",
                path,
                env,
                28800,
            )
    summary = path / f"{mode}.summary.json"
    if not summary.exists():
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join([str(ROOT), str(Path(plan["data"]) / "metricsdeps")]),
        )
        n = len(list(path.glob("score*.log")))
        command(
            [str(ROOT / "tools/evaluation/score.py"), mode], path / f"score{n}.log", path, env, 3600
        )
    score = read(summary)
    actual = records(pred, score)
    tok = Tokenizer.from_file(str(Path(plan["model"]) / "tokenizer.json"))
    previous = Path.cwd()
    try:
        os.chdir(path)
        ids = verify_inputs(mode, tok, actual)
    finally:
        os.chdir(previous)
    print("SCORED", case, score.get("correct", score.get("macro")), flush=True)
    return score, ids


def run(args):
    folder = args.out.resolve()
    plan, meta, version, cfg_hash = start_run(args, folder)
    audit = {k: prefix(args, folder, k) for k in ("S4", "S5", "S2", "S3", "S1")}
    count = check_prefix(audit)
    require(count == 7132, "expected full prefix matrix")
    print("PREFIX OK", count, flush=True)
    save(folder / "prefix.json", {"identity": partition.identity(meta), "same_prefix": audit})
    args.evidence = folder / f"{version}-full-accuracy.json"
    if not args.evidence.exists():
        scores, inputs = {}, {}
        for mode, key in (("gsm", "gsm8k"), ("lb", "longbench_v1")):
            if mode == "lb" and args.partition:
                partition.collect(folder, args.runtime, plan)
            scores[key], inputs[mode] = full(plan, args.runtime, folder, mode)
        gate = quality(scores["gsm8k"], scores["longbench_v1"])
        identity = {
            "version": version,
            "engine_commit": args.source,
            "wheel_sha256": meta["wheel_sha256"],
            "profile_sha256": cfg_hash,
            "same_prefix": audit,
        }
        save(folder / f"{version}-checks.json", dict(identity, gsm8k=scores["gsm8k"]))
        save(
            args.evidence,
            dict(
                identity,
                model=FULL["model"],
                hardware=FULL["hardware"],
                protocol=FULL["protocol"],
                scope="fresh full 910B4 TP4 S3 and S4",
                longbench_partitions=read(folder / "partitions.json") if args.partition else None,
                checkpoints=read(RESULTS / "0.1.35-full-accuracy.json")["checkpoints"],
                scoring_sha256=meta["score_sha256"],
                predict_sha256=meta["predict_sha256"],
                reconstructed_inputs=inputs,
                dspark=scores,
                gate=gate,
            ),
        )
    result = read(args.evidence)
    print("GATE", result["gate"], flush=True)
    require(
        result["same_prefix"] == audit
        and quality(result["dspark"]["gsm8k"], result["dspark"]["longbench_v1"])["passed"],
        "do not benchmark rejected candidates",
    )
    args.out = folder / "measure"
    args.cases = ["S4", "S5", "S2", "S3", "S1"]
    for args.step in ("profile", "http"):
        qualified.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "data", "dspark", "wheel", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--source", required=True, help="Candidate source revision or source archive SHA256"
    )
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument(
        "--partition",
        action="store_true",
        help="Run the second S4 partition and verify the first before scoring",
    )
    options = p.parse_args()
    require(options.rounds > 0, "nonpositive rounds")
    run(options)
