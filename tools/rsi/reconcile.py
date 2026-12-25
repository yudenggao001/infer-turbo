"""Reconstruct and rescore the two completed 0.1.35 LongBench shards on the data host."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from array import array
from pathlib import Path
from zipfile import ZipFile

from qwen_engine.bench import CASES, require

from .device import check_artifact, preflight
from .policy import FULL, RESULTS, ROOT, digest, quality, read, save


def equivalent(a, b):
    return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")


def records(path, summary):
    require(digest(path) == summary["pred_sha256"], "prediction digest mismatch")
    items = [json.loads(line) for line in path.read_bytes().splitlines()]
    table = {x["id"]: x for x in items}
    require(len(table) == len(items) == summary["count"], "duplicate or missing IDs")
    require(
        all(
            x["length"] == x["raw"]
            and 0 < x["out"] <= x["limit"]
            and x["finish"] in ("length", "stop")
            and 0 < x["ttft_ms"] <= x["last_ms"]
            for x in items
        ),
        "invalid row",
    )
    for key, name in (("length", "input_tokens"), ("out", "output_tokens")):
        require(sum(x[key] for x in items) == summary[name], "token total mismatch")
    return table


def verify_inputs(mode, tok, actual):
    from tools.evaluation.predict import rows

    h = hashlib.sha256()
    total = 0
    for n, (k, i, prompt, limit) in enumerate(rows(mode, tok), 1):
        ids = tok.encode(prompt, add_special_tokens=False).ids
        x = actual[f"{k}:{i}"]
        require(
            len(ids) + limit <= 75808 and len(ids) == x["length"] and x["limit"] == limit,
            "unexpected truncation or length",
        )
        h.update(f"{k}:{i} {limit} {len(ids)}\n".encode())
        h.update(array("I", ids).tobytes())
        total += len(ids)
    obs = {"count": n, "input_tokens": total, "reconstructed_prompt_ids_sha256": h.hexdigest()}
    require(obs == FULL["checks"]["inputs"][mode], "reconstructed token IDs differ")
    return obs


def reconcile(args):
    from tokenizers import Tokenizer

    src, data, out = args.archive.resolve(), args.data.resolve(), args.out.resolve()
    audit = read(RESULTS / "0.1.35-checks.json")
    (wheel,) = (src / "wheels35").glob("*.whl")
    check_artifact(wheel, audit)
    preflight({"model": args.model, "dspark": args.dspark, "inputs": args.inputs, "data": data})
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    for tag in ("aaudit", "baudit", "weights", "gsmrun", "lbarun", "lbbrun", "lbrun"):
        require((src / (tag + ".exit")).read_text().strip() == "0", f"failed stage {tag}")
    with ZipFile(wheel) as z:
        cfg = z.read("qwen_engine/_ascend/dspark.json")
        require(
            hashlib.sha256(cfg).hexdigest() == audit["bundled_profile_sha256"], "profile mismatch"
        )
        for path in z.namelist():
            if path.startswith("qwen_engine/") and not path.endswith("/"):
                require(
                    z.read(path) == (src / "installed" / path).read_bytes(),
                    f"wheel mismatch {path}",
                )
    for name in CASES:
        rows = [
            json.loads(line[6:])
            for line in (src / f"check2{name}.log").read_text().splitlines()
            if line.startswith("AUDIT ")
        ]
        require(
            len(rows) == 1
            and rows[0]["case"] == name
            and all(rows[0][k] == v for k, v in audit["same_prefix"][name].items()),
            "audit mismatch",
        )
    score = ROOT / "tools/evaluation/score.py"
    predict = ROOT / "tools/evaluation/predict.py"
    require(
        digest(data / "fixedscore.py") == FULL["checks"]["scoring_sha256"], "wrong reference scorer"
    )
    for folder in ("gsm", "lb", "lba", "lbb"):
        for code, ref in [(score, "fixedscore.py"), (predict, "check_predict.py")]:
            require(
                equivalent(src / folder / code.name, code) and equivalent(data / ref, code),
                f"{folder}: {code.name} differs beyond line endings",
            )
    out.mkdir(parents=True, exist_ok=True)
    shards = [(src / part / "lb.pred.jsonl").read_bytes() for part in ("lba", "lbb")]
    require(
        b"".join(shards) == (src / "lb/lb.pred.jsonl").read_bytes(), "shard order or content drift"
    )
    meta, scores, matches = {}, {}, {}
    for mode, key in (("gsm", "gsm8k"), ("lb", "longbench_v1")):
        pred = src / mode / f"{mode}.pred.jsonl"
        summary = read(src / mode / f"{mode}.summary.json")
        if mode == "gsm":
            require(summary == audit["gsm8k"], "wrong GSM generation")
        actual = records(pred, summary)
        for side, folder in (("native", "native"), ("qweninfer", "qi")):
            other = records(data / folder / pred.name, FULL[side][key])
            require(
                other.keys() == actual.keys()
                and all(
                    (x["limit"], x["length"]) == (other[i]["limit"], other[i]["length"])
                    for i, x in actual.items()
                ),
                "different examples or lengths",
            )
            matches[f"{mode}_{side}"] = {
                "count": len(other),
                "token_identical": sum(
                    x["sha256"] == other[i]["sha256"] for i, x in actual.items()
                ),
            }
        work = out / mode
        work.mkdir(exist_ok=True)
        for f in ["test.jsonl", *FULL["native"]["longbench_v1"]["sha256"], pred.name]:
            path = work / f
            target = pred if f == pred.name else data / f
            if not path.exists():
                path.symlink_to(target)
            require(path.resolve() == target.resolve(), "wrong input link")
        with (work / "rescore.log").open("w") as log:
            subprocess.run(
                [sys.executable, str(score), mode],
                cwd=work,
                env=dict(
                    os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.getenv("PYTHONPATH", "")])
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        scores[key] = read(work / f"{mode}.summary.json")
        require(scores[key] == summary, "independent score differs")
        print(
            mode,
            "rescored",
            summary["count"],
            summary.get("macro", summary.get("correct")),
            flush=True,
        )
        previous = Path.cwd()
        try:
            os.chdir(work)
            meta[mode] = verify_inputs(mode, tok, actual)
        finally:
            os.chdir(previous)
        print(mode, "inputs OK", meta[mode], flush=True)
    gate = quality(scores["gsm8k"], scores["longbench_v1"])
    report = {
        "version": audit["version"],
        "engine_commit": audit["engine_commit"],
        "wheel_sha256": digest(wheel),
        "same_prefix": audit["same_prefix"],
        "profile_sha256": audit["bundled_profile_sha256"],
        "model": FULL["model"],
        "hardware": FULL["hardware"],
        "protocol": FULL["protocol"],
        "checkpoints": read(src / "weights.log"),
        "scoring_sha256": FULL["checks"]["scoring_sha256"],
        "scoring_verification": "LF-normalized source identity and exact independent rescore",
        "scope": "archived 0.1.35 generations, two S4 task shards, offline reconciliation",
        "longbench_shard_counts": [len(x.splitlines()) for x in shards],
        "reconstructed_inputs": meta,
        "output_comparison": matches,
        "dspark": scores,
        "gate": gate,
    }
    save(out / "0.1.35-full-accuracy.json", report)
    print(gate)
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "model", "dspark", "inputs", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    sys.exit(reconcile(p.parse_args()))
