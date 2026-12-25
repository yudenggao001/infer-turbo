"""Two additional independent HTTP starts for the predeclared close scenarios."""

import argparse
from pathlib import Path

from qwen_engine.bench import require, summarize

from . import qualified
from .policy import MTP, NATIVE, TIMES, archive, digest, read, save

CLOSE = ("S4", "S5", "S2")


def pooled(k, roots, ids):
    identity = read(roots[0] / "identity.json")
    require(identity["rounds"] == 1, "expect independent single-round jobs")
    series = []
    rounds = []
    aliases = set()
    for root in roots:
        path = root / f"{k}.json"
        require(read(root / "identity.json") == identity, "different wheel, accuracy or client")
        x = qualified.metric(k, path, ids, identity)
        raw = read(path)
        alias = raw["config"]["model"]
        require(alias not in aliases, "duplicate service")
        aliases.add(alias)
        rounds.extend(raw["cases"][k]["rounds"])
        series.append({"run_sha256": digest(path), "metrics": x})
    result = summarize(k, rounds)
    comparison = {}
    for label, ref in (("native", NATIVE[k]["baseline"]), ("mtp", archive(MTP)[k])):
        comparison[label] = {
            "speedup": result["tok_s"] / ref["tok_s"],
            "latency_drop": {t: 1 - result[t] / ref[t] for t in TIMES},
        }
    return {"measurements": series, "pooled": result, "comparison": comparison}


def confirm(args):
    folder = args.out.resolve()
    args.runtime = folder / "runtime"
    (args.evidence,) = folder.glob("0.1.*-full-accuracy.json")
    _, ids = qualified.qualify(args)
    args.cases = list(CLOSE)
    args.step = "http"
    args.rounds = 1
    primary = folder / "measure"
    verdict = read(primary / "decision.json")
    require(
        verdict["identity"]["wheel_sha256"] == digest(args.wheel)
        and verdict["identity"]["evidence_sha256"] == digest(args.evidence),
        "wrong primary",
    )
    roots = [primary]
    for n in (2, 3):
        args.out = folder / f"confirm{n}"
        qualified.run(args)
        roots.append(args.out)
    result = {
        "version": read(args.evidence)["version"],
        "identity": verdict["identity"],
        "protocol": "initial HTTP plus two independently started candidate services, all rows pooled",
        "cases": {k: pooled(k, roots, ids) for k in CLOSE},
    }
    save(folder / (result["version"] + "-confirmation.json"), result)
    for k, x in result["cases"].items():
        print("POOLED", k, x["pooled"], x["comparison"]["mtp"]["speedup"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "wheel", "inputs", "model", "dspark"):
        p.add_argument("--" + name, type=Path, required=True)
    confirm(p.parse_args())
