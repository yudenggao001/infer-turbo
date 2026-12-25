"""Reconcile measurements of the same release from a second 910B4 node."""

import argparse
from pathlib import Path

from qwen_engine.bench import CASES, require, summarize

from .confirm import CLOSE, pooled
from .policy import MTP, RESULTS, archive, decide, digest, quality, read, save, verify


def compare(root, version):
    primary = read(RESULTS / (version + ".json"))
    evidence = read(RESULTS / (version + "-full-accuracy.json"))
    first = root / "measure"
    meta = read(first / "identity.json")
    require(
        meta == read(RESULTS / (version + "-profiling.json"))["identity"],
        "different deployment identity",
    )
    best = archive(MTP)
    acc = quality(evidence["dspark"]["gsm8k"], evidence["dspark"]["longbench_v1"])
    require(acc["passed"] and evidence["wheel_sha256"] == meta["wheel_sha256"], "unqualified wheel")
    ids, metrics, hashes = {}, {}, {}
    for k in CASES:
        file = first / f"{k}.json"
        raw = read(file)
        require(
            list(raw["cases"]) == [k]
            and dict(raw["config"], model="qwen36") == primary["candidate_config"],
            "wrong scenario or client",
        )
        x = raw["cases"][k]
        ids[k] = [v["id"] for v in x["rounds"][0]["samples"]]
        metrics[k] = verify(
            k, dict(x, candidate=summarize(k, x["rounds"])), primary["candidate_config"]
        )
        hashes[k] = digest(file)
        require(hashes[k] != primary["cases"][k]["run_sha256"], "not an independent run")
    result = decide(acc, lambda: metrics, best, "dspark")
    require(dict(result, identity=meta) == read(first / "decision.json"), "different device result")
    confirm = read(root / (version + "-confirmation.json"))
    require(confirm["identity"] == meta, "unmatched confirmation")
    for k in CLOSE:
        require(
            pooled(k, [first, root / "confirm2", root / "confirm3"], ids) == confirm["cases"][k],
            "wrong replicate rounds",
        )
    return {
        "version": version,
        "identity": meta,
        "first": result,
        "hashes": hashes,
        "confirmation": confirm["cases"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("version")
    args = p.parse_args()
    save(RESULTS / f"{args.version}-replica.json", compare(args.root, args.version))
