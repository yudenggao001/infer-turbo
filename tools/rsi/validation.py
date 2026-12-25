"""Independently recompute a predeclared three-round sweep for every workload."""

import argparse
from pathlib import Path

from qwen_engine.bench import CASES, require, summarize

from .measurements import PRIMARY, SECONDARY
from .policy import MTP, RESULTS, archive, decide, digest, fresh_case, quality, read, save


def slow_prompts(rounds):
    """Preserve just the three slowest synthetic row positions in each run."""
    result = []
    for r in rounds:
        samples = [
            {
                "row": i,
                "ttft_ms": s["ttft_ms"],
                "tpot_ms": (s["last_ms"] - s["ttft_ms"]) / (s["output_tokens"] - 1),
            }
            for i, s in enumerate(r["samples"])
        ]
        result.append(sorted(samples, key=lambda x: x["tpot_ms"], reverse=True)[:3])
    return result


def validate(folder, previous, version, node):
    require(node in (PRIMARY[version], SECONDARY[version]), "unrecognized study node")
    meta = read(folder / "identity.json")
    doc = read(RESULTS / f"{version}.json")
    reference = read(RESULTS / f"{version}-profiling.json")["identity"]
    replica = read(RESULTS / f"{version}-replica.json")
    cfg = dict(doc["candidate_config"], rounds=3)
    evidence = RESULTS / f"{version}-full-accuracy.json"
    a = read(evidence)
    gate = quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
    require(
        gate["passed"]
        and gate == a["gate"]
        and meta == dict(reference, rounds=3)
        and meta["evidence_sha256"] == digest(evidence)
        and meta["wheel_sha256"] == a["wheel_sha256"] == doc["wheel_sha256"]
        and replica["identity"] == reference,
        "wrong fixed-run evidence",
    )
    metrics, runs, hashes = {}, {}, {}
    for k in CASES:
        first = previous / f"{k}.json"
        path = folder / f"{k}.json"
        expected = (
            replica["hashes"][k] if node == SECONDARY[version] else doc["cases"][k]["run_sha256"]
        )
        require(digest(first) == expected, "unexpected first run")
        original, raw = read(first), read(path)
        require(
            raw["config"]["model"].startswith("qi-")
            and raw["config"]["model"] != original["config"]["model"]
            and dict(raw["config"], model=cfg["model"]) == cfg,
            "invalid client or reused service",
        )
        raw["config"]["model"] = cfg["model"]
        ids = [s["id"] for s in original["cases"][k]["rounds"][0]["samples"]]
        metrics[k] = fresh_case(k, raw, ids, meta["client_sha256"], 3)
        runs[k] = [summarize(k, [r]) for r in raw["cases"][k]["rounds"]]
        hashes[k] = digest(path)
    result = decide(gate, lambda: metrics, archive(MTP), "dspark")
    require(dict(result, identity=meta) == read(folder / "decision.json"), "device result mismatch")
    return {
        "version": version,
        "node": node,
        "identity": meta,
        "hashes": hashes,
        "protocol": "three consecutive HTTP rounds on one newly started service per case, separate from independent restarts",
        "rounds": runs,
        "s2_slowest": slow_prompts(read(folder / "S2.json")["cases"]["S2"]["rounds"]),
        "decision": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("version")
    p.add_argument("--node", required=True)
    args = p.parse_args()
    record = validate(args.folder, args.previous, args.version, args.node)
    save(RESULTS / f"{args.version}-validation-{args.node}.json", record)
    print(record["decision"]["faster"])
