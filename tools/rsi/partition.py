"""Run one LongBench partition per TP4 node and verify the union before scoring."""

import argparse
import json
from itertools import islice
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

from qwen_engine.bench import require

from .device import command, server
from .policy import FULL, check_prefix, digest, read, save

BOUNDS = ((0, 2350), (2350, 4750))


def infer(index):
    from tools.evaluation import predict

    rows = predict.rows

    def partition(mode, tok):
        yield from islice(rows(mode, tok), *BOUNDS[index])

    with patch.object(predict, "rows", partition):
        predict.main("lb")


def identity(meta):
    return {k: meta[k] for k in ("wheel_sha256", "engine_commit", "predict_sha256", "score_sha256")}


def run_part(folder, target, plan, index):
    part = folder / f"part{index}"
    part.mkdir(exist_ok=True)
    meta = identity(read(folder / "run.json"))
    gate = read(folder / "prefix.json")
    require(
        gate["identity"] == meta and check_prefix(gate["same_prefix"]) == 7132,
        "unverified source or target",
    )
    for name in FULL["native"]["longbench_v1"]["sha256"]:
        link = part / name
        source = Path(plan["data"]) / name
        if not link.exists():
            link.symlink_to(source)
        require(link.resolve() == source, "unexpected input link")
    output = part / "lb.pred.jsonl"
    n = len(list(part.glob("*.server.log")))
    a, b = BOUNDS[index]
    if not output.exists() or len(output.read_bytes().splitlines()) != b - a:
        with server(plan, target, part, "S4", f"lb{n}") as env:
            command(
                ["-u", "-m", "tools.rsi.partition", "--generate", str(index)],
                part / f"predict{n}.log",
                part,
                env,
                28800,
            )
    require(len(output.read_bytes().splitlines()) == b - a, "incomplete partition")
    save(
        part / "ready.json",
        {"identity": meta, "part": index, "count": b - a, "sha256": digest(output)},
    )
    print("READY", index, b - a, flush=True)


def merge(folder):
    meta = identity(read(folder / "run.json"))
    output = folder / "lb" / "lb.pred.jsonl"
    output.parent.mkdir(exist_ok=True)
    parts = []
    raw = []
    seen = set()
    for index, (a, b) in enumerate(BOUNDS):
        part = folder / f"part{index}"
        report = read(part / "ready.json")
        file = part / "lb.pred.jsonl"
        require(
            report == {"identity": meta, "part": index, "count": b - a, "sha256": digest(file)},
            "partition provenance differs",
        )
        data = file.read_bytes()
        rows = data.splitlines()
        keys = {json.loads(row)["id"] for row in rows}
        require(
            len(rows) == len(keys) == b - a and seen.isdisjoint(keys) and data.endswith(b"\n"),
            "duplicate, short or corrupt partition",
        )
        seen.update(keys)
        raw.append(data)
        parts.append(report)
    require(len(seen) == 4750, "wrong partition size")
    tmp = output.with_suffix(".tmp")
    tmp.write_bytes(b"".join(raw))
    tmp.replace(output)
    save(folder / "partitions.json", parts)


def collect(folder, target, plan):
    run_part(folder, target, plan, 1)
    print("WAIT first LongBench partition", flush=True)
    begin = monotonic()
    while not (folder / "part0/ready.json").exists():
        if monotonic() - begin > 28800:
            raise TimeoutError("missing first partition")
        sleep(5)
    merge(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", type=int, choices=(0, 1))
    for name in ("model", "inputs", "data", "dspark", "wheel", "out"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--source")
    args = p.parse_args()
    if args.generate is not None:
        infer(args.generate)
    else:
        from .candidate import start_run

        root = args.out.resolve()
        plan, _, _, _ = start_run(args, root)
        run_part(root, args.runtime, plan, 0)
