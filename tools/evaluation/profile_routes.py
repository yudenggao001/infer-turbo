"""Run a synchronized proposal audit with the installed private 0.1.35 wheel."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from qwen_engine.ascend import BUNDLE, worker_env


def select(root, case, arm):
    version = "0.1.34" if arm == "pure" else "0.1.35"
    archive = root / "docs/evaluation/profiles" / f"910b4-tp4-dspark-{version}.json"
    spec = json.loads(archive.read_bytes())
    if spec["version"] != version:
        raise ValueError("Incorrect archived profile")
    scenario = spec["scenarios"][case]
    if arm == "fixed":
        if case not in ("S2", "S4", "S5"):
            raise ValueError("Fixed calibration was profiled only for S2, S4 and S5")
        del scenario["env"]["QWEN_DSPARK_ROUTE"]
        scenario["env"]["QWEN_DSPARK_LEAD"] = "2"
    return scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["S1", "S2", "S3", "S4", "S5"], required=True)
    parser.add_argument("--arm", choices=["pure", "fixed", "candidate"], required=True)
    for name in ("model", "dspark", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    archive = root / "docs/evaluation/profiles/910b4-tp4-dspark-0.1.35.json"
    if json.loads((BUNDLE / "dspark.json").read_bytes()) != json.loads(archive.read_bytes()):
        parser.error("Use the 0.1.35 wheel and matching source tree")
    scenario = select(root, args.case, args.arm)
    env = worker_env(scenario)
    env["PYTHONPATH"] += os.pathsep + str(root)
    env["AUDIT_ROUTES"] = "1"
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    name = f"route{args.arm}{args.case}"
    if (output / (name + ".1.0.json")).exists():
        parser.error("Select an unused output directory")
    # Run outside the checkout so Python loads the wheel before the source.
    subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nproc-per-node=4",
            "-m",
            "tests.dspark_lead",
            args.case,
            name,
            str(args.inputs.resolve()),
            "1",
            "serve",
            "--model",
            str(args.model.resolve()),
            *scenario["serve_args"],
            "--dspark",
            str(args.dspark.resolve()),
        ],
        env=env,
        cwd=output,
        check=True,
    )


if __name__ == "__main__":
    main()
