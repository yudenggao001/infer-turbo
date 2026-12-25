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
    parser.add_argument("--long-sweep", action="store_true", help="S2 schedule and history probes")
    parser.add_argument("--fence-sweep", action="store_true", help="S2 layer fence intervals")
    parser.add_argument(
        "--s4-sweep",
        choices=("ops", "copy", "budget", "overlap", "align", "streams"),
        help="Development variants after the 0.1.36 gate",
    )
    parser.add_argument(
        "--history-sweep", action="store_true", help="S5 verification width diagnostics"
    )
    parser.add_argument(
        "--packed-sweep", action="store_true", help="Developer S4 pacing comparison"
    )
    parser.add_argument(
        "--probe", type=Path, help="Bounded development overrides; never used for HTTP"
    )
    parser.add_argument("--case", choices=["S1", "S2", "S3", "S4", "S5"], required=True)
    parser.add_argument("--arm", choices=["pure", "fixed", "candidate", "installed"], required=True)
    parser.add_argument(
        "--prefix",
        action="store_true",
        help="Check the installed profile against the one-column target",
    )
    for name in ("model", "dspark", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.long_sweep and (args.arm != "installed" or args.case != "S2" or args.probe):
        parser.error("Use --arm installed --case S2 for the long sweep")
    if args.fence_sweep and (
        args.long_sweep or args.arm != "installed" or args.case != "S2" or args.probe or args.prefix
    ):
        parser.error("Use --arm installed --case S2 for the fence sweep")
    if args.s4_sweep and (
        args.arm != "installed" or args.case != "S4" or args.packed_sweep or args.probe
    ):
        parser.error("Select a single S4 probe against the installed profile")
    if args.history_sweep and (
        args.arm != "installed" or args.case != "S5" or args.probe or args.prefix
    ):
        parser.error("Use --arm installed --case S5 for history diagnostics")
    if args.packed_sweep and (
        args.arm != "installed" or args.case != "S4" or args.probe or args.prefix
    ):
        parser.error("Use --arm installed --case S4 for the pacing comparison")
    root = Path(__file__).resolve().parents[2]
    archive = root / "docs/evaluation/profiles/910b4-tp4-dspark-0.1.35.json"
    installed = json.loads((BUNDLE / "dspark.json").read_bytes())
    if args.arm == "installed":
        scenario = installed["scenarios"][args.case]
        if installed != json.loads((root / "profiles/910b4-tp4-dspark.json").read_bytes()):
            parser.error("Installed profile does not match the candidate source")
    elif installed != json.loads(archive.read_bytes()):
        parser.error("Use the 0.1.35 wheel and matching source tree")
    else:
        scenario = select(root, args.case, args.arm)
    if args.probe:
        overrides = json.loads(args.probe.read_bytes())
        allowed = {
            "QWEN_RS_PARALLEL",
            "QWEN_RS_THREE_MIN",
            "QWEN_RS_ORDER",
            "QWEN_MTP_LATE_WINDOW",
            "QWEN_DSPARK_ROUTE",
            "QWEN_RS_PERIOD",
        }
        if args.arm != "installed" or args.prefix or set(overrides) - allowed:
            parser.error("Invalid diagnostic override")
        scenario["env"].update(overrides)
    if args.long_sweep:
        scenario["env"]["QWEN_DSPARK_COMPACT"] = "1"
    if args.s4_sweep == "overlap":
        scenario["env"]["QWEN_DRAFT_OVERLAP"] = "1"
    if args.s4_sweep == "streams":
        scenario["env"].update(QWEN_RS_PARALLEL="1", QWEN_RS_UNPLANNED_PERIOD="4")
    if args.s4_sweep == "copy":
        scenario["env"].update(
            QWEN_DSPARK_CAPACITY="15",
            QWEN_LOOKUP_EXPAND="1",
            QWEN_LOOKUP_EXPAND_BATCH="4",
            QWEN_LOOKUP_ROW="8",
            QWEN_LOOKUP_DIRECT="8",
            QWEN_LOOKUP_WINDOW="96",
            QWEN_LOOKUP_EXPAND_PERCENT="50",
        )
    env = worker_env(scenario)
    env["PYTHONPATH"] += os.pathsep + str(root)
    env["AUDIT_ROUTES"] = "1"
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    name = f"route{'candidate' if args.arm == 'installed' else args.arm}{args.case}"
    if args.prefix:
        if args.arm != "installed":
            parser.error("Prefix replay requires --arm installed")
        subprocess.run(
            [
                "torchrun",
                "--standalone",
                "--nproc-per-node=4",
                "-m",
                "tests.dspark_parity",
                "--case",
                args.case,
                "--inputs",
                str(args.inputs.resolve()),
                "--model",
                str(args.model.resolve()),
                "--dspark",
                str(args.dspark.resolve()),
            ],
            cwd=output,
            env=env,
            check=True,
        )
        return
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
            "fence"
            if args.fence_sweep
            else "long"
            if args.long_sweep
            else args.s4_sweep
            or ("packed" if args.packed_sweep else "history" if args.history_sweep else "1"),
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
