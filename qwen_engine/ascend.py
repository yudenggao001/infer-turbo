"""Launch a tested 910B4 profile from the private operator wheel."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "_ascend"


def worker_env(profile, bundle=BUNDLE):
    """Isolate kernel search paths and Qwen-specific flags to the torchrun child."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN_")}
    env.update(profile["env"])
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    ops = bundle / "infer_ops"
    for key, paths in {
        "PYTHONPATH": [ROOT.parent, bundle / "overlay", bundle],
        "LD_LIBRARY_PATH": [ops / "lib"],
        "ASCEND_CUSTOM_OPP_PATH": [ops / "opp/vendors/infer_ops_math"],
    }.items():
        if not all(p.is_dir() for p in paths):
            raise RuntimeError(f"Missing native runtime for {key}. Install the 910B4 wheel.")
        env[key] = os.pathsep.join(
            [*(str(p) for p in paths), *([env[key]] if env.get(key) else [])]
        )
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["S1", "S2", "S3", "S4", "S5"], required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dspark", type=Path, help="Use this reduced-head draft instead of MTP")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8031)
    parser.add_argument("--name", default="qwen36")
    parser.add_argument(
        "--check", action="store_true", help="Validate paths and versions without allocating NPUs"
    )
    args = parser.parse_args()
    if not (BUNDLE / "runtime.json").is_file():
        parser.error("The standalone 910B4 binary wheel is required")
    manifest = json.loads((BUNDLE / "runtime.json").read_bytes())
    for name, expected in manifest["requires"].items():
        actual = version(name)
        if actual != expected:
            parser.error(f"Wheel built for {name}=={expected}, found {actual}")
    for path in (args.model, args.dspark):
        if path is not None and not (path / "config.json").is_file():
            parser.error(f"Missing config.json in {path}")
    if not 0 < args.port < 65536:
        parser.error("Invalid port")
    mode = "dspark" if args.dspark else "mtp"
    config = json.loads((BUNDLE / f"{mode}.json").read_bytes())
    profile = config["scenarios"][args.profile]
    env = worker_env(profile)
    print(
        f"QwenInfer {mode} {args.profile} TP{config['tp']} on {args.host}:{args.port}", flush=True
    )
    if args.check:
        print(json.dumps(manifest["requires"], sort_keys=True))
        return
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={config['tp']}",
        "-m",
        "qwen_engine",
        "serve",
        "--model",
        str(args.model.resolve()),
        "--name",
        args.name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        *profile["serve_args"],
    ]
    if args.dspark:
        cmd += ["--dspark", str(args.dspark.resolve())]
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
