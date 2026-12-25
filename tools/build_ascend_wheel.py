"""Assemble a platform wheel from the matching 910B4 build artifacts, offline."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
KERNELS = [
    "qk22",
    "pack30",
    "mm22",
    "tail20",
    "p2p20",
    "p2p19",
    "gate18",
    "qkv17",
    "gate16",
    "mlp22",
]


def reuse_operators(wheel, expected_sha256, dst):
    """Carry native assets over only from a pinned reference wheel."""
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Base wheel checksum mismatch")
    prefix = "qwen_engine/_ascend/"
    with ZipFile(wheel) as z:
        manifest = json.loads(z.read(prefix + "runtime.json"))
        if manifest["requires"] != {name: version(name) for name in ("torch", "torch-npu")}:
            raise ValueError("Incompatible torch or torch-npu")
        for name, expected in manifest["sha256"].items():
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or "\\" in name or rel.as_posix() != name:
                raise ValueError("Invalid operator path")
            if name in ("mtp.json", "dspark.json"):
                continue
            data = z.read(prefix + name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Invalid operator checksum {name}")
            path = dst / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as stream:
                stream.write(data)


def assemble(args, build):
    shutil.copy2(ROOT / "pyproject.toml", build)
    shutil.copytree(
        ROOT / "qwen_engine",
        build / "qwen_engine",
        ignore=shutil.ignore_patterns("__pycache__", "_ascend", "*.pyc"),
    )
    dst = build / "qwen_engine/_ascend"
    dst.mkdir()
    for mode, suffix in (("dspark", "-dspark"), ("mtp", "")):
        shutil.copyfile(ROOT / f"profiles/910b4-tp4{suffix}.json", dst / f"{mode}.json")
    if getattr(args, "base_wheel", None):
        reuse_operators(args.base_wheel, args.base_sha256, dst)
    else:
        copy_operators(args, dst)
    return finish(build, dst)


def copy_operators(args, dst):
    for name in KERNELS:
        directory = args.mm22 if name == "mm22" and args.mm22 else args.kernels / name
        (ext,) = directory.glob(f"_{name}_op.*.so")
        for f in (ext, directory / f"lib{name}.so"):
            shutil.copy2(f, dst)
        if name not in {"qk22", "mlp22"}:
            shutil.copy2(directory / f"{name}.py", dst)
        if name == "tail20":
            (dst / "overlay").mkdir()
            for k in ("qkv17", "gate16"):
                shutil.copy2(directory / "overlay" / f"{k}.py", dst / "overlay")
        for f in directory.iterdir():
            if f.name.startswith(("LICENSE", "NOTICE")) and f.is_file():
                shutil.copy2(f, dst / f"{name}.{f.name}")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy2(args.licenses / f, dst / f"infer_ops.{f}")
    shutil.copytree(
        args.infer_ops,
        dst / "infer_ops",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "adapters"),
    )


def finish(build, dst):
    for required in ["lib/libshmem.so", "opp/vendors/infer_ops_math", "ops/dspark.py"]:
        if not (dst / "infer_ops" / required).exists():
            raise FileNotFoundError(required)
    runtime = {
        "requires": {name: version(name) for name in ("torch", "torch-npu")},
        "sha256": {
            p.relative_to(dst).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(dst.rglob("*"))
            if p.is_file()
        },
    }
    (dst / "runtime.json").write_text(json.dumps(runtime, indent=2, sort_keys=True))
    # BinaryDistribution forces a native CPython/ABI/platform tag and platlib.
    (build / "setup.py").write_text(
        "from setuptools import Distribution, setup\n"
        "class BinaryDistribution(Distribution):\n"
        "    def has_ext_modules(self): return True\n"
        "setup(distclass=BinaryDistribution, package_data={'qwen_engine': ['_ascend/**/*', '_ascend/*']})\n"
    )
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--kernels",
        type=Path,
        help="Directory containing compiled kernel subdirectories",
    )
    p.add_argument("--mm22", type=Path, help="Optional separately built MM22 directory")
    p.add_argument("--infer-ops", type=Path, help="Built infer_ops package directory")
    p.add_argument("--licenses", type=Path, help="Matching infer-ops source root")
    p.add_argument("--out", type=Path, default=ROOT / "dist")
    p.add_argument(
        "--base-wheel", type=Path, help="Reuse native assets from a pinned private wheel"
    )
    p.add_argument("--base-sha256")
    args = p.parse_args()
    if args.base_wheel:
        if not args.base_sha256 or any((args.mm22, args.kernels, args.infer_ops, args.licenses)):
            p.error("A pinned wheel replaces all native build inputs")
    elif not all((args.kernels, args.infer_ops, args.licenses)) or args.base_sha256:
        p.error("Provide kernels, infer-ops and licenses, or a pinned base wheel")
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "aarch64", (3, 12)):
        p.error("Build in the target Linux ARM64 CPython 3.12 image")
    with tempfile.TemporaryDirectory() as work:
        build = Path(work)
        dst = assemble(args, build)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                "--wheel-dir",
                str(build / "out"),
                str(build),
            ],
            check=True,
        )
        (wheel,) = (build / "out").glob("*-cp312-cp312-linux_aarch64.whl")
        with ZipFile(wheel) as z:
            for f in dst.rglob("*"):
                if f.is_file() and z.read(f.relative_to(build).as_posix()) != f.read_bytes():
                    raise ValueError(f"Incomplete wheel file {f.name}")
            if z.testzip():
                raise ValueError("Invalid wheel archive")
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / wheel.name).open("xb") as output, wheel.open("rb") as source:
            shutil.copyfileobj(source, output)
        print(hashlib.sha256(wheel.read_bytes()).hexdigest(), wheel.name)


if __name__ == "__main__":
    main()
