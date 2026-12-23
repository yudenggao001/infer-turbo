"""Compare QwenInfer runs that changed service profiles only.

This checks embedded files, not external weights, datasets, CANN or runtime state.
The caller must verify those independently. No imports or extraction from the wheels.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = "qwen_engine/"
NATIVE = ROOT + "_ascend/"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def contents(path):
    with ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate wheel entries")
        profiles = json.loads(z.read(NATIVE + "dspark.json"))
        manifest = json.loads(z.read(NATIVE + "runtime.json"))
        files = {
            p: hashlib.sha256(z.read(p)).hexdigest()
            for p in z.namelist()
            if p.startswith(ROOT) and not p.endswith("/")
        }
        if any(files.get(NATIVE + k) != v for k, v in manifest["sha256"].items()):
            raise ValueError(f"Native file mismatch in {path}")
        for name in ["dspark.json", "runtime.json"]:
            del files[NATIVE + name]
        engine = {p.removeprefix(ROOT): v for p, v in files.items()}
        if "__main__.py" not in engine or "dspark.py" not in engine:
            raise ValueError("Missing QwenInfer engine")
        return engine, manifest["requires"], profiles


def compare(left, right):
    before, abi, old = contents(left)
    after, abi2, new = contents(right)
    if before != after or abi != abi2:
        raise ValueError("Different engine, libraries or ABI requirements")
    if any(old[k] != new[k] for k in ["tp", "model", "hardware"]):
        raise ValueError("Incompatible target profiles")
    a, b = old["scenarios"], new["scenarios"]
    if a.keys() != b.keys() or set(a) != {f"S{i}" for i in range(1, 6)}:
        raise ValueError("Missing scenario")
    changed = sorted(k for k, v in a.items() if v != b[k])
    if {"S3", "S4"}.intersection(changed):
        raise ValueError("GSM8K or LongBench service profile changed")
    return {
        "source": old["version"],
        "unchanged_engine_files": len(before),
        "engine_manifest_sha256": fingerprint(before),
        "changed_profiles": changed,
        "unchanged_accuracy_profiles": {k: fingerprint(a[k]) for k in ("S3", "S4")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
