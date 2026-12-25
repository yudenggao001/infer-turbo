"""Compare a private wheel with the previous iteration and its frozen source."""

import argparse
import json
import tarfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from qwen_engine.bench import CASES, require

from .policy import digest, save

BUNDLE = "qwen_engine/_ascend/"
PROFILE = BUNDLE + "dspark.json"
RUNTIME = BUNDLE + "runtime.json"


def tree(z):
    return {p for p in z.namelist() if p.startswith("qwen_engine/") and not p.endswith("/")}


def normalized(buf):
    return buf.replace(b"\r\n", b"\n")


def compare(wheel, parent, source):
    with ZipFile(parent) as old, ZipFile(wheel) as new, tarfile.open(source, "r:gz") as src:
        require(tree(old) == tree(new), "unexpected changes to engine file list")
        same, changed = 0, []
        config = json.loads(new.read(PROFILE))
        runtime = json.loads(new.read(RUNTIME))
        require(
            config == json.load(src.extractfile("profiles/910b4-tp4-dspark.json")),
            "profile changed",
        )
        require(wheel.name.startswith("qwen_infer-" + config["version"] + "-"), "version mismatch")
        for path in sorted(tree(old)):
            before, after = old.read(path), new.read(path)
            if path.startswith(BUNDLE) and path not in (PROFILE, RUNTIME):
                require(before == after, "base asset changed: " + path)
                same += 1
            elif normalized(before) != normalized(after):
                changed.append(path)
            if path.endswith(".py") and not path.startswith(BUNDLE):
                require(
                    normalized(after) == normalized(src.extractfile(path).read()),
                    "stale source: " + path,
                )
        for path, value in runtime["sha256"].items():
            require(sha256(new.read(BUNDLE + path)).hexdigest() == value, "runtime hash mismatch")
        changes = {}
        for k, ref in json.loads(old.read(PROFILE))["scenarios"].items():
            cur = config["scenarios"][k]
            if ref == cur:
                continue
            diff = {}
            for key in sorted(set(ref["env"]) | set(cur["env"])):
                a, b = ref["env"].get(key), cur["env"].get(key)
                if a != b:
                    diff[key] = {"before": a, "after": b}
            if cur["serve_args"] != ref["serve_args"]:
                diff["serve_args"] = {"before": ref["serve_args"], "after": cur["serve_args"]}
            changes[k] = diff
        require(set(config["scenarios"]) == set(CASES), "missing cases")
        return {
            "version": config["version"],
            "wheel": wheel.name,
            "wheel_sha256": digest(wheel),
            "parent_wheel_sha256": digest(parent),
            "source_archive_sha256": digest(source),
            "bundled_profile_sha256": sha256(new.read(PROFILE)).hexdigest(),
            "requires": runtime["requires"],
            "identical_bundle_files": same,
            "normalized_changed_files": changed,
            "changed_scenarios": list(changes),
            "changes": changes,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wheel", "parent", "source", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    record = compare(args.wheel, args.parent, args.source)
    save(args.out, record)
    print(record["wheel_sha256"], record["changed_scenarios"])
