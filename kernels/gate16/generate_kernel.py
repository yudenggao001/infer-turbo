# SPDX-License-Identifier: Apache-2.0
"""Rebuild a single W8A8 experiment from a caller-supplied infer-ops header."""

import argparse
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = {
    "LF": "e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179",
    "CRLF": "d5cbcff67a3614b85defe660618063f6c4bc08687d2a79ad1d0846a46d34d22c",
}
# Both distributions carry this same generator. Preserve the exact line
# endings of the respective headers that were compiled on the device.
TARGETS = {
    "gate16": ("CRLF", "685ecd2b140147090a519a0d67b59c790f5386ceabe331a355a49a52f62c13a4"),
    "qkv17": ("LF", "7d0f7536a25bdcbc548f2c6590ee77123ed5e886cbc6ccdf813e3d54aa619d34"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(data):
    remaining = data.replace(b"\r\n", b"")
    if b"\r" in remaining or (b"\r" in data and b"\n" in remaining):
        raise ValueError("Mixed line endings or bare CR")
    if not data.endswith(b"\n"):
        raise ValueError("Missing final newline")
    return data.replace(b"\r\n", b"\n"), "CRLF" if b"\r" in data else "LF"


def restore(source, delta, name):
    original, eol = normalize(source)
    if digest(source) != SOURCE[eol] or digest(original) != SOURCE["LF"]:
        raise ValueError(f"Wrong input SHA256 ({eol}): {digest(source)}")
    lines = original.splitlines(keepends=True)
    result = []
    # @@ L N @@ replaces N lines starting at one-based source line L.
    # N=0 inserts text immediately before L. No context or fuzzy matching.
    cursor = None
    for line in normalize(delta)[0].splitlines(keepends=True):
        match = re.fullmatch(rb"@@ (\d+) (\d+) @@\n", line)
        if match:
            start, length = map(int, match.groups())
            start -= 1
            if start < (cursor or 0) or start + length > len(lines):
                raise ValueError("Invalid or overlapping source range")
            result.extend(lines[cursor:start])
            cursor = start + length
        elif line.startswith(b"@@") or (cursor is None and not line.startswith(b"#")):
            raise ValueError("Invalid delta format")
        elif cursor is not None:
            result.append(line)
    if cursor is None:
        raise ValueError("Missing replacement data")
    result.extend(lines[cursor:])
    target_eol, expected = TARGETS[name]
    output = b"".join(result)
    if target_eol == "CRLF":
        output = output.replace(b"\n", b"\r\n")
    if digest(output) != expected:
        raise ValueError(f"Wrong output SHA256 ({target_eol}): {digest(output)}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path, help="Original infer-ops w8a8_kernel.h")
    parser.add_argument(
        "--check", action="store_true", help="Check both input formats without writing"
    )
    args = parser.parse_args()
    try:
        patches = [
            ROOT / (name + ".delta") for name in TARGETS if (ROOT / (name + ".delta")).is_file()
        ]
        if len(patches) != 1:
            raise ValueError("Keep exactly one operator delta beside this script")
        patch = patches[0]
        name = patch.stem
        source, delta = args.header.read_bytes(), patch.read_bytes()
        data = restore(source, delta, name)
        target = ROOT / (name + "_kernel.h")
        if target.is_symlink():
            raise ValueError("Refusing a symbolic link as the output")
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Existing {target.name} differs, refusing to overwrite")
        if args.check:
            lf, _ = normalize(source)
            for raw in (lf, lf.replace(b"\n", b"\r\n")):
                if restore(raw, delta, name) != data:
                    raise ValueError("Input line endings changed the result")
        elif not target.exists():
            with target.open("xb") as out:
                out.write(data)
            if target.read_bytes() != data:
                raise ValueError("Failed output readback")
        print(f"source {normalize(source)[1]} SHA256 {digest(source)}")
        print(f"{target.name} {TARGETS[name][0]} SHA256 {digest(data)}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
