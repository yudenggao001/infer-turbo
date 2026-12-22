# SPDX-License-Identifier: Apache-2.0
"""Rebuild two W8A8 experiments from a caller-supplied infer-ops header."""

import argparse
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = {
    "LF": "e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179",
    "CRLF": "d5cbcff67a3614b85defe660618063f6c4bc08687d2a79ad1d0846a46d34d22c",
}
# Follow each original experiment's line-ending convention.
TARGETS = {
    "gate16": (
        "CRLF",
        "e1701dba06793b0f0fd06999efdb3a46bf41838e4af2377234c2328e9c98a860",
    ),
    "qkv17": ("LF", "d3da85ebd40157dad73b043dff78edcc0e424f97088f73f3db041f64d58e8a22"),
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
        source = args.header.read_bytes()
        for name, (eol, sha) in TARGETS.items():
            delta = (ROOT / (name + ".delta")).read_bytes()
            data = restore(source, delta, name)
            target = ROOT / (name + "_kernel.h")
            if target.is_symlink():
                raise ValueError("Refusing a symbolic link as the output")
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Existing {target.name} differs, refusing to overwrite")
            if args.check:
                raw = normalize(source)[0]
                assert restore(raw, delta, name) == data
                assert restore(raw.replace(b"\n", b"\r\n"), delta, name) == data
            elif not target.exists():
                with target.open("xb") as out:
                    out.write(data)
                if target.read_bytes() != data:
                    raise ValueError("Failed output readback")
            print(f"{target.name} {eol} SHA256 {sha}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
