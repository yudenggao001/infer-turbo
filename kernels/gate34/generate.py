# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the Gate16 control and its Gate34 AIV epilogue from infer-ops."""

import argparse
import runpy
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE16 = "685ecd2b140147090a519a0d67b59c790f5386ceabe331a355a49a52f62c13a4"
OVERLAP = """
            // A complete stripe contains 34 consecutive gate/up pairs
            // belonging to one CTA. Only the owning AIV reads its 64 rows.
            // Consume bank 1 after an odd tile. Its MTE3 -> MTE2 event
            // orders all earlier BF16 writes, and Quant22 returns the event.
            if ((idx & 1U) && idx >= 68U) {
                const uint32_t pair = (idx % 68U) / 2U;
                if (pair < 32U) {
                    const uint32_t prev = (idx / 68U - 1U) * cores + bid;
                    const uint32_t src = prev * 128U + r + pair * 2U;
                    uint32_t bank34 = 1U;
                    qwen_mlp22::Quant22(d, codes34, steps34, src, src, m, bank34);
                }
            }
"""
DRAIN = """
        // For the final private stripe a CTA may have had fewer than
        // 32 subsequent pairs. Finish the missing rows on this same AIV.
        // Always start with bank 1 to wait for the final odd store.
        const uint32_t last34 = (striped / 68U - 1U) * cores + bid;
        const uint32_t base34 = last34 * 128U + asc_get_sub_block_id() * 64U;
        uint32_t pass34 = 1U;
        for (uint32_t pos = count - striped; pos < 64U; pos += 2U) {
            const uint32_t src = base34 + pos;
            qwen_mlp22::Quant22(d, codes34, steps34, src, src, m, pass34);
        }
"""


def generate(data):
    if sha256(data).hexdigest() != GATE16:
        raise ValueError("Gate16 header SHA256 mismatch. Preserve CRLF in gate16_kernel.h")
    text = data.decode().replace("\r\n", "\n")

    def replace(old, new, count=1):
        nonlocal text
        if text.count(old) != count:
            raise ValueError(f"Unexpected Gate16 source near {old}")
        text = text.replace(old, new)

    replace("qwen_gate16", "qwen_gate34", 2)
    replace(
        "    int32_t formula) {",
        """    __gm__ int8_t* codes34, __gm__ float* steps34) {
    constexpr int32_t formula = 0; // Gate16 div, BF16 rounding unchanged""",
    )
    replace(
        "static_assert(2 * Bytes <= 192 * 1024);",
        "static_assert(Bytes <= qwen_mlp22::Bank22);",
    )
    replace("(idx % 2) * Bytes", "(idx % 2) * qwen_mlp22::Bank22")
    end = """            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);
        }
        for (uint32_t s = 0; s < 2; ++s)"""
    replace(
        end,
        """            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);"""
        + OVERLAP
        + """        }"""
        + DRAIN
        + """        for (uint32_t s = 0; s < 2; ++s)""",
    )
    return text


BASE = ROOT.parent / "gate16"
GENERATOR = runpy.run_path(str(BASE / "generate_kernel.py"))
HEADER = Path("ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h")
SOURCES = {
    "gate16.asc": BASE / "gate16.asc",
    "gate16_op.cpp": BASE / "gate16_op.cpp",
    "quant22.h": ROOT.parent / "mlp22" / "quant22.h",
    "gate34.asc": ROOT / "gate34.asc",
    "gate34_op.cpp": ROOT / "gate34_op.cpp",
    "setup.py": ROOT / "setup.py",
}
# The eight files used to build the standalone Gate34 / Gate16 comparison.
EXPECTED = {
    "gate16_kernel.h": GATE16,
    "gate34_kernel.h": "afe49e471088e53847c9d97a57e05f8884827170b9ca5a7f5f2a76ddff86074c",
    "gate16.asc": "3a77c4d004694459373211fb89cc3ee221497576d3a7b3d026aa912eb6dd0a8e",
    "gate16_op.cpp": "767fb483198aa9e9a91638f314282d345fdd7f7096241b9bc8d0415161c11e3f",
    "quant22.h": "d1977699194b494721f1e248e4405c7a8663b55e6dd13021ab17c3872476fcd7",
    "gate34.asc": "8ef1b18d76665c9c868a3a7633e9d145f71942621487e40250d91aa48af253f5",
    "gate34_op.cpp": "13a1212484d877e1fdba2fd27b9cdc2f4c2c52062ba8533d3e2c302139f195e6",
    "setup.py": "010d1a5edfaccfede7e69c6cb6b784b38beb4b21312a8c6570705992303f833e",
}


def read_source(path):
    return (path / HEADER if path.is_dir() else path).read_bytes()


def restore(source):
    """Apply the existing Gate16 patch in memory. Do not change either sibling."""
    delta = (BASE / "gate16.delta").read_bytes()
    control = GENERATOR["restore"](source, delta, "gate16")
    files = {name: GENERATOR["normalize"](path.read_bytes())[0] for name, path in SOURCES.items()}
    files["gate16_kernel.h"] = control
    files["gate34_kernel.h"] = generate(control).encode()
    for name, expected in EXPECTED.items():
        digest = sha256(files[name]).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected SHA256 for {name}: {digest}")
    return files


def stage(files, root=ROOT):
    folder = root / "build" / "source"
    if folder.resolve() != folder or folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Refusing a redirected build directory")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = folder / name
        if target.is_symlink():
            raise ValueError(f"Refusing a symbolic link as {name}")
        if not target.exists():
            with target.open("xb") as out:
                out.write(data)
        if target.read_bytes() != data:
            raise ValueError(f"Different {name} in build/source. Use a clean build directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="infer-ops root or original w8a8_kernel.h")
    parser.add_argument("--check", action="store_true", help="Verify LF and CRLF in memory")
    args = parser.parse_args()
    try:
        source = read_source(args.source)
        files = restore(source)
        lf, eol = GENERATOR["normalize"](source)
        if args.check:
            for raw in (lf, lf.replace(b"\n", b"\r\n")):
                if restore(raw) != files:
                    raise ValueError("Input line endings changed the build")
        else:
            stage(files)
        print(f"source {eol} SHA256 {sha256(source).hexdigest()}")
        for name, data in files.items():
            print(f"{name} {GENERATOR['normalize'](data)[1]} SHA256 {sha256(data).hexdigest()}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
