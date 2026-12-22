# SPDX-License-Identifier: Apache-2.0
"""Rebuild only from the user's local authorized infer-ops sources."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path("common/include/kernel/catccos_comm")
TARGET = "d2622ff9bcb3c7d8540b1299f62aca8581ec52f2d91252f9b27b804c611c12b7"
FILES = {
    "kernel/p2p_allreduce_add_rms_norm_kernel.hpp": "0bd77115d4847bfc2112660de53f40cb010e51c860467fe2a6e34cddbed89a0d",
    "tile/tile_remote_mte.hpp": "443718960e3d888946bbe0e1d9ae64ffe2466eba3a21f8a5009de4c48866b922",
    "block/block_comm_pipeline.hpp": "bd0097e9516c5810836d707b16396aab6ba776e87ca297a8d53cfe1ec40ab096",
}


def source(repo, name):
    path = BASE / name
    if (repo / path).is_file():
        data = (repo / path).read_bytes()
    else:
        # Sparse checkout: read the existing local Git object, never fetch it.
        data = subprocess.check_output(
            ["git", "-C", str(repo), "show", "HEAD:" + path.as_posix()],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
        )
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected SHA256 for {name}")
    return data.decode().splitlines(keepends=True)


def take(lines, first, last):
    return "".join(lines[first - 1 : last]).replace("CATLASS_DEVICE", "__aicore__ inline")


def generate(repo):
    k, t, b = (source(repo, name) for name in FILES)
    # Select the original signal primitive, local FP32 norm and two reducers.
    # The peer table is prebound on the host via the same ACLSHMEM instance.
    text = (
        take(t, 1, 15)
        + """
#pragma once
// Modified for QwenInfer: prebound TP4 peers and BF16-only output gather.
namespace qwen_p2p19 {
struct TilePut {
    using Element = bfloat16_t;
"""
        + take(t, 55, 64)
    )
    text += "namespace tile {\n" + take(t, 94, 151) + "}\n"
    text += "namespace block {\n" + take(b, 250, 595) + "}\n"
    text += take(k, 23, 35) + take(k, 38, 599)
    text += take(k, 608, 616) + take(k, 619, 624) + take(k, 627, 644)
    text += take(k, 646, 694) + "        AscendC::GlobalTensor<bfloat16_t> yGm;\n"
    text += (
        take(k, 697, 700)
        + "        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.yOut));\n"
    )
    text += take(k, 703, 728) + take(k, 730, 731) + take(k, 733, 744)
    text += take(k, 746, 821)
    text += "        const uint64_t localOff = static_cast<uint64_t>(cid) * kH;\n"
    text += take(k, 822, 871).replace("resGm[myRowOff]", "resGm[localOff]")
    text += """
        // Stage 2: retain this PE's residual shard. Only the normalized
        // BF16 activation is published to the three peers.
"""
    text += take(k, 875, 877) + take(k, 886, 887).replace("myRowOff", "localOff")
    text += take(k, 890, 890) + take(k, 894, 894)
    text += "        AscendC::Cast(uResBf, uValF, AscendC::RoundMode::CAST_RINT, kH);\n"
    text += take(k, 902, 903) + take(k, 906, 915).replace("kPackBf16Elems", "kH")
    text += "        AscendC::DataCopy(yGm[myRowOff], uResBf, kH);\n"
    text += take(k, 919, 929) + take(k, 931, 943)
    text += take(k, 945, 947).replace("kPackBf16Elems", "kH")
    text += "            AscendC::DataCopy(yGm[peerRowOff], uOutBf, kH);\n"
    text += take(k, 951, 962)
    for old, new in (
        ("gen2", "gen1"),
        ("uFlag2", "uFlag1"),
        ("slotFlagOff2", "slotFlagOff1"),
        ("slotDataOff2", "slotDataOff1"),
        ("s2 * kMaxCores", "s1 * kMaxCores"),
        ("P2pReduceScatterNormQuantAllGatherKernel", "Shard"),
    ):
        text = text.replace(old, new)
    return (text + "} // namespace qwen_p2p19\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="infer-ops source root")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = ROOT / "p2p19_kernel.h"
    data = generate(args.repo)
    if hashlib.sha256(data).hexdigest() != TARGET:
        raise ValueError("Unexpected generated header")
    print("p2p19_kernel.h SHA256", hashlib.sha256(data).hexdigest())
    if out.is_symlink() or (out.exists() and out.read_bytes() != data):
        raise ValueError("Refusing to replace a different generated header")
    if not args.check and not out.exists():
        with out.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
