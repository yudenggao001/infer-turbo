# SPDX-License-Identifier: Apache-2.0
"""Rebuild only from the user's local authorized infer-ops sources."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path("common/include/kernel/catccos_comm")
TARGET = "83635ca14e677b007ab3dff8deee3cf3a47a4bb07d4411eeed5ee7f9ccaa336a"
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
    text = (
        take(t, 1, 15)
        + """
#pragma once
// QwenInfer P2P20: keep the TP4 residual shard and gather only codes and scale.
namespace qwen_p2p20 {
struct TilePut {
    using Element = bfloat16_t;
"""
        + take(t, 55, 64)
    )
    text += "namespace tile {\n" + take(t, 94, 151) + "}\n"
    text += "namespace block {\n" + take(b, 250, 407) + "};\n}\n"
    text += """
__aicore__ inline void AbsMax(
    AscendC::LocalTensor<float>& uRowF,
    AscendC::LocalTensor<float>& uTmpRowF,
    AscendC::LocalTensor<float>& uWorkF) {
    constexpr uint32_t kH = 5120U;
"""
    text += take(b, 423, 424) + take(b, 433, 440) + take(b, 442, 442)
    text += '}\n#include "quantize.h"\n'
    text += take(k, 608, 616) + take(k, 619, 646)
    text += "        GM_ADDR debug;\n"
    text += take(k, 647, 652) + "        uint32_t mode;\n"
    text += take(k, 653, 728) + take(k, 730, 731) + take(k, 733, 744)
    text += take(k, 746, 821)
    text += "        const uint64_t localOff = static_cast<uint64_t>(cid) * kH;\n"
    text += take(k, 822, 871).replace("resGm[myRowOff]", "resGm[localOff]")
    text += take(k, 875, 877) + take(k, 886, 887).replace("myRowOff", "localOff")
    text += take(k, 890, 890) + take(k, 894, 894)
    text += """
        // Preserve the original BF16 boundary. Optional owner-only audit
        // writes are disabled during throughput measurement.
        AscendC::Cast(uOutBf, uValF, AscendC::RoundMode::CAST_RINT, kH);
        AscendC::PipeBarrier<PIPE_V>();
        if (params.debug != nullptr) {
            AscendC::GlobalTensor<bfloat16_t> debug;
            debug.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.debug));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::DataCopy(debug[localOff], uOutBf, kH);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        QuantizeRounded(uOutBf, uValF, uTmpF, uWorkF, uResBf, params.mode);
        auto uPackI8 = uResBf.ReinterpretCast<int8_t>();
"""
    text += take(k, 902, 903) + take(k, 906, 929) + take(k, 931, 943)
    text += take(k, 945, 947) + take(k, 949, 962)
    for old, new in (
        ("gen2", "gen1"),
        ("uFlag2", "uFlag1"),
        ("slotFlagOff2", "slotFlagOff1"),
        ("slotDataOff2", "slotDataOff1"),
        ("s2 * kMaxCores", "s1 * kMaxCores"),
        ("P2pReduceScatterNormQuantAllGatherKernel", "Shard"),
    ):
        text = text.replace(old, new)
    return (text + "} // namespace qwen_p2p20\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="infer-ops source root")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = ROOT / "p2p20_kernel.h"
    data = generate(args.repo)
    if hashlib.sha256(data).hexdigest() != TARGET:
        raise ValueError("Unexpected generated header")
    print("p2p20_kernel.h SHA256", hashlib.sha256(data).hexdigest())
    if out.is_symlink() or (out.exists() and out.read_bytes() != data):
        raise ValueError("Refusing to replace a different generated header")
    if not args.check and not out.exists():
        with out.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
