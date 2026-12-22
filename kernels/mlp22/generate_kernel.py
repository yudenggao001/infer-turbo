# SPDX-License-Identifier: Apache-2.0
"""Adapt the verified infer-ops W8A8 source only at four dataflow boundaries."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADER = "ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h"
SHA = "e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179"

CUBE = """
            // The producer has drained all code and scale writes for this
            // segment. Both AIVs signal, including an empty last half.
            const uint32_t seg22 = Segment22(wave, striped, base);
            if (!wave || seg22 != Segment22(wave - 1U, striped, base))
                asc_sync_block_wait(PIPE_MTE2, 11);
            const uint32_t ai22 = Row22(seg22, bid, banks22);
"""

VECTOR = """
            const uint32_t seg22 = Segment22(idx, striped, base);
            const uint32_t ti22 = Row22(seg22, bid, banks22) + r;
            if (idx == next22) {
                // At startup and for a short terminal stripe, finish any
                // remaining pairs before consuming outputs from this stripe.
                for (; pre22 < 64U; pre22 += 2U)
                    Quant22(activation22, a, token, i + pre22, ti22 + pre22, m, pass22);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
                asc_sync_block_arrive(PIPE_MTE2, 11);
                next22 = idx + min(40U - col, count - idx);
                pre22 = 0U;
                if (next22 < count) {
                    src22 = quant_tile_id<40, 40, true>(
                        next22, striped, base, bid, cores, height) / 40U * 128U + r;
                    dst22 = Row22(seg22 + 1U, bid, banks22) + r;
                }
            }
            const uint32_t bank22 = pass22++ & 1U;
"""

AHEAD = """
            // The current AIV has consumed a result from this segment.
            // Its cube has finished every read of the preceding segment.
            // That old bank is now safe to recycle for the next segment.
            if (next22 < count && pre22 < 64U) {
                Quant22(activation22, a, token, src22 + pre22, dst22 + pre22, m, pass22);
                pre22 += 2U;
            }
"""


def generate(data):
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Wrong infer-ops W8A8 source hash")
    src = data.decode()

    def replace(old, new, n=1):
        nonlocal src
        if src.count(old) != n:
            raise ValueError(f"Unexpected source region {old!r}")
        src = src.replace(old, new)

    replace("infer_ops_w8a8", "qwen_mlp22", 2)
    replace("#include <c_api/asc_simd.h>", '#include <c_api/asc_simd.h>\n#include "quant22.h"')
    replace(
        "__gm__ int32_t* workspace, uint32_t m) {",
        """__gm__ int32_t* workspace, uint32_t m,
    __gm__ bfloat16_t* activation22, uint32_t banks22) {
    static_assert(N == 5120 && K == 4352 && BM == 128 && TileK == 256);
    static_assert(Buffers == 4 && Stripe == 40 && (Schedule == 6 || Schedule == 7));""",
    )
    replace("const uint32_t pair_m =", CUBE.strip() + "\n            const uint32_t pair_m =")
    replace("a + uint64_t(i) * K", "a + uint64_t(ai22) * K", 4)
    replace(
        "static_assert(2 * Bytes <= 192 * 1024);",
        """static_assert(Bytes <= Bank22);
        uint32_t next22 = 0, pre22 = 0, pass22 = 0, src22 = 0, dst22 = 0;""",
    )
    replace(
        "const auto e = static_cast<event_t>(idx % 2);",
        VECTOR.strip() + "\n            const auto e = static_cast<event_t>(bank22);",
    )
    replace("(idx % 2) * Bytes", "bank22 * Bank22")
    replace("row, token + i,", "row, token + ti22,")
    release = "asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);"
    replace(release, release + AHEAD.rstrip())
    return src.encode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = args.source / HEADER if args.source.is_dir() else args.source
    target = ROOT / "mlp22_kernel.h"
    data = generate(path.read_bytes())
    if target.is_symlink() or (target.exists() and target.read_bytes() != data):
        raise RuntimeError("Preserving existing modified header")
    if not args.check and not target.exists():
        with target.open("xb") as out:
            out.write(data)
    print("mlp22_kernel.h", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
