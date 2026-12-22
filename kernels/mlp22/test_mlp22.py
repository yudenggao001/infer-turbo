# SPDX-License-Identifier: Apache-2.0
import hashlib
import os
from pathlib import Path

import bench
import generate_kernel as gen
import mlp22 as op
import pytest
import torch


def schedule(m, bid):
    height = (m + 127) // 128
    total = height * 40
    striped = total // 20 // 40 * 40
    rest = total - striped * 20
    base = striped * 20 + rest // 20 * bid + min(bid, rest % 20)
    count = striped + rest // 20 + int(bid < rest % 20)
    for idx in range(count):
        tile = (idx // 40 * 20 + bid) * 40 + idx % 40 if idx < striped else base + idx - striped
        seg = idx // 40 if idx < striped else striped // 40 + (base % 40 + idx - striped) // 40
        yield tile // 40, tile % 40, seg


def test_supported_m():
    # No new mapping exists between two neighboring 128-row boundaries.
    # Check each real final length, including single-row tails.
    for m in range(1280, 10241):
        real = m - (((m + 127) // 128 - 1) * 128)
        seen = []
        for sub in (0, 64):
            for i in range(0, 64, 2):
                r = i + sub
                seen.extend(range(r, min(r + 2, real)))
        assert seen == list(range(real))
        assert (m + 127) // 128 <= 80
        # Scalar stores in the separate quant kernel never share
        # 32-byte scale blocks across AIV cores.
        groups = (m + 7) // 8
        assert 8 * groups - m <= 7


@pytest.mark.parametrize("height", range(10, 81))
def test_events_and_banks(height):
    m = height * 128
    coverage = []
    for bid in range(20):
        tiles = list(schedule(m, bid))
        ref = list(op.segments(m, bid))
        assert 1 <= len(ref) <= 5
        assert tiles == [
            (r, c, seg) for seg, (r, col, count) in enumerate(ref) for c in range(col, col + count)
        ]
        coverage.extend(r * 40 + c for r, c, _ in tiles)
        # AIC consumes pairs of columns. No pair crosses any row or
        # CTA boundary. The flag must be waited once at each segment.
        cube_waits = []
        for idx in range(0, len(tiles), 2):
            r, c, seg = tiles[idx]
            assert not c % 2 and tiles[idx + 1] == (r, c + 1, seg)
            if not idx or seg != tiles[idx - 1][2]:
                cube_waits.append((idx, seg))

        # Each AIV has the same arrival pattern for ready flag 11. The
        # two-bank schedule must never recycle a segment being consumed.
        ready = []
        pending = 0
        nxt = 0
        written = {}
        for idx, (row, col, seg) in enumerate(tiles):
            if idx == nxt:
                for i in range(pending, 64, 2):
                    written[seg % 2, i] = row
                assert [written[seg % 2, i] for i in range(0, 64, 2)] == [row] * 32
                ready.append((idx, seg))
                nxt = idx + min(40 - col, len(tiles) - idx)
                pending = 0
            if nxt < len(tiles) and pending < 64:
                # The MTE3->MTE2 chain puts this write downstream of
                # consuming at least one result of the current segment.
                r2, _, s2 = tiles[nxt]
                assert s2 == seg + 1 and s2 % 2 != seg % 2
                written[s2 % 2, pending] = r2
                pending += 2
            assert written[seg % 2, 0] == row
        assert ready == cube_waits
        # Acknowledgements use 8..10 only, even on a partial stripe.
        assert [8 + i % 3 for i in range(len(tiles) - 3)] == [
            8 + i % 3 for i in range(3, len(tiles))
        ]
    assert sorted(coverage) == list(range(height * 40))


@pytest.mark.parametrize("m", [1280, 2048, 2433, 4096, 5120, 7936, 8100, 8192, 10001, 10240])
@pytest.mark.parametrize("audit", [True, False])
def test_retained(m, audit):
    for dst, src, n in op.retained(m, audit):
        assert 0 <= dst < dst + n <= (5 if audit else 2) * 20 * 128
        assert 0 <= src < src + n <= m
    if audit:
        assert {src for _, src, _ in op.retained(m, True)} == set(range(0, m, 128))
    q = torch.arange(m, dtype=torch.int32).to(torch.int8).reshape(-1, 1)
    step = torch.arange(m).float()
    y = torch.arange(m).bfloat16()
    nrow = (5 if audit else 2) * 20 * 128
    actual = (y, torch.zeros(nrow, 1, dtype=torch.int8), torch.zeros(nrow))
    for dst, src, count in op.retained(m, audit):
        for buf, data in zip(actual[1:], (q, step), strict=True):
            buf[dst : dst + count] = data[src : src + count]
    bench.check_workspace(m, audit, actual, q, step, y)
    actual[1][dst] ^= 1
    with pytest.raises(AssertionError):
        bench.check_workspace(m, audit, actual, q, step, y)


def test_ub_and_absmax():
    assert 8704 * 10 + 2048 * 4 < 96 * 1024
    assert 8192 * 10 + (128 + 64 * 9) * 4 + 256 <= 96 * 1024
    x = bench.adversarial()
    assert tuple(x.shape) == (266, 4352)
    # Add both signs and all possible maxima in the 32-lane tail.
    t = torch.cat([x, torch.eye(256, 4352).roll(-256, 1).bfloat16()])
    first = t.float().abs().view(-1, 544, 8).amax(-1)
    first[:, :32] = torch.maximum(first[:, :32], first[:, 512:])
    peak = first[:, :512].view(-1, 64, 8).amax(-1).amax(-1)
    assert torch.equal(peak, t.float().abs().amax(-1))
    assert 4352 * 128 * 128 < 2**31 - 1


def test_generation():
    root = Path(os.getenv("INFER_OPS", Path(__file__).resolve().parents[2] / "infer-ops"))
    path = root / gen.HEADER
    if not path.is_file():
        pytest.skip("Set INFER_OPS to an infer-ops checkout")
    data = path.read_bytes()
    got = gen.generate(data)
    assert (
        hashlib.sha256(got).hexdigest()
        == "7977e92c6c64dd05cd33105b8e028fa66bf5e059ac5f47600027841aad08b5d2"
    )
    assert got == gen.generate(data.replace(b"\r\n", b"\n"))
    assert got.count(b"a + uint64_t(ai22) * K") == 4
    assert b"row, token + ti22," in got
    assert b"asc_sync_block_wait(PIPE_MTE2, 11)" in got
    assert b"asc_sync_block_arrive(PIPE_MTE2, 11)" in got
    assert b"asc_mmad(" in got and b"asc_float2bfloat16_rn" in got
    with pytest.raises(ValueError):
        gen.generate(data + b" ")


@pytest.mark.parametrize(
    "argv",
    [
        "--rows 1279",
        "--rows 10241",
        "--layer 63",
        "--rotate 0",
        "--rounds 0",
        "--quant-only --graph",
    ],
)
def test_bad_args(argv):
    with pytest.raises(SystemExit):
        bench.parse(argv.split())


def test_exact_float_words():
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.tensor([0.0], dtype=dtype)
        with pytest.raises(AssertionError):
            bench.check("signed zero", x, -x)
