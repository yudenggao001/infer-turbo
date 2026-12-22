# SPDX-License-Identifier: Apache-2.0
"""CPU index/coverage model. Actual DataCopyPad semantics require the NPU probe."""

from types import SimpleNamespace

import pack30
import probe
import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def simulate(x, ab):
    """Model transfers in 16-bit words; the second half of stride-32 padding is inaccessible."""
    rows = x.size(0) * 8
    stride = ab.stride(1)
    aiv_rows = 1 if rows <= 32 else 2
    blocks = rows // aiv_rows
    grid = blocks + rows // 8
    assert 1 <= grid <= 40
    widths = (2560, 1536, 12, 12)
    out = [torch.empty(rows * width, dtype=torch.int16) for width in widths]
    seen = [torch.zeros(rows, dtype=torch.int32) for _ in widths]
    src = x.view(torch.int16).view(-1)
    aux = ab.view(torch.int16).as_strided(((rows - 1) * stride + 24,), (1,))

    def store(index, row, words):
        n = widths[index]
        assert row * n % 16 == 0
        out[index][row * n : row * n + words.numel()].copy_(words.flatten())
        seen[index][row : row + words.numel() // n] += 1

    for block in range(grid):
        if block < blocks:
            row = block * aiv_rows
            ub = src[row * 4096 : (row + aiv_rows) * 4096].clone()
            for idx, start, length, skip in [(0, 0, 160, 96), (1, 2560, 96, 160)]:
                words = ub.as_strided((aiv_rows, length * 16), ((length + skip) * 16, 1), start)
                store(idx, row, words)
        else:
            row = (block - blocks) * 8
            for half in (0, 1):
                start = row * stride + 12 * half
                # 24 B plus 24 or 40 B gap. Every UB row occupies one 32 B block.
                gm_gap_bytes = (stride - 12) * 2
                step = (24 + gm_gap_bytes) // 2
                ub = torch.full((8, 16), 0x7FFF, dtype=torch.int16)
                ub[:, :12].copy_(aux.as_strided((8, 12), (step, 1), start))
                store(half + 2, row, ub[:, :12])
    assert all((used == 1).all() for used in seen)
    return tuple(t.view(torch.bfloat16).view(-1, 8, n) for t, n in zip(out, widths, strict=True))


@pytest.mark.parametrize("rows", probe.ROWS)
@pytest.mark.parametrize("stride", probe.STRIDES)
def test_dispatch(rows, stride):
    ((x, storage),) = probe.samples(rows, stride, 1, rows + stride)
    ab = storage[..., :24]
    assert pack30.layout_ok(x, ab)
    expected = probe.baseline(x, ab)
    got = simulate(x, ab)
    for i, (lhs, rhs) in enumerate(zip(expected, got, strict=True)):
        probe.check_tensor(i, lhs, rhs)
    storage.view(torch.int16)[..., 24:] = -233
    for i, (lhs, rhs) in enumerate(zip(expected, simulate(x, ab), strict=True)):
        probe.check_tensor(i, lhs, rhs)


def test_layout_rejects():
    x = torch.empty((2, 8, 4096), dtype=torch.bfloat16)
    ab = torch.empty((2, 8, 24), dtype=torch.bfloat16)
    bad = (
        (x, ab.float()),
        (x.float(), ab),
        (x[:, :4], ab[:, :4]),
        (x.repeat(5, 1, 1), ab.repeat(5, 1, 1)),
        (x[..., :2048], ab),
        (x[..., ::2], ab),
        (x, ab[:1]),
        (x, ab[..., :20]),
        (x, ab.repeat(1, 1, 2)[..., ::2]),
        (x, ab.repeat(1, 1, 2)[..., :24]),
        (x, ab.repeat(1, 2, 1)[:, :8]),
        (x, ab.new_empty(2 * 8 * 24 + 1)[1:].view_as(ab)),
        (x.split([2560, 1536], -1), ab),
        (None, ab),
    )
    for qkvz, aux in bad:
        assert not pack30.layout_ok(qkvz, aux)


def test_verify_packet():
    b = SimpleNamespace(prefill=False, accepted=torch.ones(2), pages=torch.ones(2, 8))
    assert pack30.verify_packet(b)
    for key, value in (
        ("prefill", True),
        ("verify_pair", (0, 1, 2)),
        ("accepted", None),
        ("pages", torch.ones(2)),
    ):
        assert not pack30.verify_packet(SimpleNamespace(**{**vars(b), key: value}))


def test_bit_check_rejects_signed_zero():
    zero = torch.zeros(1, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="differing"):
        probe.check_tensor("signed zero", zero, -zero)


def test_probe_cli():
    args = probe.options([])
    assert tuple(args.rows) == tuple(range(8, 65, 8)) and tuple(args.strides) == (
        24,
        32,
    )
    for bad in ("--rows 7", "--rows 72", "--strides 48", "--rotate 0", "--iters 0"):
        with pytest.raises(SystemExit):
            probe.options(bad.split())
