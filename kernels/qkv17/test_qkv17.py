# SPDX-License-Identifier: Apache-2.0
"""CPU checks of plan 41 tile ownership, two destination strides, and opt-in wiring."""

from types import SimpleNamespace

import pytest
import qkv17
import torch


def schedule(height):
    # Plan 41: 20 AIC with 32 tiles per stripe, then a shared remainder.
    striped = height // 20 * 32
    rest = height * 32 - striped * 20
    for bid in range(20):
        base = striped * 20 + rest // 20 * bid + min(bid, rest % 20)
        count = striped + rest // 20 + (bid < rest % 20)
        for idx in range(count):
            tile = base + idx - striped
            if idx < striped:
                tile = (idx // 32 * 20 + bid) * 32 + idx % 32
            yield divmod(tile, 32)


def test_every_plan41_height_including_terminal_stripe():
    for height in range(20, 257):
        assert sorted(schedule(height)) == [(i, j) for i in range(height) for j in range(32)]


@pytest.mark.parametrize("m", [2433, 2495, 2496, 2497, 2560, 2689, 4096, 8191])
def test_aiv_stores_match_original_layout_including_tail(m):
    # Unique (row,column) labels over all 4096 source channels. An as_strided
    # destination models the MTE3 copy length plus the gap between output rows.
    raw = torch.arange(m * 4096, dtype=torch.int32).view(m, 4096)
    left = torch.full((m, 2560), -1, dtype=raw.dtype)
    right = torch.full((m, 1536), -1, dtype=raw.dtype)
    for tile, col in schedule((m + 127) // 128):
        j = col * 128
        target, local = (left, j) if j < 2560 else (right, j - 2560)
        stride = target.size(1)
        for sub in range(2):
            i = tile * 128 + sub * 64
            nr = min(m - i, 64)
            if nr <= 0:
                continue
            gap_bytes = (stride - 128) * 2
            view = target.as_strided((nr, 128), (128 + gap_bytes // 2, 1), i * stride + local)
            view.copy_(raw[i : i + nr, j : j + 128])
    assert torch.equal(raw[:, :2560], left)
    assert torch.equal(raw[:, 2560:], right)
    assert left.is_contiguous() and right.view(-1, 12, 128).is_contiguous()


def source():
    return SimpleNamespace(
        weight=torch.empty(qkv17.PACKED, dtype=torch.int8, device="meta"),
        scale=torch.empty(4096, dtype=torch.bfloat16, device="meta"),
        packed_mm=True,
    )


@pytest.mark.parametrize(
    "m,good", [(1, False), (2432, False), (2433, True), (32768, True), (32769, False)]
)
def test_row_and_device_guards(m, good):
    proj = source()
    x = torch.empty((m, 5120), dtype=torch.int8, device="meta")
    token = torch.empty(m, device="meta")
    assert qkv17.eligible(m) == good
    with pytest.raises(ValueError, match="NPU" if good else "number of rows"):
        qkv17.check(x, proj.weight, proj.scale, token)
    with pytest.raises(ValueError, match="TP4"):
        qkv17.Projection(proj, 2048)
    proj.packed_mm = None
    with pytest.raises(ValueError, match="TP4"):
        qkv17.Projection(proj, 2560)
