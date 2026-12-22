# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import gate16
import pytest
import torch


def schedule(height):
    striped = height // 20 * 68
    rest = (height * 68 - striped * 20) // 2
    for bid in range(20):
        base = striped * 20 + 2 * (rest // 20 * bid + min(bid, rest % 20))
        count = striped + 2 * (rest // 20 + (bid < rest % 20))
        assert not base % 2 and not count % 2
        for wave in range(0, count, 2):
            pair = []
            for side in (0, 1):
                idx = wave + side
                tile = base + idx - striped
                if idx < striped:
                    tile = (idx // 68 * 20 + bid) * 68 + idx % 68
                i, col = divmod(tile, 68)
                j = col // 2 + col % 2 * 34
                assert idx % 2 == col % 2
                pair.append((i, j))
            (row, gate), (uprow, up) = pair
            assert row == uprow and gate + 34 == up
            yield row, gate


def test_whole_domain_including_terminal_stripe():
    for height in range(20, 257):
        seen = list(schedule(height))
        assert len(seen) == height * 34
        assert set(seen) == {(row, col) for row in range(height) for col in range(34)}


def test_pairing_matches_dense_gate_up_and_bf16_rounding():
    torch.manual_seed(7)
    for height in (20, 21, 32, 64, 80, 128):
        # An independent scalar per 128 x 128 tile covers both swizzles,
        # while retaining a nontrivial per-channel and per-row scale.
        accum = torch.randint(-(2**25), 2**25, (height, 68))
        scale = (torch.rand(68) * 0.001).bfloat16()
        token = torch.rand(height, 1) * 0.0002
        raw = (accum.float() * scale.float() * token).bfloat16()
        gate, up = raw.float().chunk(2, -1)
        expected = ((gate / (1.0 + torch.exp(-gate))) * up).bfloat16()
        output = torch.full_like(expected, float("nan"))
        rows, cols = (torch.tensor(v) for v in zip(*schedule(height)))
        gate, up = [
            (accum[rows, j].float() * scale[j].float() * token[rows, 0]).bfloat16().float()
            for j in (cols, cols + 34)
        ]
        output[rows, cols] = ((gate / (1.0 + torch.exp(-gate))) * up).bfloat16()
        assert torch.equal(output, expected)


def test_workspace():
    cells, bn, rows = 64 * 128, 128, 64
    bank = cells * 10 + (bn + rows * 9) * 4 + bn * 2
    assert bank % 32 == 0 and 2 * bank <= 192 * 1024
    assert 20 * 3 * 128 * 128 * 4 == 3932160
    assert cells // 64 == 128


def test_mode_default_and_invalid(monkeypatch):
    monkeypatch.delenv("QWEN_GATE16", raising=False)
    assert gate16.enabled() is None
    monkeypatch.setenv("QWEN_GATE16", "1")
    with pytest.raises(ValueError):
        gate16.enabled()
    monkeypatch.setattr(gate16, "prepare", lambda: None)
    for name, mode in gate16.FORMULAS.items():
        monkeypatch.setenv("QWEN_GATE16", name)
        assert gate16.enabled() == mode


@pytest.mark.parametrize("m", [2432, 2561, 8191, 32769, 0, 2560, 32768, 8192])
def test_guards(m):
    x = torch.empty((m, 5120), dtype=torch.int8, device="meta")
    weight = torch.empty(gate16.PACKED, dtype=torch.int8, device="meta")
    scale = torch.empty(8704, dtype=torch.bfloat16, device="meta")
    token = torch.empty(m, dtype=torch.float32, device="meta")
    projection = SimpleNamespace(weight=weight, packed_mm=1)
    good = m in (2560, 32768, 8192)
    assert gate16.eligible(m, projection) == good
    projection.packed_mm = None
    assert not gate16.eligible(m, projection)
    with pytest.raises(ValueError, match="NPU" if good else "number of rows"):
        gate16.check(x, weight, scale, token, 1)
    with pytest.raises(ValueError, match="Invalid mode"):
        gate16.check(x, weight, scale, token, 3)
