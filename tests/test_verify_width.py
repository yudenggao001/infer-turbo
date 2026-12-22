from types import SimpleNamespace

import pytest
import torch

from qwen_engine.attention import Delta


class Projection:
    def __init__(self, size):
        self.weight = torch.empty(24, size, dtype=torch.bfloat16)
        self.rows = []

    def __call__(self, x):
        self.rows.append(x.numel() // x.size(-1))
        return x[..., :24]


@pytest.mark.parametrize(
    "shape,verifying,rows",
    [
        ((8, 6, 5120), True, [48]),
        ((8, 8, 5120), True, [48, 16]),
        ((8, 17, 5120), True, [48, 48, 40]),
        ((8, 17, 5120), False, [136]),
        ((8, 17, 1024), True, [136]),
    ],
)
def test_projection_row_order(shape, verifying, rows):
    layer = SimpleNamespace(ab=Projection(shape[-1]))
    batch = SimpleNamespace(accepted=torch.ones(shape[0]) if verifying else None)
    x = torch.randn(*shape, 2).bfloat16()[..., 0]
    out = Delta.project_ab(layer, x, batch)
    assert layer.ab.rows == rows
    torch.testing.assert_close(out, x[..., :24], rtol=0, atol=0)


@pytest.mark.parametrize("batch,width", [(4, 16), (8, 12), (8, 16), (8, 17)])
@torch.inference_mode()
def test_ab_direct_matches_separate_tiles(batch, width):
    from qwen_engine.weights import Projection

    inp = torch.randn(batch, width, 5120).bfloat16()
    mat = Projection(torch.randn(24, 5120).bfloat16())
    layer = SimpleNamespace(ab=mat, ab_direct=False)
    b = SimpleNamespace(accepted=torch.ones(batch))
    expected = Delta.project_ab(layer, inp, b)
    layer.ab_direct = True
    torch.testing.assert_close(Delta.project_ab(layer, inp, b), expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch,width", [(b, 8) for b in range(1, 9)] + [(3, 32), (4, 32)])
@torch.inference_mode()
def test_ab_padded_layout_keeps_tiles_and_real_channels(batch, width, monkeypatch):
    from qwen_engine.weights import Projection

    # Integer-valued BF16 products make the expected result insensitive to CPU tiling.
    inp = torch.randint(-1, 2, (batch, width, 5120)).bfloat16()
    w = torch.randint(-1, 2, (24, 5120)).bfloat16()
    packed = torch.nn.functional.pad(w, (0, 0, 0, 8), value=3).t().contiguous()
    layer = SimpleNamespace(ab=Projection(w), ab_nz=packed, ab_direct=True)
    b = SimpleNamespace(accepted=torch.ones(batch))
    mm = torch.mm
    calls = []

    def record(src, weight, **kwargs):
        assert weight is packed
        calls.append(src.size(0))
        return mm(src, weight, **kwargs)

    monkeypatch.setattr(torch, "mm", record)
    ab = Delta.project_ab(layer, inp, b)
    assert calls == [len(tile) for tile in inp.flatten(0, 1).split(48)]
    assert ab.shape == (batch, width, 24)
    torch.testing.assert_close(ab, layer.ab(inp), rtol=0, atol=0)


@pytest.mark.parametrize("width,accepted", [(8, None), (1, True), (17, True), (136, True)])
def test_ab_padded_fallback(width, accepted):
    layer = SimpleNamespace(ab=Projection(5120), ab_nz=object())
    inp = torch.rand(1, width, 5120).bfloat16()
    out = Delta.project_ab(layer, inp, SimpleNamespace(accepted=accepted))
    assert torch.equal(out, inp[..., :24])
