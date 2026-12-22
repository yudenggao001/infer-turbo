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
