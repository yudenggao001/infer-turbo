import pytest
import torch
from torch.nn import functional as F

from qwen_engine.linear import linear, pack_weight, swiglu


def test_bf16_linear_and_swiglu():
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    w = torch.randn(6, 4, dtype=x.dtype)
    b = torch.randn(6, dtype=x.dtype)
    actual = swiglu(linear(x, pack_weight(w), bias=b))
    gate, up = F.linear(x, w, b).chunk(2, -1)
    torch.testing.assert_close(actual, F.silu(gate) * up)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dynamic_w8a8_token_and_channel_scales(dtype):
    x = torch.tensor([[[0, 0, 0]], [[127, 2.25, -4]], [[-254, 7.5, 4]]], dtype=dtype)
    w = torch.tensor([[2, 4, 5], [-4, 3, 7]], dtype=torch.int8)
    s = torch.tensor([[0.5], [0.125]])
    b = torch.tensor([0.25, -0.25], dtype=dtype)
    # Rows 1 and 2 have quantization steps 1 and 2 respectively.
    dequant = torch.tensor([[[0.0, 0, 0]], [[127.0, 2, -4]], [[-254.0, 8, 4]]])
    expected = F.linear(dequant, w.float() * s).to(dtype) + b
    torch.testing.assert_close(linear(x, pack_weight(w), s, b), expected)
    torch.testing.assert_close(linear(x[1, 0], w, s.flatten(), b), expected[1, 0])
    assert linear(x[:0], w, s).shape == (0, 1, 2)


def test_bad_quant_metadata_is_rejected():
    x = torch.ones(1, 4)
    w = torch.ones(3, 4, dtype=torch.int8)
    for invalid in (None, torch.ones(4), torch.ones(3, dtype=torch.int64)):
        with pytest.raises(ValueError, match="scale"):
            linear(x, w, invalid)
    with pytest.raises(ValueError, match="scale"):
        linear(x, w.float(), torch.ones(3))
    with pytest.raises(ValueError, match="bias"):
        linear(x, w, torch.ones(3), torch.ones(3, dtype=torch.int32))


def test_ascend_dynamic_w8a8():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    x = torch.randn(8, 1, 128, dtype=torch.bfloat16)
    w = torch.randint(-127, 128, (256, 128), dtype=torch.int8)
    s = torch.rand(256, dtype=x.dtype) * 0.001
    expected = linear(x, w, s)
    actual = linear(x.npu(), pack_weight(w.npu()), s.npu()).cpu()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
