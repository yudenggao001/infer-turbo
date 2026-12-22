import pytest
import torch
from torch.nn import functional as F

from qwen_engine.linear import linear, pack_weight
from qwen_engine.moe import routed_experts


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("quant", [True, False])
def test_experts_against_token_loop(normalize, quant):
    rng = torch.Generator().manual_seed(158)
    x = torch.randn(2, 3, 8, generator=rng).transpose(0, 1)
    router = torch.randn(7, 8, generator=rng)
    first = torch.randn(7, 12, 8, generator=rng)
    last = torch.randn(7, 8, 6, generator=rng)
    s1 = s2 = None
    if quant:
        s1 = first.abs().amax(-1, keepdim=True) / 127
        s2 = last.abs().amax(-1, keepdim=True) / 127
        first, last = (first / s1).round().char(), (last / s2).round().char()
    actual = routed_experts(
        x, router, first, last, 2, normalize=normalize, gate_up_scale=s1, down_scale=s2
    )
    expected = []
    for token in x.reshape(-1, x.shape[-1]):
        prob = (router @ token).softmax(-1)
        indices = prob.argsort(descending=True)[:2]
        out = torch.zeros_like(token)
        for i in indices:
            gate, up = linear(token, first[i], s1[i] if quant else None).chunk(2)
            out += prob[i] * linear(F.silu(gate) * up, last[i], s2[i] if quant else None)
        expected.append(out / prob[indices].sum() if normalize else out)
    torch.testing.assert_close(actual, torch.stack(expected).reshape_as(x))


def test_tensor_parallel_sum_and_empty_batch():
    x, router = torch.randn(3, 16), torch.randn(8, 16)
    gate, up = torch.randn(2, 8, 12, 16)
    down = torch.randn(8, 16, 12)
    full = torch.cat((gate, up), dim=1)
    ref = routed_experts(x, router, full, down, 3)
    y = sum(
        routed_experts(x, router, torch.cat((g, u), 1), d, 3)
        for g, u, d in zip(gate.chunk(4, 1), up.chunk(4, 1), down.chunk(4, 2))
    )
    torch.testing.assert_close(y, ref, atol=2e-5, rtol=1e-5)
    assert routed_experts(x[:0], router, full, down, 1).shape == (0, 16)
    with pytest.raises(ValueError, match="top_k"):
        routed_experts(x, router, full, down, 9)
    with pytest.raises(ValueError, match="scale"):
        routed_experts(x, router, full.char(), down, 2)


@pytest.mark.parametrize("quant", [False, True])
def test_ascend_routing(quant):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    rng = torch.Generator().manual_seed(612)
    x = torch.randn(32, 128, generator=rng, dtype=torch.bfloat16)
    router = torch.eye(8, 128, dtype=x.dtype)
    first = torch.randn(8, 256, 128, generator=rng, dtype=x.dtype) / 16
    last = torch.randn(8, 128, 128, generator=rng, dtype=x.dtype) / 16
    scales = {}
    if quant:
        scales = {
            "gate_up_scale": first.abs().amax(-1) / 127,
            "down_scale": last.abs().amax(-1) / 127,
        }
        first = (first / scales["gate_up_scale"].unsqueeze(-1)).round().char()
        last = (last / scales["down_scale"].unsqueeze(-1)).round().char()
    expected = routed_experts(x, router, first, last, 2, **scales)
    actual = routed_experts(
        x.npu(),
        router.npu(),
        pack_weight(first.npu()),
        pack_weight(last.npu()),
        2,
        **{key: value.npu() for key, value in scales.items()},
    ).cpu()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.04
