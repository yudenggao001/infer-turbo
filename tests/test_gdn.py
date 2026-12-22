"""Side-by-side checks against a per-token Qwen recurrence, including rollback."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.nn import functional as F

from qwen_engine.gdn import _mega, gdn


def _case(length=137, *, nk=2, nv=6, dk=8, dv=5, width=4, drafts=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(374)

    def rand(*shape):
        return (torch.randn(shape, generator=generator) * 0.3).to(dtype)

    channels = 2 * nk * dk + nv * dv
    # Real projections are strided slices of a larger packed matmul.
    sizes = channels, nv * dv, nv, nv
    inputs = rand(2, length, sum(sizes)).split(sizes, dim=-1)
    weights = rand(channels, 1, width), rand(nv).float(), rand(nv).float(), 1 + rand(dv)
    cache = rand(14, width - 1 + drafts, channels), rand(14, nv, dk, dv).float()
    return inputs, weights, cache


def _reference(inputs, weights, history, state, eps=1e-6, gate="silu"):
    qkv, z, a, b = inputs
    w, log, bias, norm = weights
    heads, dk, dv = state.shape
    key = (qkv.size(-1) - heads * dv) // 2
    kv_map = torch.arange(heads) // (heads // (key // dk))
    result = []
    for i in range(qkv.size(0)):
        window = torch.cat((history, qkv[i : i + 1]))
        history = window[1:]
        x = F.silu((window.float() * w[:, 0].t().float()).sum(0)).to(qkv.dtype).float()
        q, k, v = x.split((key, key, heads * dv))
        q, k = q.view(-1, dk)[kv_map], k.view(-1, dk)[kv_map]
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / dk**0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        decay = torch.exp(-log.exp() * F.softplus(a[i].float() + bias))
        state = state * decay[:, None, None]
        residual = v.view(heads, dv) - torch.einsum("hk,hkv->hv", k, state)
        state += torch.einsum("hk,hv,h->hkv", k, residual, b[i].float().sigmoid())
        y = torch.einsum("hk,hkv->hv", q, state)
        y = y / (y.square().mean(-1, keepdim=True) + eps).sqrt()
        activate = F.silu if gate == "silu" else torch.sigmoid
        result.append((y * norm).flatten() * activate(z[i].float()))
    return torch.stack(result).to(qkv.dtype), history, state


@pytest.mark.parametrize("length,width", [(1, 2), (6, 4), (7, 3), (64, 4), (65, 5), (137, 4)])
@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
def test_prefill_and_recurrence(length, width, gate):
    inputs, weights, cache = _case(length, width=width)
    slots = torch.tensor([9, 0], dtype=torch.int32)
    conv, ssm = (x.clone() for x in cache)
    result = gdn(*inputs, *weights, *cache, slots, eps=2e-5, gate=gate)
    for row, idx in enumerate(slots):
        expected, conv[idx], ssm[idx] = _reference(
            [x[row] for x in inputs],
            weights,
            conv[idx],
            ssm[idx],
            eps=2e-5,
            gate=gate,
        )
        torch.testing.assert_close(result[row], expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(cache[0], conv)
    torch.testing.assert_close(cache[1], ssm, atol=1e-6, rtol=1e-5)


def test_prefill_continuation_matches_uninterrupted_with_strong_decay():
    inputs, weights, cache = _case(nk=1, nv=1)
    weights[1].fill_(3.0)
    slots = torch.tensor([2, 5], dtype=torch.int32)
    reference_cache = tuple(x.clone() for x in cache)
    whole = gdn(*inputs, *weights, *reference_cache, slots)
    pieces = [
        gdn(*(x[:, i:j] for x in inputs), *weights, *cache, slots)
        for i, j in [(0, 12), (12, 136), (136, 137)]
    ]
    assert torch.isfinite(whole).all()
    torch.testing.assert_close(torch.cat(pieces, 1), whole, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(cache, reference_cache)


@pytest.mark.parametrize("counts", [(1, 6), (3, 2)])
def test_mtp_discards_rejected_states(counts):
    inputs, weights, cache = _case(length=18, drafts=5)
    pages = torch.tensor([[0, 2, 5, 12, 6, 9], [8, 3, 1, 7, 10, 11]], dtype=torch.int32)
    original = tuple(x.clone() for x in cache)
    gdn(*(x[:, :11] for x in inputs), *weights, *cache, pages[:, 0])
    candidates = gdn(*(x[:, 11:17] for x in inputs), *weights, *cache, pages)
    committed = gdn(
        *(x[:, 17:] for x in inputs),
        *weights,
        *cache,
        pages,
        accepted=torch.tensor(counts, dtype=torch.int32),
    )
    for i, count in enumerate(counts):
        slot = pages[i, 0]
        selected = [torch.cat((x[i, : 11 + count], x[i, 17:])) for x in inputs]
        expected, conv, ssm = _reference(
            selected, weights, original[0][slot, :3], original[1][slot]
        )
        actual = torch.cat((candidates[i, :count], committed[i]))
        torch.testing.assert_close(actual, expected[11:], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(cache[0][slot, :3], conv)
        torch.testing.assert_close(cache[1][slot], ssm)
    for old, new in zip(original, cache):
        torch.testing.assert_close(new[[4, 13]], old[[4, 13]])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mtp_reloads_rounded_checkpoint_after_each_readout(dtype):
    inputs, weights, (conv, state) = _case(length=6, drafts=5)
    state = state.to(dtype)
    history, ref = conv.clone(), state.clone()
    pages = torch.tensor([[0, 2, 5, 12, 6, 9], [8, 3, 1, 7, 10, 11]], dtype=torch.int32)
    multi = gdn(*inputs, *weights, conv, state, pages, backend="torch")
    base = pages[:, 0]
    for i in range(6):
        single = gdn(
            *(x[:, i : i + 1] for x in inputs), *weights, history, ref, base, backend="torch"
        )
        # The CPU vectorized SiLU and reduction order can vary with row count.
        torch.testing.assert_close(multi[:, i : i + 1], single, atol=1e-6, rtol=1e-6)
        tol = 1e-6 if dtype == torch.float32 else 0
        torch.testing.assert_close(state[pages[:, i]], ref[base], atol=tol, rtol=tol)
        torch.testing.assert_close(conv[base, i : i + 3], history[base, :3])


def test_invalid_metadata_fails_before_writing():
    inputs, weights, cache = _case(length=2, drafts=1)
    original = tuple(x.clone() for x in cache)
    pages = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    with pytest.raises(ValueError, match="accepted"):
        gdn(*inputs, *weights, *cache, pages, accepted=torch.tensor([0, 2], dtype=torch.int32))
    with pytest.raises(ValueError, match="distinct"):
        gdn(*inputs, *weights, *cache, pages.zero_())
    with pytest.raises(ValueError, match="MegaGDN"):
        gdn(
            *inputs,
            *weights,
            *cache,
            pages[0] + torch.arange(2, dtype=torch.int32),
            backend="infer_ops",
        )
    torch.testing.assert_close(cache, original)


def test_mega_argument_order_offsets_and_output_ownership():
    inputs, weights, cache = _case(nk=1, nv=2, dk=128, dv=128, dtype=torch.bfloat16)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    ops = MagicMock()
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_stream.return_value.npu_stream = 0
        output = _mega(ops, *inputs, *weights, *cache, slots, None)
        args, kwargs = ops.mega_gdn_paged_prefill.call_args
        assert args[13] == 2 * 2 * 2
        assert kwargs["global_null"] is False
        assert args[11].tolist() == [0, 137, 274]
        torch.testing.assert_close(args[1], inputs[3].flatten(0, 1))
        torch.testing.assert_close(args[2], inputs[2].flatten(0, 1))
        torch.testing.assert_close(args[4], weights[0][:, 0].t())
        assert kwargs["out"].data_ptr() == output.data_ptr()
        decode = [x[:1, :1].expand(65, 1, -1) for x in inputs]
        _mega(ops, *decode, *weights, *cache, torch.arange(65, dtype=torch.int32), None)
        calls = ops.mega_gdn_paged_decode.call_args_list
        assert len(calls) == 2
        assert calls[0].args[9].shape == (64, 1)
        assert calls[1].args[10].tolist() == [64, 65]


def test_mega_on_ascend():
    pytest.importorskip("torch_npu")
    pytest.importorskip("infer_ops")
    if not torch.npu.is_available():
        pytest.skip("No Ascend device")
    inputs, weights, cache = _case(144, nk=1, nv=2, dk=128, dv=128, drafts=5, dtype=torch.bfloat16)
    npu_cache = tuple(x.npu() for x in cache)
    npu_weights = tuple(x.npu() for x in weights)
    pages = torch.tensor([[0, 5, 2, 7, 3, 4], [6, 9, 8, 1, 10, 11]], dtype=torch.int32)
    for start, end, slots, accepted in [
        (0, 137, pages[:, 0], None),
        (137, 143, pages, None),
        (143, 144, pages, torch.tensor([3, 6], dtype=torch.int32)),
    ]:
        block = [x[:, start:end] for x in inputs]
        expected = gdn(*block, *weights, *cache, slots, backend="torch", accepted=accepted)
        actual = gdn(
            *(x.npu() for x in block),
            *npu_weights,
            *npu_cache,
            slots.npu(),
            backend="infer_ops",
            accepted=None if accepted is None else accepted.npu(),
        )
        for x, y in [(expected, actual), (cache[1][pages[:, 0]], npu_cache[1].cpu()[pages[:, 0]])]:
            assert (
                F.cosine_similarity(x.float().flatten(), y.cpu().float().flatten(), dim=0) > 0.998
            )
        torch.testing.assert_close(cache[0][pages[:, 0], :3], npu_cache[0].cpu()[pages[:, 0], :3])


def test_mega_bf16_mtp_matches_individual_calls():
    """Exercise the loaded binary, independently of weights and attention."""
    pytest.importorskip("torch_npu")
    pytest.importorskip("infer_ops")
    if not torch.npu.is_available():
        pytest.skip("No Ascend device")
    inputs, weights, (conv, state) = _case(
        length=6, nk=4, nv=12, dk=128, dv=128, drafts=5, dtype=torch.bfloat16
    )
    inputs = tuple(x.npu() for x in inputs)
    weights = tuple(x.npu() for x in weights)
    conv, state = conv.npu(), state.bfloat16().npu()
    history, ref = conv.clone(), state.clone()
    pages = torch.tensor(
        [[0, 2, 5, 12, 6, 9], [8, 3, 1, 7, 10, 11]], dtype=torch.int32, device=state.device
    )
    multi = gdn(*inputs, *weights, conv, state, pages, backend="infer_ops")
    base = pages[:, 0].contiguous()
    for i in range(6):
        single = gdn(
            *(x[:, i : i + 1] for x in inputs), *weights, history, ref, base, backend="infer_ops"
        )
        torch.testing.assert_close(multi[:, i : i + 1].cpu(), single.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(
            state.index_select(0, pages[:, i].long()).cpu(),
            ref.index_select(0, base.long()).cpu(),
            atol=0,
            rtol=0,
        )
