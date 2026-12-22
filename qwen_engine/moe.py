"""Top-k Qwen routed experts. Shared experts and TP reduction belong to the block."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .linear import linear, swiglu


def _reference(
    x: Tensor,
    ids: Tensor,
    probs: Tensor,
    gate_up: Tensor,
    down: Tensor,
    gate_up_scale: Tensor | None,
    down_scale: Tensor | None,
) -> Tensor:
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(gate_up.shape[0]):
        rows, slots = torch.where(ids == expert)
        if not rows.numel():
            continue
        s1 = gate_up_scale[expert] if gate_up_scale is not None else None
        s2 = down_scale[expert] if down_scale is not None else None
        middle = swiglu(linear(x[rows], gate_up[expert], s1))
        y = linear(middle, down[expert], s2)
        result.index_add_(0, rows, y.float() * probs[rows, slots, None])
    return result.to(x.dtype)


def _ascend(
    x: Tensor,
    ids: Tensor,
    probs: Tensor,
    gate_up: Tensor,
    down: Tensor,
    gate_up_scale: Tensor | None,
    down_scale: Tensor | None,
) -> Tensor:
    import torch_npu

    experts = gate_up.shape[0]
    # Route and, for INT8 gate/up, quantize the tokens in one pass. All
    # experts reside on each TP rank. No capacity padding or token dropping.
    ordered, restore, counts, step = torch_npu.npu_moe_init_routing_v2(
        x.contiguous(),
        ids.int(),
        active_num=ids.numel(),
        expert_num=experts,
        active_expert_range=[0, experts],
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        quant_mode=1 if gate_up_scale is not None else -1,
    )
    counts = counts.long()

    def project(rows: Tensor, weight: Tensor, scale: Tensor | None, tokens: Tensor | None):
        kw = {}
        if scale is not None:
            kw.update(scale=[scale.to(x.dtype)], per_token_scale=[tokens], output_dtype=x.dtype)
        return torch_npu.npu_grouped_matmul(
            x=[rows],
            weight=[weight.transpose(1, 2)],
            split_item=2,
            group_type=0,
            group_list_type=1,
            group_list=counts,
            **kw,
        )[0]

    middle = swiglu(project(ordered, gate_up, gate_up_scale, step))
    del ordered
    if down_scale is not None:
        middle, step = torch_npu.npu_dynamic_quant(middle, dst_type=torch.int8)
    y = project(middle, down, down_scale, step)
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=y, sorted_indices=restore.abs(), probs=probs.to(x.dtype)
    )


def _check_scale(weight: Tensor, scale: Tensor | None) -> Tensor | None:
    if weight.dtype == torch.int8:
        shape = tuple(weight.shape[:2])
        if (
            scale is None
            or not scale.is_floating_point()
            or scale.shape not in (shape, (*shape, 1))
        ):
            raise ValueError("INT8 experts require one floating scale per expert and output")
        return scale.reshape(shape)
    if scale is not None or not weight.is_floating_point():
        raise ValueError("experts require floating weights or dynamic W8A8 weights and scales")
    return None


def routed_experts(
    x: Tensor,
    router: Tensor,
    gate_up: Tensor,
    down: Tensor,
    top_k: int,
    *,
    normalize: bool = True,
    gate_up_scale: Tensor | None = None,
    down_scale: Tensor | None = None,
) -> Tensor:
    """Return the local TP contribution to the routed branch.

    Weights have shapes [E,H], [E,2*I,H], [E,H,I] where I is the local
    intermediate width. Gate and up must be sharded separately before
    concatenation. Scales follow the leading two weight dimensions.
    """
    if x.ndim < 1 or router.ndim != 2 or not router.is_floating_point():
        raise ValueError("expected [..., H] input and floating [E, H] router")
    experts, hidden = router.shape
    if not 1 <= top_k <= experts:
        raise ValueError("top_k must be between 1 and the number of experts")
    if (
        x.shape[-1] != hidden
        or down.ndim != 3
        or down.shape[:2] != (experts, hidden)
        or gate_up.shape != (experts, 2 * down.shape[-1], hidden)
    ):
        raise ValueError("inconsistent hidden, expert or intermediate dimensions")
    gate_up_scale = _check_scale(gate_up, gate_up_scale)
    down_scale = _check_scale(down, down_scale)
    if not x.numel():
        return torch.empty_like(x)
    rows = x.reshape(-1, hidden)
    logits = F.linear(rows.to(router.dtype), router)
    probs, ids = logits.softmax(dim=-1, dtype=torch.float32).topk(top_k, dim=-1)
    if normalize:
        probs = probs / probs.sum(dim=-1, keepdim=True)
    run = _ascend if rows.device.type == "npu" else _reference
    y = run(rows, ids, probs, gate_up, down, gate_up_scale, down_scale)
    return y.reshape_as(x)
