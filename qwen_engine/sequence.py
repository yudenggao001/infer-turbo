"""Shard long prompt residuals over TP ranks between attention and dense MLPs."""

import torch
import torch.distributed as dist

from .linear import swiglu


def _gather(x, tp):
    out = x.new_empty((tp * x.size(0), *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def _scatter_add(local, partial):
    out = torch.empty_like(local)
    dist.reduce_scatter_tensor(out, partial.reshape(-1, local.size(-1)).contiguous())
    return local + out


def _gate_up(local, proj, tp):
    """Gather the same per-row W8A8 representation the linear layer consumes."""
    if proj.scale is None:
        return proj(_gather(local, tp))
    if local.device.type == "npu":
        import torch_npu

        q, step = torch_npu.npu_dynamic_quant(local.contiguous(), dst_type=torch.int8)
        return torch_npu.npu_quant_matmul(
            _gather(q, tp),
            proj.weight.t(),
            proj.scale,
            pertoken_scale=_gather(step.reshape(-1), tp),
            output_dtype=local.dtype,
        )
    # Reference path for testing communication and rank ordering with Gloo.
    x = local.float()
    step = x.abs().amax(-1, keepdim=True) / 127
    step = torch.where(step == 0, 1.0, step)
    q = _gather((x / step).round().clamp(-127, 127).to(torch.int8), tp)
    acc = q.int() @ proj.weight.t().int()
    return (acc.float() * _gather(step, tp) * proj.scale.float()).to(local.dtype)


def forward(model, x, batch):
    """Keep residuals and norms local, restore sequence order for every attention."""
    tp = model.tp
    local = x.flatten(0, 1).chunk(tp, 0)[model.rank]
    for layer in model.layers:
        hidden = _gather(layer.pre(local), tp).view_as(x)
        local = _scatter_add(local, layer.attn(hidden, batch))
        gate_up = _gate_up(layer.post(local), layer.mlp.gate_up, tp)
        local = _scatter_add(local, layer.mlp.out(swiglu(gate_up)))
    return _gather(model.norm(local), tp).view_as(x)
