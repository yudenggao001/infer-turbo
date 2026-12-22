"""Dense and expert projections with ModelSlim dynamic W8A8 support."""

import torch
from torch import Tensor
from torch.nn import functional as F


def pack_weight(weight: Tensor, *, nz: bool = True) -> Tensor:
    """Pack a finished TP shard once, preserving its [..., out, in] interface.

    Ascend grouped and quantized matmuls take [in, out] weights. Returning a
    view means their transposes in the hot path only change tensor metadata.
    """
    if weight.device.type != "npu" or (weight.ndim == 2 and weight.dtype != torch.int8):
        return weight
    packed = weight.transpose(-2, -1).contiguous()
    if nz and weight.dtype == torch.int8 and min(weight.shape[-2:]) > 1:
        import torch_npu

        packed = torch_npu.npu_format_cast(packed, 29)  # ACL_FORMAT_FRACTAL_NZ
    return packed.transpose(-2, -1)


def swiglu(gate_up: Tensor) -> Tensor:
    """Qwen stores the gate first, followed by the value projection."""
    if gate_up.device.type == "npu":
        import torch_npu

        return torch_npu.npu_swiglu(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _reference_w8a8(x: Tensor, weight: Tensor, scale: Tensor) -> Tensor:
    # Dynamic symmetric per-token quantization. An all-zero row must remain
    # zero after dequantization, including in a batch with nonzero rows.
    x32 = x.float()
    step = x32.abs().amax(dim=-1, keepdim=True) / 127
    step = torch.where(step == 0, 1.0, step)
    q = (x32 / step).round().clamp(-127, 127).int()
    acc = q @ weight.t().int()
    return (acc.float() * step * scale.float()).to(x.dtype)


def _ascend_w8a8(x: Tensor, weight: Tensor, scale: Tensor) -> Tensor:
    import torch_npu

    # The token scale must be a vector, including for batched single-token decode.
    q, step = torch_npu.npu_dynamic_quant(x.contiguous(), dst_type=torch.int8)
    return torch_npu.npu_quant_matmul(
        q, weight.t(), scale, pertoken_scale=step.reshape(-1), output_dtype=x.dtype
    )


def linear(
    x: Tensor, weight: Tensor, scale: Tensor | None = None, bias: Tensor | None = None
) -> Tensor:
    """Apply [out, in] weights to the last dimension of x.

    An INT8 weight requires a symmetric per-output weight scale. A floating
    bias is added after dequantization. Static W8A8 quant_bias is incompatible.
    """
    if weight.dtype != torch.int8:
        if scale is not None:
            raise ValueError("weight scales require an INT8 weight")
        return F.linear(x, weight, bias)

    if weight.ndim != 2 or x.shape[-1] != weight.shape[1] or not x.is_floating_point():
        raise ValueError("dynamic W8A8 expects floating [..., in] and INT8 [out, in]")
    out = weight.shape[0]
    if scale is None or scale.shape not in ((out,), (out, 1)) or not scale.is_floating_point():
        raise ValueError("dynamic W8A8 requires a floating weight scale per output")
    if bias is not None and (bias.shape != (out,) or not bias.is_floating_point()):
        raise ValueError("bias must be a floating vector with one element per output")
    shape = (*x.shape[:-1], out)
    if not x.numel():
        return x.new_empty(shape)
    rows = x.reshape(-1, x.shape[-1])
    matmul = _ascend_w8a8 if x.device.type == "npu" else _reference_w8a8
    result = matmul(rows, weight, scale.reshape(-1))
    if bias is not None:
        result = result + bias.to(x.dtype)
    return result.reshape(shape)
