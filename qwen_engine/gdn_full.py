"""Opt-in fused W8A8 projection and paged DeltaNet decode on Ascend."""

import os

import torch

from .gdn import _decode_starts, _provider


def prepare_full(layer):
    """Fail before graph capture if an explicitly requested layer is unsupported."""
    if os.getenv("QWEN_GDN_FULL", "0") != "1":
        return None
    if layer.layout.device.type != "npu" or layer.layout.backend not in ("auto", "infer_ops"):
        raise ValueError("QWEN_GDN_FULL requires an NPU and the infer_ops GDN backend")
    import torch_npu

    ops = _provider(True)
    if not getattr(ops, "has_full_decode", lambda: False)():
        raise RuntimeError("QWEN_GDN_FULL requires infer_ops with MegaGdnFullDecode")
    return FullDecode(layer, ops, torch_npu)


class FullDecode:
    """Hold captured weight views and converted scales for the model lifetime."""

    def __init__(self, layer, ops, npu):
        slots, nv, dk, dv = layer.state.shape
        channels = layer.channels
        nk, rem = divmod(channels - nv * 128, 256)
        if not (
            dk == dv == 128
            and not rem
            and nk in (1, 2, 4, 8, 16)
            and nv % nk == 0
            and 1 <= nv // nk <= 4
            and layer.eps == 1e-6
            and layer.gate == "silu"
            and layer.conv.shape == (channels, 1, 4)
            and layer.norm.shape == (128,)
            and layer.a_log.shape == layer.dt.shape == (nv,)
            and layer.history.shape == (slots, layer.layout.draft + 3, channels)
            and layer.state.dtype in (torch.float32, torch.bfloat16)
            and all(t.dtype == torch.bfloat16 for t in (layer.history, layer.conv, layer.norm))
        ):
            raise ValueError("QWEN_GDN_FULL requires supported BF16 SiLU GDN geometry and state")
        # pack_weight stores a transposed view of canonical [K, N] FRACTAL_NZ.
        # Pass the entire buffer twice. The extension computes the Z byte offset.
        nz = layer.proj.weight.t()
        hidden, width = nz.shape
        scale = layer.proj.scale
        ab = layer.ab.weight
        if not (
            64 <= hidden <= 65472
            and hidden % 64 == 0
            and width == channels + nv * 128
            and nz.dtype == torch.int8
            and not nz.storage_offset()
            and nz.is_contiguous()
            and npu.get_npu_format(nz) == 29
            and scale is not None
            and scale.shape == (width,)
            and scale.dtype in (torch.bfloat16, torch.float32)
            and ab.shape == (2 * nv, hidden)
            and ab.dtype == torch.bfloat16
            and layer.ab.scale is None
        ):
            raise ValueError("QWEN_GDN_FULL requires merged NZ W8A8 QKVZ and BF16 A/B weights")
        # The unfused path projects [A, B]. MegaGdnFullDecode expects [B, A].
        a, b = ab.chunk(2, 0)
        ba = torch.cat((b, a), 0).contiguous()
        self.weights = nz, scale[:channels].float(), nz, scale[channels:].float(), ba
        self.conv = layer.conv[:, 0].t().contiguous()
        self.history, self.state = layer.history, layer.state
        self.a_log, self.dt, self.norm = layer.a_log, layer.dt, layer.norm
        self.op = ops.mega_gdn_full_decode
        self.quant = npu.npu_dynamic_quant

    def __call__(self, x, pages, accepted):
        batch, width, hidden = x.shape
        if not (1 <= batch <= 64 and 1 <= width <= 17 and batch * width <= 1024):
            raise ValueError("QWEN_GDN_FULL supports B <= 64, T <= 17 and B*T <= 1024")
        pages = pages.view(batch, -1)
        if not (
            x.dtype == torch.bfloat16
            and pages.dtype == torch.int32
            and width <= pages.size(1) <= self.history.size(1) - 2
            and (accepted is None or (accepted.shape == (batch,) and accepted.dtype == torch.int32))
        ):
            raise ValueError("Invalid QWEN_GDN_FULL inputs or page metadata")
        stream = torch.npu.current_stream(x.device).npu_stream
        starts = _decode_starts(x.device, stream, batch, width)
        rows = x.reshape(-1, hidden).contiguous()
        quant, scale = self.quant(rows, dst_type=torch.int8)
        out = rows.new_empty((batch * width, self.state.size(1), 128))
        self.op(
            quant,
            scale.flatten(),
            rows,
            *self.weights,
            self.conv,
            self.history,
            self.a_log,
            self.dt,
            self.state,
            pages,
            starts,
            accepted,
            self.norm,
            global_null=False,
            out=out,
        )
        return out.view(batch, width, -1)
