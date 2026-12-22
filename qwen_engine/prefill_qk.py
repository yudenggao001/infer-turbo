"""Layout-only QKV unpacking and stepwise BF16 rotary embedding for prefill."""

import os
from functools import cache
from importlib.util import find_spec

import torch


@cache
def _ops():
    extension = find_spec("_qk22_op")
    if extension is None or not extension.origin or not extension.origin.endswith(".so"):
        raise RuntimeError("Build kernels/qk22 and add its directory to PYTHONPATH")
    torch.ops.load_library(extension.origin)
    return torch.ops.qwen_qk22


def load_qk(attn, weights):
    if (
        os.environ["QWEN_PREFILL_QK"] != "1"
        or weights.device.type != "npu"
        or weights.dtype != torch.bfloat16
        or weights.tp != 4
        or (attn.heads, attn.kv, attn.d) != (6, 1, 256)
        or weights.cfg.q4
        or os.getenv("QWEN_QK_ROPE", "0") not in ("0", "decode")
    ):
        raise ValueError(
            "QWEN_PREFILL_QK=1 requires Qwen3.x NPU TP4 BF16 6/1 x 256, QWEN_QK_ROPE=0 or decode"
        )
    return _ops()


def _table(x):
    # Layout repeats the rotary frequencies in two identical halves.
    rows = x.view(-1, 64)[:, :32].contiguous()
    result = rows.new_empty((rows.size(0) * 7, 32))
    result[: 6 * len(rows)].view(-1, 6, 32).copy_(rows[:, None])
    result[6 * len(rows) :].copy_(rows)
    return result


def _supported(x, device):
    """Mirror qk22_op.cpp before submitting a kernel on the current stream."""
    if (
        device.type != "npu"
        or x.device != device
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    import torch_npu

    address = x.data_ptr()
    return address != 0 and address % 32 == 0 and torch_npu.get_npu_format(x) in (0, 2)


def project(attn, ops, qkv, b):
    """Return None before writing any cache when a tensor cannot use QK22."""
    device = qkv.device
    n = b.ids.numel()
    if qkv.shape != (*b.ids.shape, 3584) or not _supported(qkv, device):
        return None
    # Immutable positions within a prefill segment. Never share the
    # expanded rotary tables across segments or with a decode graph.
    tables = getattr(b, "_qk_tables", None)
    if tables is None:
        if any(
            t.shape != (*b.ids.shape, 1, 64) or not _supported(t, device) for t in (b.cos, b.sin)
        ):
            return None
        tables = b._qk_tables = (_table(b.cos), _table(b.sin))
    if any(t.shape != (n * 7, 32) or not _supported(t, device) for t in tables):
        return None
    q, k, v, gate = ops.pack(qkv.view(-1, 3584))
    q, k = attn.qnorm(q), attn.knorm(k)
    if not _supported(q, device) or not _supported(k, device):
        return None
    q, k = ops.rope(q, k, *tables)
    return tuple(t.view(*b.ids.shape, *t.shape[1:]) for t in (q, k, v, gate))
