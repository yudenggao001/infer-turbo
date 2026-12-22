"""Qwen Gated DeltaNet between the input and output projections.

Both backends use [slot, history, channel] causal-convolution storage and
[slot, value head, key dimension, value dimension] recurrent storage. Slot 0
is usable. The scheduler must zero newly allocated slots before first use.
"""

import math
import warnings
from functools import cache, lru_cache
from itertools import accumulate

import torch
from torch import Tensor
from torch.nn import functional as F


class SplitProjection:
    """Materialize QKV and Z directly in the contiguous layouts read by MegaGDN."""

    def __init__(self, qkv, z):
        self.qkv = qkv
        self.z = z

    def from_quant(self, q, step, dtype):
        return self.qkv.from_quant(q, step, dtype), self.z.from_quant(q, step, dtype)

    def __call__(self, x):
        if x.device.type != "npu":
            return self.qkv(x), self.z(x)
        import torch_npu

        q, step = torch_npu.npu_dynamic_quant(x.flatten(0, 1).contiguous(), dst_type=torch.int8)
        return tuple(t.view(*x.shape[:2], -1) for t in self.from_quant(q, step, x.dtype))


@lru_cache(maxsize=2)
def _provider(required):
    try:
        from infer_ops.ops import gdn as ops

        ops.initialize()
        return ops
    except (ImportError, OSError, RuntimeError) as exc:
        if required:
            raise RuntimeError("Could not load the Ascend infer_ops MegaGDN extension") from exc
        warnings.warn(f"MegaGDN unavailable, using PyTorch GDN: {exc}", RuntimeWarning)
        return None


def _starts(device, stream_id, batch, length):
    return torch.arange(0, (batch + 1) * length, length, device=device, dtype=torch.int32)


# Captured decode tasks retain a raw address. Arbitrarily many prompt lengths
# must not evict their metadata from the prefill LRU and free that allocation.
_decode_starts = cache(_starts)


@lru_cache(maxsize=64)
def _prefill_groups(device, stream_id, sizes, group_tokens=8192):
    """Bound multi-sequence workspace. Leave A2's streamed singletons intact."""
    groups = []
    begin = offset = 0
    while begin < len(sizes):
        end = begin + 1
        total = sizes[begin]
        if total <= 8192:
            while end < len(sizes) and sizes[end] <= 8192 and total + sizes[end] <= group_tokens:
                total += sizes[end]
                end += 1
        group = sizes[begin:end]
        starts = torch.tensor([0, *accumulate(group)], device=device, dtype=torch.int32)
        # Every request owns separate 128-token tiles, even for a partial tail.
        tiles = sum((n + 127) // 128 for n in group)
        groups.append((slice(begin, end), slice(offset, offset + total), starts, tiles))
        begin, offset = end, offset + total
    return groups


def _mega(
    ops,
    qkv,
    z,
    a,
    b,
    weight,
    log,
    bias,
    norm,
    conv,
    ssm,
    slots,
    accepted,
    sizes=None,
    read_pages=None,
    group_tokens=8192,
):
    batch, length, channels = qkv.shape
    heads = ssm.shape[1]
    stream = torch.npu.current_stream(qkv.device).npu_stream
    weight = weight[:, 0].t().contiguous()
    z = z.reshape(-1, heads, 128).contiguous()
    qkv = qkv.reshape(-1, channels).contiguous()
    a = a.reshape(-1, heads).contiguous()
    b = b.reshape(-1, heads).contiguous()
    out = torch.empty_like(z)
    if slots.ndim == 2 or length == 1:
        pages = slots.reshape(batch, -1).contiguous()
        starts = _decode_starts(qkv.device, stream, batch, length)
        # Paged decode accepts up to 64 requests and absolute token offsets.
        for begin in range(0, batch, 64):
            end = min(begin + 64, batch)
            ops.mega_gdn_paged_decode(
                qkv,
                z,
                b,
                a,
                weight,
                conv,
                log,
                bias,
                ssm,
                pages[begin:end],
                starts[begin : end + 1],
                None if accepted is None else accepted[begin:end],
                norm,
                global_null=False,
                out=out,
            )
    else:
        counts = (length,) * batch if sizes is None else tuple(sizes)
        for seqs, rows, starts, tiles in _prefill_groups(qkv.device, stream, counts, group_tokens):
            indices = slots[seqs].contiguous()
            initial = indices if read_pages is None else read_pages[seqs].contiguous()
            ops.mega_gdn_paged_prefill(
                qkv[rows],
                b[rows],
                a[rows],
                z[rows],
                weight,
                conv,
                log,
                bias,
                initial,
                indices,
                ssm,
                starts,
                norm,
                tiles * heads,
                global_null=False,
                out=out[rows],
            )
    return out.view(batch, length, -1)


def _solve(lower, rhs):
    """Solve (I + lower) @ delta = rhs for strictly lower-triangular lower."""
    if lower.device.type != "npu":
        return torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    # The strictly triangular part is nilpotent. Repeated squaring works on
    # CANN releases without a device implementation of solve_triangular.
    power = -lower
    span = 1
    while span < lower.size(-1):
        rhs = rhs + power @ rhs
        span *= 2
        if span < lower.size(-1):
            power = power @ power
    return rhs


def _chunk(q, k, v, g, beta, state):
    """Solve all in-chunk corrections in parallel. q/k/v are [B,H,T,D]."""
    prefix = g.cumsum(-1)
    # Mask the non-causal triangle before exp to avoid overflow on long decays.
    relative = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
    decay = relative.tril().exp().tril()
    carry = prefix.exp().unsqueeze(-1)
    kt = k.transpose(-1, -2)
    lower = ((k @ kt) * decay * beta).tril(-1)
    delta = _solve(lower, (v - (k @ state) * carry) * beta)
    output = (q @ state) * carry + ((q @ kt) * decay) @ delta
    state = state * carry[..., -1:, :] + kt @ (decay[..., -1, :, None] * delta)
    return output, state


def _step(q, k, v, g, beta, state):
    state = state * g.exp()[..., None, None]
    residual = (v - (k.unsqueeze(-2) @ state).squeeze(-2)) * beta
    state = state + k.unsqueeze(-1) * residual.unsqueeze(-2)
    return (q.unsqueeze(-2) @ state).squeeze(-2), state


def _torch(qkv, z, a, b, weight, log, bias, norm, conv, ssm, slots, accepted, eps, gate):
    batch, length, _ = qkv.shape
    _, heads, dk, dv = ssm.shape
    verify = slots.ndim == 2
    pages = slots.long().view(batch, -1)
    base = pages[:, 0]
    history_len = weight.size(-1) - 1
    history = conv.index_select(0, base)
    if accepted is None:
        history = history[:, :history_len]
        read = base
    else:
        offset = accepted.long()[:, None] - 1
        read = pages.gather(1, offset).squeeze(1)
        rows = offset + torch.arange(history_len, device=conv.device)
        history = history.gather(1, rows.unsqueeze(-1).expand(-1, -1, conv.size(-1)))
    state = ssm.index_select(0, read).float()
    # Tap-wise sums avoid large depthwise-convolution workspaces for short
    # inputs and handle kernels wider than the current token block.
    window = torch.cat((history, qkv), dim=1)
    taps = weight[:, 0].t().float()
    key_dim = (qkv.size(-1) - heads * dv) // 2
    groups = heads // (key_dim // dk)
    log_decay = -log.exp() * F.softplus(a.float() + bias)
    beta = b.float().sigmoid().unsqueeze(-1)
    out = torch.empty_like(z, memory_format=torch.contiguous_format)
    recurrent = verify or length <= 6
    for start in range(0, length, 64):
        stop = min(start + 64, length)
        part = slice(start, stop)
        x = window[:, part].float() * taps[0]
        for i in range(1, len(taps)):
            x.addcmul_(window[:, start + i : stop + i].float(), taps[i])
        x = F.silu(x).to(qkv.dtype).float()
        q, k, v = x.split((key_dim, key_dim, heads * dv), dim=-1)
        q = q.unflatten(-1, (-1, dk))
        k = k.unflatten(-1, (-1, dk))
        v = v.unflatten(-1, (heads, dv))
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * dk**-0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        if groups > 1:
            q = q.repeat_interleave(groups, dim=2)
            k = k.repeat_interleave(groups, dim=2)
        if recurrent:
            outputs = []
            for i in range(stop - start):
                token = start + i
                row, state = _step(
                    q[:, i],
                    k[:, i],
                    v[:, i],
                    log_decay[:, token],
                    beta[:, token],
                    state,
                )
                if verify:
                    # The readout above uses the full accumulator, but the next
                    # transition must see the same checkpoint as a fresh decode.
                    checkpoint = state.to(ssm.dtype)
                    ssm.index_copy_(0, pages[:, token], checkpoint)
                    state = checkpoint.float()
                outputs.append(row)
            h = torch.stack(outputs, dim=1)
        else:
            h, state = _chunk(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                log_decay[:, part].transpose(1, 2),
                beta[:, part].transpose(1, 2),
                state,
            )
            h = h.transpose(1, 2)
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        activation = F.silu if gate == "silu" else torch.sigmoid
        out[:, part] = (h * norm.float()).flatten(-2) * activation(z[:, part].float())
    if not verify:
        ssm.index_copy_(0, base, state.to(ssm.dtype))
    # For verification the overlapping windows for all candidate histories
    # fit in one slot. The next call only has to choose a starting row.
    updated = window[:, 1:] if verify else window[:, length:]
    conv[:, : updated.size(1)].index_copy_(0, base, updated.to(conv.dtype))
    return out


@torch.no_grad()
def gdn(
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    conv_weight: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    norm_weight: Tensor,
    conv_state: Tensor,
    ssm_state: Tensor,
    slots: Tensor,
    *,
    eps: float = 1e-6,
    backend: str = "auto",
    accepted: Tensor | None = None,
    gate: str = "silu",
    sizes: list[int] | None = None,
    read_pages: Tensor | None = None,
    group_tokens: int = 8192,
) -> Tensor:
    """Return [B,T,Nv*Dv] and update the selected cache rows in place.

    Use distinct int32 slots [B] for prefill or ordinary decode. For speculative
    verification pass [B,Q] pages with T <= Q and a [B] int32 count of tokens
    accepted from the PREVIOUS call (including the mandatory first token).
    The first call reads column 0. Each subsequent call reads column accepted-1,
    then overwrites columns 0..T-1. Allocate Q+kernel-2 conv rows per slot.
    A call with [B,Q] and T=1 can commit the chosen prefix back to column 0.
    For packed prefill pass [1,sum(sizes),C] projections and one slot per size.
    MegaGDN prefill accepts read_pages with -1 for fresh requests and the
    corresponding physical write page for continuations.
    """
    batch, length, channels = qkv.shape
    capacity, heads, dk, dv = ssm_state.shape
    width = conv_weight.size(-1)
    key_heads, rem = divmod(channels - heads * dv, 2 * dk)
    if (
        batch < 1
        or length < 1
        or key_heads < 1
        or rem
        or heads % key_heads
        or z.shape != (batch, length, heads * dv)
        or a.shape != (batch, length, heads)
        or b.shape != a.shape
        or A_log.shape != (heads,)
        or dt_bias.shape != (heads,)
        or norm_weight.shape != (dv,)
        or conv_weight.shape != (channels, 1, width)
        or width < 2
        or eps <= 0
    ):
        raise ValueError("Invalid GDN projection, head geometry or normalization parameters")
    if sizes is not None and (
        batch != 1
        or not sizes
        or min(sizes) < 1
        or sum(sizes) != length
        or slots.ndim != 1
        or accepted is not None
    ):
        raise ValueError("Invalid packed GDN prefill sizes or slots")
    requests = batch if sizes is None else len(sizes)
    if slots.ndim not in (1, 2) or slots.size(0) != requests or slots.dtype != torch.int32:
        raise ValueError("slots must be int32 [B] or [B,Q]")
    if read_pages is not None and (
        backend != "infer_ops"
        or length <= 1
        or slots.ndim != 1
        or read_pages.shape != slots.shape
        or read_pages.dtype != torch.int32
        or read_pages.device != slots.device
    ):
        raise ValueError("Initial pages require one int32 index per MegaGDN prefill request")
    pages = slots.size(1) if slots.ndim == 2 else 1
    if slots.ndim == 2 and (length > pages or pages > 17):
        raise ValueError("Verification requires T <= Q <= 17")
    if (
        conv_state.ndim != 3
        or conv_state.size(0) != capacity
        or conv_state.size(1) < width + pages - 2
        or conv_state.size(2) != channels
    ):
        raise ValueError("Invalid convolution state size for the GDN cache")
    if accepted is not None and (
        slots.ndim != 2 or accepted.shape != (batch,) or accepted.dtype != torch.int32
    ):
        raise ValueError("accepted must be int32 [B] and requires [B,Q] slots")
    if slots.device.type == "cpu":
        if slots.min() < 0 or slots.max() >= capacity or slots.unique().numel() != slots.numel():
            raise ValueError("GDN pages must be distinct and in range")
        if accepted is not None and (accepted.min() < 1 or accepted.max() > pages):
            raise ValueError("accepted must be in [1,Q]")
    if backend not in ("auto", "torch", "infer_ops"):
        raise ValueError(f"Unknown GDN backend: {backend}")
    if gate not in ("silu", "sigmoid"):
        raise ValueError(f"Unknown GDN gate: {gate}")
    log, bias = A_log.float(), dt_bias.float()
    args = (
        qkv,
        z,
        a,
        b,
        conv_weight,
        log,
        bias,
        norm_weight,
        conv_state,
        ssm_state,
        slots,
        accepted,
    )
    if backend != "torch":
        supported = (
            qkv.device.type == "npu"
            and width == 4
            and dk == dv == 128
            and eps == 1e-6
            and key_heads in (1, 2, 4, 8, 16)
            and heads <= 4 * key_heads
            and all(
                t.dtype == torch.bfloat16
                for t in (qkv, z, a, b, conv_weight, norm_weight, conv_state)
            )
            and ssm_state.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and conv_state.is_contiguous()
            and ssm_state.is_contiguous()
        )
        if supported:
            ops = _provider(backend == "infer_ops")
            if ops is not None:
                if gate == "sigmoid":
                    # The kernel always multiplies by SiLU(z). Pass a constant
                    # gate and undo SiLU(1) before applying Qwen4's sigmoid.
                    y = _mega(
                        ops, qkv, torch.ones_like(z), *args[2:], sizes=sizes, read_pages=read_pages
                    )
                    return (y.float() * (1 + 1 / math.e) * z.float().sigmoid()).to(z.dtype)
                return _mega(
                    ops, *args, sizes=sizes, read_pages=read_pages, group_tokens=group_tokens
                )
        elif backend == "infer_ops":
            raise ValueError("MegaGDN requires compatible BF16 NPU inputs, cache, heads and kernel")
    if sizes is not None:
        parts = zip(*(x.split(sizes, dim=1) for x in (qkv, z, a, b)))
        weights_and_cache = (conv_weight, log, bias, norm_weight, conv_state, ssm_state)
        return torch.cat(
            [
                _torch(*part, *weights_and_cache, slots[i : i + 1], None, eps, gate)
                for i, part in enumerate(parts)
            ],
            dim=1,
        )
    return _torch(*args, eps, gate)
