"""Prune only the final target layer outputs unused by trimmed singleton MTP."""

import torch

from .attention import Attention


def validate(m):
    """Keep this experiment on the measured dense 27B W8A8 TP4 geometry."""
    cfg = m.cfg
    if not (
        m.device.type == "npu"
        and m.tp == 4
        and not cfg.q4
        and not cfg.num_experts
        and cfg.hidden_size == 5120
        and m.embed.dtype == torch.bfloat16
        and len(m.layers) == 64
        and cfg.layer_types.count("full_attention") == 16
        and cfg.layer_types.count("linear_attention") == 48
        and cfg.layer_types[-1] == "full_attention"
        and isinstance(m.layers[-1].attn, Attention)
        and (m.layers[-1].attn.heads, m.layers[-1].attn.kv, m.layers[-1].attn.d) == (6, 1, 256)
        and m.layout.backend == "infer_ops"
        and m.layout.pooled
        and m.layout.block == 128
        and m.layout.ssm_dtype == torch.bfloat16
        and m.rs_prefill == "1"
        and m.rs_slice == 6912
        and not m.rs_three_min
        and 0 < m.overlap_threshold <= 20480
        and m.rs_gate16 is not None
        and m.trim_history
        and m.mtp_kv is not None
        and m.draft_window.tokens == 4096
        and m.draft == 31
        and (m.mtp_steps == 7 or (m.mtp_steps in (1, 2) and m.proposal_steps == 7))
    ):
        raise ValueError(
            "QWEN_RS_LAST requires dense 27B BF16 TP4, RS slice 6912 and trimmed MTP 7/31"
        )
    layer = m.layers[-1]
    for proj in (layer.attn.qkv, layer.attn.o, layer.mlp.gate_up, layer.mlp.out):
        if proj.packed_mm is None or proj.weight.dtype != torch.int8 or proj.scale is None:
            raise ValueError("QWEN_RS_LAST requires packed W8A8 target projections")


def mark(model, b, next_ids):
    # Only Runner.prefill consumes this private, partially populated result.
    # Public model.forward, continuation, packed prompts and graph capture
    # must keep returning every target hidden value as before.
    if (
        next_ids is None
        and b.prefill
        and b.sizes is None
        and b.accepted is None
        and b.ids.shape == (1, 20480)
        and len(b.rows) == 1
        and b.starts == [0]
        and model.layout.capture is None
        and model.trim_history
        and model.mtp_kv is not None
    ):
        spans = model.draft_window.history_segments(b.starts, b.ids.size(1))
        if spans == [(0, 128), (16384, 20480)]:
            b.rs_last = (128, 4096)


def plan(model, batch, dim, halves):
    """Check ownership on the real partition before taking any shortcut."""
    prefix, suffix = batch.rs_last
    if (
        dim != 1
        or len(halves) != 3
        or model.tp != 4
        or not isinstance(model.layers[-1].attn, Attention)
    ):
        return None
    begin = 0
    for h in halves:
        b = h.batch
        if (
            h.pad
            or b.sizes is not None
            or b.starts != [begin]
            or b.rows != batch.rows
            or b.ids.size(0) != 1
            or b.ids.numel() % model.tp
        ):
            return None
        begin += b.ids.numel()
    first, last = halves[0].batch.ids.numel(), halves[-1].batch.ids.numel()
    if not (
        begin == batch.ids.size(1)
        and 0 < prefix <= min(first, last) // model.tp
        and 0 < suffix <= last - last // model.tp
    ):
        return None
    return Last(prefix, suffix, last)


class Last:
    def __init__(self, prefix, suffix, last):
        self.prefix, self.suffix, self.last = prefix, suffix, last
        self.outputs = []

    def attention(self, h, attn, index):
        # Execute all original QKV projections, RoPE and page writes, including
        # the middle lane. The two live lanes retain the original FIA shapes.
        b = h.batch
        q, step = h.take()
        qkv = attn.qkv.from_quant(q, step, h.x.dtype).view(*b.ids.shape, -1)

        def after_kv(query, gate):
            if index == 1:
                return
            span = slice(None, self.prefix) if index == 0 else slice(-self.suffix, None)
            out = attn.ascend(query, b) if query.device.type == "npu" else attn.reference(query, b)
            self.outputs.append((out[:, span] * gate[:, span].sigmoid()).flatten(-2))

        attn.projected(qkv, b, after_kv=after_kv)

    def compact(self, x):
        return torch.cat((x[: self.prefix], x[-self.suffix :]), 0)

    def expand(self, value):
        # Restore the last lane's original TP ownership for both reductions.
        # No uninitialized padding participates in a collective.
        spare = self.last - self.prefix - self.suffix
        return torch.cat(
            (value[: self.prefix], value[:1].expand(spare, -1), value[self.prefix :]), 0
        )

    def finish(self, x, halves, layer):
        h = halves[-1]
        if h.model.rank == 0:
            # The first 128 rows belong to rank zero in lane 0. Its final
            # lane owns rows 0:1664, entirely outside the retained suffix.
            h.local[: self.prefix].copy_(halves[0].local[: self.prefix])
        attention = layer.attn.o(torch.cat(self.outputs, 1)).flatten(0, 1)
        h.submit(self.expand(attention), layer.post)
        partial = h.mlp(layer, self.compact)
        h.submit(self.expand(partial), h.model.norm)
        hidden = h.take()[0]
        # The original prompt offsets are used by both eager and captured
        # MTP. Never expose stale data in the otherwise unread interior.
        result = torch.zeros_like(x)
        result[0, : self.prefix].copy_(hidden[: self.prefix])
        result[0, -self.suffix :].copy_(hidden[-self.suffix :])
        return result
