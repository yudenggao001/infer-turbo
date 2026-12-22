"""Interleave two prefill microbatches on a single compute stream.

HCCL owns the asynchronous communication stream. Both halves always run
their activations, GDN updates and KV writes on the caller's stream in
causal order. Only the reductions of distinct projection outputs overlap.
"""

import os
from bisect import bisect_left

import torch
import torch.distributed as dist

from .attention import Batch, Delta
from .linear import swiglu


def prepare_quant(model):
    if (
        model.prefill_quant not in ("1", "mlp")
        or not model.overlap_threshold
        or model.device.type != "npu"
        or model.cfg.hidden_size != 5120
        or model.embed.dtype != torch.bfloat16
    ):
        raise ValueError(
            "QWEN_PREFILL_QUANT=1 or mlp needs overlapped BF16 NPU prefill and hidden size 5120"
        )
    for i, layer in enumerate(model.layers):
        if layer.mlp.gate_up.scale is None:
            raise ValueError("QWEN_PREFILL_QUANT needs W8A8 gate/up")
        if i and model.prefill_quant == "1":
            attn = layer.attn
            if (attn.proj if isinstance(attn, Delta) else attn.qkv).scale is None:
                raise ValueError("QWEN_PREFILL_QUANT=1 needs W8A8 QKV/Z projections")
    from infer_ops.ops import comm_norm

    comm_norm.initialize_fused()
    if not comm_norm.provider_info().get("gamma_add_rms_quant"):
        raise RuntimeError("QWEN_PREFILL_QUANT needs XllmGammaAddRmsNormQuant")
    if os.getenv("QWEN_GATE16", "0") != "0":
        gate16 = getattr(model, "gate34_pair", None)
        if gate16 is None:
            import gate16

        mode = gate16.enabled()
        for layer in model.layers:
            proj = layer.mlp.gate_up
            if gate16.eligible(8192, proj):
                proj._gate16 = (gate16, mode)
    return comm_norm


def _split(layout, batch):
    """Preserve request order and prefer disjoint state over splitting a sequence."""
    ids, rows, starts = batch.ids, batch.rows, batch.starts
    if len(rows) == 1:
        # S5. Keep the cut at a 128-token GDN tile boundary. The second
        # Batch continues the same cache slot and must not mark it fresh.
        cut = ids.size(1) // 256 * 128
        first = Batch(layout, ids[:, :cut], rows, starts, prefill=True)
        second = Batch(layout, ids[:, cut:], rows, [starts[0] + cut], prefill=True)
        return 1, cut, first, second
    if batch.sizes is None:
        cut = len(rows) // 2
        first = Batch(layout, ids[:cut], rows[:cut], starts[:cut], prefill=True)
        second = Batch(layout, ids[cut:], rows[cut:], starts[cut:], prefill=True)
        return 0, cut, first, second

    # Keep disjoint state if a sequence boundary is within one GDN tile
    # of the midpoint. Otherwise a single slot can span both halves.
    ends = batch.cumulative
    n = min(range(1, len(rows)), key=lambda i: abs(2 * ends[i - 1] - ends[-1]))
    cut = ends[n - 1]
    if layout.overlap_tile and abs(2 * cut - ends[-1]) > 256:
        i = bisect_left(ends, ends[-1] // 2)
        base = ends[i] - batch.sizes[i]
        # Align within this sequence's current chunk. Packed neighbours
        # can end on arbitrary offsets in the flat input.
        width = (ends[-1] - 2 * base + 128) // 256 * 128
        if 0 < width < batch.sizes[i]:
            cut = base + width
            first = Batch(
                layout,
                ids[:, :cut],
                rows[: i + 1],
                starts[: i + 1],
                prefill=True,
                lengths=[*batch.sizes[:i], width],
            )
            second = Batch(
                layout,
                ids[:, cut:],
                rows[i:],
                [starts[i] + width, *starts[i + 1 :]],
                prefill=True,
                lengths=[batch.sizes[i] - width, *batch.sizes[i + 1 :]],
            )
            return 1, cut, first, second
    first = Batch(layout, ids[:, :cut], rows[:n], starts[:n], prefill=True, lengths=batch.sizes[:n])
    second = Batch(
        layout, ids[:, cut:], rows[n:], starts[n:], prefill=True, lengths=batch.sizes[n:]
    )
    return 1, cut, first, second


class _Half:
    def __init__(self, x, batch, serial):
        self.x, self.batch, self.serial = x, batch, serial
        self.delta = self.work = None

    def reduce(self, delta):
        # Keep both the input storage and Work handle alive until the add.
        self.delta = delta
        self.work = dist.all_reduce(delta, async_op=not self.serial)

    def wait(self):
        if self.work is not None:
            self.work.wait()
            self.work = None

    def residual(self):
        if self.delta is not None:
            self.wait()
            self.x = self.x + self.delta
            self.delta = None
        return self.x

    def quantized(self, norm, projection, op, *, activate=False):
        """Consume a completed TP sum with GammaAddRmsNormQuant or its dual form."""
        self.wait()
        # RMS already holds 1 + checkpoint weight, so use gamma_offset = 0.
        q, step, residual, *hidden = op(
            self.delta.flatten(0, 1), self.x.flatten(0, 1), norm.weight, norm.eps, 0.0
        )
        self.delta = None
        self.x = residual.view_as(self.x)
        hook = getattr(projection, "_gate16", None) if activate else None
        fused = hook is not None and hook[0].eligible(q.size(0), projection)
        if fused:
            result = hook[0].run(q, projection.weight, projection.scale, step.reshape(-1), hook[1])
        else:
            result = projection.from_quant(q, step, self.x.dtype)
        shape = (*self.x.shape[:2], -1)
        y = (
            tuple(t.view(shape) for t in result)
            if isinstance(result, tuple)
            else result.view(shape)
        )
        if activate and not fused:
            y = swiglu(y)
        return y, hidden[0].view_as(self.x) if hidden else None

    def attention(self, layer, ops):
        a = layer.attn
        if isinstance(a, Delta):
            # Keep A and B on the BF16 projection, only QKVZ consumes INT8.
            y, x = self.quantized(
                layer.pre, a.input_projection(self.batch), ops.gamma_add_rmsnorm_quant_dual
            )
            return a(x, self.batch, qkvz=y)
        y, _ = self.quantized(layer.pre, a.qkv, ops.gamma_add_rmsnorm_quant)
        return a.projected(y, self.batch)

    def mlp(self, layer, ops):
        y, _ = self.quantized(
            layer.post, layer.mlp.gate_up, ops.gamma_add_rmsnorm_quant, activate=True
        )
        return layer.mlp.out(y)


def forward(model, x, batch):
    """Wait on each in-place sum immediately before its first consumer."""
    dim, cut, first, second = _split(model.layout, batch)
    a, b = x.split((cut, x.size(dim) - cut), dim=dim)
    halves = (_Half(a, first, model.overlap_serial), _Half(b, second, model.overlap_serial))
    try:
        mode = model.prefill_quant
        for i, layer in enumerate(model.layers):
            for h in halves:
                if i and mode == "1":
                    h.reduce(h.attention(layer, model.prefill_ops))
                else:
                    h.reduce(layer.attn(layer.pre(h.residual()), h.batch))
            for h in halves:
                if mode != "0":
                    h.reduce(h.mlp(layer, model.prefill_ops))
                else:
                    h.reduce(layer.mlp(layer.post(h.residual())))
        return model.norm(torch.cat([h.residual() for h in halves], dim=dim))
    finally:
        # If a projection raises, a reduction for the other half may still
        # own its output. Successful paths have already consumed both works.
        for h in halves:
            h.wait()
