"""Two causal prefill halves with a local residual shard on each TP4 rank.

Queue the entire RS -> local norm/quant -> AG for A before the reduction
for B. Only projections, GDN and attention run on the main stream. Each
half waits only for its own ready event, never the other half's gather.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .attention import Delta
from .linear import swiglu
from .overlap import _split
from .sequence import _gather


def prepare(model):
    if (
        model.rs_prefill not in ("1", "serial")
        or model.tp != 4
        or model.prefill_quant != "1"
        or model.overlap_serial
    ):
        raise ValueError(
            "QWEN_RS_PREFILL=1 or serial needs TP4, QWEN_PREFILL_QUANT=1 and QWEN_OVERLAP_SERIAL=0"
        )
    for layer in model.layers[1:]:
        attn = layer.attn
        if isinstance(attn, Delta):
            if attn.ab.weight.dtype != torch.bfloat16 or attn.ab.scale is not None:
                raise ValueError("QWEN_RS_PREFILL needs unquantized BF16 A/B weights")
            # Each rank owns rows, not columns, during normalization. Project
            # all ranks' narrow A/B features before gathering the INT8 rows.
            attn.rs_ab = _gather(attn.ab.weight, model.tp)
    model.rs_stream = torch.npu.Stream()


class _Half:
    def __init__(self, model, x, batch, main, side):
        self.model, self.batch = model, batch
        self.main, self.side = main, side
        self.done = torch.npu.Event() if side is not None else None
        self.pad = -batch.ids.numel() % model.tp
        self.x = x
        self.initial = self._padded(x)
        self.local = self.initial.chunk(model.tp)[model.rank]
        self.pending = self.partial = None

    def _padded(self, data):
        flat = data.reshape(-1, data.size(-1)).contiguous()
        if not self.pad:
            return flat
        # Padding participates only in collectives and row-local operations.
        return torch.cat((flat, flat[-1:].expand(self.pad, -1)))

    def _normalize(self, norm, following):
        model = self.model
        delta = torch.empty_like(self.local)
        dist.reduce_scatter_tensor(delta, self.partial, async_op=True).wait()
        if norm is model.norm:
            return (_gather(norm(self.local + delta), model.tp),)
        dual = isinstance(following, Delta)
        ops = model.prefill_ops
        op = ops.gamma_add_rmsnorm_quant_dual if dual else ops.gamma_add_rmsnorm_quant
        q, step, self.local, *hidden = op(delta, self.local, norm.weight, norm.eps, 0.0)
        jobs = []

        def gather(src):
            dst = src.new_empty((src.size(0) * model.tp, *src.shape[1:]))
            jobs.append((dst, src, dist.all_gather_into_tensor(dst, src, async_op=True)))

        try:
            gather(q)
            gather(step.reshape(-1))
            if dual:
                gather(F.linear(hidden[0], following.rs_ab))
        finally:
            for _, _, work in jobs:
                work.wait()
        return tuple(dst for dst, _, _ in jobs)

    def submit(self, data, norm, following=None):
        # Keep the main-stream partial alive through the consumer wait.
        self.partial = self._padded(data)
        if self.side is None:
            self.pending = self._normalize(norm, following)
            return
        # The old gathered buffers stay referenced until the side stream has
        # ordered their reuse after the main-stream GEMM that consumed them.
        self.side.wait_stream(self.main)
        with torch.npu.stream(self.side):
            self.pending = self._normalize(norm, following)
            self.done.record(self.side)

    def take(self):
        if self.done is not None:
            self.done.wait(self.main)
        self.partial = None
        return tuple(t[: self.batch.ids.numel()] for t in self.pending)

    def attention(self, layer):
        attn, b = layer.attn, self.batch
        if self.pending is None:
            return attn(layer.pre(self.x), b)
        q, step, *extra = self.take()
        shape = (*b.ids.shape, -1)
        if isinstance(attn, Delta):
            y = attn.input_projection(b).from_quant(q, step, self.x.dtype)
            qkvz = tuple(t.view(shape) for t in y) if isinstance(y, tuple) else y.view(shape)
            ab = extra[0].view(*b.ids.shape, self.model.tp, -1)[..., self.model.rank, :]
            return attn(None, b, qkvz=qkvz, ab=ab)
        return attn.projected(attn.qkv.from_quant(q, step, self.x.dtype).view(shape), b)

    def mlp(self, layer):
        q, step = self.take()
        gate = layer.mlp.gate_up.from_quant(q, step, self.x.dtype)
        return layer.mlp.out(swiglu(gate))


def forward(model, x, batch):
    dim, cut, first, second = _split(model.layout, batch)
    a, b = x.split((cut, x.size(dim) - cut), dim=dim)
    side = model.rs_stream if model.rs_prefill == "1" else None
    main = torch.npu.current_stream() if side is not None else None
    halves = (_Half(model, a, first, main, side), _Half(model, b, second, main, side))
    try:
        for i, layer in enumerate(model.layers):
            following = model.layers[i + 1] if i + 1 < len(model.layers) else None
            for h in halves:
                h.submit(h.attention(layer), layer.post)
            for h in halves:
                h.submit(
                    h.mlp(layer),
                    following.pre if following else model.norm,
                    following.attn if following else None,
                )
        return torch.cat([h.take()[0].view_as(h.x) for h in halves], dim=dim)
    finally:
        if side is not None:
            # Join both directions before releasing final buffers, including
            # on an exception. No device-wide synchronization in the hot path.
            main.wait_stream(side)
            side.wait_stream(main)
