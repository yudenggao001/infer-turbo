"""Causal prefill microbatches with a local residual shard on each TP4 rank.

Queue the entire RS -> local norm/quant -> AG for A before the reduction
for B. Only projections, GDN and attention run on the main stream. Each
half waits only for its own ready event, never the other half's gather.
"""

import os
from functools import lru_cache
from importlib.util import find_spec
from itertools import pairwise

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .attention import Attention, Batch, Delta
from .linear import swiglu
from .overlap import _split
from .sequence import _gather


@lru_cache(maxsize=1)
def _load_mlp():
    import torch_npu  # noqa: F401

    # The extension registers a Torch operator and has no PyInit symbol.
    spec = find_spec("_mlp22_op")
    if spec is None or not spec.origin or not spec.origin.endswith(".so"):
        raise RuntimeError("QWEN_RS_MLP=1 requires _mlp22_op*.so on PYTHONPATH")
    torch.ops.load_library(spec.origin)
    return torch.ops.qwen_mlp22.down.default


def _eligible_down(x, proj):
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.size(1) != 4352
        or not 1280 <= x.size(0) <= 10240
        or getattr(proj, "packed_mm", None) is None
        or proj.weight.dtype != torch.int8
        or proj.weight.shape != (40, 136, 128, 32)
        or proj.scale is None
        or proj.scale.dtype != torch.bfloat16
        or proj.scale.shape != (5120,)
    ):
        return False
    import torch_npu

    for t in (x, proj.weight, proj.scale):
        if t.device != x.device or not t.is_contiguous():
            return False
        address = t.data_ptr()
        if not address or address % 32 or torch_npu.get_npu_format(t) not in (0, 2):
            return False
    return True


def _down(model, proj, x):
    op = getattr(model, "rs_mlp", None)
    if op is None or not _eligible_down(x, proj):
        return proj(x)
    # Two local quantization slots per core. The extra outputs stay on the
    # current stream. Only the finished BF16 result crosses into RS.
    return op(x, proj.weight, proj.scale, False)[0]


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
    model.rs_window = int(os.getenv("QWEN_RS_WINDOW", "0"))
    model.rs_slice = int(os.getenv("QWEN_RS_SLICE", "0"))
    if model.rs_slice and (model.rs_slice % 128 or not 4096 <= model.rs_slice <= 10240):
        raise ValueError("QWEN_RS_SLICE requires 4096..10240 in multiples of 128 or zero")
    model.rs_three_min = int(os.getenv("QWEN_RS_THREE_MIN", "0"))
    model.rs_boundary = int(os.getenv("QWEN_RS_BOUNDARY", "128"))
    if model.rs_boundary not in (128, 256, 512, 768, 1024, 1536, 2048):
        raise ValueError("QWEN_RS_BOUNDARY must be 128, 256, 512, 768, 1024, 1536 or 2048")
    if model.rs_three_min and not 9216 <= model.rs_three_min <= 29952:
        raise ValueError("QWEN_RS_THREE_MIN requires 9216..29952 or zero")
    model.rs_order = os.getenv("QWEN_RS_ORDER", "wave")
    if model.rs_window and (model.rs_window < 256 or model.rs_window % 256):
        raise ValueError("QWEN_RS_WINDOW must be zero or a positive multiple of 256")
    if model.rs_order not in ("wave", "stagger"):
        raise ValueError("QWEN_RS_ORDER must be wave or stagger")
    model.rs_gate16 = None
    if os.getenv("QWEN_GATE16", "0") != "0":
        gate16 = getattr(model, "gate34_pair", None)
        if gate16 is None:
            import gate16

        model.rs_gate16 = gate16, gate16.enabled()
    pad = os.getenv("QWEN_RS_GATE_PAD", "0")
    if pad not in ("0", "1") or (pad == "1" and model.rs_gate16 is None):
        raise ValueError("QWEN_RS_GATE_PAD=1 requires a fused gate projection")
    model.rs_gate_pad = pad == "1"
    down = os.getenv("QWEN_RS_DOWN_PAD", "0")
    if down not in ("0", "1") or (down == "1" and not model.rs_gate_pad):
        raise ValueError("QWEN_RS_DOWN_PAD=1 requires QWEN_RS_GATE_PAD=1")
    model.rs_down_pad = down == "1"
    gdn_pad = os.getenv("QWEN_RS_GDN_PAD", "0")
    if gdn_pad not in ("0", "1"):
        raise ValueError("QWEN_RS_GDN_PAD must be 0 or 1")
    model.rs_gdn_pad = gdn_pad == "1"
    attn_pad = os.getenv("QWEN_RS_ATTN_PAD", "0")
    if attn_pad not in ("0", "1"):
        raise ValueError("QWEN_RS_ATTN_PAD must be 0 or 1")
    model.rs_attn_pad = attn_pad == "1"
    mlp = os.getenv("QWEN_RS_MLP", "0")
    if mlp not in ("0", "1"):
        raise ValueError("QWEN_RS_MLP must be 0 or 1")
    model.rs_mlp = _load_mlp() if mlp == "1" else None
    for layer in model.layers[1:]:
        attn = layer.attn
        if isinstance(attn, Delta):
            if attn.ab.weight.dtype != torch.bfloat16 or attn.ab.scale is not None:
                raise ValueError("QWEN_RS_PREFILL needs unquantized BF16 A/B weights")
            # Each rank owns rows, not columns, during normalization. Project
            # all ranks' narrow A/B features before gathering the INT8 rows.
            attn.rs_ab = _gather(attn.ab.weight, model.tp)
    model.rs_stream = torch.npu.Stream()
    parallel = os.getenv("QWEN_RS_PARALLEL", "0")
    if parallel not in ("0", "1"):
        raise ValueError("QWEN_RS_PARALLEL must be 0 or 1")
    model.rs_parallel = parallel == "1"
    model.rs_unplanned_period = int(os.getenv("QWEN_RS_UNPLANNED_PERIOD", "0"))
    if model.rs_unplanned_period not in (0, 2, 4, 8, 12, 16) or (
        model.rs_unplanned_period and model.rs_prefill != "1"
    ):
        raise ValueError("QWEN_RS_UNPLANNED_PERIOD requires asynchronous RS and a valid interval")
    model.rs_packed_period = int(os.getenv("QWEN_RS_PACKED_PERIOD", "0"))
    if model.rs_packed_period not in (0, 2, 4, 8, 12, 16) or (
        model.rs_packed_period and (model.rs_order != "wave" or model.rs_prefill != "1")
    ):
        raise ValueError("QWEN_RS_PACKED_PERIOD needs a wave schedule and a valid layer interval")
    if model.rs_parallel:
        # Keep the reduction group and its rank order fixed. Only gathers
        # use the second group. Never create a group from a request path.
        model.rs_gather = dist.new_group(ranks=list(range(model.tp)))
        model.rs_alternate = torch.npu.Stream()


def _windows(batch, budget):
    """Keep each virtual chunk identical to a separate dense prefill call.

    A packed prompt or incompatible cut goes through the established two-way
    splitter. No new window splits a GDN tile, strands a short singleton or
    changes the rectangular grouping between ranks.
    """
    length = batch.ids.size(1)
    n = len(batch.rows)
    width, rem = divmod(budget, n)
    if (
        batch.sizes is not None
        or rem
        or width < 256
        or width % 128
        or width >= length
        or (n == 1 and 0 < length % width < 256)
    ):
        return [(0, length)]
    return [(i, min(i + width, length)) for i in range(0, length, width)]


@lru_cache(maxsize=64)
def _schedule(n, layers, order):
    """Pair (stage, lane), strictly increasing along each dependency axis.

    Even stages are attention, odd stages MLP. Stagger lets a ready MLP
    precede the next window's attention without reordering two writes to
    the same GDN or KV state. All ranks derive this list from metadata.
    """
    jobs = [(i, j) for i in range(2 * layers) for j in range(n)]
    if order == "stagger" and n > 2:
        jobs.sort(key=lambda t: (t[0] * n + 2 * t[1], t[0]))
    return tuple(jobs)


def _gate_rows(n):
    # All ranks gather exactly the real shards, including the existing
    # TP alignment. Only the local fused GEMM sees up to 127 extra rows.
    return (n + 127) // 128 * 128 if 2432 < n <= 32768 else n


def _attention_partial(proj, out, gate, pad):
    """Keep the gated FIA result in a TP-aligned input to the packed O projection."""
    n = out.numel() // 1536
    if out.shape != gate.shape or out.shape[-2:] != (6, 256) or pad != -n % 4 or not pad:
        raise ValueError("Expected a TP4 gated attention result with a tail")
    # No extra KV access. Only the row-local projection sees the duplicates.
    rows = out.new_empty((n + pad, 1536))
    torch.mul(out, gate.sigmoid(), out=rows[:n].view_as(out))
    rows[n:].copy_(rows[n - 1 : n])
    return proj(rows)


def _can_pad_attention(attn, x):
    return (
        isinstance(attn, Attention)
        and attn.indexer is None
        and (attn.heads, attn.kv, attn.d) == (6, 1, 256)
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and x.size(-1) == 5120
        and 2048 <= x.numel() // 5120 <= 10240
        and getattr(attn.o, "packed_mm", None) is not None
        and attn.o.weight.shape == (40, 48, 128, 32)
        and attn.o.weight.dtype == torch.int8
        and attn.o.scale is not None
        and attn.o.scale.shape == (5120,)
        and attn.o.scale.dtype == torch.bfloat16
    )


class _Half:
    def __init__(self, model, x, batch, main, side):
        self.model, self.batch = model, batch
        self.main, self.side = main, side
        self.group = model.rs_gather if side is not None and model.rs_parallel else None
        self.done = torch.npu.Event() if side is not None else None
        self.pad = -batch.ids.numel() % model.tp
        self.down_pad = bool(self.pad and getattr(model, "rs_down_pad", False))
        self.gdn_pad = self.pad if getattr(model, "rs_gdn_pad", False) else 0
        self.attn_pad = self.pad if getattr(model, "rs_attn_pad", False) else 0
        self.initial = self._padded(x)
        self.x = self.initial[: batch.ids.numel()].view_as(x)
        self.local = self.initial.chunk(model.tp)[model.rank]
        self.pending = self.partial = None
        self.gate_buffers = None
        self.taps = []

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
            residual = self.local + delta
            spark = getattr(model, "dspark", None)
            if spark is not None and len(model.layers) - 1 in spark.taps:
                self._capture(spark, residual)
            last = norm(residual)
            if self.group is None:
                return (_gather(last, model.tp),)
            dst = torch.empty_like(self.initial)
            dist.all_gather_into_tensor(dst, last, group=self.group, async_op=True).wait()
            return (dst,)
        dual = isinstance(following, Delta)
        ops = model.prefill_ops
        op = ops.gamma_add_rmsnorm_quant_dual if dual else ops.gamma_add_rmsnorm_quant
        q, step, self.local, *hidden = op(delta, self.local, norm.weight, norm.eps, 0.0)
        jobs = []

        # following=None denotes the post-attention normalization here.
        # Reuse one private pair per lane, allocated on its producer stream.
        # submit() orders the next write after the main-stream MLP consumer.
        buffers = None
        if following is None and getattr(model, "rs_gate_pad", False):
            n = q.size(0) * model.tp
            rows = _gate_rows(self.batch.ids.numel())
            if rows > n:
                if self.gate_buffers is None:
                    self.gate_buffers = (q.new_zeros((rows, q.size(1))), step.new_ones(rows))
                buffers = self.gate_buffers

        def gather(src, buffer=None):
            n = src.size(0) * model.tp
            dst = buffer if buffer is not None else src.new_empty((n, *src.shape[1:]))
            target = dst[:n] if buffer is not None else dst
            work = dist.all_gather_into_tensor(target, src, group=self.group, async_op=True)
            jobs.append((dst, src, work))

        try:
            gather(q, buffers[0] if buffers else None)
            gather(step.reshape(-1), buffers[1] if buffers else None)
            if dual:
                gather(F.linear(hidden[0], following.rs_ab))
        finally:
            for _, _, work in jobs:
                work.wait()
        spark = getattr(model, "dspark", None)
        if spark is not None and norm in spark.boundaries:
            self._capture(spark, self.local)
        return tuple(dst for dst, _, _ in jobs)

    def _capture(self, spark, rows):
        # Retain our complete hidden rows across tap layers. Project once at
        # the last tap, on the same stream that produced the residuals.
        if hasattr(self, "ds_parts"):
            self._capture_compact(spark, rows)
            return
        keep = getattr(self, "ds_keep", None)
        if keep is not None:
            self._capture_window(spark, rows, *keep)
            return
        self.taps.append(rows)
        if len(self.taps) == len(spark.taps):
            local = spark.project(self.taps)
            dst = torch.empty_like(self.initial)
            dist.all_gather_into_tensor(dst, local, group=self.group, async_op=True).wait()
            self.context = dst[: self.batch.ids.numel()].view_as(self.x)
            self.taps.clear()

    def _capture_compact(self, spark, rows):
        # Each rank owns a contiguous shard. Pack in position order and
        # communicate a common number of rows even on empty ranks.
        parts, counts = self.ds_parts
        stride = max(counts)
        if not stride:
            self.context = []
            return
        self.taps.append(rows)
        if len(self.taps) != len(spark.taps):
            return
        rank = self.model.rank
        src = rows.new_zeros(stride, rows.size(1))
        if counts[rank]:

            def select(t):
                spans = parts[rank]
                return (
                    t[slice(*spans[0])]
                    if len(spans) == 1
                    else torch.cat([t[i:j] for i, j in spans])
                )

            src[: counts[rank]].copy_(spark.project([select(t) for t in self.taps]))
        self.taps.clear()
        dst = src.new_empty(stride * self.model.tp, rows.size(1))
        dist.all_gather_into_tensor(dst, src, group=self.group, async_op=True).wait()
        self.context = [dst[i * stride : i * stride + n] for i, n in enumerate(counts) if n]

    def _capture_window(self, spark, rows, lo, hi):
        # Only the draft's sink page and suffix can be queried. All ranks
        # agree on the interval, even ranks with no visible rows of their own.
        if lo == hi:
            self.context = self.x
            return
        shard = len(rows)
        offset = self.model.rank * shard
        start, end = max(lo - offset, 0), min(hi - offset, shard)
        self.taps.append(rows[start:end] if end > start else None)
        if len(self.taps) != len(spark.taps):
            return
        stride = min(hi - lo, shard)
        part = rows.new_zeros(stride, rows.size(1))
        if start < end:
            part[: end - start].copy_(spark.project(self.taps))
        self.taps.clear()
        dst = part.new_empty(stride * self.model.tp, rows.size(1))
        dist.all_gather_into_tensor(dst, part, group=self.group, async_op=True).wait()
        self.context = torch.zeros_like(self.x)
        for rank in range(self.model.tp):
            a, b = max(lo, rank * shard), min(hi, (rank + 1) * shard)
            if a < b:
                self.context[0, a:b].copy_(dst[rank * stride : rank * stride + b - a])

    def submit(self, data, norm, following=None):
        # Keep the main-stream partial alive through the consumer wait.
        # Direct GDN stores and aligned FFN partials already have the
        # correct TP tail. Unpadded attention stays on the ordinary path.
        if (self.down_pad or self.gdn_pad or self.attn_pad) and data.shape == self.initial.shape:
            self.partial = data.contiguous()
        else:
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
            if self.gdn_pad and isinstance(attn, Delta):
                return attn(layer.pre(self.x), b, rs_pad=self.gdn_pad)
            return attn(layer.pre(self.x), b)
        q, step, *extra = self.take()
        shape = (*b.ids.shape, -1)
        if isinstance(attn, Delta):
            y = attn.input_projection(b).from_quant(q, step, self.x.dtype)
            qkvz = tuple(t.view(shape) for t in y) if isinstance(y, tuple) else y.view(shape)
            ab = extra[0].view(*b.ids.shape, self.model.tp, -1)[..., self.model.rank, :]
            if self.gdn_pad:
                return attn(None, b, qkvz=qkvz, ab=ab, rs_pad=self.gdn_pad)
            return attn(None, b, qkvz=qkvz, ab=ab)
        qkv = attn.qkv.from_quant(q, step, self.x.dtype).view(shape)
        if self.attn_pad and _can_pad_attention(attn, self.x):

            def after_kv(query, gate):
                return _attention_partial(attn.o, attn.ascend(query, b), gate, self.attn_pad)

            return attn.projected(qkv, b, after_kv=after_kv)
        return attn.projected(qkv, b)

    def mlp(self, layer, compact=None):
        q, step = self.take()
        if compact is not None:
            q, step = compact(q), compact(step)
        proj = layer.mlp.gate_up
        hook = self.model.rs_gate16
        if hook is not None:
            rows = q.size(0)
            if getattr(self.model, "rs_gate_pad", False):
                padded = _gate_rows(rows)
                # The TP-aligned tail may already reach the 128-row tile.
                # Its lanes are duplicates of a real row, independent of it.
                if padded > rows and self.pending[0].size(0) == padded:
                    q, step = self.pending
            if hook[0].eligible(q.size(0), proj):
                fused = getattr(self.model, "rs_gate34", None)
                if fused is not None and compact is None and 2560 <= q.size(0) <= 10240:
                    from .gate34 import project

                    aligned = self.initial.size(0) if self.down_pad else rows
                    return project(fused, q, step, proj, layer.mlp.out, rows, aligned)
                y = hook[0].run(q, proj.weight, proj.scale, step, hook[1])
                if self.down_pad:
                    aligned = self.initial.size(0)
                    if y.size(0) >= aligned:
                        # Use 1..3 extra row-local outputs as storage for the
                        # existing RS tail, never the whole Gate16 tile. Keep
                        # the original last-row replica even in dummy lanes.
                        partial = _down(self.model, layer.mlp.out, y[:aligned])
                        partial[rows:].copy_(partial[rows - 1 : rows])
                        return partial
                return _down(self.model, layer.mlp.out, y[:rows])
            q, step = q[:rows], step[:rows]
        gate = proj.from_quant(q, step, self.x.dtype)
        return _down(self.model, layer.mlp.out, swiglu(gate))


def _thirds(sizes, tolerance=128):
    """Return three contiguous groups of (index, offset, length) triples.

    A cut inside a request is always relative to that request, never a
    multiple of 128 in the flat buffer. Prefer an existing boundary if it
    avoids splitting a request without leaving the kernel's supported range.
    """
    total = sum(sizes)
    if total < 9216 or min(sizes) < 1:
        raise ValueError("Three-way overlap requires at least 9216 real tokens")
    bounds = [0]
    for length in sizes:
        bounds.append(bounds[-1] + length)

    def boundary(target, distance):
        near = min(bounds, key=lambda b: abs(b - target))
        if abs(near - target) <= distance:
            return near
        start = max(b for b in bounds if b < target)
        return start + ((target - start + 64) // 128) * 128

    a, b = boundary(total // 3, tolerance), boundary((2 * total) // 3, tolerance)
    if tolerance != 128 and not all(2560 <= width <= 10240 for width in (a, b - a, total - b)):
        a, b = boundary(total // 3, 128), boundary((2 * total) // 3, 128)
    return tuple(
        tuple(
            (i, max(left, p) - p, min(right, q) - max(left, p))
            for i, (p, q) in enumerate(pairwise(bounds))
            if left < q and right > p
        )
        for left, right in ((0, a), (a, b), (b, total))
    )


def _third_parts(model, x, batch, main, side, alternate):
    sizes = batch.sizes or [batch.ids.size(1)]
    parts = []
    begin = 0
    for index, group in enumerate(_thirds(sizes, getattr(model, "rs_boundary", 128))):
        rows = [batch.rows[i] for i, _, _ in group]
        starts = [batch.starts[i] + offset for i, offset, _ in group]
        lengths = [count for _, _, count in group]
        end = begin + sum(lengths)
        segment = Batch(
            model.layout,
            batch.ids[:, begin:end].contiguous(),
            rows,
            starts,
            prefill=True,
            lengths=lengths if len(group) > 1 else None,
        )
        stream = alternate if index % 2 else side
        parts.append(_Half(model, x[:, begin:end], segment, main, stream))
        begin = end
    return 1, parts


def _slice_stride(model, length):
    stride = getattr(model, "rs_slice", 0)
    if stride and length > 2 * stride and not 0 < length % stride < 2560:
        return stride
    return 0


class RSPlan:
    """Reuse position-only data for complete singleton prompts. No graph capture."""

    def __init__(self, model, value):
        mode, _, width = value.partition(":")
        if mode != "plan" or not width.isdecimal():
            raise ValueError("QWEN_RS_REPLAY expects 0 or plan:<width>")
        width = int(width)
        self.stride = _slice_stride(model, width)
        layout = self.layout = model.layout
        if (
            not self.stride
            or model.rs_prefill != "1"
            or model.tp != 4
            or not 0 < model.overlap_threshold <= width <= model.max_length
            or model.rs_three_min
            or not layout.pooled
            or layout.backend != "infer_ops"
        ):
            raise ValueError("QWEN_RS_REPLAY requires sliced TP4 RS, paged KV and infer_ops")
        self.slots = torch.arange(layout.slots, device=layout.device)
        self.fresh = self.slots * (layout.draft + 1)
        ids = layout.steps.new_zeros((1, width))
        b = self.template = Batch(layout, ids, [0], [0], prefill=True)
        b.rs_segments = []
        for begin in range(0, width, self.stride):
            lane = Batch(layout, ids[:, begin : begin + self.stride], b.rows, [begin], prefill=True)
            lane.block_table, lane.slots, lane.pages = b.block_table, b.slots, b.pages
            if not begin:
                lane.fresh = b.fresh
            b.rs_segments.append(lane)

    def matches(self, model, ids, rows, starts, next_ids, lengths):
        return (
            next_ids is None
            and lengths is None
            and len(rows) == 1
            and starts[0] == 0
            and 0 <= rows[0] < self.layout.slots
            and ids.shape == self.template.ids.shape
            and ids.dtype == self.template.ids.dtype
            and ids.device == self.template.ids.device
            and model.layout is self.layout
            and self.layout.capture is None
            and model.rs_slice == self.stride
            and not model.rs_three_min
            and model.rs_prefill == "1"
        )

    def stage(self, b, row, ids):
        # One inference thread per model. Every mutable binding is refreshed,
        # even on consecutive requests for the same logical slot.
        layout = self.layout
        b.rows[0] = row
        b.ids.copy_(ids)
        b.block_table.copy_(layout.blocks[row : row + 1])
        b.pages.copy_(layout.pages[row, :1])
        b.fresh.copy_(self.fresh[row : row + 1])
        b.slots.copy_(self.slots[row : row + 1])
        b.offsets = layout.physical(b.block_table, b.positions)
        for lane in b.rs_segments:
            # RS_SLICE guarantees 128-token aligned interior boundaries.
            lane.offsets = b.offsets[lane.starts[0] : lane.lengths[0]]


def _parts(model, x, batch, main, side, alternate):
    minimum = getattr(model, "rs_three_min", 0)
    if (
        minimum
        and minimum <= batch.ids.size(1) <= 29952
        and (batch.sizes is not None or len(batch.rows) == 1)
    ):
        return _third_parts(model, x, batch, main, side, alternate)
    # Dense singletons can use one lane per slice. Keep a complete tile
    # at every interior boundary and retain the existing path for short tails.
    length = batch.ids.size(1)
    stride = _slice_stride(model, length)
    if stride and batch.sizes is None and len(batch.rows) == 1:
        prepared = getattr(batch, "rs_segments", None)
        segments = []
        for i, begin in enumerate(range(0, length, stride)):
            end = min(length, begin + stride)
            current = (
                prepared[i]
                if prepared is not None
                else Batch(
                    model.layout,
                    batch.ids[:, begin:end].contiguous(),
                    batch.rows,
                    [batch.starts[0] + begin],
                    prefill=True,
                )
            )
            segments.append(
                _Half(model, x[:, begin:end], current, main, alternate if i % 2 else side)
            )
        return 1, segments
    spans = _windows(batch, model.rs_window)
    halves = []
    for begin, end in spans:
        current, data = batch, x
        if len(spans) > 1:
            current = Batch(
                model.layout,
                batch.ids[:, begin:end].contiguous(),
                batch.rows,
                [s + begin for s in batch.starts],
                prefill=True,
            )
            data = x[:, begin:end]
        dim, cut, first, second = _split(model.layout, current)
        a, b = data.split((cut, data.size(dim) - cut), dim=dim)
        halves.extend(
            (_Half(model, a, first, main, side), _Half(model, b, second, main, alternate))
        )
    return dim, halves


def _join(dim, halves, context=False):
    def get(h):
        return h.context if context else h.take()[0].view_as(h.x)

    if dim == 1:
        # For a single sequence, all boundaries are chronological.
        return torch.cat([get(h) for h in halves], dim=1)
    if len(halves) == 2:
        return torch.cat([get(h) for h in halves], dim=0)
    # Consecutive pairs cover the same rows in each time window. Cat by
    # sequence and then by time to restore the original [batch, time] order.
    return torch.cat(
        [torch.cat([get(h) for h in halves[i : i + 2]], dim=0) for i in range(0, len(halves), 2)],
        dim=1,
    )


def _draft_spans(batch, halves, window):
    """Intersect the draft's two visible spans with chronological RS partitions."""
    visible = window.history_segments(batch.starts, batch.ids.numel())
    start = 0
    for h in halves:
        end = start + h.batch.ids.numel()
        spans = [
            (max(i, start) - start, min(j, end) - start)
            for i, j in visible
            if i < end and j > start
        ]
        if not spans:
            h.ds_keep = (0, 0)
        elif len(spans) == 1 and spans[0] != (0, end - start):
            h.ds_keep = spans[0]
        start = end


def _compact_spans(batch, halves, window, tp):
    sizes = batch.sizes if batch.sizes is not None else [batch.ids.numel()]
    visible = window.packed_segments(batch.starts, sizes)
    base = 0
    for h in halves:
        end = base + h.batch.ids.numel()
        shard = (end - base + tp - 1) // tp
        parts = []
        for rank in range(tp):
            a = base + rank * shard
            b = min(end, a + shard)
            parts.append(
                [(max(i, a) - a, min(j, b) - a) for i, j in visible if a < b and i < b and j > a]
            )
        h.ds_parts = (parts, [sum(j - i for i, j in spans) for spans in parts])
        base = end
    return visible


def _draft_context(dim, halves, visible):
    if visible is None:
        return _join(dim, halves, context=True).flatten(0, 1)
    return visible, torch.cat([x for h in halves for x in h.context])


def forward(model, x, batch):
    side = model.rs_stream if model.rs_prefill == "1" else None
    main = torch.npu.current_stream() if side is not None else None
    alternate = model.rs_alternate if side is not None and model.rs_parallel else side
    dim, halves = _parts(model, x, batch, main, side, alternate)
    try:
        spark = getattr(model, "dspark", None)
        visible = None
        if (
            getattr(spark, "compact", False)
            and dim == 1
            and (batch.sizes is not None or len(batch.rows) == 1)
        ):
            visible = _compact_spans(batch, halves, spark.window, model.tp)
        elif (
            getattr(spark, "window", None) is not None
            and dim == 1
            and batch.sizes is None
            and len(batch.rows) == 1
        ):
            _draft_spans(batch, halves, spark.window)
        last = None
        if getattr(batch, "rs_last", None) is not None:
            from .rs_last import plan

            last = plan(model, batch, dim, halves)
        period = (
            getattr(model, "rs_period", 0)
            if main is not None and hasattr(batch, "rs_segments")
            else 0
        )
        if main is not None and getattr(batch, "sizes", None) is not None:
            period = getattr(model, "rs_packed_period", 0)
        if main is not None and not period and not hasattr(batch, "rs_segments"):
            period = getattr(model, "rs_unplanned_period", 0)
        fence = None
        for stage, index in _schedule(len(halves), len(model.layers), model.rs_order):
            # Bound host distance without pausing the device. At the start of
            # each group, only wait for work older than one complete group.
            if period and index == 0 and stage and stage % (2 * period) == 0:
                previous = fence
                fence = torch.npu.Event()
                fence.record(main)
                if previous is not None:
                    previous.synchronize()
            i = stage // 2
            layer, h = model.layers[i], halves[index]
            if last is not None and i + 1 == len(model.layers):
                if stage % 2 == 0:
                    last.attention(h, layer.attn, index)
                continue
            if stage % 2 == 0:
                h.submit(h.attention(layer), layer.post)
            else:
                following = model.layers[i + 1] if i + 1 < len(model.layers) else None
                h.submit(
                    h.mlp(layer),
                    following.pre if following else model.norm,
                    following.attn if following else None,
                )
        if last is not None:
            if spark is not None:
                batch.ds_context = _draft_context(dim, halves, visible)
            return last.finish(x, halves, model.layers[-1])
        result = _join(dim, halves)
        if getattr(model, "dspark", None) is not None:
            batch.ds_context = _draft_context(dim, halves, visible)
        return result
    finally:
        if side is not None:
            # Join both directions before releasing final buffers, including
            # on an exception. No device-wide synchronization in the hot path.
            main.wait_stream(side)
            if alternate is not side:
                main.wait_stream(alternate)
                alternate.wait_stream(main)
            side.wait_stream(main)
