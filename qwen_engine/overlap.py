"""Interleave two prefill microbatches on a single compute stream.

HCCL owns the asynchronous communication stream. Both halves always run
their activations, GDN updates and KV writes on the caller's stream in
causal order. Only the reductions of distinct projection outputs overlap.
"""

import torch
import torch.distributed as dist

from .attention import Batch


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

    # Packed prompt tails use a flat token axis. Split only between requests
    # and rebuild local query lengths and per-sequence block tables.
    ends = batch.cumulative
    n = min(range(1, len(rows)), key=lambda i: abs(2 * ends[i - 1] - ends[-1]))
    cut = ends[n - 1]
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


def forward(model, x, batch):
    """Wait on each in-place sum immediately before its first consumer."""
    dim, cut, first, second = _split(model.layout, batch)
    a, b = x.split((cut, x.size(dim) - cut), dim=dim)
    halves = (_Half(a, first, model.overlap_serial), _Half(b, second, model.overlap_serial))
    try:
        for layer in model.layers:
            for h in halves:
                h.reduce(layer.attn(layer.pre(h.residual()), h.batch))
            for h in halves:
                h.reduce(layer.mlp(layer.post(h.residual())))
        return model.norm(torch.cat([h.residual() for h in halves], dim=dim))
    finally:
        # If a projection raises, a reduction for the other half may still
        # own its output. Successful paths have already consumed both works.
        for h in halves:
            h.wait()
