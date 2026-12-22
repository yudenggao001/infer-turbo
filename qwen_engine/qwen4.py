"""Qwen4 gated residual streams and per-layer hashed n-gram embeddings."""

import math
import os
import re
from itertools import accumulate

import torch
import torch.distributed as dist
from torch.nn import functional as F


class _GroupRMS:
    def __init__(self, w, name):
        self.hidden, self.eps = w.cfg.hidden_size, w.cfg.rms_norm_eps
        self.scale = 1 + w.tensor(name + ".weight", torch.float32)

    def __call__(self, x):
        streams = x.unflatten(-1, (-1, self.hidden)).float()
        inverse = torch.rsqrt(streams.square().mean(-1, keepdim=True) + self.eps)
        return ((streams * inverse).flatten(-2) * self.scale).to(x.dtype)


class _Pair:
    """Merge compatible projections while allowing mixed-precision checkpoints."""

    def __init__(self, w, left, right):
        weight = w.raw(left + ".weight")
        self.width = weight.shape[0]
        if weight.dtype == w.raw(right + ".weight").dtype:
            self.left = w.project((left,), (right,))
            self.right = None
        else:
            self.left, self.right = w.project((left,)), w.project((right,))

    def __call__(self, x):
        y = self.left(x)
        if self.right is None:
            return y[..., : self.width], y[..., self.width :]
        return y, self.right(x)


class Hyper:
    """Read a single sublayer input from the streams and compute its write gates."""

    def __init__(self, w, prefix, combine=True):
        self.count = w.cfg.hc_count
        self.norm = _GroupRMS(w, prefix + "hc_norm")
        self.combine = combine
        down = prefix + "input_mix_weight_down"
        self.down = (
            _Pair(w, down, prefix + "block_inject_weight") if combine else w.project((down,))
        )
        self.up = w.project((prefix + "input_mix_weight_up",))

    def __call__(self, x):
        normalized = self.norm(x)
        if self.combine:
            bottleneck, inject = self.down(normalized)
        else:
            bottleneck = self.down(normalized)
        gate = self.up(F.silu(bottleneck / self.count)).sigmoid()
        mixed = (normalized * gate).unflatten(-1, (self.count, -1)).mean(-2)
        if self.combine:
            return mixed, 2 * torch.sigmoid(inject / self.count)
        return mixed


def _hash_parameters(c, layer_index):
    """Rebuild the deterministic checkpoint hash buffers if omitted at export."""
    heads = (c.ngram_size - 1) * c.heads_per_ngram
    sizes = []
    candidate = c.ngram_vocab_size_base
    while len(sizes) < (layer_index + 1) * heads:
        if candidate >= 2 and all(candidate % d for d in range(2, math.isqrt(candidate) + 1)):
            sizes.append(candidate)
        candidate += 1
    sizes = torch.tensor(sizes[-heads:], dtype=torch.long)
    offsets = sizes.cumsum(0) - sizes

    # SplitMix64 generates odd multipliers bounded to keep token products
    # within signed int64. Only the initialization step wraps modulo 2**64.
    mask, step = (1 << 64) - 1, 0x9E3779B97F4A7C15
    seed = c.seed + 10007 * layer_index
    bound = max(1, ((1 << 63) - 1) // c.vocab_size // 2)
    multipliers = []
    for lag in range(c.ngram_size):
        h = (seed + (lag + 2) * step) & mask
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask
        multipliers.append(1 + 2 * ((h ^ (h >> 31)) % bound))
    return torch.tensor(multipliers, dtype=torch.long), sizes, offsets


def _parts(w, prefix):
    if prefix + "weight" in w.names:
        return [w.raw(prefix + "weight")]
    pattern = re.compile(re.escape(prefix) + r"shard_(\d+)\.weight")
    parts = sorted((int(m[1]), key) for key in w.names if (m := pattern.fullmatch(key)))
    if not parts or [i for i, _ in parts] != list(range(w.cfg.split_ngram_parts)):
        raise ValueError(f"Missing or inconsistent PLE shards for {prefix}")
    return [w.raw(key) for _, key in parts]


class _Table:
    """Keep CPU safetensors mapped, or load just this rank's interval into HBM."""

    def __init__(self, w, prefix, width, min_rows):
        parts = _parts(w, prefix)
        if any(
            p.ndim != 2
            or p.shape[1] != width
            or p.dtype != parts[0].dtype
            or not p.is_floating_point()
            for p in parts
        ):
            raise ValueError(f"Invalid PLE weight layout for {prefix}")
        ends = list(accumulate(map(len, parts)))
        if ends[-1] < min_rows:
            raise ValueError(f"PLE table {prefix} is shorter than the configured hash ranges")
        mode = os.getenv("QWEN_PLE_DEVICE", "cpu")
        self.device, self.dtype, self.tp = w.device, w.dtype, w.tp
        if mode == "cpu":
            self.parts = parts
            self.ends = torch.tensor(ends[:-1])
            self.starts = [0] + ends[:-1]
        elif mode == "tp":
            self.parts = None
            self.begin, self.end = (ends[-1] * i // w.tp for i in (w.rank, w.rank + 1))
            # One extra zero row stands for all out-of-shard lookups.
            self.weight = torch.empty(
                self.end - self.begin + 1, width, device=w.device, dtype=w.dtype
            )
            self.weight[-1].zero_()
            for part, stop in zip(parts, ends):
                start = stop - len(part)
                lo, hi = max(start, self.begin), min(stop, self.end)
                if lo < hi:
                    self.weight[lo - self.begin : hi - self.begin].copy_(
                        part[lo - start : hi - start]
                    )
        else:
            raise ValueError("QWEN_PLE_DEVICE must be cpu or tp")

    def __call__(self, rows):
        if self.parts is None:
            local = (
                torch.where((rows >= self.begin) & (rows < self.end), rows, self.end) - self.begin
            )
            emb = F.embedding(local.to(self.device), self.weight)
            if self.tp > 1:
                dist.all_reduce(emb)
            return emb.flatten(-2)
        if len(self.parts) == 1:
            emb = F.embedding(rows, self.parts[0])
        else:
            # Group requests by file shard, then undo the grouping in-place.
            indices = rows.reshape(-1)
            groups, order = torch.bucketize(indices, self.ends, right=True).sort()
            shards, counts = torch.unique_consecutive(groups, return_counts=True)
            width = self.parts[0].shape[1]
            emb = self.parts[0].new_empty((indices.numel(), width))
            for i, positions in zip(shards.tolist(), order.split(counts.tolist())):
                selected = indices[positions] - self.starts[i]
                emb.index_copy_(0, positions, self.parts[i].index_select(0, selected))
            emb = emb.view(*rows.shape, width)
        return emb.flatten(-2).to(device=self.device, dtype=self.dtype)


class PLE:
    """Incremental PLE for unpadded batches. Slot reuse is indicated by start=0."""

    def __init__(self, w, prefix, layer_index, slots):
        c = w.cfg
        self.order, self.heads = c.ngram_size, c.heads_per_ngram
        self.hidden = c.hidden_size
        nheads = (self.order - 1) * self.heads
        if nheads <= 0 or c.ple_embed_dim % nheads or c.ple_conv_kernel_size < 1:
            raise ValueError("Invalid PLE embedding or convolution dimensions")
        eos = c.eos_token_id
        self.eos = eos[0] if isinstance(eos, list) else eos
        if self.eos is None:
            raise ValueError("PLE requires eos_token_id")
        p = prefix + "ple_embedding."
        keys = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        generated = _hash_parameters(c, layer_index)
        self.mul, sizes, offsets = (
            w.raw(p + k).long() if p + k in w.names else default
            for k, default in zip(keys, generated)
        )
        self.table = _Table(
            w, p + "ngram_embedding.", c.ple_embed_dim // nheads, int((sizes + offsets).max())
        )
        self.sizes, self.offsets = sizes.split(self.heads), offsets.split(self.heads)
        self.ids = torch.full((slots, self.order - 1), self.eos, dtype=torch.long)
        self.proj = _Pair(w, prefix + "key_proj", prefix + "value_proj")
        self.key, self.query, self.conv = (
            _GroupRMS(w, prefix + "norm_" + k) for k in ("key", "query", "conv")
        )
        self.kernel = w.tensor(prefix + "conv1d.weight").squeeze(1).T.contiguous()
        self.ctx = (c.ple_conv_kernel_size - 1) * self.order
        self.state = self.kernel.new_zeros(slots, self.ctx, c.hc_count * self.hidden)

    def _rows(self, ids, slots, reset):
        # Hash on the host for exact int64 remainder, including on 910B4.
        ids = ids.to(device="cpu", dtype=torch.long)
        slots = slots.cpu()
        history = self.ids.index_select(0, slots)
        if reset is not None:
            history[reset] = self.eos
        window = torch.cat((history, ids), 1)
        self.ids.index_copy_(0, slots, window[:, 1 - self.order :])
        mixed = ids * self.mul[0]
        crossed = torch.zeros_like(ids, dtype=torch.bool)
        rows = []
        for lag in range(1, self.order):
            previous = window[:, self.order - 1 - lag : -lag]
            # A token following EOS must not see IDs from the previous segment.
            mixed ^= previous.masked_fill(crossed, self.eos) * self.mul[lag]
            crossed |= previous == self.eos
            rows.append(mixed.unsqueeze(-1) % self.sizes[lag - 1] + self.offsets[lag - 1])
        return torch.cat(rows, -1)

    def __call__(self, x, ids, slots, starts):
        reset = torch.tensor([s == 0 for s in starts]) if 0 in starts else None
        embeddings = self.table(self._rows(ids, slots, reset))
        key, value = self.proj(embeddings)
        affinity = self.key(key) * self.query(x)
        score = affinity.unflatten(-1, (-1, self.hidden)).sum(-1) / math.sqrt(self.hidden)
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt())
        gated = (gate.unsqueeze(-1) * value.unsqueeze(-2)).flatten(-2)
        history = self.state.index_select(0, slots)
        if reset is not None:
            history.masked_fill_(reset.to(x.device)[:, None, None], 0)
        window = torch.cat((history, self.conv(gated)), 1)
        if self.ctx:
            self.state.index_copy_(0, slots, window[:, -self.ctx :])
        # Each tap is a strided time shift. This also covers one-token decode
        # without allocating a convolution padded to the entire prompt length.
        length = x.shape[1]
        out = window[:, :length].float() * self.kernel[0]
        for tap in range(1, len(self.kernel)):
            begin = tap * self.order
            out.addcmul_(window[:, begin : begin + length], self.kernel[tap])
        return gated + F.silu(out.to(x.dtype))
