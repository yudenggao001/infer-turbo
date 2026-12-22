"""Qwen4 QSA for unpadded text. Each cache row is an independent token stream."""

import torch


def _normalize_rotate(x, scale, eps, cos, sin):
    y = x.float()
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * scale).to(x.dtype)
    rotary = cos.size(-1)
    part = y[..., :rotary]
    left, right = part.chunk(2, dim=-1)
    rotated = part * cos + torch.cat((-right, left), dim=-1) * sin
    return torch.cat((rotated, y[..., rotary:]), dim=-1)


def _dense(q, k, v, offset):
    """All completed blocks fit the budget. Share KV across queries and GQA heads."""
    length, heads, dim = q.shape
    kv = k.size(-2)
    grouped = q.view(length, kv, -1, dim).transpose(0, 1).reshape(kv, -1, dim)
    scores = (grouped @ k.permute(1, 2, 0)) * dim**-0.5
    if length > 1:
        times = torch.arange(k.size(0), device=q.device)
        future = times[None, :] > times[offset:, None]
        scores.view(kv, length, -1, k.size(0)).masked_fill_(future[None, :, None, :], -torch.inf)
    probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    context = probs @ v.transpose(0, 1)
    return context.view(kv, length, -1, dim).transpose(0, 1).reshape(length, heads, dim)


def _sparse(q, k, v, ids, invalid):
    """Gather only selected KV rows, without replication across query heads."""
    length, heads, dim = q.shape
    kv = k.size(-2)
    selected = ids.flatten()

    def take(bank):
        return bank.index_select(0, selected).view(length, -1, kv, dim).transpose(1, 2)

    scores = (q.view(length, kv, -1, dim) @ take(k).transpose(-1, -2)) * dim**-0.5
    scores.masked_fill_(invalid[:, None, None, :], -torch.inf)
    probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return (probs @ take(v)).view(length, heads, dim)


class QSA:
    """Layer-local Qwen sparse indexer with append-only compressed-key storage.

    The indexer sees all its query heads on each TP rank. Its selected token
    indices are shared by the local main attention heads. Partial groups carry
    raw keys between calls. A new sequence at offset zero ignores old cache data.
    """

    def __init__(self, w, prefix, slots, capacity, cos, sin):
        cfg = w.cfg
        self.heads = cfg.indexer_n_heads
        self.dim = cfg.indexer_head_dim
        self.ratio = cfg.indexer_compress_ratio
        self.budget = cfg.indexer_budget
        self.eps = cfg.rms_norm_eps
        self.capacity = capacity
        self.cos, self.sin = cos, sin
        if (
            cfg.indexer_kv_heads != 1
            or min(self.heads, self.dim, self.ratio, self.budget) < 1
            or self.budget % self.ratio
            or cos.shape != sin.shape
            or cos.size(0) < capacity
            or cos.size(-1) > self.dim
            or cos.size(-1) % 2
        ):
            raise ValueError("Invalid Qwen4 indexer head geometry, token budget or rotary cache")
        self.project = w.project((prefix + "index_qk_proj",))
        self.q_scale = 1 + w.tensor(prefix + "q_layernorm.weight").float()
        self.k_scale = 1 + w.tensor(prefix + "k_layernorm.weight").float()
        self.keys = torch.empty(
            slots, capacity // self.ratio, self.dim, device=w.device, dtype=w.dtype
        )
        self.tail = self.keys.new_empty((slots, self.ratio - 1, self.dim))
        self.offsets = torch.arange(self.ratio, device=w.device)
        self.groups = torch.arange(capacity // self.ratio, device=w.device)

    def _append(self, row, start, raw):
        first, pending = divmod(start, self.ratio)
        if pending:
            raw = torch.cat((self.tail[row, :pending], raw))
        count, left = divmod(len(raw), self.ratio)
        if left:
            self.tail[row, :left].copy_(raw[-left:])
        if count:
            span = slice(first * self.ratio, (first + count) * self.ratio, self.ratio)
            groups = raw[: count * self.ratio].reshape(count, self.ratio, self.dim)
            # Pool unnormalized keys first. The position is the first token
            # of each group, even when that token came from a previous call.
            pooled = groups.float().mean(1).to(raw.dtype)
            self.keys[row, first : first + count] = _normalize_rotate(
                pooled,
                self.k_scale,
                self.eps,
                self.cos[span],
                self.sin[span],
            )

    def _select(self, index_q, keys, start):
        """Top-k over complete causal groups plus a compulsory partial tail."""
        length = len(index_q)
        end = start + length
        n_groups = end // self.ratio
        query = _normalize_rotate(
            index_q,
            self.q_scale,
            self.eps,
            self.cos[start:end, None],
            self.sin[start:end, None],
        )
        scores = query.float().flatten(0, 1) @ keys[:n_groups].t()
        scores = scores.view(length, self.heads, n_groups).relu_().sum(1)
        positions = torch.arange(start + 1, end + 1, device=index_q.device)[:, None]
        complete = positions // self.ratio
        candidates = self.groups[:n_groups]
        # All-negative heads give exactly zero. Prefer the earlier group for
        # this tie independently of chunk size, without sorting all groups.
        scores = torch.where(scores == 0, -(candidates.float() + 1), scores)
        scores.masked_fill_(candidates >= complete, -torch.inf)
        chosen = scores.topk(self.budget // self.ratio, dim=-1, sorted=False).indices
        tokens = (chosen[..., None] * self.ratio + self.offsets).flatten(1)
        tail = complete * self.ratio + self.offsets[:-1]
        ids = torch.cat((tokens, tail), dim=1)
        invalid = ids >= positions
        return ids.masked_fill(invalid, 0), invalid

    @torch.no_grad()
    def __call__(self, x, q, k_cache, v_cache, rows, starts):
        """Return [B,T,Nq,D] after the caller has appended the main K and V."""
        batch, length = x.shape[:2]
        if (
            len(rows) != batch
            or len(starts) != batch
            or len(set(rows)) != batch
            or length < 1
            or any(r < 0 or r >= len(self.keys) for r in rows)
            or any(s < 0 or s + length > self.capacity for s in starts)
            or q.shape[:2] != x.shape[:2]
            or q.size(2) % k_cache.size(2)
        ):
            raise ValueError("Invalid QSA batch, cache row or token range")
        # The first unselected complete group occurs at budget + ratio tokens.
        dense_limit = self.budget + self.ratio - 1
        if self.capacity > dense_limit:
            projection = self.project(x).view(batch, length, self.heads + 1, self.dim)
        result = torch.empty_like(q, memory_format=torch.contiguous_format)
        # Bound each gather to 64 MiB. Neither the index scores nor the main
        # attention weights ever have two unbounded context-length dimensions.
        kv_bytes = dense_limit * k_cache.size(-2) * k_cache.size(-1) * k_cache.element_size()
        tile = min(128, max(1, (64 << 20) // kv_bytes))
        for i, (row, start) in enumerate(zip(rows, starts)):
            k, v = k_cache[row], v_cache[row]
            if self.capacity > dense_limit:
                self._append(row, start, projection[i, :, -1])
            dense = min(length, max(0, dense_limit - start))
            for begin in range(0, dense, 128):
                stop = min(dense, begin + 128)
                result[i, begin:stop] = _dense(
                    q[i, begin:stop],
                    k[: start + stop],
                    v[: start + stop],
                    start + begin,
                )
            if dense == length:
                continue
            keys = self.keys[row, : (start + length) // self.ratio].float()
            for begin in range(dense, length, tile):
                stop = min(length, begin + tile)
                ids, invalid = self._select(projection[i, begin:stop, :-1], keys, start + begin)
                result[i, begin:stop] = _sparse(q[i, begin:stop], k, v, ids, invalid)
        return result
