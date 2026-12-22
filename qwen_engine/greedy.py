"""Optional full-vocabulary BF16 projection and TP greedy reduction paths."""

import os
import warnings

import torch
import torch.distributed as dist
import torch.nn.functional as F


def align_rows(h):
    """Use the same BF16 reduction path for singleton and batched vocabulary logits."""
    n = h.numel() // h.size(-1)
    if not 1 <= n <= 128:
        raise ValueError("Aligned target head requires 1..128 rows")
    rows = max(32, (n + 15) // 16 * 16)
    x = h.reshape(n, h.size(-1))
    return (x if rows == n else F.pad(x, (0, 0, 0, rows - n))), n


class FlatTop1:
    """Gather one score row and one local-ID row per TP rank."""

    def __init__(self, tp, positions, device):
        self.tp = tp
        self.score_rows = torch.arange(0, 2 * tp, 2, device=device)
        self.indices = torch.arange(2 * positions, device=device)

    def __call__(self, values, ids, stride):
        n = ids.numel()
        pair = torch.stack((values.flatten().float(), ids.flatten().float()))
        full = pair.new_empty(2 * self.tp, n)
        dist.all_gather_into_tensor(full, pair)
        # The local reduction and the rank reduction both prefer the first
        # maximum. Keep offsets integer even when the model uses BF16 logits.
        ranks = full.index_select(0, self.score_rows).argmax(0)
        base = (
            self.indices[n : 2 * n]
            if 2 * n <= self.indices.numel()
            else torch.arange(n, 2 * n, device=ids.device)
        )
        index = torch.add(base, ranks, alpha=2 * n)
        local = full.flatten().index_select(0, index).long()
        return torch.add(local, ranks, alpha=stride).view_as(ids)


class TiledHead:
    """Visit every vocabulary row in ID order, reducing each block immediately."""

    def __init__(self, parts):
        self.parts = tuple(parts)

    def __call__(self, h):
        return torch.cat([F.linear(h, p) for p in self.parts], dim=-1)

    def top1(self, h):
        values, ids = F.linear(h, self.parts[0]).max(-1)
        offset = self.parts[0].size(0)
        for p in self.parts[1:]:
            scores, local = F.linear(h, p).max(-1)
            # Equal scores belong to the earlier tile. Preserve torch.max's
            # first-NaN rule as well, including across block boundaries.
            take = (scores > values) | (scores.isnan() & ~values.isnan())
            ids = torch.where(take, local + offset, ids)
            values = torch.where(take, scores, values)
            offset += p.size(0)
        return values, ids


def matches(original, parts, slots, width, tp):
    """Check all reachable decode shapes before any graph uses the new layout."""
    g = torch.Generator().manual_seed(701)
    hidden = torch.randn(slots, width, original.size(1), generator=g).to(original)
    invalid = original.new_zeros(1, dtype=torch.int32)
    for batch in range(1, slots + 1):
        for n in sorted({1, width}):
            x = hidden[:batch, :n].contiguous()
            ref = F.linear(x, original)
            start = 0
            for p in parts:
                end = start + p.size(0)
                invalid += (F.linear(x, p) != ref[..., start:end]).any().int()
                start = end
            if start != original.size(0):
                raise ValueError("Tiled projection does not cover the full vocabulary")
    if tp > 1:
        dist.all_reduce(invalid)
    return invalid.item() == 0


def prepare(model, nz):
    mode = os.getenv("QWEN_BF16_NZ", "0")
    tile = int(os.getenv("QWEN_HEAD_TILE", "0"))
    if mode not in ("0", "1", "head", "fc") or tile < 0:
        raise ValueError("QWEN_BF16_NZ expects 0, 1, head or fc. QWEN_HEAD_TILE must be >= 0")
    if model.device.type != "npu" or (mode == "0" and not tile):
        return
    import torch_npu

    for name in ("head", "fc"):
        proj = getattr(model, name, None)
        if proj is None or proj.weight.dtype != torch.bfloat16 or proj.scale is not None:
            continue
        pack = nz and mode in ("1", name)
        split = name == "head" and 0 < tile < proj.weight.size(0)
        if not pack and not split:
            continue
        parts = proj.weight.split(tile) if split else (proj.weight,)
        if pack:
            # Pack [N,K] in that order. Transposing before the cast can
            # change the reduction tree and rounded BF16 logits.
            parts = tuple(torch_npu.npu_format_cast(p.contiguous(), 29) for p in parts)
        widths = model.decode_widths(1) if getattr(model, "expand", False) else (1 + model.draft,)
        if not all(matches(proj.weight, parts, model.layout.slots, w, model.tp) for w in widths):
            if not model.rank:
                warnings.warn(f"BF16 {name} check failed, keeping the original projection")
            continue
        if split:
            model.head = TiledHead(parts)
            if model.draft_head is proj:
                model.draft_head = model.head
        else:
            proj.weight = parts[0]
        if not model.rank:
            print(f"Checked BF16 {name} NZ={pack} tiles={len(parts)}", flush=True)
