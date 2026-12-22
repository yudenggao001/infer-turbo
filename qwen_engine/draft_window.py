"""Only constrain attention in the draft layer. Keep the target prefix whole."""

from copy import copy

import torch


class DraftWindow:
    def __init__(self, layout, tokens):
        if tokens < 2 * layout.block or tokens % layout.block:
            raise ValueError("QWEN_MTP_WINDOW needs at least two complete KV blocks")
        self.tokens = tokens
        self.block = layout.block
        # The prefix page, recent complete pages and a partial tail.
        self.width = min(tokens // self.block + 1, layout.blocks.size(1))
        self.cols = layout.steps[1 : self.width].view(1, -1)

    def history_segments(self, starts, width):
        """Keep all rows visible to any query at the chunk end or later.

        The next query's suffix always starts strictly after end - window:
        moving to the first query of another page can only move it forward.
        Keep an extra partial page if needed. A chunk sharing the first
        physical block with an earlier chunk must retain that block too.
        """
        prefix = max(0, self.block - min(starts))
        cut = width - self.tokens
        if cut <= prefix:
            return [(0, width)]
        return ([(0, prefix)] if prefix else []) + [(cut, width)]

    def lengths(self, lengths):
        return [n - max(0, (n - self.tokens) // self.block) * self.block for n in lengths]

    def rollout(self, table, first, steps):
        # Assemble once per draft graph. Each step starts on a 32-byte
        # boundary even for partial batches and windows with a tail page.
        n = table.size(0)
        stride = (self.width + 7) // 8 * 8
        step = torch.arange(steps, device=table.device, dtype=torch.long)
        pos = first[None, :] + step[:, None]
        skip = ((pos + 1 - self.tokens) // self.block).clamp_min(0)
        col = torch.arange(stride, device=table.device, dtype=torch.long)
        page = (skip[:, :, None] + col[None, None, :]).clamp_max(table.size(1) - 1)
        page = torch.where(col[None, None, :] == 0, 0, page)
        src = table.unsqueeze(0).expand(steps, n, -1)
        return src.gather(2, page)

    def bind(self, batch, positions, *, table_view=None):
        # update only the FIA read view. The existing absolute KV writes and
        # rotary positions must remain valid for following speculative steps.
        if batch.ids.size(1) != 1 or batch.sizes is not None:
            raise ValueError("Draft attention window requires a single query per row")
        b = copy(batch)
        b.lengths = self.lengths(batch.lengths)
        if table_view is not None:
            b.block_table = table_view
            return b
        table = batch.block_table
        if positions is None:
            positions = torch.tensor(batch.starts, device=table.device, dtype=torch.long)
        skip = ((positions + 1 - self.tokens) // self.block).clamp_min(0)
        cols = (self.cols + skip[:, None]).clamp_max(table.size(1) - 1)
        b.block_table = torch.cat((table[:, :1], table.gather(1, cols)), 1)
        return b
