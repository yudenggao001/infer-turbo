"""Only constrain attention in the draft layer. Keep the target prefix whole."""

from copy import copy

import torch


class DraftWindow:
    def __init__(self, layout, tokens, *, late="0", steps=0):
        if tokens < 2 * layout.block or tokens % layout.block:
            raise ValueError("QWEN_MTP_WINDOW needs at least two complete KV blocks")
        self.tokens = tokens
        self.block = layout.block
        # The prefix page, recent complete pages and a partial tail.
        self.width = min(tokens // self.block + 1, layout.blocks.size(1))
        self.cols = layout.steps[1 : self.width].view(1, -1)
        self.short = None
        if late != "0":
            try:
                after, size = map(int, late.split("/"))
            except ValueError:
                raise ValueError("QWEN_MTP_LATE_WINDOW needs steps/short_window") from None
            if not (
                1 <= after < steps and 2 * self.block <= size < tokens and not size % self.block
            ):
                raise ValueError("QWEN_MTP_LATE_WINDOW needs a proper prefix and fewer whole pages")
            self.after = after
            self.short = DraftWindow(layout, size)

    def for_step(self, step):
        """Only later queries of a decode rollout may read a shorter suffix."""
        return self.short if self.short is not None and step >= self.after else self

    def split_rollout(self, table, first, steps):
        # Keep each physical table independently aligned. At the transition
        # the RoPE and write positions continue to advance from the real end.
        prefix = self.rollout(table, first, self.after)
        suffix = self.short.rollout(table, first + self.after, steps - self.after)
        return tuple(prefix[i] for i in range(self.after)) + tuple(
            suffix[i] for i in range(steps - self.after)
        )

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

    def packed_segments(self, starts, sizes):
        """Flatten only visible rows. Every packed sequence has its own sink page."""
        spans = []
        offset = 0
        for start, width in zip(starts, sizes, strict=True):
            for left, right in self.history_segments([start], width):
                if spans and spans[-1][1] == offset + left:
                    spans[-1] = (spans[-1][0], offset + right)
                else:
                    spans.append((offset + left, offset + right))
            offset += width
        return spans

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
        return self.bind_block(batch, positions, table_view=table_view)

    def bind_block(self, batch, positions, *, table_view=None):
        """Noncausal proposals read through the last query, even across a page boundary."""
        if batch.sizes is not None or batch.ids.size(1) > self.block:
            raise ValueError("Draft window requires unpacked queries up to one page wide")
        b = copy(batch)
        b.lengths = self.lengths(batch.lengths)
        if table_view is not None:
            b.block_table = table_view
            return b
        table = batch.block_table
        if positions is None:
            positions = (
                batch.positions[:, -1]
                if batch.ids.size(1) > 1
                else torch.tensor(batch.starts, device=table.device, dtype=torch.long)
            )
        skip = ((positions + 1 - self.tokens) // self.block).clamp_min(0)
        cols = (self.cols + skip[:, None]).clamp_max(table.size(1) - 1)
        b.block_table = torch.cat((table[:, :1], table.gather(1, cols)), 1)
        return b
