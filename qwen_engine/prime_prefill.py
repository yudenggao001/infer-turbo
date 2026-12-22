"""Capture the MTP proposal following a fresh, exact-width singleton prompt."""

import os
from copy import copy

import torch

from .attention import Batch


def configured_width(model):
    width = int(os.getenv("QWEN_MTP_PREFILL_GRAPH", "0"))
    if not width:
        return 0
    if (
        model.mtp_kv is None
        or not model.mtp_steps
        or not model.layout.pooled
        or not model.trim_history
        or model.draft_window is None
        or not model.draft_window.tokens + model.layout.block < width <= model.max_length
    ):
        raise ValueError(
            "QWEN_MTP_PREFILL_GRAPH needs paged MTP KV-only prefill with trimmed history "
            "and a width above window + one page, up to --max-length"
        )
    return width


class PrimeInputs:
    """Own all fixed-position metadata. Only the page mapping and inputs vary.

    The target model still processes the entire request. Copy exactly the
    shifted embeddings and target features the existing draft window consumes.
    The two FC calls retain their original row counts including the final token.
    """

    def __init__(self, model, width):
        layout = model.layout
        self.width = width
        self.steps = model.mtp_steps
        spans = model.draft_window.history_segments([0], width)
        if len(spans) != 2 or spans[-1][1] != width:
            raise ValueError("Expected a separate prefix page and the final MTP window")
        self.segments = []
        for begin, end in spans:
            ids = layout.steps.new_zeros((1, end - begin))
            hidden = model.embed.new_zeros((1, end - begin, model.cfg.hidden_size))
            batch = Batch(layout, ids, [0], [begin])
            self.segments.append((slice(begin, end), hidden, batch))
        # Before admission, use distinct scratch pages. Never install this
        # temporary mapping in the actual page table owned by the scheduler.
        cols = layout.blocks.size(1)
        if cols > layout.num_blocks or width + self.steps - 1 > layout.capacity:
            raise ValueError("Insufficient scratch space for the MTP prefill graph")
        self.table = layout.steps[:cols].to(torch.int32).view(1, -1)
        _, _, tail = self.segments[-1]
        self.history = Batch(layout, tail.ids[:, :-1], [0], tail.starts)
        self.first_last = layout.steps[tail.ids.size(1) - 1 : tail.ids.size(1)].clone()
        self.last = layout.steps[width - 1 : width].clone()
        self.queries = []
        for step in range(self.steps):
            # Binding an identity table once gives the exact logical column
            # indices of the eager read, including the partial last page.
            query = Batch(layout, tail.ids[:, -1:], [0], [width - 1 + step])
            query.block_table = self.table
            read = model.draft_window.bind(query, query.positions[:, 0])
            self.queries.append((query, read.block_table.long()))

    def stage(self, layout, row, hidden, shifted):
        if (
            not 0 <= row < layout.slots
            or shifted.shape != (1, self.width)
            or hidden.shape != (1, self.width, self.segments[-1][1].size(2))
            or hidden.dtype != self.segments[-1][1].dtype
            or shifted.dtype != layout.steps.dtype
            or shifted.device != self.table.device
            or hidden.device != self.table.device
        ):
            raise ValueError("Unexpected MTP prefill graph input")
        self.table.copy_(layout.blocks[row : row + 1])
        for span, dst, batch in self.segments:
            dst.copy_(hidden[:, span])
            batch.ids.copy_(shifted[:, span])

    def run(self, model):
        # No host tensors, dynamic lengths or command updates in capture.
        # Only the read view is windowed. Writes use absolute positions.
        def bind(template):
            b = copy(template)
            b.block_table = self.table
            b.offsets = model.layout.physical(self.table, b.positions)
            return b

        _, hidden, prefix = self.segments[0]
        model.predict_step(hidden, bind(prefix), None, kv_prefill=True)
        _, hidden, tail = self.segments[-1]
        drafts = []
        for step, (template, columns) in enumerate(self.queries):
            b = bind(template)
            read = self.table.gather(1, columns)
            if step == 0:
                hidden, token = model.predict_step(
                    hidden,
                    tail,
                    self.first_last,
                    kv_prefill=True,
                    draft_table=read,
                    kv_batches=(bind(self.history), b),
                )
            else:
                b.ids = drafts[-1]
                hidden, token = model.predict_step(hidden, b, self.last, draft_table=read)
            drafts.append(token)
        return torch.cat(drafts, 1)


class PrimeGraph:
    def __init__(self, model, width, stream):
        self.inputs = PrimeInputs(model, width)
        self.inputs.run(model)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        # Fresh singleton length and every FIA length are static. As in
        # ShortGraph the regular FIA calls can be recorded without rebinding.
        with torch.npu.graph(self.graph, stream=stream):
            self.result = self.inputs.run(model)

    def replay(self, layout, row, hidden, shifted):
        self.inputs.stage(layout, row, hidden, shifted)
        self.graph.replay()
        return self.result


def capture_prime(model, stream):
    width = configured_width(model)
    if not width:
        return
    before = torch.npu.memory_allocated()
    model.graphs["prime", 1, width] = PrimeGraph(model, width, stream)
    torch.npu.synchronize()
    if not model.rank:
        mib = (torch.npu.memory_allocated() - before) / 2**20
        print(f"Captured MTP prefill at width {width}, extra allocated {mib:.2f} MiB", flush=True)
