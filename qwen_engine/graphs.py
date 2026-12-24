"""Exact-size ACL graph replay for dense hybrid Qwen models.

The host-side FIA lengths must be rebound even when the device pointers
and the number of sequences are stable. Each captured FIA waits for its
own update event. Other ops, including HCCL, stay in the same graph.
"""

import os
from copy import copy

import torch

from .attention import Batch
from .prime_prefill import capture_prime
from .short_prefill import capture_short


def rollout(layout, b, starts, last, steps):
    """All later MTP positions are known when the first verified query launches."""
    batch = starts.size(0)
    extra = layout.steps[1:steps]
    pos = (starts + last)[:, None] + extra
    if layout.pooled:
        offsets = layout.physical(b.block_table, pos).view_as(pos)
    else:
        base = b.offsets.view(batch, -1)[:, 0]
        offsets = (base + last)[:, None] + extra
    index = pos.t().contiguous().flatten()
    cos = layout.cos.index_select(0, index).view(steps - 1, batch, 1, 1, -1)
    sin = layout.sin.index_select(0, index).view_as(cos)
    return offsets.t().contiguous(), cos, sin


class DecodeInputs:
    """Static graph inputs for one exact batch size and verification width."""

    def __init__(self, layout, batch, width, target):
        self.target = target
        self.width = width
        self.overlap = layout.device.type == "npu" and os.getenv("QWEN_GRAPH_CHAIN") == "1"
        self.meta = torch.ones((3, batch), dtype=torch.long, device=layout.device)
        self.meta[0].copy_(torch.arange(batch, device=layout.device))
        if not target:
            self.meta[2].zero_()
        # The pending table belongs to the Runner. Copying its few IDs keeps
        # independent runners and partially captured batch sizes interchangeable.
        shape = (layout.slots, layout.draft + 1) if target else (batch, width)
        self.tokens = torch.zeros(shape, dtype=torch.long, device=layout.device)

    def build(self, layout):
        """Capture the dynamic gathers with the static model dispatch."""
        batch = self.meta.size(1)
        ids = self.tokens
        if self.target:
            ids = self.tokens.index_select(0, self.meta[0])[:, : self.width].contiguous()
        accepted = self.meta[2].int() if self.target and layout.draft else None
        self.batch = Batch(
            layout, ids, list(range(batch)), [1] * batch, accepted, metadata=self.meta
        )
        return self.batch

    def stage(self, ids, rows, starts, counts):
        # A single ordered H2D copy supplies rows, absolute starts, and either
        # the *previous* GDN acceptance or the *current* final MTP query index.
        indices = counts if self.target else [n - 1 for n in counts]
        # A new pinned source per transfer lets the allocator keep it alive
        # until DMA completes, even across a decode followed by a prefill.
        meta = torch.tensor(
            [rows, starts, indices], dtype=torch.long, device="cpu", pin_memory=self.overlap
        )
        self.meta.copy_(meta, non_blocking=self.overlap)
        self.tokens.copy_(ids)
        b = self.batch
        b.rows, b.starts = rows, starts
        # FIA's host-side lengths still have to be updated on each replay.
        b.lengths = [s + self.width for s in starts]
        return b


class DecodeGraph:
    def __init__(self, model, kind, batch, width, stream, update, *, prefix=None):
        self.qk_positions = kind == "target" and os.getenv("QWEN_QK_ROPE", "0") != "0"
        self.tasks = []
        self.update = update
        self.workspace = {}
        rows = list(range(batch))
        ids = torch.zeros(batch, width, device=model.device, dtype=torch.long)
        target = kind == "target"
        self.inputs = (
            DecodeInputs(model.layout, batch, width, target)
            if os.getenv("QWEN_GRAPH_INPUTS") == "1"
            else None
        )
        chain = os.getenv("QWEN_GRAPH_CHAIN") == "1"
        if chain and self.inputs is None:
            raise ValueError("QWEN_GRAPH_CHAIN requires QWEN_GRAPH_INPUTS=1")
        self.verification = self.next_packet = None
        self.window = None if target else getattr(model, "draft_window", None)
        # Width-one graphs finish prompt proposals. Preserve their original
        # full-window reads, just like the eager and singleton prompt paths.
        self.split = self.window is not None and width > 1 and self.window.short is not None
        self.tail = not target and model.mtp_tail and width > 1
        accepted = (
            torch.ones(batch, device=model.device, dtype=torch.int32)
            if target and model.draft
            else None
        )
        self.b = Batch(model.layout, ids, rows, [1] * batch, accepted)
        self.bound_target = None
        if target:

            def run():
                if self.inputs is not None:
                    self.b = self.inputs.build(model.layout)
                x = model.forward(self.b)
                token = model.top1(x)
                if chain and model.draft:
                    # The host still checks the contiguous verified prefix before
                    # choosing actual KV lengths for the draft attention tasks.
                    self.verification = torch.stack((token, self.b.ids))
                return x, token
        else:
            self.hidden = model.embed.new_zeros((batch, width, model.cfg.hidden_size))
            if chain and model.expand:
                self.padding = ids.new_zeros((batch, model.draft - model.mtp_steps))
            self.last = torch.zeros(batch, device=model.device, dtype=torch.long)
            self.positions = torch.ones(batch, device=model.device, dtype=torch.long)
            if self.inputs is not None:
                self.positions, self.last = self.inputs.meta[1], self.inputs.meta[2]
            if prefix is not None:
                # The target graph owns stable RoPE, page mappings, shifted
                # predictions and starts. Only the accepted end is unknown.
                self.bound_target = prefix.target
                self.inputs = None
                self.b, self.hidden = prefix.batch, prefix.projected
                self.positions = prefix.target.inputs.meta[1]
                self.last = torch.zeros(batch, device=model.device, dtype=torch.long)

            def run():
                if self.inputs is not None:
                    self.b = self.inputs.build(model.layout)
                # Capture the entire autoregressive draft chain. Each step's KV
                # position is the verified prefix end plus the step number.
                read = None
                if self.window:
                    plan = self.window.split_rollout if self.split else self.window.rollout
                    read = plan(self.b.block_table, self.positions + self.last, model.mtp_steps)
                h, token = model.predict_step(
                    self.hidden,
                    self.b,
                    self.last,
                    tail_counts=[1] * batch if self.tail else None,
                    draft_table=read[0] if read is not None else None,
                    refreshed=prefix is not None,
                )
                drafts = [token]
                table = None
                if model.draft_index and model.mtp_steps > 1:
                    table = rollout(
                        model.layout, self.b, self.positions, self.last, model.mtp_steps
                    )
                for step in range(1, model.mtp_steps):
                    b = copy(self.b)
                    b.ids = token
                    if table is not None:
                        b.offsets, b.cos, b.sin = (t[step - 1] for t in table)
                        if batch * (step - 1) % 4:
                            # The KV scatter receives a 32-byte aligned int64 address.
                            b.offsets = b.offsets.clone()
                    else:
                        pos = self.positions + self.last + step
                        b.offsets = (
                            model.layout.physical(b.block_table, pos[:, None])
                            if model.layout.pooled
                            else self.b.offsets.view(batch, width)[:, 0] + self.last + step
                        )
                        b.cos = model.layout.cos.index_select(0, pos)[:, None, None, :]
                        b.sin = model.layout.sin.index_select(0, pos)[:, None, None, :]
                    b.cumulative = list(range(1, batch + 1))
                    b.lengths = [2 + step] * batch
                    h, token = model.predict_step(
                        h,
                        b,
                        self.last,
                        draft_table=read[step] if read is not None else None,
                        draft_step=step if self.split else 0,
                    )
                    drafts.append(token)
                if (
                    chain
                    and (not model.lookup or model.expand)
                    and not (getattr(model, "dspark", None) and model.dspark.lead)
                ):
                    # self.last is set only after the target verification read.
                    first = self.b.ids.gather(1, self.last[:, None])
                    parts = (first, *drafts)
                    if model.expand:
                        parts += (self.padding,)
                    self.next_packet = torch.cat(parts, 1)
                    return self.next_packet[:, 1 : model.mtp_steps + 1]
                return torch.cat(drafts, 1)

        # The only state active during warmup is scratch state from capture().
        run()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        model.layout.capture = self
        try:
            with torch.npu.graph(self.graph, stream=stream):
                self.result = run()
        finally:
            model.layout.capture = None

    def attention(self, trim=None, **kwargs):
        import torch_npu

        query = kwargs["query"]
        size = query.size(0)
        if size not in self.workspace:
            self.workspace[size] = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                **kwargs
            )
        out = [torch.empty_like(query), query.new_empty(1)]
        kwargs.update(workspace=self.workspace[size], out=out)
        stream = torch.npu.current_stream()
        ready = torch.npu.ExternalEvent()
        ready.wait(stream)
        ready.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        torch_npu.npu_fused_infer_attention_score.out(**kwargs)
        handle = torch.npu.graph_task_group_end(stream)
        self.tasks.append((handle, ready, kwargs, trim))
        return out

    def replay(self, b, h=None, last=None, counts=None):
        import torch_npu

        if getattr(self, "bound_target", None) is not None:
            if b is not self.bound_target.b or h is not None or counts is None:
                raise ValueError("A bound tail requires the current target and accepted lengths")
            ends = torch.tensor([n - 1 for n in counts], dtype=torch.long, pin_memory=True)
            self.last.copy_(ends, non_blocking=True)
            self.update.wait_stream(torch.npu.current_stream())
        elif self.inputs is not None:
            if h is not None:
                self.inputs.stage(b.ids, b.rows, b.starts, counts)
            elif b is not self.b:
                raise ValueError("Target graph requires staged inputs")
        else:
            for field in ("ids", "offsets", "block_table", "cos", "sin"):
                getattr(self.b, field).copy_(getattr(b, field))
            if h is not None:
                self.last.copy_(last)
                self.positions.copy_(torch.tensor(b.starts, device=h.device))
            else:
                if getattr(self, "qk_positions", False):
                    self.b.positions.copy_(b.positions)
                self.b.pages.copy_(b.pages)
                if b.accepted is not None:
                    self.b.accepted.copy_(b.accepted)
        if h is not None:
            self.hidden.copy_(h)
            # An identical-size prompt tail may follow this decode without a
            # host read in between. Never re-signal events for a live replay.
            self.update.wait_stream(torch.npu.current_stream())
        self.graph.replay()
        grouped = None
        if counts is None and isinstance(b, Batch) and getattr(b, "fia_step", 0):
            grouped = b.visible_lengths()
        with torch.npu.stream(self.update):
            for step, (handle, event, kwargs, trim) in enumerate(self.tasks):
                kwargs["actual_seq_lengths_kv"] = (
                    [s + n + step for s, n in zip(b.starts, counts)]
                    if counts is not None and (step or self.tail)
                    else [length - trim for length in b.lengths]
                    if trim
                    else b.lengths
                )
                if getattr(self, "window", None) is not None:
                    window = (
                        self.window.for_step(step) if getattr(self, "split", False) else self.window
                    )
                    kwargs["actual_seq_lengths_kv"] = window.lengths(
                        kwargs["actual_seq_lengths_kv"]
                    )
                if grouped is not None:
                    kwargs["actual_seq_lengths_kv"] = grouped
                elif counts is None and "actual_seq_lengths" in kwargs:
                    # Keep captured zero-length target rows when rebinding a
                    # ragged real batch, including each trimmed FIA window.
                    pad = len(kwargs["actual_seq_lengths"]) - len(b.lengths)
                    if pad > 0:
                        kwargs["actual_seq_lengths_kv"] = (
                            kwargs["actual_seq_lengths_kv"] + [0] * pad
                        )
                torch.npu.graph_task_update_begin(self.update, handle)
                torch_npu.npu_fused_infer_attention_score.out(**kwargs)
                torch.npu.graph_task_update_end(self.update)
                event.record(self.update)
        return self.result


class EarlyDraft:
    """Run the mandatory shifted FC and KV write during CPU verification."""

    def __init__(self, model, target, n, width, stream, update):
        self.target = target
        hidden, shifted = target.replay(target.b)
        self.batch = copy(target.b)
        self.batch.ids, self.batch.accepted = shifted, None
        self.packet = torch.empty_like(target.verification, device="cpu", pin_memory=True)
        self.ready = torch.npu.Event()
        model._refresh_tail(hidden, self.batch)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.projected = model._refresh_tail(hidden, self.batch)
        # Force the captured outputs to be initialized before warming the
        # dependent graph. No live request exists during capture.
        self.graph.replay()
        self.draft = DecodeGraph(model, "draft", n, width, stream, update, prefix=self)

    def begin(self):
        # Single stream. Wait only for the D2H copy, never for an FIA whose
        # length depends on verification. The pinned buffer is exclusive to
        # this graph, and each waiter consumes it before the next replay.
        self.packet.copy_(self.target.verification, non_blocking=True)
        self.ready.record()
        self.graph.replay()
        self.ready.synchronize()
        return self.packet


def capture_early(model, batches, stream, update):
    mode = os.getenv("QWEN_DRAFT_OVERLAP", "0")
    if mode == "0":
        return
    if (
        mode != "1"
        or os.getenv("QWEN_GRAPH_INPUTS") != "1"
        or os.getenv("QWEN_GRAPH_CHAIN") != "1"
        or not model.mtp_tail
        or model.mtp_kv is None
        or (model.mtp_steps != 7 and not getattr(model, "dspark", None))
        or (model.lookup and not model.expand)
    ):
        raise ValueError("QWEN_DRAFT_OVERLAP=1 requires chained tail MTP7 with KV-only prefill")
    # Keep ordinary draft graphs available for eager callers, prefill and
    # wider verification, and only attach to the exact narrow target graph.
    for n in sorted(set(batches), reverse=True):
        target = model.graphs.get(("target", n, 8))
        if target is not None:
            model.graphs["early", n, 8] = EarlyDraft(model, target, n, 8, stream, update)


class RefreshGraph:
    """Replay only the shifted KV write using the just-replayed target buffers."""

    def __init__(self, model, target, stream):
        self.target = target
        # Capture does not necessarily materialize the target outputs. Prime
        # its fixed buffers on scratch slots before the first embedding read.
        hidden, shifted = target.replay(target.b)
        b = copy(target.b)
        b.ids, b.accepted = shifted, None

        def run():
            model.predict_step(hidden, b, None, kv_prefill=True)

        run()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            run()

    def replay(self):
        self.graph.replay()


def capture_prefill_suffix(model, batches, stream, update):
    """Capture only the one-query steps after a real prompt's first draft.

    Keep the first FC and its KV writes in the original prompt shape. The
    remaining steps are a width-one draft graph with a different step count.
    A shallow copy retains all shared buffers, caches and TP communication.
    """
    value = os.getenv("QWEN_GRAPH_PREFILL_SUFFIX", "0")
    if value == "0":
        return
    if (
        value != "1"
        or os.getenv("QWEN_GRAPH_INPUTS") != "1"
        or os.getenv("QWEN_GRAPH_CHAIN") != "1"
        or model.mtp_steps < 2
        or model.mtp_kv is None
    ):
        raise ValueError(
            "QWEN_GRAPH_PREFILL_SUFFIX=1 needs graph inputs, chain, KV-only prefill and >=2 MTP steps"
        )
    suffix = copy(model)
    suffix.mtp_steps -= 1
    for n in sorted(set(batches), reverse=True):
        key = ("prefill_draft", n, model.mtp_steps)
        model.graphs[key] = DecodeGraph(suffix, "draft", n, 1, stream, update)


def capture(model, batches):
    if (
        model.device.type != "npu"
        or model.cfg.q4
        or model.cfg.num_experts
        or model.layout.backend != "infer_ops"
    ):
        raise ValueError("Graph replay needs dense Qwen3.x on NPU and --gdn infer_ops")
    if getattr(model, "draft", 0) == 31 and os.getenv("QWEN_GRAPH_INPUTS") != "1":
        raise ValueError("Two verification windows require QWEN_GRAPH_INPUTS=1 for capture")
    if min(batches) < 1 or max(batches) > model.layout.slots:
        raise ValueError("graph batch sizes must fit --slots")
    stream, update = torch.npu.Stream(), torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        # Capture before admitting requests. Fresh assignments zero GDN and
        # overwrite the entire visible KV prefix, including this scratch data.
        rows = list(range(max(batches)))
        ids = torch.zeros((len(rows), 1), device=model.device, dtype=torch.long)
        b = Batch(model.layout, ids, rows, [0] * len(rows))
        h = model.forward(b)
        if model.mtp_steps:
            model.predict_step(h, b, None)
        for n in sorted(set(batches), reverse=True):
            for width in model.decode_widths(n):
                # The first MTP call refreshes exactly the target's width,
                # even when its accepted count exceeds the next graph width.
                kinds = ("target", "draft") if model.mtp_steps else ("target",)
                for kind in kinds:
                    key = (kind, n, width)
                    model.graphs[key] = DecodeGraph(model, *key, stream, update)
                if model.mtp_steps and (model.direct or getattr(model, "spark_route", 0)):
                    target = model.graphs["target", n, width]
                    model.graphs["refresh", n, width] = RefreshGraph(model, target, stream)
            if getattr(model, "dspark", None) is not None:
                from .dspark import ProposalGraph

                model.dspark.graphs[n] = ProposalGraph(model.dspark, n, stream, update)
            if not model.rank:
                print(f"Captured decode batch {n}", flush=True)
        capture_early(model, batches, stream, update)
        capture_prefill_suffix(model, batches, stream, update)
        capture_short(model, stream)
        capture_prime(model, stream)
    torch.npu.synchronize()
