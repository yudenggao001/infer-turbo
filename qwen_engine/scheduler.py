"""One device owner. HTTP threads only submit immutable inputs and consume results."""

import os
from dataclasses import dataclass, field
from math import isfinite
from queue import Empty, Queue
from threading import TIMEOUT_MAX, Event
from time import monotonic

import torch
import torch.distributed as dist


@dataclass
class Request:
    prompt: list[int]
    limit: int
    ignore_eos: bool = False
    events: Queue = field(default_factory=Queue)
    cancel: Event = field(default_factory=Event)
    offset: int = 0
    generated: int = 0
    # HTTP constructs each request immediately before submission. Time already
    # spent queued must count against the optional first-batch wait.
    created: float = field(
        default_factory=lambda: monotonic(), init=False, repr=False, compare=False
    )
    # Count useful decode passes against this request, never its reusable slot.
    full_waits: int = field(default=0, init=False, repr=False, compare=False)


class Dispatch:
    """Broadcast compact commands only. All ranks own the same speculative state."""

    def __init__(self, runner):
        self.runner = runner
        self.model = m = runner.model
        # Packed prefill adds a query length per slot to the usual row and start.
        self.size = 4 + 3 * m.layout.slots
        self.control = None
        if (
            m.tp > 1
            and os.getenv("QWEN_LOCAL_CONTROL") == "1"
            and getattr(m.device, "type", None) == "npu"
        ):
            from .control import LocalControl

            # Profilers create several dispatch wrappers for one runner. Only
            # the first construction is collective across the TP group.
            if getattr(runner, "_control", None) is None:
                runner._control = LocalControl.connect(m, self.size)
            self.control = runner._control
        self.command = (
            torch.empty(self.size, dtype=torch.int32, device=m.device)
            if self.control is None and m.tp > 1 and os.getenv("QWEN_GRAPH_INPUTS") == "1"
            else None
        )

    def _header(self, values=None):
        if self.control is not None:
            if values is None:
                return self.control.receive()
            self.control.send(values)
            return
        if self.command is not None:
            # The owner serializes commands. Followers consume each command
            # with tolist() before issuing another broadcast on this buffer.
            data = self.command
            if values is not None:
                payload = values + [0] * (self.size - len(values))
                data.copy_(torch.tensor(payload, dtype=data.dtype, device="cpu"))
        else:
            data = torch.zeros(self.size, dtype=torch.int32, device=self.model.device)
            if values is not None:
                data[: len(values)] = torch.tensor(
                    values, dtype=torch.int32, device=self.model.device
                )
        dist.broadcast(data, 0)
        return data

    def stop(self):
        if self.model.tp > 1:
            try:
                self._header([0])
            finally:
                self._close_control()

    def _close_control(self):
        if self.control is not None:
            self.control.close()
            self.runner._control = None

    def update_blocks(self, table):
        self.model.layout.blocks.copy_(table)
        if self.model.tp > 1:
            self._header([3])
            dist.broadcast(self.model.layout.blocks, 0)

    def prefill(self, rows, starts, ids, more):
        lengths = [len(prompt) for prompt in ids]
        packed = len(set(lengths)) > 1
        if packed and more:
            raise ValueError("Only final prompt chunks may be packed")
        payload = [[t for prompt in ids for t in prompt]] if packed else ids
        data = torch.tensor(payload, dtype=torch.long, device=self.model.device)
        if self.model.tp > 1:
            header = [4 if packed else 1, len(rows), data.size(1), int(more), *rows, *starts]
            if packed:
                header.extend(lengths)
            self._header(header)
            dist.broadcast(data, 0)
        if packed:
            return self.runner.prefill(rows, data, starts, lengths=lengths)
        return self._run(rows, starts, data, more)

    def _run(self, rows, starts, data, more):
        if more:
            return self.runner.prefill(rows, data[:, :-1], starts, data[:, -1:])
        return self.runner.prefill(rows, data, starts)

    def decode(self, rows):
        if self.model.tp > 1:
            if getattr(self.model, "expand", False):
                # All ranks enter the same graph, even on the local control path.
                width = self.runner.decode_width(rows)
                self._header([2, len(rows), width, 0, *rows])
                return self.runner.decode(rows, width=width)
            self._header([2, len(rows), 0, 0, *rows])
        return self.runner.decode(rows)

    def follow(self):
        try:
            self._receive()
        finally:
            self._close_control()

    def _receive(self):
        while True:
            header = self._header()
            op, count, width, more, *metadata = (
                header if self.control is not None else header.tolist()
            )
            rows = metadata[:count]
            if op == 0:
                break
            if op == 3:
                dist.broadcast(self.model.layout.blocks, 0)
                continue
            if op in (1, 4):
                shape = (1 if op == 4 else count, width)
                data = torch.empty(shape, device=self.model.device, dtype=torch.long)
                dist.broadcast(data, 0)
                starts = metadata[count : 2 * count]
                if op == 4:
                    lengths = metadata[2 * count : 3 * count]
                    self.runner.prefill(rows, data, starts, lengths=lengths)
                else:
                    self._run(rows, starts, data, more)
            elif width:
                self.runner.decode(rows, width=width)
            else:
                self.runner.decode(rows)


class PagePool:
    """Reserve the worst-case length on admission so decoding cannot run out of KV."""

    def __init__(self, layout):
        self.layout = layout
        self.free = list(reversed(range(layout.num_blocks)))
        self.table = torch.zeros(layout.blocks.shape, dtype=torch.int32)
        self.owned = {}

    def reserve(self, row, request):
        tokens = len(request.prompt) + request.limit + 2 * self.layout.draft
        count = (tokens + self.layout.block - 1) // self.layout.block
        if count > len(self.free):
            return False
        pages = [self.free.pop() for _ in range(count)]
        self.owned[row] = pages
        self.table[row, :count] = torch.tensor(pages, dtype=torch.int32)
        return True

    def release(self, row):
        self.free.extend(reversed(self.owned.pop(row)))
        self.table[row].zero_()


def _prompt_rows(waiting, remaining, budget, threshold):
    """Pack whole prompts around the FIFO head; prefer balanced overlap cuts."""
    total = sum(remaining.values())
    all_fit = total <= budget
    if all_fit and (len(waiting) > 8 or not threshold or total < threshold):
        return waiting
    rows = [r for r in waiting if remaining[r] <= budget][:8]
    if len(rows) < 2:
        return rows
    sizes = [remaining[r] for r in rows]

    # Bounded subset search. Each optional row is on the left, right or
    # skipped. Keep the FIFO head on the left, so at most 3**7 assignments.
    totals = [0] * (1 << len(rows))
    for mask in range(1, len(totals)):
        bit = mask & -mask
        totals[mask] = totals[mask ^ bit] + sizes[bit.bit_length() - 1]
    best, split = (-1, 0), (1, 0)
    # Do not strand a short tail just to get a more symmetric split.
    masks = [len(totals) - 1] if all_fit else range(1, len(totals), 2)
    for mask in masks:
        total = totals[mask]
        if total > budget:
            continue
        left, gap = mask, 0
        if threshold and total >= threshold:
            if mask == 1:
                gap = total % 256 if total >= 256 else 0
            else:
                gap = total
                right = mask ^ 1
                while right:
                    delta = abs(total - 2 * totals[right])
                    if delta < gap:
                        left, gap = mask ^ right, delta
                    right = (right - 1) & (mask ^ 1)
        # Reward work that both halves can overlap, then minimize skew.
        score = total - gap, -gap
        if score > best:
            best, split = score, (left, mask ^ left)
    return [r for half in split for i, r in enumerate(rows) if half & (1 << i)]


def _prompt_width(length, budget, neighbor=0):
    """Balance an oversized prompt, keeping the minimum number of chunks."""
    parts = (length + budget - 1) // budget
    low = length - (parts - 1) * budget
    even = (length + parts // 2) // parts
    width = max((low + 127) // 128, (even + 64) // 128) * 128
    if width > budget:
        width = budget // 128 * 128
    if width < low:
        width = max(low, even)
    # Leave space for the next whole prompt if this removes a separate
    # dispatch without making either cut more skewed than 2:1.
    if parts == 2 and neighbor and length - width + neighbor > budget:
        first = ((length + neighbor - budget + 127) // 128) * 128
        if first <= budget and 2 * (length - first) >= max(first, neighbor):
            width = first
    return width


class Scheduler:
    def __init__(self, dispatch, chunk):
        self.dispatch = dispatch
        self.slots = dispatch.model.layout.slots
        self.stop_ids = dispatch.model.cfg.stop_ids
        self.chunk = chunk
        self.incoming = Queue(maxsize=max(32, self.slots * 8))
        self.live = {}
        self.pool = PagePool(dispatch.model.layout) if dispatch.model.layout.pooled else None
        self.deferred = None
        try:
            self.coalesce = float(os.getenv("QWEN_COALESCE_MS", "0")) / 1000
        except ValueError as exc:
            raise ValueError("QWEN_COALESCE_MS must be numeric") from exc
        if not isfinite(self.coalesce) or not 0 <= self.coalesce < TIMEOUT_MAX:
            raise ValueError("QWEN_COALESCE_MS must be a finite nonnegative queue timeout")
        self.initial_order = os.getenv("QWEN_COALESCE_ORDER", "fifo")
        if self.initial_order not in ("fifo", "shortest", "tier"):
            raise ValueError("QWEN_COALESCE_ORDER must be fifo, shortest or tier")
        self.burst = int(os.getenv("QWEN_DECODE_BURST", "0"))
        if self.burst < 0:
            raise ValueError("QWEN_DECODE_BURST must be nonnegative")
        self.burst_cap = int(os.getenv("QWEN_BURST_MAX_TOKENS", "0"))
        if self.burst_cap < 0:
            raise ValueError("QWEN_BURST_MAX_TOKENS must be nonnegative")
        self.recent = set()
        self.burst_left = 0
        self.first_decode_min = int(os.getenv("QWEN_DECODE_FIRST_MIN_TOKENS", "0"))
        if self.first_decode_min < 0:
            raise ValueError("QWEN_DECODE_FIRST_MIN_TOKENS must be nonnegative")
        self.first_decode_swaps = 0
        self.first_rounds = int(os.getenv("QWEN_DECODE_FIRST_ROUNDS", "1"))
        if self.first_rounds < 1:
            raise ValueError("QWEN_DECODE_FIRST_ROUNDS must be positive")
        join_decode = os.getenv("QWEN_JOIN_DECODE", "0")
        if join_decode not in ("0", "1"):
            raise ValueError("QWEN_JOIN_DECODE must be 0 or 1")
        self.join_decode = join_decode == "1"
        self.decode_rounds = [0] * self.slots
        m = dispatch.model
        self.packed = (
            os.getenv("QWEN_PACKED_PREFILL", "0") == "1"
            and not m.cfg.q4
            and not m.cfg.num_experts
            and (not m.draft or m.mtp_kv is not None or not m.mtp_steps)
        )
        self.bypassed = False
        self.balance = os.getenv("QWEN_PREFILL_BALANCE") == "1"
        if self.balance and not self.packed:
            raise ValueError("QWEN_PREFILL_BALANCE needs a model supporting QWEN_PACKED_PREFILL=1")
        self.overlap_threshold = getattr(m, "overlap_threshold", 0)
        self.refill_rounds = int(os.getenv("QWEN_PREFILL_REFILL", "0"))
        self.priority_pair = int(os.getenv("QWEN_PREFILL_PAIR", "0"))
        if not 0 <= self.refill_rounds <= 2 or self.priority_pair not in (0, 1):
            raise ValueError("QWEN_PREFILL_REFILL must be 0..2 and QWEN_PREFILL_PAIR 0 or 1")
        self.full_rounds = int(os.getenv("QWEN_REFILL_FULL_ROUNDS", "0"))
        if not 0 <= self.full_rounds <= 12 or (
            self.full_rounds and not (self.refill_rounds and self.burst_cap)
        ):
            raise ValueError(
                "QWEN_REFILL_FULL_ROUNDS requires 0..12 and, when enabled, "
                "positive QWEN_PREFILL_REFILL and QWEN_BURST_MAX_TOKENS"
            )
        self.refill_order = os.getenv("QWEN_REFILL_ORDER", "fifo")
        if self.refill_order not in ("fifo", "tier"):
            raise ValueError("QWEN_REFILL_ORDER must be fifo or tier")
        if self.refill_order != "fifo" and self.priority_pair:
            raise ValueError("QWEN_REFILL_ORDER cannot be combined with pair priority")
        self.refill_guard = None
        self.refill_pending = False
        self.refill_used = 0
        self.protected_head = False
        short_single = os.getenv("QWEN_SHORT_SINGLE", "0")
        if short_single not in ("0", "1"):
            raise ValueError("QWEN_SHORT_SINGLE must be 0 or 1")
        self.short_single = short_single == "1"
        self.fixed_tile = int(os.getenv("QWEN_PREFILL_FIXED_TILE", "0"))
        if (self.refill_rounds or self.priority_pair or self.refill_order != "fifo") and (
            not self.balance or self.fixed_tile
        ):
            raise ValueError("Refill scheduling needs balanced prefill without fixed tiling")
        if not 0 <= self.fixed_tile <= chunk or self.fixed_tile % 128:
            raise ValueError("QWEN_PREFILL_FIXED_TILE must be 0 or a multiple of 128 up to --chunk")

    def _release(self, row):
        if self.refill_guard is self.live[row]:
            self.refill_guard = None
        self.recent.discard(row)
        self.decode_rounds[row] = 0
        del self.live[row]
        if self.pool:
            self.pool.release(row)

    def _emit(self, rows, chunks):
        for row, chunk in zip(rows, chunks, strict=True):
            item = self.live[row]
            if item.generated:
                self.decode_rounds[row] += 1
            # All live rows share the decode passes, but only qualifying
            # fresh requests may keep those passes alive after cancellation.
            if (
                self.burst
                and not item.generated
                and (not self.burst_cap or item.limit <= self.burst_cap)
            ):
                self.recent.add(row)
                self.burst_left = self.burst
            emit = []
            reason = None
            for token in chunk:
                emit.append(token)
                item.generated += 1
                if not item.ignore_eos and token in self.stop_ids:
                    reason = "stop"
                    break
                if item.generated == item.limit:
                    reason = "length"
                    break
            item.events.put((emit, reason))
            if reason:
                if self.refill_rounds:
                    self.refill_pending = True
                self._release(row)

    def _rectangular(self, rows, width, more):
        jobs = [self.live[r] for r in rows]
        starts = [j.offset for j in jobs]
        # The extra token primes the MTP cache without advancing the offset.
        data = [j.prompt[j.offset : j.offset + width + int(more)] for j in jobs]
        output = self.dispatch.prefill(rows, starts, data, more)
        for j in jobs:
            j.offset += width
        if output is not None:
            self._emit(rows, output)

    def _pack(self, waiting, remaining):
        if self.balance:
            head = waiting[0]
            length = remaining[head]
            width = self.chunk // len(waiting)
            # Keep rectangular full-budget chunks for equal, tile-aligned
            # prompts with no tail. Other batches always advance the FIFO head.
            if (
                width
                and width % 128 == 0
                and length % width == 0
                and len(set(remaining.values())) == 1
            ):
                return False
            if length > self.chunk:
                neighbor = remaining[waiting[1]] if len(waiting) > 1 else 0
                width = _prompt_width(length, self.chunk, neighbor)
                self._rectangular([head], width, True)
                return True
            # MegaGDN bounds its own workspace on sequence boundaries, so
            # the dispatch can use the entire configured token budget.
            rows = _prompt_rows(waiting, remaining, self.chunk, self.overlap_threshold)
        else:
            # A long head request may be bypassed once before it must make progress.
            if not self.packed or len(waiting) < 2:
                return False
            budget = min(self.chunk, 8192)
            rows = []
            for row in waiting:
                if remaining[row] <= budget:
                    rows.append(row)
                    budget -= remaining[row]
            if len({remaining[r] for r in rows}) < 2 or (self.bypassed and rows[0] != waiting[0]):
                self.bypassed = False
                return False
            self.bypassed = rows[0] != waiting[0]
        jobs = [self.live[r] for r in rows]
        starts = [j.offset for j in jobs]
        data = [j.prompt[j.offset :] for j in jobs]
        output = self.dispatch.prefill(rows, starts, data, False)
        for j in jobs:
            j.offset = len(j.prompt)
        self._emit(rows, output)
        return True

    def _priority(self, order, size, limit):
        # Three short prompts can share one dispatch. Within a tier, prefer
        # a smaller generation budget, then a shorter prompt. Ties are FIFO.
        if order == "tier":
            return size * 3 > self.chunk, limit, size
        return size

    def _prefill(self, waiting, remaining):
        if self.refill_order != "fifo":
            # A fresh, oversubscribed queue may skip one head, once. Keep
            # its request identity across arrivals and clear it on release.
            old = waiting[0]
            guard = self.refill_guard
            self.refill_guard = None
            if (
                guard is not self.live[old]
                and len(waiting) > 1
                and max(remaining.values()) <= self.chunk < sum(remaining.values())
                and not any(self.live[r].offset for r in waiting)
            ):
                head = min(
                    waiting,
                    key=lambda r: self._priority(
                        self.refill_order, remaining[r], self.live[r].limit
                    ),
                )
                if head != old:
                    self.refill_guard = self.live[old]
                    waiting = [head] + [r for r in waiting if r != head]

        if self.fixed_tile or self.short_single:
            # Keep captured fresh prompts out of both ragged and rectangular
            # multi-row calls. A continuation of the same width cannot replay.
            for i, row in enumerate(waiting):
                job = self.live[row]
                length = remaining[row]
                if self.fixed_tile and len(job.prompt) >= self.fixed_tile:
                    width = min(self.fixed_tile, length)
                elif (
                    self.short_single
                    and not job.offset
                    and length <= self.chunk
                    and self.dispatch.model.graphs.get(("short", 1, length)) is not None
                ):
                    width = length
                else:
                    continue
                if i == 0:
                    self.bypassed = False
                    self._rectangular([row], width, length > width)
                    return
                # Work in the preceding FIFO prefix can still be packed.
                waiting = waiting[:i]
                remaining = {r: remaining[r] for r in waiting}
                break
        if self._pack(waiting, remaining):
            return
        group = waiting[: self.chunk]
        width = min(self.chunk // len(group), remaining[group[0]])
        more = remaining[group[0]] > width
        rows = (
            [r for r in group if remaining[r] > width]
            if more
            else [r for r in group if remaining[r] == width]
        )
        self._rectangular(rows, width, more)

    def _refill(self, waiting, remaining, decoding):
        # A completion frees a slot before an HTTP worker can submit its
        # replacement. Spend at most two useful decode passes on this gap.
        # Never sleep, displace a deferred request, or delay a partial prompt.
        pending = self.refill_pending or self.refill_used
        self.refill_pending = False
        if self.full_rounds and waiting:
            head = self.live[waiting[0]]
            if head.full_waits and len(waiting) > 1:
                # Admit the old head now, even if the new prompt does not fit.
                self.refill_guard = head
                self.refill_used = 0
                self.protected_head = False
                return waiting
            if (
                len(waiting) == 1
                and len(self.live) == self.slots
                and len(decoding) >= 2
                and head.full_waits < self.full_rounds
                and not head.offset
                and not self.protected_head
                and self.refill_guard is not head
                and self.deferred is None
                and 4 * remaining[waiting[0]] <= 3 * self.chunk
            ):
                # A near-finished row may free space for a partner. Only wait
                # while a longer answer can also use every shared decode pass.
                left = [self.live[r].limit - self.live[r].generated for r in decoding]
                if min(left) <= self.burst_cap < max(left) and max(left) >= 2 * head.limit:
                    head.full_waits += 1
                    return []
        if (
            pending
            and decoding
            and waiting
            and self.refill_used < self.refill_rounds
            and not self.protected_head
            and self.refill_guard is not self.live[waiting[0]]
            and len(self.live) < self.slots
            and self.deferred is None
            and (not self.pool or self.pool.free)
            and not any(self.live[r].offset for r in waiting)
            and 4 * sum(remaining.values()) <= 3 * self.chunk
        ):
            self.refill_used += 1
            return []
        if not waiting:
            # An ordinary burst without a waiting dispatch cannot spend or
            # renew this budget. A new cohort must not inherit pending work.
            if not remaining:
                self.refill_used = 0
                self.protected_head = False
            return waiting
        self.refill_used = 0
        # An incompatible pair needs two launches regardless of order.
        # Start a much larger output budget first at most once, then serve
        # the FIFO head even if the next refill has a larger budget again.
        protect = self.protected_head
        self.protected_head = False
        if self.priority_pair and not protect and decoding and len(waiting) == 2:
            first, second = waiting
            a, b = self.live[first], self.live[second]
            if (
                not a.offset
                and not b.offset
                and max(remaining.values()) <= self.chunk < sum(remaining.values())
                and b.limit >= 2 * a.limit
            ):
                self.protected_head = True
                return [second, first]
        return waiting

    def _decode(self, rows):
        if not getattr(self.dispatch.model, "lookup_streak", 0):
            return self.dispatch.decode(rows)
        # Only rank zero votes on the width. Do not change admitted rows,
        # verification, completion handling, or the TP command format.
        runner = self.dispatch.runner
        runner.decode_budget = {r: self.live[r].limit - self.live[r].generated for r in rows}
        try:
            return self.dispatch.decode(rows)
        finally:
            runner.decode_budget = None

    def step(self, *, block=False):
        # Only an empty scheduler may start a cohort. A deferred request
        # already waited for pages and must take priority without another wait.
        deferred = self.deferred
        idle = not self.live and deferred is None
        deadline = None
        for row, job in list(self.live.items()):
            if job.cancel.is_set():
                self._release(row)
        changed = False
        for row in range(self.slots):
            if row in self.live:
                continue
            timeout = 0.2 if block and not self.live else 0
            if deadline is not None:
                timeout = 0 if self.pool and not self.pool.free else max(0, deadline - monotonic())
            try:
                job = self.deferred or self.incoming.get(timeout=timeout)
                self.deferred = None
            except Empty:
                break
            if idle and block and self.coalesce and deadline is None:
                # The first arrival sets one absolute deadline, including any
                # queue delay. Never restart it on a later arrival or cancel.
                deadline = job.created + self.coalesce
            if not job.cancel.is_set():
                if self.pool and not self.pool.reserve(row, job):
                    self.deferred = job
                    break
                self.live[row] = job
                changed = True
        if deadline is not None:
            # A previous arrival may have disconnected while we waited.
            for row, job in list(self.live.items()):
                if job.cancel.is_set():
                    self._release(row)
        if idle and self.initial_order != "fifo" and len(self.live) > 1:
            # Page reservations and slot identities remain FIFO. Establish one
            # stable order for this cohort only. All refills append behind it.
            self.live = dict(
                sorted(
                    self.live.items(),
                    key=lambda t: self._priority(self.initial_order, len(t[1].prompt), t[1].limit),
                )
            )
        if changed and self.pool:
            self.dispatch.update_blocks(self.pool.table)
        decoding = [r for r, j in self.live.items() if j.generated]
        remaining = {r: len(j.prompt) - j.offset for r, j in self.live.items() if not j.generated}
        waiting = list(remaining)
        if (self.refill_order != "fifo" or self.full_rounds) and waiting:
            head = self.live[waiting[0]]
            # Honor the initial cohort's order for its first dispatch. A
            # head that already waited for pages gets the same protection.
            if idle or head is deferred:
                self.refill_guard = head
        # Once a prompt completes, let its first few decode steps run before
        # another large prefill. All ready rows share these steps. Only a
        # completed prefill can replenish the budget, so waiting jobs progress.
        if self.recent and self.burst_left:
            self.burst_left -= 1
            waiting = []
            if not self.burst_left:
                self.recent.clear()
        if self.refill_rounds or self.priority_pair:
            waiting = self._refill(waiting, remaining, decoding)
        if (
            self.first_decode_min
            and waiting
            and decoding
            and min(self.chunk, sum(remaining.values())) >= self.first_decode_min
            and any(
                self.decode_rounds[r] < self.first_rounds and not self.live[r].ignore_eos
                for r in decoding
            )
        ):
            # A long prefill can delay an early decode by a whole prompt
            # dispatch. Reverse just these two already planned operations.
            # The row sets are disjoint. Newly freed slots are not reused
            # until the next admission pass, even if a short job finishes.
            self.first_decode_swaps += 1
            self._emit(decoding, self._decode(decoding))
            decoding = []
        if waiting:
            self._prefill(waiting, remaining)
            if self.join_decode and decoding:
                # Existing work only. A swapped decode already cleared this list.
                # Fresh jobs have a first prediction and their own bound draft.
                # Use live order and never revive an EOS, canceled or partial row.
                decoding = [
                    row
                    for row, job in self.live.items()
                    if job.generated and not job.cancel.is_set()
                ]
        if decoding:
            self._emit(decoding, self._decode(decoding))

    def fail(self, exc):
        if self.deferred:
            self.deferred.events.put(exc)
        for job in self.live.values():
            job.events.put(exc)
        while not self.incoming.empty():
            self.incoming.get().events.put(exc)
