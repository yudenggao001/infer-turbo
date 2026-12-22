"""One device owner. HTTP threads only submit immutable inputs and consume results."""

from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event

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


class Dispatch:
    """Broadcast compact commands only. All ranks own the same speculative state."""

    def __init__(self, runner):
        self.runner = runner
        self.model = m = runner.model
        self.size = 4 + 2 * m.layout.slots

    def _header(self, values=None):
        data = torch.zeros(self.size, dtype=torch.int32, device=self.model.device)
        if values is not None:
            data[: len(values)] = torch.tensor(values, dtype=torch.int32, device=self.model.device)
        dist.broadcast(data, 0)
        return data

    def stop(self):
        if self.model.tp > 1:
            self._header([0])

    def update_blocks(self, table):
        self.model.layout.blocks.copy_(table)
        if self.model.tp > 1:
            self._header([3])
            dist.broadcast(self.model.layout.blocks, 0)

    def prefill(self, rows, starts, ids, more):
        data = torch.tensor(ids, dtype=torch.long, device=self.model.device)
        if self.model.tp > 1:
            self._header([1, len(rows), data.size(1), int(more), *rows, *starts])
            dist.broadcast(data, 0)
        return self._run(rows, starts, data, more)

    def _run(self, rows, starts, data, more):
        if more:
            return self.runner.prefill(rows, data[:, :-1], starts, data[:, -1:])
        return self.runner.prefill(rows, data, starts)

    def decode(self, rows):
        if self.model.tp > 1:
            self._header([2, len(rows), 0, 0, *rows])
        return self.runner.decode(rows)

    def follow(self):
        while True:
            op, count, width, more, *metadata = self._header().tolist()
            rows = metadata[:count]
            if op == 0:
                break
            if op == 3:
                dist.broadcast(self.model.layout.blocks, 0)
                continue
            if op == 1:
                data = torch.empty((count, width), device=self.model.device, dtype=torch.long)
                dist.broadcast(data, 0)
                self._run(rows, metadata[count : count * 2], data, more)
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

    def _release(self, row):
        del self.live[row]
        if self.pool:
            self.pool.release(row)

    def _emit(self, rows, chunks):
        for row, chunk in zip(rows, chunks, strict=True):
            item = self.live[row]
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
                self._release(row)

    def step(self, *, block=False):
        for row, job in list(self.live.items()):
            if job.cancel.is_set():
                self._release(row)
        changed = False
        for row in range(self.slots):
            if row in self.live:
                continue
            try:
                job = self.deferred or self.incoming.get(
                    timeout=0.2 if block and not self.live else 0
                )
                self.deferred = None
            except Empty:
                break
            if not job.cancel.is_set():
                if self.pool and not self.pool.reserve(row, job):
                    self.deferred = job
                    break
                self.live[row] = job
                changed = True
        if changed and self.pool:
            self.dispatch.update_blocks(self.pool.table)
        decoding = [r for r, j in self.live.items() if j.generated]
        waiting = [r for r, j in self.live.items() if not j.generated]
        if waiting:
            # Group equal-width chunks. Every row either finishes or primes the MTP cache.
            remaining = {r: len(self.live[r].prompt) - self.live[r].offset for r in waiting}
            group = waiting[: self.chunk]
            width = min(self.chunk // len(group), remaining[group[0]])
            more = remaining[group[0]] > width
            rows = (
                [r for r in group if remaining[r] > width]
                if more
                else [r for r in group if remaining[r] == width]
            )
            jobs = [self.live[r] for r in rows]
            starts = [j.offset for j in jobs]
            data = [j.prompt[j.offset : j.offset + width + int(more)] for j in jobs]
            output = self.dispatch.prefill(rows, starts, data, more)
            for j in jobs:
                j.offset += width
            if output is not None:
                self._emit(rows, output)
        if decoding:
            self._emit(decoding, self.dispatch.decode(decoding))

    def fail(self, exc):
        if self.deferred:
            self.deferred.events.put(exc)
        for job in self.live.values():
            job.events.put(exc)
        while not self.incoming.empty():
            self.incoming.get().events.put(exc)
