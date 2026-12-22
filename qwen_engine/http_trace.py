"""Optional host-only scheduling observations for reset-delimited HTTP trials."""

import hashlib
import json
import os
import warnings
from collections import Counter
from contextlib import contextmanager
from queue import Queue
from time import monotonic

from .scheduler import Scheduler


class Window:
    def __init__(self, number, expected):
        self.number = number
        self.expected = expected
        self.arrivals = self.released = 0
        self.first = []
        self.events = []
        self.start = None
        self.closed = False

    def add(self, job, live):
        # Called with the same mutex as FIFO insertion. Retain no job references.
        self.arrivals += 1
        job.trace_window = self
        if self.arrivals <= 8:
            now = monotonic()
            if self.start is None:
                self.start = now
            self.first.append({"ms": self.relative(now), "live": live})
            job.trace_rank = self.arrivals

    def relative(self, now):
        return round((now - self.start) * 1000, 3)

    def report(self):
        prefills = [e for e in self.events if e["phase"] == "prefill"]
        decodes = [e for e in self.events if e["phase"] == "decode"]
        # Same shape encoding as tests.coalesce_ab. Ignore page addresses and
        # slot numbers. Only per-launch physical prompt lengths affect this hash.
        shapes = [(not e["final_rows"], e["sizes"]) for e in prefills]
        final = sum(e["final_rows"] for e in prefills)
        first = prefills[0] if prefills else None
        summary = {
            "round": self.number,
            "complete": self.released == final == self.arrivals == self.expected,
            "arrivals": self.arrivals,
            "first_eight": self.first,
            "arrival_span_ms": self.first[-1]["ms"],
            "first_dispatch_ms": first["start_ms"] if first else None,
            "initial_admitted": first["batch"] + first["waiting_prefill"] if first else 0,
            "prefill_calls": len(prefills),
            "prefill_final_rows": final,
            "prefill_host_ms": round(sum(e["host_ms"] for e in prefills), 3),
            "prefill_calls_by_batch": dict(Counter(e["batch"] for e in prefills)),
            "decode_calls": len(decodes),
            "decode_host_ms": round(sum(e["host_ms"] for e in decodes), 3),
            "decode_calls_by_batch": dict(Counter(e["batch"] for e in decodes)),
            "refill_decodes": sum(e.get("refill_action") == "hold" for e in decodes),
            "full_refill_decodes": sum(e.get("refill_action") == "full" for e in decodes),
            "pair_reorders": sum(e.get("refill_action") == "pair" for e in prefills),
            "prefill_shapes_sha256": hashlib.sha256(json.dumps(shapes).encode()).hexdigest(),
        }
        return {"summary": summary, "events": self.events}


class ArrivalQueue(Queue):
    """Timestamp successful submissions, never rejected or parsed requests."""

    def __init__(self, scheduler, expected):
        super().__init__(maxsize=scheduler.incoming.maxsize)
        self.scheduler = scheduler
        self.expected = expected
        self.current = None
        self.number = 0

    def reset(self):
        with self.mutex:
            self.number += 1
            self.current = Window(self.number, self.expected)

    def _put(self, job):
        super()._put(job)
        window = self.current
        if window is not None and window.arrivals < self.expected:
            window.add(job, len(self.scheduler.live))


class TraceDispatch:
    """Forward existing device calls untouched and observe only Python metadata."""

    def __init__(self, scheduler, base):
        self.scheduler = scheduler
        self.base = base
        self.model = base.model

    @property
    def runner(self):
        # Scheduler communicates remaining output limits to the width selector.
        return self.base.runner

    def update_blocks(self, table):
        self.base.update_blocks(table)

    def begin(self, rows, phase):
        s = self.scheduler
        window = getattr(s.live[rows[0]], "trace_window", None)
        if window is None or window.closed:
            return None
        if any(getattr(s.live[r], "trace_window", None) is not window for r in rows):
            # Never log shapes from unarmed traffic or a different round.
            return None
        decoding = sum(bool(job.generated) for job in s.live.values())
        event = {
            "phase": phase,
            "batch": len(rows),
            "live_before_step": s.live_before_step,
            "idle_start": s.idle_start,
            "queued": s.incoming.qsize() + int(s.deferred is not None),
            "waiting_prefill": len(s.live) - decoding - (len(rows) if phase == "prefill" else 0),
            "waiting_decode": decoding - (len(rows) if phase == "decode" else 0),
        }
        if s.refill_action:
            event["refill_action"] = s.refill_action
        return window, event, monotonic()

    @staticmethod
    def finish(state, end, **shape):
        window, event, start = state
        event.update(
            start_ms=window.relative(start), host_ms=round((end - start) * 1000, 3), **shape
        )
        window.events.append(event)

    def prefill(self, rows, starts, ids, more):
        state = self.begin(rows, "prefill")
        result = self.base.prefill(rows, starts, ids, more)
        if state:
            end = monotonic()
            sizes = [len(data) - int(more) for data in ids]
            ranks = [getattr(self.scheduler.live[r], "trace_rank", None) for r in rows]
            self.finish(
                state,
                end,
                sizes=sizes,
                positions=sum(sizes),
                final_rows=0 if more else len(rows),
                first_eight_ranks=ranks,
            )
        return result

    def decode(self, rows):
        state = self.begin(rows, "decode")
        result = self.base.decode(rows)
        if state:
            end = monotonic()
            width = self.base.runner.last_width
            self.finish(state, end, width=width, positions=len(rows) * width)
        return result


class TracedScheduler(Scheduler):
    """Rank-zero only. Flush between trials, never during a device dispatch."""

    def __init__(self, dispatch, chunk, sink, expected):
        super().__init__(dispatch, chunk)
        self.dispatch = TraceDispatch(self, dispatch)
        self.incoming = ArrivalQueue(self, expected)
        self.ready = None
        self.sink = sink
        self.refill_action = None

    def _refill(self, waiting, remaining, decoding):
        # Record the decision, not eligibility. Both phases of a swapped
        # step may see the same label. Count only its affected dispatch.
        head = self.live[waiting[0]] if waiting else None
        previous = head.full_waits if head is not None else 0
        selected = super()._refill(waiting, remaining, decoding)
        if waiting and not selected:
            self.refill_action = "full" if head.full_waits > previous else "hold"
        elif selected != waiting:
            self.refill_action = "pair"
        return selected

    def reset_trace(self):
        if self.sink is not None:
            self.incoming.reset()

    def _release(self, row):
        window = getattr(self.live[row], "trace_window", None)
        super()._release(row)
        if window is not None:
            window.released += 1
            if window.released == window.expected:
                self.ready = window

    def _write(self, window):
        if self.sink is not None and window and window.arrivals and not window.closed:
            window.closed = True
            try:
                self.sink.write(json.dumps(window.report(), allow_nan=False) + "\n")
                self.sink.flush()
            except OSError:
                self.sink = None
                warnings.warn("HTTP trace write failed, disabling further tracing", stacklevel=2)

    def step(self, *, block=False):
        self.refill_action = None
        self.live_before_step = len(self.live)
        self.idle_start = not self.live and self.deferred is None
        super().step(block=block)
        if self.ready:
            self._write(self.ready)
            self.ready = None
        elif not self.live and self.deferred is None:
            window = self.incoming.current
            if (
                window
                and not window.closed
                and window.arrivals == window.expected
                and self.incoming.empty()
            ):
                # A canceled job can be discarded before reserving a slot.
                self._write(window)


@contextmanager
def observe(dispatch, chunk, path, expected):
    if expected < 1:
        raise ValueError("Set QWEN_HTTP_TRACE_REQUESTS to the positive request count per reset")
    with open(path, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as sink:
        scheduler = TracedScheduler(dispatch, chunk, sink, expected)
        try:
            yield scheduler
        finally:
            scheduler._write(scheduler.incoming.current)
