"""Profile a continuous stream, splitting prefill stalls from useful decode work."""

from collections import defaultdict
from statistics import mean
from time import perf_counter

import torch

from qwen_engine.scheduler import Dispatch, Request, Scheduler


class StreamStats(Scheduler):
    """Keep aggregate counters only. No generated ID or text is written to disk."""

    def __init__(self, dispatch, chunk):
        super().__init__(dispatch, chunk)
        self.prefill_stats = defaultdict(float)
        self.by_batch = defaultdict(lambda: defaultdict(float))
        self.finished = 0

    def _release(self, row):
        self.finished += 1
        super()._release(row)

    def _emit(self, rows, chunks):
        requests = [self.live[row] for row in rows]
        before = [job.generated for job in requests]
        now = perf_counter()
        super()._emit(rows, chunks)
        observer = getattr(self.dispatch.runner, "record_emission", None)
        if observer is not None:
            for row, job, n in zip(rows, requests, before, strict=True):
                if n:
                    observer(row, job.generated - n)
        for job, n in zip(requests, before, strict=True):
            if not n:
                job.first = now
            else:
                self.by_batch[len(rows)]["emitted"] += job.generated - n
                if n == 1:
                    job.first_decode_gap_ms = (now - job.first) * 1000
            job.last = now
            # The consumer is local and the profiler never reuses these tokens.
            job.events.get_nowait()


class SyncDispatch(Dispatch):
    """Synchronize after each dispatch for attribution, outside the HTTP service."""

    def prefill(self, rows, starts, ids, more):
        waiting = [j for j in self.stats.live.values() if j.generated]
        start = perf_counter()
        out = super().prefill(rows, starts, ids, more)
        torch.npu.synchronize()
        ms = (perf_counter() - start) * 1000
        s = self.stats.prefill_stats
        s["calls"] += 1
        s["ms"] += ms
        s["tokens"] += sum(len(x) - int(more) for x in ids)
        if waiting:
            s["while_decoding_ms"] += ms
        for job in waiting:
            job.blocked_ms += ms
        return out

    def decode(self, rows):
        start = perf_counter()
        out = super().decode(rows)
        torch.npu.synchronize()
        stats = self.stats.by_batch[len(rows)]
        ms = (perf_counter() - start) * 1000
        stats["ms"] += ms
        stats["calls"] += 1
        stats["verified"] += sum(map(len, out))
        if self.model.expand:
            stats[f"width_{self.runner.last_width}_calls"] += 1
            stats[f"width_{self.runner.last_width}_ms"] += ms
        if self.model.direct:
            stats["skipped_chains"] += int(self.runner.last_skipped)
            stats["skipped_rows"] += len(rows) * int(self.runner.last_skipped)
            for row, ids in zip(rows, out, strict=True):
                if not self.runner.lookup.leads[row]:
                    stats["direct_packets"] += 1
                    stats["proposed_direct"] += self.runner.lookup.lengths[row]
                    stats["accepted_direct"] += len(ids) - 1
        return out


def continuous(runner, rows, chunk, concurrency):
    """Admit another job immediately on completion, respecting the frozen concurrency."""
    d = SyncDispatch(runner)
    scheduler = d.stats = StreamStats(d, chunk)
    if not 1 <= concurrency <= scheduler.slots:
        raise ValueError("Invalid concurrency")
    jobs = []
    torch.npu.synchronize()
    start = perf_counter()
    while scheduler.finished < len(rows):
        while len(jobs) < min(len(rows), scheduler.finished + concurrency):
            r = rows[len(jobs)]
            if len(r["prompt"]) + r["max_tokens"] > runner.model.max_length:
                raise ValueError("Request exceeds the context window")
            job = Request(r["prompt"], r["max_tokens"], r["ignore_eos"])
            job.arrival = perf_counter()
            job.blocked_ms = 0.0
            jobs.append(job)
            scheduler.incoming.put_nowait(job)
        scheduler.step()
    wall = (perf_counter() - start) * 1000
    buckets = {}
    for name, selected in (
        ("all", jobs),
        ("up_to_8", [j for j in jobs if j.generated <= 8]),
        ("over_8", [j for j in jobs if j.generated > 8]),
    ):
        if not selected:
            continue
        multi = [j for j in selected if j.generated > 1]
        buckets[name] = {
            "requests": len(selected),
            "emitted": sum(j.generated for j in selected),
            "ttft_ms": 1000 * mean(j.first - j.arrival for j in selected),
            "first_decode_gap_ms": mean(j.first_decode_gap_ms for j in multi) if multi else None,
            "tpot_ms": 1000 * mean((j.last - j.first) / (j.generated - 1) for j in multi)
            if multi
            else None,
            "prefill_component_tpot_ms": mean(j.blocked_ms / (j.generated - 1) for j in multi)
            if multi
            else None,
        }
    return {
        "synchronized_wall_ms": wall,
        "first_decode_swaps": scheduler.first_decode_swaps,
        "prefill": dict(scheduler.prefill_stats),
        "decode_by_batch": dict(sorted(scheduler.by_batch.items())),
        "outputs": buckets,
    }
