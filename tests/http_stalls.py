"""Profile server-side dispatch waits on a live HTTP worker, outside acceptance runs.

Use as a replacement for the qwen_engine CLI module with the same serve flags.
Record no tokens, text, prompt sizes or identifiers. Times are host dispatch
intervals, not sums of device kernels. Do not add extra device synchronization.
"""

import json
from time import perf_counter
from unittest.mock import patch

from qwen_engine import cli, server
from qwen_engine.scheduler import Dispatch, Scheduler


class ObservedDispatch(Dispatch):
    def prefill(self, rows, starts, ids, more):
        waiting = [job for job in self.scheduler.live.values() if job.generated]
        start = perf_counter()
        result = super().prefill(rows, starts, ids, more)
        elapsed = (perf_counter() - start) * 1000
        for job in waiting:
            job.prefill_wait += elapsed
            job.prefill_calls += 1
        return result

    def decode(self, rows):
        start = perf_counter()
        result = super().decode(rows)
        elapsed = (perf_counter() - start) * 1000
        for row in rows:
            job = self.scheduler.live[row]
            job.decode_time += elapsed
            job.decodes += 1
        return result


class ObservedScheduler(Scheduler):
    def __init__(self, dispatch, chunk):
        super().__init__(dispatch, chunk)
        dispatch.scheduler = self

    def _emit(self, rows, chunks):
        jobs = [self.live[r] for r in rows]
        stop = perf_counter()
        for job in jobs:
            if job.generated == 0:
                job.first_at = stop
                job.decode_time = job.prefill_wait = 0.0
                job.prefill_calls = job.decodes = 0
        super()._emit(rows, chunks)
        for row, job in zip(rows, jobs, strict=True):
            if row in self.live:
                continue
            gap = (stop - job.first_at) * 1000
            report = {
                "ignore_eos": job.ignore_eos,
                "output_tokens": job.generated,
                "first_to_last_ms": gap,
                "prefill_wait_ms": job.prefill_wait,
                "prefill_calls": job.prefill_calls,
                "decode_ms": job.decode_time,
                "decode_calls": job.decodes,
                "tpot_ms": gap / (job.generated - 1) if job.generated > 1 else None,
            }
            print("Waits " + json.dumps(report, allow_nan=False), flush=True)


def main():
    with (
        patch.object(server, "Dispatch", ObservedDispatch),
        patch.object(server, "Scheduler", ObservedScheduler),
    ):
        cli.main()


if __name__ == "__main__":
    main()
