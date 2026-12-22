"""TP4 S4 replay with a controlled first wave and production admission logic."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path
from queue import Empty
from random import Random
from time import monotonic, sleep
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs, score_round, summarize
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.stream_profile import continuous


def permutation(order, n, seed):
    indices = list(range(n))
    if order == "reverse":
        indices.reverse()
    elif order == "shuffle":
        Random(seed).shuffle(indices)
    elif order != "original":
        raise ValueError("Unknown submission order")
    return indices


class Arrivals:
    """Single-owner delayed FIFO. Only the initial wave has scheduled arrivals."""

    def __init__(self, jobs):
        self.pending = deque(jobs)

    def put_nowait(self, job):
        self.pending.append(job)

    def get(self, timeout):
        if not self.pending:
            if timeout:
                sleep(timeout)
            raise Empty
        delay = self.pending[0].created - monotonic()
        if delay > timeout:
            if timeout:
                sleep(timeout)
            raise Empty
        if delay > 0:
            sleep(delay)
        return self.pending.popleft()


class Observe(Scheduler):
    def __init__(self, dispatch, chunk):
        super().__init__(dispatch, chunk)
        self.finished = 0
        self.initial = None
        self.shapes = []
        self.decodes = Counter()

    def _prefill(self, waiting, remaining):
        if self.initial is None:
            self.initial = len(waiting), monotonic()
        super()._prefill(waiting, remaining)

    def _emit(self, rows, chunks):
        now = monotonic()
        jobs = [self.live[r] for r in rows]
        if jobs[0].generated:
            self.decodes[len(rows)] += 1
        super()._emit(rows, chunks)
        for job in jobs:
            packet, reason = job.events.get_nowait()
            if not job.output:
                job.first = now
            job.output.extend(packet)
            if reason:
                self.finished += 1
                job.finish, job.last = reason, now


def trial(dispatch, rows, chunk, order, gap_ms, seed, drive=None):
    s = Observe(dispatch, chunk)
    n = s.slots
    indices = permutation(order, n, seed)
    if n != CASES["S4"].concurrency or len(rows) != CASES["S4"].requests:
        raise ValueError("Use the entire S4 workload")
    jobs = []
    for row in rows:
        if len(row["prompt"]) + row["max_tokens"] > dispatch.model.max_length:
            raise ValueError("Prompt exceeds the context limit")
        job = Request(row["prompt"], row["max_tokens"], row["ignore_eos"])
        job.output = []
        jobs.append(job)

    original = dispatch.prefill

    def observe(rows, starts, data, more):
        s.shapes.append((more, tuple(len(ids) - int(more) for ids in data)))
        return original(rows, starts, data, more)

    dispatch.prefill = observe
    try:
        if drive is not None:
            wall = drive(s, jobs)
            start = min(job.created for job in jobs)
        else:
            s.incoming = Arrivals(jobs[i] for i in indices)
            next_job = n
            start = monotonic()
            for i, index in enumerate(indices):
                jobs[index].created = start + i * gap_ms / 1000
            while s.finished < len(rows):
                while next_job < min(len(rows), s.finished + n):
                    job = jobs[next_job]
                    job.created = monotonic()
                    s.incoming.put_nowait(job)
                    next_job += 1
                s.step(block=True)
            wall = monotonic() - start
    finally:
        dispatch.prefill = original
    if s.live or s.deferred or s.incoming.pending or (s.pool and s.pool.owned):
        raise RuntimeError("Trial leaked requests or pages")
    # Only the initial enqueue order changed. Samples are collected in the
    # original order before scoring, even when completions were interleaved.
    samples = []
    for job, row in zip(jobs, rows, strict=True):
        if len(job.output) != job.generated or not 0 < job.generated <= job.limit:
            raise RuntimeError("Invalid output count")
        stop = not job.ignore_eos and job.output[-1] in s.stop_ids
        if job.finish != ("stop" if stop else "length") or (
            not stop and job.generated != job.limit
        ):
            raise RuntimeError("Incorrect stop boundary")
        samples.append(
            {
                "id": row["id"],
                "ids": job.output,
                "text": "",
                "finish": job.finish,
                "ttft_ms": (job.first - job.created) * 1000,
                "last_ms": (job.last - job.created) * 1000,
            }
        )
    return (
        wall,
        samples,
        {
            "initial_admitted": s.initial[0],
            "first_dispatch_ms": (s.initial[1] - start) * 1000,
            "prefill_calls": len(s.shapes),
            "prefill_shapes_sha256": hashlib.sha256(json.dumps(s.shapes).encode()).hexdigest(),
            "decode_calls_by_batch": dict(s.decodes),
        },
    )


def report(rows, tokenizer, result, reference):
    wall, samples, stats = result
    scored = score_round(CASES["S4"], rows, samples, wall, tokenizer)
    fingerprint = [s["output_sha256"] for s in scored["samples"]]
    same = sum(a == b for a, b in zip(fingerprint, reference or fingerprint, strict=True))
    return fingerprint, {**stats, **summarize("S4", [scored]), "matching_requests": same}


def checked_trial(dispatch, *args):
    hits = Counter()

    def record(fn, n):
        def replay(*a, **kw):
            hits[n] += 1
            return fn(*a, **kw)

        return replay

    with ExitStack() as stack:
        for key, graph in dispatch.model.graphs.items():
            if key[0] == "prefill_draft":
                stack.enter_context(patch.object(graph, "replay", record(graph.replay, key[1])))
        wall, samples, stats = trial(dispatch, *args)
    if sum(n * count for n, count in hits.items()) != len(samples):
        raise ValueError("Missing or duplicate first-packet graph replay")
    stats["suffix_replays_by_batch"] = dict(hits)
    return wall, samples, stats


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    digest, rows = read_inputs(args.inputs, "S4")
    n = CASES["S4"].concurrency
    os.environ["QWEN_GRAPH_PREFILL_SUFFIX"] = "1"
    os.environ["QWEN_MTP_PREFILL_GRAPH"] = "0"
    m = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if m.mtp_steps != 7 or m.expand:
        raise ValueError("Use the standard S4 7-step configuration")
    capture(m, list(range(1, n + 1)))
    if any(("prefill_draft", i, 7) not in m.graphs for i in range(1, n + 1)):
        raise ValueError("Missing prefill suffix graph")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json")) if not m.rank else None
    reference = None
    per_mode = {}
    per_order = {}
    for order in args.orders:
        for mode in args.modes:
            wait = 0 if mode == "off" else args.wait_ms
            os.environ["QWEN_COALESCE_MS"] = str(wait)
            os.environ["QWEN_COALESCE_ORDER"] = "shortest" if mode == "shortest" else "fifo"
            runner = Runner(m)
            dispatch = Dispatch(runner)
            dist.barrier()
            if m.rank:
                dispatch.follow()
            else:
                try:
                    warm = [
                        {"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True}
                        for r in rows[:n]
                    ]
                    continuous(runner, warm, args.chunk, n)
                    torch.npu.synchronize()
                    result = checked_trial(
                        dispatch, rows, args.chunk, order, args.gap_ms, args.seed
                    )
                finally:
                    dispatch.stop()
                out, stats = report(rows, tokenizer, result, reference)
                reference = reference or out
                for key, group, name in [
                    (mode, per_mode, "matching_same_mode"),
                    (order, per_order, "matching_same_order"),
                ]:
                    first = group.setdefault(key, out)
                    stats[name] = sum(a == b for a, b in zip(out, first, strict=True))
                print(
                    json.dumps(
                        {
                            "case": "S4",
                            "mode": mode,
                            "order": order,
                            "seed": args.seed,
                            "wait_ms": wait,
                            "gap_ms": args.gap_ms,
                            "data_sha256": digest,
                            **stats,
                        }
                    ),
                    flush=True,
                )
            torch.npu.synchronize()
            dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=20480)
    parser.add_argument("--kv-tokens", type=int, default=196608)
    parser.add_argument("--wait-ms", type=float, default=15)
    parser.add_argument("--gap-ms", type=float, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--orders",
        nargs="+",
        choices=("original", "reverse", "shuffle"),
        default=["original", "reverse"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("off", "fifo", "shortest"),
        default=["off", "fifo", "shortest"],
    )
    args = parser.parse_args()
    if not (0 < args.wait_ms <= 1000 and math.isfinite(args.gap_ms) and 0 <= args.gap_ms <= 1000):
        parser.error("Use a positive wait and nonnegative gap up to 1000 ms")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
