"""Sweep the narrow MTP rollout or prefill window on a frozen workload. Never emit IDs."""

import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.stream_profile import StreamStats, continuous


def observed(runner, rows, chunk, n):
    # The scheduler can interleave or reuse slots. Associate output with
    # the original job, and drop bonus tokens beyond its stop boundary.
    index = {id(r["prompt"]): i for i, r in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("Distinct request buffers required")
    outputs = [[] for _ in rows]
    emit = StreamStats._emit

    def record(self, slots, packets):
        jobs = [self.live[s] for s in slots]
        counts = [j.generated for j in jobs]
        emit(self, slots, packets)
        for job, before, packet in zip(jobs, counts, packets, strict=True):
            outputs[index[id(job.prompt)]].extend(packet[: job.generated - before])

    with patch.object(StreamStats, "_emit", record):
        stats = continuous(runner, rows, chunk, n)
    if any(len(y) != r["max_tokens"] for y, r in zip(outputs, rows, strict=True)):
        raise ValueError("Incomplete fixed-length run")
    return outputs, stats


def compare(outputs, reference):
    if len(outputs) != len(reference):
        raise ValueError("Different request counts")
    first = []
    for actual, expected in zip(outputs, reference, strict=True):
        if len(actual) != len(expected):
            raise ValueError("Different generation lengths")
        first.append(next((i for i, t in enumerate(actual) if t != expected[i]), None))
    return {
        "positions": sum(map(len, outputs)),
        "matching_requests": first.count(None),
        "first_differences": first,
        "max_token_share": max(max(Counter(y).values()) / len(y) for y in outputs),
    }


def capture_plan(configs):
    # Only rank zero stores the reference outputs. Base collective graph
    # capture exclusively on the common launch sequence, never on local data.
    previous = None
    for steps, window in configs:
        yield steps, window, steps != previous
        previous = steps


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    if args.limit:
        rows = rows[: args.limit]
    slots = max(n, 2)
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=31,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (m.mtp_steps == 7 and m.expand and m.direct and m.lookup and m.fia_rows == 20):
        raise ValueError("Use the dynamic S5 MTP7 configuration as the starting point")
    reference = None
    if args.windows:
        if m.rs_prefill != "1" or any(w < 0 or w % 256 for w in args.windows):
            raise ValueError("Use RS prefill and windows that are multiples of 256")
        configs = [(7, w) for w in args.windows]
    else:
        configs = [(k, None) for k in dict.fromkeys([7, *args.steps])]
    for steps, window, recapture in capture_plan(configs):
        torch.npu.synchronize()
        dist.barrier()
        if window is not None:
            m.rs_window = window
        if recapture:
            m.graphs.clear()
            gc.collect()
            m.mtp_steps = steps
            os.environ["QWEN_MTP_STEPS"] = str(steps)
            capture(m, list(range(1, slots + 1)))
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
                outputs, stats = observed(runner, rows, args.chunk, n)
                if reference is None:
                    reference = outputs
                print(
                    json.dumps(
                        {
                            "case": args.case,
                            "data_sha256": digest,
                            "requests": len(rows),
                            "concurrency": n,
                            "chunk": args.chunk,
                            "narrow_steps": steps,
                            "rs_window": window,
                            "vs_mtp7": compare(outputs, reference),
                            "summary": stats,
                        }
                    ),
                    flush=True,
                )
            finally:
                dispatch.stop()
        del dispatch, runner
        torch.npu.synchronize()
        dist.barrier()


def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S5"], default="S5")
    p.add_argument("--limit", type=int, default=0)
    sweep = p.add_mutually_exclusive_group()
    sweep.add_argument(
        "--windows", type=int, nargs="+", help="Compare RS windows to the first one at fixed MTP7"
    )
    sweep.add_argument("--steps", type=int, choices=range(1, 16), nargs="+", default=[5, 9, 11, 15])
    p.add_argument("--kv-tokens", type=int, default=98304)
    p.add_argument("--chunk", type=int, default=20480)
    args = p.parse_args()
    if args.limit and args.limit < CASES[args.case].concurrency:
        p.error("Supply at least one wave")
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Require TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
