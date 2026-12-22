"""Compare affinity of the submitting thread without recapturing or changing model settings."""

import argparse
import ctypes
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.startup import rank_mask
from tests.mm22_ab import execute, summarize


@torch.inference_mode()
def run(args, device):
    _, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    slots = max(2, n)
    if args.limit:
        if not n <= args.limit <= len(rows):
            raise ValueError("Select at least one wave and no more than the complete stream")
        rows = rows[: args.limit]
    long_input = args.case != "S4"
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        draft=31 if long_input else 7,
        kv_tokens={"S2": 147456, "S4": 196608, "S5": 98304}[args.case],
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    capture(m, list(range(1, slots + 1)))
    full = os.sched_getaffinity(0)
    local = rank_mask(args.cpus, m.rank, m.tp, full)
    cpu = ctypes.CDLL(None).sched_getcpu
    reference = None
    try:
        for mode in args.modes:
            torch.npu.synchronize()
            dist.barrier()
            affinity = full if mode == "free" else local
            os.sched_setaffinity(0, affinity)
            if os.sched_getaffinity(0) != affinity:
                raise RuntimeError("Affinity readback mismatch")
            start = cpu()
            timed = execute(Runner(m), rows, n, 20480, 1)
            end = cpu()
            meta = torch.tensor([start, end], device=device, dtype=torch.int32)
            locs = [torch.empty_like(meta) for _ in range(4)]
            dist.all_gather(locs, meta)
            if not m.rank:
                digest, stats = timed[0]
                if reference is None:
                    reference = digest
                print(
                    json.dumps(
                        {
                            "case": args.case,
                            "mode": mode,
                            "n": len(rows),
                            "cpus": [t.tolist() for t in locs],
                            "same_output": [digest == reference],
                            "timings": [summarize(stats)],
                        }
                    ),
                    flush=True,
                )
    finally:
        os.sched_setaffinity(0, full)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S4", "S5"], required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cpus", required=True)
    p.add_argument(
        "--modes", nargs="+", choices=["free", "local"], default=["free", "local", "local", "free"]
    )
    args = p.parse_args()
    if os.environ.get("HCCL_DETERMINISTIC") != "strict":
        p.error("Use strict HCCL")
    import torch_npu  # noqa: F401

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
