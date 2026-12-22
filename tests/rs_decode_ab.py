"""Isolate changes to prefill scheduling and verification width on Ascend TP4.

For each --mtp 15 or 31 run, keep a single model instance and vary only the
residual reduction path. Counters include explicit dispatch synchronization
and have no HTTP or network costs. Never use them as HTTP measurements.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.stream_profile import continuous


@torch.inference_mode()
def run(args, device):
    case = CASES[args.case]
    digest, rows = read_inputs(args.inputs, args.case)
    slots = max(2, case.concurrency)
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if m.rs_prefill != "1" or not m.expand or m.mtp_steps != 7:
        raise ValueError("Enable TP4 RS, dynamic expansion and MTP7")
    capture(m, list(range(1, slots + 1)))
    for rs in args.order:
        m.rs_prefill = rs
        runner = Runner(m)
        dispatch = Dispatch(runner)
        dist.barrier()
        if m.rank:
            dispatch.follow()
        else:
            try:
                warm = [
                    {"prompt": row["prompt"][:32], "max_tokens": 8, "ignore_eos": True}
                    for row in rows[: case.concurrency]
                ]
                continuous(runner, warm, args.chunk, case.concurrency)
                result = continuous(runner, rows, args.chunk, case.concurrency)
                print(
                    json.dumps(
                        {
                            "case": args.case,
                            "data_sha256": digest,
                            "width": args.mtp + 1,
                            "rs": rs,
                            "chunk": args.chunk,
                            "summary": result,
                        }
                    ),
                    flush=True,
                )
            finally:
                dispatch.stop()
        torch.npu.synchronize()
        dist.barrier()


def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S5", "S2"], default="S5")
    p.add_argument("--mtp", type=int, choices=[15, 31], required=True)
    p.add_argument("--order", choices=["0", "1"], nargs="+", default=["0", "1"])
    p.add_argument("--chunk", type=int, default=16384)
    p.add_argument("--kv-tokens", type=int, default=98304)
    args = p.parse_args()
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
