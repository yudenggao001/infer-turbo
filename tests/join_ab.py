"""Alternate S2 decode admission policies with identical graphs and weights."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.startup import dispatch_cpus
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

    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        draft=31,
        kv_tokens=147456,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    capture(m, list(range(1, slots + 1)))
    reference = None
    with dispatch_cpus(m):
        for mode in args.modes:
            os.environ["QWEN_JOIN_DECODE"] = str(mode)
            torch.npu.synchronize()
            dist.barrier()
            timed = execute(Runner(m), rows, n, 20480, 1)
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
                            "same_output": digest == reference,
                            "decode_by_batch": stats["decode_by_batch"],
                            **summarize(stats),
                        }
                    ),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2"], default="S2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--modes", nargs="+", choices=[0, 1], type=int, default=[0, 1, 1, 0])
    args = p.parse_args()
    if args.modes[0] != 0:
        p.error("Start with the control")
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
