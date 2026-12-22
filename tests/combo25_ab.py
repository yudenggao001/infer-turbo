"""Audit the combined prefill and GDN changes against the unchanged TP4 path."""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.attention import Delta
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from tests.mm22_ab import AuditRunner, execute, summarize


@torch.inference_mode()
def run(args, device):
    data_sha, rows = read_inputs(args.inputs, args.case)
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
    ab = [(l.attn, l.attn.ab_nz) for l in m.layers if isinstance(l.attn, Delta)]
    plan, last = m.rs_plan, m.rs_last
    if len(ab) != 48 or any(w is None for _, w in ab) or m.mtp_steps != 7:
        raise ValueError("Set QWEN_AB_NZ=1 with MTP7")
    if long_input != last or long_input != (plan is not None):
        raise ValueError("Enable plan and last together only on S2 and S5")
    reference = None
    for mode in args.modes:
        torch.npu.synchronize()
        dist.barrier()
        m.graphs.clear()
        gc.collect()
        m.rs_last = last and mode in ("prefill", "all")
        m.rs_plan = plan if m.rs_last else None
        for layer, w in ab:
            layer.ab_nz = w if mode in ("ab", "all") else None
        capture(m, list(range(1, slots + 1)))
        checker = AuditRunner(m)
        audited = execute(checker, rows, n, 20480, 1)
        audit = checker.finish()
        del checker
        if not m.rank:
            audit["output"] = audited[0][0]
        if reference is None:
            reference = audit
        changed = [key for key in reference if reference[key] != audit[key]]
        # The four digests are available on every rank. Only rank 0 sees the
        # complete output, so pass any failure to all ranks before re-entry.
        fail = torch.tensor([int(bool(changed))], device=device)
        dist.all_reduce(fail)
        if fail.item():
            raise ValueError(f"TP4 mismatch for {mode}: {changed}")
        timed = execute(Runner(m), rows, n, 20480, args.repeat)
        bad = any(output != reference["output"] for output, _ in timed)
        fail.fill_(int(bad))
        dist.all_reduce(fail)
        if fail.item():
            raise ValueError("Timed run diverged from the checked stream")
        if not m.rank:
            print(
                json.dumps(
                    {
                        "case": args.case,
                        "data_sha256": data_sha,
                        "mode": mode,
                        "requests": len(rows),
                        "verification_positions": audit["positions"],
                        "packets": audit["packets"],
                        "all_ranks_bitwise": True,
                        "timings": [summarize(stats) for _, stats in timed],
                    }
                ),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S4", "S5"], required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["base", "prefill", "ab", "all"],
        default=["base", "all", "base"],
    )
    args = p.parse_args()
    if args.repeat < 1 or args.modes[0] != "base" or len(args.modes) < 2:
        p.error("Start with a base control and at least one candidate")
    if args.case == "S4" and "prefill" in args.modes:
        p.error("No long singleton path on S4")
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
