"""TP4 audit of all retained target features, caches and next packets, then timing."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Attention
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.rs_last import Last, validate
from tests.prime_ab import page_table, timed


def snapshot(m, row, hidden, pending):
    # Materialize only in the audit. No extra tensors survive on the NPU.
    yield "retained_hidden", torch.cat((hidden[:, :128], hidden[:, -4096:]), 1)
    yield "pending", pending
    pages = m.layout.blocks[row, : 20480 // m.layout.block].long()
    state = row * (m.draft + 1)
    for i, layer in enumerate(m.layers):
        a = layer.attn
        if isinstance(a, Attention):
            for name, x in (("k", a.k), ("v", a.v)):
                # Include guard pages of the changed layer and all live pages
                # of earlier layers, in logical rather than physical order.
                yield f"target_{i}_{name}", x if layer is m.layers[-1] else x.index_select(0, pages)
        else:
            yield f"history_{i}", a.history[state]
            yield f"ssm_{i}", a.state[state]
    yield "draft_k", m.predictor.attn.k
    yield "draft_v", m.predictor.attn.v


def clear(m, row):
    for layer in [*m.layers, m.predictor]:
        a = layer.attn
        if isinstance(a, Attention):
            a.k.fill_(-13)
            a.v.fill_(17)
        else:
            slot = row * (m.draft + 1)
            a.history[slot].zero_()
            a.state[slot].zero_()


def verify(m, values, expected, invalid):
    # Compare raw storage on the host, including signed zero, and vote once
    # across all ranks before taking any new data-dependent decode branch.
    names = []
    mismatch = [invalid]
    for name, x in values:
        value = x.detach().contiguous().cpu()
        names.append(name)
        if expected is None:
            raise ValueError("Missing comparison reference")
        if name not in expected:
            raise ValueError("Unexpected audit field")
        old = expected[name]
        mismatch.append(
            old.shape != value.shape
            or old.dtype != value.dtype
            or not torch.equal(old.view(torch.uint8), value.view(torch.uint8))
        )
    if len(names) != len(expected):
        raise ValueError("Incomplete comparison")
    flags = torch.tensor(mismatch, device=m.device, dtype=torch.int32)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    errors = [
        key for key, bad in zip(["route_or_output", *names], flags.tolist(), strict=True) if bad
    ]
    if errors:
        raise AssertionError(f"Nonidentical prefill or verification: {errors}")


def packet(m, r, row):
    ids = r.decode([row])
    width = r.last_width
    target = m.graphs["target", 1, width]
    hidden, top = target.result
    yield "verify_hidden", hidden
    yield "verify_top1", top
    yield "verify_pending", r.pending[row]
    yield "verify_output", torch.tensor([width, r.positions[row], r.counts[row], *ids[0]])


def audit(m, ids, row, steps):
    finish = Last.finish
    forward = m.forward
    plan = m.rs_plan
    stored = []
    hits = []
    staged = []

    def count(*args, **kwargs):
        hits.append(True)
        return finish(*args, **kwargs)

    def keep(b):
        staged.append(hasattr(b, "rs_segments"))
        h = forward(b)
        stored.append(h)
        return h

    for enabled in (False, True):
        clear(m, row)
        m.rs_last = enabled
        m.rs_plan = plan if enabled else None
        r = Runner(m)
        with patch.object(m, "forward", keep), patch.object(Last, "finish", count):
            output = r.prefill([row], ids, [0])
        hidden = stored.pop()
        values = snapshot(m, row, hidden, r.pending[row])
        if not enabled:
            reference = {k: x.detach().contiguous().cpu() for k, x in values}
            token = output
            trace = [
                {k: x.detach().contiguous().cpu() for k, x in packet(m, r, row)}
                for _ in range(steps)
            ]
        else:
            invalid = len(hits) != 1 or token != output or bool(stored)
            invalid |= staged != [False, plan is not None]
            verify(m, values, reference, invalid)
            for expected in trace:
                verify(m, packet(m, r, row), expected, False)
        del hidden


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    slots = max(2, CASES[args.case].concurrency)
    os.environ["QWEN_RS_LAST"] = "0"
    model = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        draft=31,
        kv_tokens=147456 if args.case == "S2" else 98304,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    validate(model)
    capture(model, list(range(1, slots + 1)))
    if ("prime", 1, 20480) not in model.graphs:
        raise ValueError("Use the existing 20K MTP prefill graph")
    model.layout.blocks.copy_(page_table(model.layout, 20480))
    jobs = [
        (torch.tensor([rows[i]["prompt"]], device=device, dtype=torch.long), row)
        for i, row in enumerate((slots - 1, 0))
    ]
    for ids, row in jobs:
        audit(model, ids, row, args.steps)
    plan = model.rs_plan
    if not model.rank:
        print(
            json.dumps(
                {
                    "case": args.case,
                    "data_sha256": digest,
                    "audited_prompts": len(jobs),
                    "verify_steps": args.steps,
                    "all_ranks_bitwise": True,
                    "reuse_plan": plan is not None,
                    "retained": 4224,
                }
            ),
            flush=True,
        )
    samples = {"base": [], "last": []}
    for i in range(args.repeat):
        ids, row = jobs[i % len(jobs)]
        for mode in ("base", "last") if i % 2 == 0 else ("last", "base"):
            model.rs_last = mode == "last"
            model.rs_plan = plan if model.rs_last else None
            r = Runner(model)
            ms, _ = timed(lambda r=r, ids=ids, row=row: r.prefill([row], ids, [0]), device)
            samples[mode].append(ms)
    med = {k: median(v) for k, v in samples.items()}
    paired = [a - b for a, b in zip(samples["base"], samples["last"], strict=True)]
    if not model.rank:
        print(
            json.dumps(
                {
                    "case": args.case,
                    "reuse_plan": plan is not None,
                    "prefill_ms": samples,
                    "median_ms": med,
                    "saved_paired_median_ms": median(paired),
                    "median_speedup": med["base"] / med["last"],
                }
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S5"], required=True)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args()
    if args.repeat < 2 or not 1 <= args.steps <= 2:
        p.error("Use at least two timing pairs and one or two verification steps")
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
