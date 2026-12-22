"""TP4 A/B of the first MTP packet on the same complete target prefill."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner


def page_table(layout, width):
    # Reserve draft and verification writes after the prompt. Interleave
    # pages so a physical/logical mix-up would overwrite another request.
    pages = (width + 2 * layout.draft + layout.block - 1) // layout.block
    if pages > layout.blocks.size(1) or pages * layout.slots > layout.num_blocks:
        raise ValueError("Insufficient test pages")
    mapping = torch.zeros_like(layout.blocks)
    index = torch.arange(pages * layout.slots, dtype=mapping.dtype, device=mapping.device)
    mapping[:, :pages].copy_(index.view(pages, layout.slots).T)
    return mapping


def timed(fn, device, count=1):
    dist.barrier()
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(count):
        result = fn()
    torch.npu.synchronize()
    elapsed = torch.tensor([(perf_counter() - start) * 1000 / count], device=device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item(), result


def check(model, name, fields, baseline, actual):
    different = []
    for expected, value in zip(baseline, actual, strict=True):
        if expected.dtype != value.dtype or expected.shape != value.shape:
            raise AssertionError("Unexpected comparison shape or dtype")
        if expected.dtype == torch.bfloat16:
            different.append(
                (
                    (expected.view(torch.int16) != value.view(torch.int16)).any()
                    | (~torch.isfinite(value)).any()
                ).int()
            )
        else:
            different.append((expected != value).any().int())
    bad = torch.stack(different)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.any().item():
        raise AssertionError(f"{name}: {dict(zip(fields, bad.tolist(), strict=True))}")


def summary(samples):
    t = {key: median(v) for key, v in samples.items()}
    return {"samples_ms": samples, "median_ms": t, "saved_ms": t["eager"] - t["graph"]}


def compare(model, prompts, width, repeat, iters):
    key = ("prime", 1, width)
    graph = model.graphs[key]
    cache = model.predictor.attn
    model.layout.blocks.copy_(page_table(model.layout, width))
    modes = ("eager", "graph")
    mtp_times = {mode: [] for mode in modes}
    prefill_times = {mode: [] for mode in modes}

    def enable(mode):
        if mode == "graph":
            model.graphs[key] = graph
        else:
            model.graphs.pop(key, None)

    def clear():
        cache.k.fill_(-13)
        cache.v.fill_(17)

    def audit(i, slot):
        # Both modes receive exactly the same target hidden states.
        rows, starts = [slot], [0]
        ids = torch.tensor([prompts[i]], dtype=torch.long, device=model.device)
        h = model.forward(Batch(model.layout, ids, rows, starts, prefill=True))
        shifted = torch.cat((ids[:, 1:], model.top1(h[:, -1:])), 1)

        def packet():
            return model.propose(h, shifted, rows, starts, [width], prefill=True)

        enable("eager")
        clear()
        expected = packet().clone(), cache.k.clone(), cache.v.clone()
        enable("graph")
        clear()
        check(
            model, "first MTP packet", ["drafts", "K", "V"], expected, (packet(), cache.k, cache.v)
        )
        del expected
        for turn in range(repeat):
            for mode in modes if turn % 2 == 0 else reversed(modes):
                enable(mode)
                ms, _ = timed(packet, model.device, iters)
                mtp_times[mode].append(ms)

    def whole(index, slot, save):
        rows = [slot]
        ids = torch.tensor([prompts[index]], dtype=torch.long, device=model.device)
        reference = None
        for mode in modes if index % 2 == 0 else reversed(modes):
            enable(mode)
            runner = Runner(model)
            clear()
            ms, first = timed(lambda r=runner: r.prefill(rows, ids, [0]), model.device)
            pending = runner.pending[slot].clone()
            out = runner.decode(rows)
            target = model.graphs["target", 1, runner.last_width]
            hidden, predicted = target.result
            # Compare the verified packet, including rejected positions and
            # speculative state used after verification. Do not print IDs.
            trace = (pending, hidden, predicted, runner.pending[slot])
            if reference is None:
                reference = tuple(x.clone() for x in trace), first, out
            else:
                check(
                    model,
                    "first verification",
                    ["prefill_pending", "hidden", "top1", "next_pending"],
                    reference[0],
                    trace,
                )
                if first != reference[1] or out != reference[2]:
                    raise AssertionError("Confirmed tokens differ after prefill")
            if save:
                prefill_times[mode].append(ms)

    try:
        # Verify two different inputs/slots and the entire MTP cache. Guard
        # words outside the valid writes must also remain exactly unchanged.
        audit(0, model.layout.slots - 1)
        audit(1, 0)
        whole(0, 0, False)
        for i in range(repeat):
            whole(i % len(prompts), i % model.layout.slots, True)
    finally:
        enable("graph")
    return {
        "isolated_mtp": summary(mtp_times),
        "complete_prefill": summary(prefill_times),
        "whole_mtp_cache_equal": True,
        "drafts_and_first_verification_equal": True,
        "audited_slots": [model.layout.slots - 1, 0],
    }


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    width = CASES[args.case].prompt_len
    slots = max(2, CASES[args.case].concurrency)
    os.environ["QWEN_MTP_PREFILL_GRAPH"] = str(width)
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
    if not (
        model.mtp_steps == 7
        and model.expand
        and model.direct
        and model.trim_history
        and model.draft_window.tokens == 4096
        and model.fia_rows == 20
        and model.fia_step == 2
        and model.align_head
        and model.mtp_p2p
    ):
        raise ValueError("Use the complete 0.1.22 S2 or S5 environment")
    capture(model, list(range(1, slots + 1)))
    report = compare(model, [r["prompt"] for r in rows], width, args.repeat, args.iters)
    if not model.rank:
        print(
            json.dumps(
                {
                    "case": args.case,
                    "data_sha256": digest,
                    "width": width,
                    "repeat": args.repeat,
                    "iters": args.iters,
                    **report,
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--case", choices=["S5", "S2"], default="S5")
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 20 or not 1 <= args.iters <= 30:
        parser.error("Supply 1..20 repeats and 1..30 iterations")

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
