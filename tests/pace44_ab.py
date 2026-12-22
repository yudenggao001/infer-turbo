"""Bound host lookahead for long RS stages, 910B4 TP4."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.startup import dispatch_cpus
from tests.last_ab import clear, packet, snapshot, verify
from tests.mm22_ab import execute, summarize
from tests.prime_ab import page_table, timed


def report(phase, **record):
    if not dist.get_rank():
        print(json.dumps({"phase": phase, **record}), flush=True)


def vote(model, failure, label):
    flag = torch.tensor([int(failure)], device=model.device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if flag.item():
        raise AssertionError(label)


def save(values):
    return {name: value.detach().contiguous().cpu() for name, value in values}


MODES = ("2", "4", "8", "12", "16", "20")


class Switcher:
    def __init__(self, model):
        assert (
            model.rs_last
            and model.rs_plan is not None
            and model.rs_parallel
            and model.rs_order == "wave"
        )
        self.model = model

    def select(self, mode):
        self.model.rs_period = int(mode)


def prefill_probe(model, switch, ids, row, mode, label):
    runner = Runner(model)
    hidden = []
    forward = model.forward

    def keep(batch):
        assert hasattr(batch, "rs_segments")
        hidden.append(forward(batch))
        return hidden[-1]

    switch.select(mode)
    with patch.object(model, "forward", keep):
        first = runner.prefill([row], ids, [0])
    vote(model, len(hidden) != 1, f"Unexpected model calls: {label}")
    return runner, first, hidden.pop()


def memory(m, before):
    stats = torch.npu.memory_stats()
    fields = [stats["num_alloc_retries"] - before]
    fields += [
        round(stats[k + "_bytes.all.peak"] / 2**20)
        for k in ("allocated", "active", "reserved", "inactive_split")
    ]
    data = torch.tensor(fields, device=m.device, dtype=torch.int32)
    values = torch.empty((m.tp * len(fields),), device=m.device, dtype=torch.int32)
    dist.all_gather_into_tensor(values, data)
    return dict(
        zip(
            ("retries", "allocated_mib", "active_mib", "reserved_mib", "split_mib"),
            values.view(m.tp, -1).T.tolist(),
            strict=True,
        )
    )


def audit(model, switch, ids, row, prompt, modes, steps):
    reference = target = None
    for mode in modes:
        label = {"prompt": prompt, "mode": mode}
        report("audit_start", **label)
        switch.select(mode)
        clear(model, row)
        r, first, hidden = prefill_probe(model, switch, ids, row, mode, label)
        values = snapshot(model, row, hidden, r.pending[row])
        if mode == "0":
            target = first
            reference = save(values)
            trace = [save(packet(model, r, row)) for _ in range(steps)]
        else:
            verify(model, values, reference, first != target)
            for step, expected in enumerate(trace):
                report("audit_decode", **label, step=step + 1)
                verify(model, packet(model, r, row), expected, False)
        report("audit_ok", **label, reference=mode == "0", steps=steps)
    return target


def summary(samples):
    base = samples["0"]
    diffs = {
        mode: [a - b for a, b in zip(base, values, strict=True)]
        for mode, values in samples.items()
        if mode != "0"
    }
    return {
        "prefill_ms": samples,
        "median_ms": {mode: median(values) for mode, values in samples.items()},
        "saved_paired_ms": diffs,
        "saved_paired_median_ms": {mode: median(v) for mode, v in diffs.items()},
    }


def measure(model, switch, jobs, targets, modes, repeat):
    samples = {k: [] for k in modes}
    for turn in range(repeat):
        # Adjacent forward/reverse rounds use the same prompt/slot.
        prompt = (turn // 2) % len(jobs)
        ids, row = jobs[prompt]
        for mode in modes if turn % 2 == 0 else reversed(modes):
            switch.select(mode)
            r = Runner(model)
            torch.npu.reset_peak_memory_stats()
            before = torch.npu.memory_stats()["num_alloc_retries"]
            ms, first = timed(
                lambda r=r, row=row, ids=ids: r.prefill([row], ids, [0]), model.device
            )
            label = {"mode": mode, "turn": turn + 1, "prompt": prompt}
            vote(model, first != targets[prompt], f"Timed first token mismatch: {label}")
            samples[mode].append(ms)
            report("timed", **label, ms=ms, **memory(model, before))
    report("summary", **summary(samples))


def stream(model, switch, rows, concurrency, modes):
    reference = None
    for mode in [*modes, *reversed(modes)]:
        switch.select(mode)
        report("stream_start", mode=mode, requests=len(rows))
        result = execute(Runner(model), rows, concurrency, 20480, 1)
        failed = False
        if not model.rank:
            digest, stats = result[0]
            if reference is None:
                reference = digest
            failed = reference != digest
            report("stream", mode=mode, same_output=not failed, **summarize(stats))
        vote(model, failed, f"Stream output differs with mode {mode}")


@torch.inference_mode()
def run(args, device):
    _, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    slots = max(2, n)
    if args.limit and not n <= args.limit <= len(rows):
        raise ValueError("--limit must cover at least one wave within the frozen input")
    modes = ["0", *args.modes]
    report("load", case=args.case, modes=modes, repeat=args.repeat)
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        draft=31,
        kv_tokens=args.kv_tokens,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    report("capture", slots=slots)
    capture(m, list(range(1, slots + 1)))
    if ("prime", 1, 20480) not in m.graphs:
        raise ValueError("Use the existing 20K MTP prefill graph")
    m.layout.blocks.copy_(page_table(m.layout, 20480))
    jobs = [
        (torch.tensor([rows[i]["prompt"]], device=device, dtype=torch.long), row)
        for i, row in enumerate((slots - 1, 0)[: args.prompts])
    ]
    switch = Switcher(m)
    try:
        with dispatch_cpus(m):
            targets = [
                audit(m, switch, ids, row, i, modes, args.steps)
                for i, (ids, row) in enumerate(jobs)
            ]
            report("verified", all_ranks_bitwise=True, prompts=len(jobs), steps=args.steps)
            measure(m, switch, jobs, targets, modes, args.repeat)
            if args.limit:
                stream(m, switch, rows[: args.limit], n, modes)
    finally:
        switch.select("0")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=("S2",), default="S2")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--kv-tokens", type=int, default=147456)
    p.add_argument("--steps", type=int, choices=(1, 2), default=2)
    p.add_argument("--prompts", type=int, choices=(1, 2), default=2)
    p.add_argument("--limit", type=int, default=0, help="Optional full decode prefix for replay")
    args = p.parse_args()
    if args.repeat < 2 or args.repeat % 2 or len(set(args.modes)) != len(args.modes):
        p.error("Use distinct modes and an even number of rounds >=2")
    if os.getenv("HCCL_DETERMINISTIC") != "strict":
        p.error("Use strict HCCL")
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
