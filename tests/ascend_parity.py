"""Opt-in TP4 check of ACL graph replay on a real dynamic W8A8 checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch


def control_parity(model, prompts):
    """Compare direct TP calls with uninterrupted rank-zero dispatch, including slot reuse."""
    data = prompts[:2, :252].tolist()

    def issue(runner, dispatch=None):
        def prefill(rows, batch):
            starts = [0] * len(rows)
            if dispatch is None:
                return runner.prefill(rows, torch.tensor(batch, device=model.device), starts)
            return dispatch.prefill(rows, starts, batch, False)

        decode = (dispatch or runner).decode
        results = [prefill([1, 0], data)]
        for _ in range(4):
            results.append(decode([1, 0]))
        results.append(decode([0]))
        results.append(prefill([1], [data[0][:52]]))
        for _ in range(4):
            results.append(decode([0, 1]))
        return results

    initial = Runner(model)
    reference = issue(initial)
    runner = Runner(model)
    dispatch = Dispatch(runner)
    if model.rank:
        dispatch.follow()
        failed = False
    else:
        try:
            dispatch.update_blocks(model.layout.blocks.clone())
            # A second wrapper emulates the leader's timed profiler dispatch.
            failed = issue(runner, Dispatch(runner)) != reference
        finally:
            dispatch.stop()
    failed |= runner.counts != initial.counts or runner.positions != initial.positions
    failed |= not torch.equal(runner.pending[:2], initial.pending[:2])
    flag = torch.tensor([int(failed)], dtype=torch.int32, device=model.device)
    dist.all_reduce(flag)
    if flag.item():
        raise AssertionError("Local command stream changed output, positions or next candidates")
    if not model.rank:
        print(json.dumps({"control": "local", "dispatch_trace_equal": True}), flush=True)


def verify_path(model, prompts, steps, graphs, sizes=None):
    """Return all accepted IDs and all proposal packets, even on partial acceptance."""
    model.graphs = graphs
    runner = Runner(model)
    rows = list(reversed(range(len(sizes) if sizes else len(prompts))))
    if sizes:
        output = runner.prefill(rows, prompts, [0] * len(rows), lengths=sizes)
    else:
        for start in range(0, prompts.size(1), 4096):
            end = min(start + 4096, prompts.size(1))
            nxt = prompts[:, end : end + 1] if end < prompts.size(1) else None
            output = runner.prefill(rows, prompts[:, start:end], [start] * len(rows), nxt)
    trace = []
    for _ in range(steps):
        proposed = runner.pending[rows].tolist()
        accepted = runner.decode(rows)
        trace.append((proposed, accepted))
        for seq, chunk in zip(output, accepted, strict=True):
            seq.extend(chunk)
    return output, trace


def forced_top1(model, prompts, tokens, sizes=None):
    """Feed the same accepted prefix one token at a time to the target alone."""
    rows = list(reversed(range(len(tokens))))
    if sizes:
        batch = Batch(model.layout, prompts, rows, [0] * len(rows), prefill=True, lengths=sizes)
        last = torch.tensor([n - 1 for n in batch.cumulative], device=model.device)
        hidden = model.forward(batch).index_select(1, last).transpose(0, 1)
    else:
        for start in range(0, prompts.size(1), 4096):
            batch = Batch(
                model.layout,
                prompts[:, start : start + 4096],
                rows,
                [start] * len(rows),
                prefill=True,
            )
            hidden = model.forward(batch)
    ends = batch.lengths
    preds = [model.top1(hidden[:, -1:])]
    width = max(map(len, tokens))
    # Pad only beyond each row's final checked token. Rows have private state.
    ref = torch.tensor([t + [0] * (width - len(t)) for t in tokens], device=model.device)
    for i in range(width - 1):
        batch = Batch(model.layout, ref[:, i : i + 1], rows, [end + i for end in ends])
        preds.append(model.top1(model.forward(batch)))
    mismatches = (torch.cat(preds, 1) != ref).tolist()
    positions = [
        [i for i, diff in enumerate(row[: len(seq)]) if diff]
        for row, seq in zip(mismatches, tokens, strict=True)
    ]
    return positions, sum(map(len, tokens))


@torch.inference_mode()
def run(args, device):
    data = args.inputs / "synthetic_20k300.jsonl"
    cases = [(2, 252), (1, 20480)]
    if args.wide:
        cases.extend([(4, 2048), (8, 511)])
    if args.packed:
        cases.append((8, None))
    slots = max(b for b, _ in cases)
    with data.open(encoding="utf-8") as f:
        prompts = torch.tensor([json.loads(next(f))["prompt"] for _ in range(slots)], device=device)
    if prompts.shape != (slots, 20480):
        raise ValueError(f"Expected {slots} frozen 20K prompts")
    context = max(21504, 20480 + 1 + args.steps * (args.mtp + 1))
    model = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=context,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16 if args.ssm == "bf16" else torch.float32,
        kv_tokens=slots * (context + 256),
        gdn_backend="infer_ops",
    )
    capture(model, [b for b, _ in cases])
    graphs = model.graphs
    # Alternate physical pages. A mistaken contiguous write will hit the other row.
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, slots).T)
    mismatch = False
    for batch, length in cases:
        sizes = [1, 35, 127, 128, 129, 231, 511, 669] if length is None else None
        x = (
            torch.cat([prompts[i, :n] for i, n in enumerate(sizes)])[None]
            if sizes
            else prompts[:batch, :length]
        )
        eager, plain_trace = verify_path(model, x, args.steps, {}, sizes)
        replay, graph_trace = verify_path(model, x, args.steps, graphs, sizes)
        positions, total = forced_top1(model, x, eager, sizes)
        matched = total - sum(map(len, positions))
        same = eager == replay and plain_trace == graph_trace
        mismatch |= not same or matched != total
        if not model.rank:
            print(
                json.dumps(
                    {
                        "batch": batch,
                        "prompt_length": sizes or length,
                        "steps": args.steps,
                        "ssm": args.ssm,
                        "mtp": model.mtp_steps,
                        "lookup": model.lookup,
                        "lookup_width": model.draft - model.mtp_steps,
                        "draft_width": model.draft,
                        "output_lengths": list(map(len, eager)),
                        "graph_trace_equal": same,
                        "single_step_top1_matches": matched,
                        "single_step_positions": total,
                        "mismatch_positions": positions,
                    }
                ),
                flush=True,
            )
    if mismatch:
        raise AssertionError("Graph, eager speculation or single-step target predictions differ")
    if os.getenv("QWEN_LOCAL_CONTROL") == "1" and model.tp > 1:
        control_parity(model, prompts)


def main():
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12, choices=range(1, 129))
    parser.add_argument("--ssm", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--mtp", type=int, choices=range(1, 17), default=5)
    parser.add_argument("--wide", action="store_true", help="Also check TP4 batches 4 and 8")
    parser.add_argument("--packed", action="store_true", help="Also verify ragged prompt lengths")
    args = parser.parse_args()
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
