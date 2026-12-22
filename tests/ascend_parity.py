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


def verify_path(model, prompts, steps, graphs):
    """Return all accepted IDs and all proposal packets, even on partial acceptance."""
    model.graphs = graphs
    runner = Runner(model)
    rows = list(reversed(range(len(prompts))))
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


def forced_top1(model, prompts, tokens):
    """Feed the same accepted prefix one token at a time to the target alone."""
    rows = list(reversed(range(len(prompts))))
    for start in range(0, prompts.size(1), 4096):
        batch = Batch(model.layout, prompts[:, start : start + 4096], rows, [start] * len(rows))
        hidden = model.forward(batch)
    preds = [model.top1(hidden[:, -1:])]
    width = max(map(len, tokens))
    # Pad only beyond each row's final checked token. Rows have private state.
    ref = torch.tensor([t + [0] * (width - len(t)) for t in tokens], device=model.device)
    for i in range(width - 1):
        batch = Batch(model.layout, ref[:, i : i + 1], rows, [prompts.size(1) + i] * len(rows))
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
    with data.open(encoding="utf-8") as f:
        prompts = torch.tensor([json.loads(next(f))["prompt"] for _ in range(2)], device=device)
    if prompts.shape != (2, 20480):
        raise ValueError("Expected two frozen 20K prompts")
    model = Model(
        args.model,
        device=device,
        slots=2,
        max_length=21504,
        draft=5,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16 if args.ssm == "bf16" else torch.float32,
        kv_tokens=45056,
        gdn_backend="infer_ops",
    )
    capture(model, [1, 2])
    graphs = model.graphs
    # Alternate physical pages. A mistaken contiguous write will hit the other row.
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 2).T)
    mismatch = False
    for batch, length in [(2, 252), (1, 20480)]:
        x = prompts[:batch, :length]
        eager, plain_trace = verify_path(model, x, args.steps, {})
        replay, graph_trace = verify_path(model, x, args.steps, graphs)
        positions, total = forced_top1(model, x, eager)
        matched = total - sum(map(len, positions))
        same = eager == replay and plain_trace == graph_trace
        mismatch |= not same or matched != total
        if not model.rank:
            print(
                json.dumps(
                    {
                        "batch": batch,
                        "prompt_length": length,
                        "steps": args.steps,
                        "ssm": args.ssm,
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
        raise AssertionError("Graph, eager MTP or single-step target predictions differ")


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12, choices=range(1, 129))
    parser.add_argument("--ssm", choices=("bf16", "fp32"), default="bf16")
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
