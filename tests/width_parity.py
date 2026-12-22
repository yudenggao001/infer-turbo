"""Use teacher-forced proposals to compare verified and single-token hidden states."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.model import Model


@torch.inference_mode()
def compare(model, ids, length, width):
    if ids.size(1) < length + width or width > 1 + model.draft or min(length, width) <= 0:
        raise ValueError("Supply enough input and checkpoint pages for this width")
    size = ids.size(0)
    rows = list(range(size))

    def reset():
        step = 8192 // size
        for s in range(0, length, step):
            x = ids[:, s : min(length, s + step)].contiguous()
            prompt = Batch(model.layout, x, rows, [s] * size, prefill=True)
            prefix = model.forward(prompt)[:, -1].clone()
        return prefix

    prefix = reset()
    accepted = torch.ones(size, device=model.device, dtype=torch.int32)
    packet = ids[:, length : length + width].contiguous()
    group = model.forward(Batch(model.layout, packet, rows, [length] * size, accepted))
    first = reset()
    columns = []
    for i in range(width):
        b = Batch(model.layout, packet[:, i : i + 1].contiguous(), rows, [length + i] * size)
        columns.append(model.forward(b))
    predictions = model.top1(group)
    singles = torch.cat([model.top1(c) for c in columns], dim=1)
    reference = torch.cat(columns, dim=1)
    diff = torch.stack(
        [
            (prefix != first).sum(),
            (group != reference).sum(),
            (predictions != singles).sum(),
        ]
    ).int()
    if model.tp > 1:
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
    return diff.tolist()


def main():
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--mtp", type=int, default=16, choices=range(1, 17))
    args = parser.parse_args()
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        context = 20608 if args.long else 4096
        model = Model(
            args.model,
            device=device,
            slots=8,
            max_length=context,
            draft=args.mtp,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            kv_tokens=8 * (context + 128),
            gdn_backend="infer_ops",
        )
        # Replace graph-warmup placeholders with disjoint physical pages.
        table = model.layout.blocks
        pages = torch.arange(table.numel(), device=device, dtype=table.dtype)
        table.copy_(pages.view(-1, 8).T)
        with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf8") as f:
            ids = torch.tensor(
                [json.loads(next(f))["prompt"][:context] for _ in range(8)], device=device
            )
        failed = False
        cases = [
            (b, 511, w)
            for b, w in ((8, 6), (8, 8), (8, 16), (4, 16), (1, 17), (8, 17))
            if w <= 1 + args.mtp
        ]
        if not any(w == args.mtp + 1 for _, _, w in cases):
            cases.append((8, 511, args.mtp + 1))
        if args.long:
            cases = [
                (b, n, 1 + args.mtp)
                for b, n in ((4, 2048), (8, 8192), (8, 16384), (4, 20463), (1, 20463))
            ]
        for batch, length, width in cases:
            pre, hidden, tokens = compare(model, ids[:batch], length, width)
            if not model.rank:
                print(
                    json.dumps(
                        {
                            "batch": batch,
                            "prompt_length": length,
                            "width": width,
                            "prefill": pre,
                            "hidden": hidden,
                            "tokens": tokens,
                        }
                    ),
                    flush=True,
                )
            failed |= bool(pre or hidden or tokens)
        if failed:
            raise AssertionError("Initial state, hidden values or greedy predictions changed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
