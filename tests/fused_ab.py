"""Paired TP4 target-only prefill timings and numerical checks on Ascend.

torchrun --standalone --nproc-per-node=4 -m tests.fused_ab \
    --model /model --inputs /inputs --repeat 2

The defaults run all 20,480 tokens per prompt, in 16,384-token chunks.
Use --layers 4 --batches 4 --tokens 4096 --repeat 1 for a one-chunk smoke
test. Truncated stacks are diagnostic only. No HTTP or draft timings here.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.model import Model


@torch.inference_mode()
def compare(model, prompts, args):
    n, length = prompts.shape
    rows = list(reversed(range(n)))
    step = args.chunk // n
    chunks = [(i, prompts[:, i : i + step].contiguous()) for i in range(0, length, step)]
    if any(ids.numel() < model.overlap_threshold for _, ids in chunks):
        raise ValueError("Choose a chunk size and prompt length that exercise RS for every chunk")
    gates = [l.mlp.gate_up for l in model.layers]
    opts = [p._gate16 for p in gates]
    gdn = [l.attn for l in model.layers if hasattr(l.attn, "qkv17")]
    projections = [a.qkv17 for a in gdn]
    modes = ["base", "gate"]
    if gdn and all(projections):
        modes += ["qkv", "both"]

    def execute(mode):
        if hasattr(model, "rs_gate16"):
            model.rs_gate16 = opts[0] if mode in ("gate", "both") else None
        for p, op in zip(gates, opts, strict=True):
            p._gate16 = op if mode in ("gate", "both") else None
        for a, op in zip(gdn, projections, strict=True):
            a.qkv17 = op if mode in ("qkv", "both") else None
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter()
        hidden = []
        for offset, ids in chunks:
            b = Batch(model.layout, ids, rows, [offset] * n, prefill=True)
            hidden.append(model.forward(b))
        torch.npu.synchronize()
        ms = torch.tensor([(perf_counter() - start) * 1000], device=model.device)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        ms = ms.item()
        # Check the continuation on identical input outside the timed region.
        h = model.forward(Batch(model.layout, prompts[:, :1], rows, [length] * n))
        return ms, hidden, h, model.top1(hidden[-1][:, -1:])

    samples = {mode: [] for mode in modes}
    # The original RS projections use the same schedule to separate ordering changes
    # from a real data race or a missing producer/consumer event.
    _, reference, next_hidden, top = execute("base")
    diffs = {mode: [0, 0, 0] for mode in modes}
    for turn in range(args.repeat + 1):
        for mode in modes if turn % 2 == 0 else reversed(modes):
            ms, out, nxt, ids = execute(mode)
            mismatch = torch.stack(
                [
                    sum((a != b).sum() for a, b in zip(reference, out, strict=True)),
                    (nxt != next_hidden).sum(),
                    (ids != top).sum(),
                ]
            )
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            diff = mismatch.tolist()
            if any(diff):
                raise AssertionError(f"{mode} differs from unchanged projection: {diff}")
            diffs[mode] = [max(a, b) for a, b in zip(diffs[mode], diff, strict=True)]
            if turn:
                samples[mode].append(ms)
            del out, nxt, ids
    times = {key: median(values) for key, values in samples.items()}
    if not model.rank:
        print(
            json.dumps(
                {
                    "batch": n,
                    "tokens_per_row": length,
                    "layers": len(model.layers),
                    "chunks": [ids.numel() for _, ids in chunks],
                    "samples_ms": samples,
                    "median_ms": times,
                    "prefill_saving_pct": {
                        name: 100 * (1 - value / times["base"]) for name, value in times.items()
                    },
                    "diff_columns_vs_original": [
                        "prefill_hidden",
                        "continuation_hidden",
                        "last_top1",
                    ],
                    "max_differences": diffs,
                    "peak_mib": int(torch.npu.max_memory_allocated() / (1 << 20)),
                }
            ),
            flush=True,
        )


@torch.inference_mode()
def run(args, device):
    with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf8") as f:
        prompts = torch.tensor([json.loads(next(f))["prompt"] for _ in range(4)], device=device)
    if prompts.shape != (4, 20480) or dist.get_world_size() != 4:
        raise ValueError("Requires TP4 and the four frozen 20k prompts")
    model = Model(
        args.model,
        device=device,
        slots=4,
        max_length=20481,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        kv_tokens=4 * 20736,
        gdn_backend="infer_ops",
        draft=args.mtp,
    )
    if args.layers:
        if not 1 <= args.layers <= len(model.layers):
            raise ValueError("Invalid layer count")
        model.layers = model.layers[: args.layers]
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 4).T)
    for n in args.batches:
        compare(model, prompts[:n, : args.tokens], args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, choices=[1, 4], default=[4, 1])
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=20480)
    parser.add_argument("--chunk", type=int, default=16384)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--mtp", type=int, default=0, help="Match server state allocation")
    args = parser.parse_args()
    if args.repeat < 1 or not 1 <= args.tokens <= 20480 or args.chunk < 1024:
        parser.error("Invalid token count, chunk size or repeats")
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    os.environ.setdefault("QWEN_W8A8_PACKED", "1")
    os.environ.setdefault("QWEN_OVERLAP_MIN_TOKENS", "4096")
    os.environ["QWEN_PREFILL_QUANT"] = "1"
    os.environ.setdefault("QWEN_RS_PREFILL", "1")
    import torch_npu  # noqa: F401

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
