r"""Check fresh exact-width graph results against ordinary unpadded prefill.

QWEN_SHORT_RANGE=96-100 torchrun --standalone --nproc-per-node=4 \
  -m tests.short_parity --model /model --inputs ../inputs --steps 4
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.bench import read_inputs
from qwen_engine.gdn import _prefill_groups
from qwen_engine.graphs import capture
from qwen_engine.model import Model
from qwen_engine.short_prefill import configured_widths
from tests.ascend_parity import forced_top1, verify_path


def caches(model):
    for layer in model.layers:
        attn = layer.attn
        if hasattr(attn, "k"):
            yield attn.k
            yield attn.v
        else:
            yield attn.history
            yield attn.state


def assess(model, batch, graph):
    # Compare every real cache page and idle page against ordinary eager.
    # A missed freshness update or another request's modified page must fail.
    active = list(caches(model))
    for tensor in active:
        tensor.fill_(0.125)
    torch.npu.synchronize()
    start = perf_counter()
    expected = model.forward(batch)
    torch.npu.synchronize()
    eager_ms = 1000 * (perf_counter() - start)
    saved = [t.clone() for t in active]
    for tensor in active:
        tensor.fill_(0.125)
    torch.npu.synchronize()
    start = perf_counter()
    actual = graph.replay(batch)
    torch.npu.synchronize()
    replay_ms = 1000 * (perf_counter() - start)
    diffs = torch.stack(
        [(expected != actual).sum()] + [(a != b).sum() for a, b in zip(saved, active, strict=True)]
    ).to(torch.int32)
    dist.all_reduce(diffs, op=dist.ReduceOp.MAX)
    return {
        "length": batch.ids.size(1),
        "hidden_errors": int(diffs[0]),
        "cache_errors": int(diffs[1:].sum()),
        "eager_ms": eager_ms,
        "replay_ms": replay_ms,
    }


@torch.inference_mode()
def run(args, device):
    widths = configured_widths()
    if not widths:
        raise ValueError("Set QWEN_SHORT_RANGE, for example 96-100")
    _, rows = read_inputs(args.inputs, "S3")
    prompts = {len(row["prompt"]): row["prompt"] for row in rows}
    with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf8") as f:
        data = json.loads(next(f))["prompt"]
    model = Model(
        args.model,
        device=device,
        slots=2,
        max_length=768,
        kv_tokens=2048,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    capture(model, [1, 2])
    graphs = model.graphs
    # Drop the LRU's references and pressure the allocator before replaying.
    _prefill_groups.cache_clear()
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 2).T)
    failed = False
    # Exercise reuse after a different width and row assignment.
    lengths = (
        list(widths) if args.all else sorted({widths[0], widths[len(widths) // 2], widths[-1]})
    )
    if len(lengths) % 2 == 0:
        lengths.append(widths[-1])
    lengths.append(widths[0])
    for i, n in enumerate(lengths):
        real = i < len(lengths) - 1 and n in prompts
        ids = torch.tensor(prompts[n] if real else data[i : i + n], device=device)[None]
        source = Batch(model.layout, ids, [i % 2], [0], prefill=True)
        result = assess(model, source, graphs["short", 1, n])
        natural = verify_path(model, ids, args.steps, {})
        replay = verify_path(model, ids, args.steps, graphs)
        mismatches, total = forced_top1(model, ids, replay[0])
        matched = total - sum(map(len, mismatches))
        result.update(
            real_s3=real,
            graph_trace_equal=natural == replay,
            output_equal=natural[0] == replay[0],
            single_step_top1_matches=matched,
            single_step_positions=total,
        )
        failed |= bool(
            result["hidden_errors"]
            or result["cache_errors"]
            or natural != replay
            or matched != total
        )
        if model.rank == 0:
            print(json.dumps(result), flush=True)
    if failed:
        raise AssertionError("Exact-width prefill graph, cache, or target prediction mismatch")


def main():
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--mtp", type=int, default=5, choices=range(1, 17))
    parser.add_argument("--all", action="store_true", help="Check every captured width")
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl")
    torch.npu.config.allow_internal_format = True
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
