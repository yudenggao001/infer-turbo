# SPDX-License-Identifier: Apache-2.0
"""A/B the candidate against unmodified QwenInfer overlapped packed prefill."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch, Delta
from qwen_engine.model import Model


@torch.inference_mode()
def run(args, device):
    with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf-8") as f:
        prompts = torch.tensor([json.loads(next(f))["prompt"] for _ in range(4)], device=device)
    model = Model(
        args.model,
        device=device,
        slots=4,
        max_length=20480,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        kv_tokens=4 * 20736,
        gdn_backend="infer_ops",
    )
    if model.tp != 4 or not model.overlap_threshold or model.prefill_quant == "0":
        raise ValueError("Requires TP4 overlapped quant prefill")
    projs = [layer.attn for layer in model.layers if isinstance(layer.attn, Delta)]
    hooks = [getattr(p, "qkv17", None) for p in projs]
    if not hooks or not all(hooks):
        raise AssertionError("Enable QWEN_QKV17 and use a QwenInfer checkout with this operator")
    op = hooks[0].op
    hits = []

    def checked(*args):
        hits.append(args[0].size(0))
        return op(*args)

    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 4).T)
    for total in args.tokens:
        if total < max(model.overlap_threshold, 5120) or total > 20480 or total % 256:
            raise ValueError("Choose an aligned total that exercises both fused halves")
        for n in (1, 4):
            rows = list(reversed(range(n)))
            ids = prompts[:n, : total // n].contiguous()
            b = Batch(model.layout, ids, rows, [0] * n, prefill=True)
            timings = {"original": [], "qkv17": []}
            for i in range(args.repeat + 1):
                results = {}
                for key in timings if not i % 2 else reversed(timings):
                    hits.clear()
                    for p, hook in zip(projs, hooks):
                        hook.op = op if i else checked
                        p.qkv17 = hook if key == "qkv17" else None
                    dist.barrier()
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    results[key] = model.forward(b)
                    torch.npu.synchronize()
                    ms = (time.perf_counter() - start) * 1000
                    slowest = torch.tensor([ms], device=device)
                    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                    if i:
                        timings[key].append(float(slowest.item()))
                    if not i and key == "qkv17" and hits != [total // 2] * (2 * len(projs)):
                        raise AssertionError(f"Qkv17 was not exercised on both halves: {hits}")
                    # Hold an independent snapshot if the model reuses its output.
                    results[key] = results[key].clone()
                raw, cand = results["original"], results["qkv17"]
                a, b_top = [model.top1(out[:, -1:]) for out in (raw, cand)]
                diffs = torch.stack(
                    [(raw.view(torch.int16) != cand.view(torch.int16)).sum(), (a != b_top).sum()]
                )
                dist.all_reduce(diffs, op=dist.ReduceOp.MAX)
                if int(diffs.sum()):
                    raise AssertionError(f"hidden/top1 mismatches {diffs.tolist()}")
                del results, raw, cand
            if not model.rank:
                medians = {k: statistics.median(v) for k, v in timings.items()}
                print(
                    json.dumps(
                        {
                            "shape": list(ids.shape),
                            "mode": os.environ["QWEN_QKV17"],
                            "hidden_diffs": 0,
                            "top1_diffs": 0,
                            "median_ms": medians,
                            "max_rank_samples_ms": timings,
                            "saved_pct": 100 * (1 - medians["qkv17"] / medians["original"]),
                        }
                    ),
                    flush=True,
                )


def main():
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192, 16384])
    parser.add_argument("--repeat", type=int, choices=range(1, 21), default=3)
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
