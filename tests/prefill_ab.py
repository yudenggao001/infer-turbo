"""TP4 prefill ablation on one QwenInfer checkpoint. No serving or graph capture."""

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
def run(args, device):
    path = args.inputs / "synthetic_20k300.jsonl"
    with path.open(encoding="utf-8") as f:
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
    if model.tp != 4:
        raise ValueError("Run with four ranks")
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 4).T)
    modes = ("unsplit", "sequence", "serial", "overlap")
    for total in args.tokens:
        if not 1024 <= total <= 20480 or total % 4:
            raise ValueError("Choose a multiple of 4 between 1024 and 20480")
        for n in (1, 4):
            rows = list(reversed(range(n)))
            ids = prompts[:n, : total // n].contiguous()
            b = Batch(model.layout, ids, rows, [0] * n, prefill=True)
            output, times = {}, {k: [] for k in modes}
            for repeat in range(args.repeat + 1):
                for mode in modes if repeat % 2 == 0 else reversed(modes):
                    model.sequence_threshold = 1 if mode == "sequence" else 0
                    model.overlap_threshold = 1 if mode in ("serial", "overlap") else 0
                    model.overlap_serial = mode == "serial"
                    dist.barrier()
                    torch.npu.synchronize()
                    start = perf_counter()
                    # Fresh rows reset their own GDN state on every iteration.
                    h = model.forward(b)
                    torch.npu.synchronize()
                    elapsed = 1000 * (perf_counter() - start)
                    if repeat:
                        times[mode].append(elapsed)
                    output[mode] = h
            top = {k: model.top1(h[:, -1:]) for k, h in output.items()}
            same = torch.stack(
                [(output[k] != output["serial"]).sum() for k in ("overlap", "unsplit")]
            )
            dist.all_reduce(same, op=dist.ReduceOp.MAX)
            if not model.rank:
                print(
                    json.dumps(
                        {
                            "shape": list(ids.shape),
                            "median_ms": {k: median(v) for k, v in times.items()},
                            "samples_ms": times,
                            "overlap_vs_serial_hidden_diffs": int(same[0]),
                            "unsplit_vs_serial_hidden_diffs": int(same[1]),
                            "top1_vs_unsplit": {
                                k: int((v == top["unsplit"]).sum()) for k, v in top.items()
                            },
                        }
                    ),
                    flush=True,
                )
            if int(same[0]):
                raise AssertionError("Async and sync halves disagree")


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
