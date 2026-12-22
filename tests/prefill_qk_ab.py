"""Compare full target prefill with and without the optional TP4 QK kernel."""

import argparse
import json
import os
from itertools import accumulate, chain
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Attention, Batch
from qwen_engine.model import Model
from qwen_engine.prefill_qk import _ops, project
from tests.gdn_pad_ab import cases


def compare(model, prompts, repeat):
    sizes = list(map(len, prompts))
    rows = list(reversed(range(len(prompts))))
    ids = torch.tensor([list(chain.from_iterable(prompts))], device=model.device, dtype=torch.long)
    ends = torch.tensor(list(accumulate(sizes)), device=model.device, dtype=torch.long) - 1
    targets = [x.attn for x in model.layers if isinstance(x.attn, Attention)]
    if not targets or not all(a.prefill_qk is not None for a in targets):
        raise ValueError("Load with QWEN_PREFILL_QK=1")
    modes = ("base", "prefill_qk")
    samples = {m: [] for m in modes}
    fields = ("hidden", "next_hidden", "top1", "next_top1")

    def run(mode, ref=None):
        for a in targets:
            a.prefill_qk = _ops() if mode == "prefill_qk" else None
        current = Batch(
            model.layout,
            ids,
            rows,
            [0] * len(rows),
            prefill=True,
            lengths=sizes if len(sizes) > 1 else None,
        )
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter()
        hidden = model.forward(current)
        torch.npu.synchronize()
        elapsed = torch.tensor([(perf_counter() - start) * 1000], device=model.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if hidden.shape[:2] != ids.shape:
            raise AssertionError("TP padding escaped from RS")
        top = model.top1(hidden.index_select(1, ends).transpose(0, 1).contiguous())
        feed = top if ref is None else ref[2]
        nxt = model.forward(Batch(model.layout, feed, rows, sizes))
        outputs = (hidden, nxt, top, model.top1(nxt))
        if ref is not None:
            bad = torch.stack(
                [
                    (a.view(torch.int16) != b.view(torch.int16)).any().int()
                    if a.dtype == torch.bfloat16
                    else (a != b).any().int()
                    for a, b in zip(outputs, ref, strict=True)
                ]
            )
            bad[0] += (~torch.isfinite(hidden)).any().int()
            bad[1] += (~torch.isfinite(nxt)).any().int()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.any().item():
                raise AssertionError(
                    f"{mode} failed {dict(zip(fields, bad.tolist(), strict=True))}"
                )
        return elapsed.item(), outputs

    original = [a.prefill_qk for a in targets]
    try:
        _, reference = run("base")
        used = 0

        def record(*args):
            nonlocal used
            parts = project(*args)
            if parts is not None:
                used += 1
            return parts

        with patch("qwen_engine.prefill_qk.project", record):
            run("prefill_qk", reference)
        coverage = torch.tensor([used, -used], device=model.device, dtype=torch.int32)
        dist.all_reduce(coverage, op=dist.ReduceOp.MAX)
        maximum, neg_minimum = coverage.tolist()
        if not used or used % len(targets) or maximum != -neg_minimum:
            raise AssertionError("No complete target segment used the candidate")
        for turn in range(repeat):
            for mode in modes if turn % 2 == 0 else reversed(modes):
                samples[mode].append(run(mode, reference)[0])
    finally:
        for target, op in zip(targets, original, strict=True):
            target.prefill_qk = op
    ms = {k: median(v) for k, v in samples.items()}
    return {
        "layers": len(model.layers),
        "attention_layers": len(targets),
        "kernel_calls": used,
        "samples_ms": samples,
        "median_ms": ms,
        "prefill_saving_pct": 100 * (1 - ms["prefill_qk"] / ms["base"]),
        "bitwise_match": dict.fromkeys(fields, True),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--mtp", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 20 or not 0 <= args.layers <= 64:
        parser.error("Invalid repeats or layer limit")
    with (args.inputs / "longbench24.jsonl").open(encoding="utf8") as f:
        workload = cases([json.loads(line)["prompt"] for line in f])
    with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf8") as f:
        workload.insert(0, ("20k", [json.loads(next(f))["prompt"]]))
    os.environ.update(
        HCCL_DETERMINISTIC="strict",
        QWEN_W8A8_PACKED="1",
        QWEN_OVERLAP_MIN_TOKENS="4096",
        QWEN_OVERLAP_SERIAL="0",
        QWEN_OVERLAP_TILE="1",
        QWEN_PREFILL_QUANT="1",
        QWEN_RS_PREFILL="1",
        QWEN_RS_GATE_PAD="1",
        QWEN_RS_DOWN_PAD="1",
        QWEN_RS_GDN_PAD="1",
        QWEN_GATE16="div",
        QWEN_QKV17="1",
        QWEN_GDN_FRESH="1",
        QWEN_PREFILL_QK="1",
    )
    os.environ.setdefault("QWEN_RS_WINDOW", "16384")
    os.environ.setdefault("QWEN_RS_ORDER", "stagger")
    os.environ.setdefault("QWEN_GDN_GROUP_TOKENS", "10240")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Requires TP4")
        model = Model(
            args.model,
            device=device,
            slots=4,
            max_length=20481,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            kv_tokens=4 * 20992,
            gdn_backend="infer_ops",
            draft=args.mtp,
        )
        if args.layers:
            model.layers = model.layers[: args.layers]
        table = model.layout.blocks
        table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, 4).T)
        for name, prompts in workload:
            result = compare(model, prompts, args.repeat)
            if not model.rank:
                print(json.dumps({"case": name, **result}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
