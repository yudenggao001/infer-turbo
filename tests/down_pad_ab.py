"""TP4 comparison of padded Down projection vs full BF16 cat on S4 prompts.

Put the compiled gate16 and qkv17 modules on PYTHONPATH, then run
torchrun --standalone --nproc-per-node=4 -m tests.down_pad_ab \
    --model /model --inputs /inputs --repeat 2

Only target prefill is timed. Use --layers 4 --repeat 1 for a smoke test.
"""

import argparse
import json
import os
from contextlib import nullcontext
from itertools import accumulate, chain
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch, Delta
from qwen_engine.model import Model
from qwen_engine.overlap import _split
from qwen_engine.rs_prefill import _gate_rows, _Half


def cases(folder):
    # Whole prompts only. The packed triple splits between requests, while
    # the final pair splits within the longer request when overlap_tile is on.
    with (folder / "longbench24.jsonl").open(encoding="utf8") as f:
        prompts = [json.loads(next(f))["prompt"] for _ in range(24)]
    by_length = {len(p): p for p in prompts}
    for name, lengths in (
        ("single", (16033,)),
        ("packed", (2912, 5103, 8081)),
        ("pair", (4860, 10976)),
    ):
        if sum(lengths) > 16384 or any(n not in by_length for n in lengths):
            raise ValueError("Expected full frozen S4 prompts within a 16K token budget")
        yield name, [by_length[n] for n in lengths]


@torch.inference_mode()
def compare(model, name, prompts, repeat):
    lengths = list(map(len, prompts))
    rows = list(reversed(range(len(prompts))))
    ids = torch.tensor([list(chain.from_iterable(prompts))], device=model.device, dtype=torch.long)
    ends = torch.tensor(list(accumulate(lengths)), device=model.device, dtype=torch.long) - 1

    def prefill():
        return Batch(
            model.layout,
            ids,
            rows,
            [0] * len(rows),
            prefill=True,
            lengths=lengths if len(rows) > 1 else None,
        )

    _, _, left, right = _split(model.layout, prefill())
    sizes = [left.ids.numel(), right.ids.numel()]
    padded = [_gate_rows(n) for n in sizes]
    if sizes == padded or (len(rows) > 1 and any(n % 128 == 0 for n in sizes)):
        raise AssertionError(f"Expected ragged RS halves, got {sizes}")
    hook, _ = model.rs_gate16
    aligned = [n + (-n % model.tp) for n in sizes]
    eligible = [
        (n, a)
        for layer in model.layers
        for n, a, g in zip(sizes, aligned, padded, strict=True)
        if n != a and hook.eligible(g, layer.mlp.gate_up)
    ]
    if not eligible and name != "pair":
        raise AssertionError("Expected an unaligned FFN half")
    submit = _Half.submit

    def execute(enable, reference_ids=None, audit=False):
        model.rs_down_pad = enable
        calls = []
        bad_tails = []

        def traced(half, data, norm, following=None):
            submit(half, data, norm, following)
            if data.ndim == 2 and half.pad:
                n = half.batch.ids.numel()
                buf = half.partial
                calls.append((n, len(data), len(buf), buf.data_ptr() == data.data_ptr()))
                bad_tails.append(
                    (buf[n:].view(torch.int16) != buf[n - 1 : n].view(torch.int16)).sum()
                )

        # Inspect actual dispatch once per mode, without adding Python hooks
        # to the timed iterations. Keep both fused projection modules enabled.
        b = prefill()
        dist.barrier()
        torch.npu.synchronize()
        with patch.object(_Half, "submit", traced) if audit else nullcontext():
            start = perf_counter()
            hidden = model.forward(b)
            torch.npu.synchronize()
            elapsed = (perf_counter() - start) * 1000
        ms = torch.tensor([elapsed], device=model.device)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        if audit:
            expected = [(n, a if enable else n, a, enable) for n, a in eligible]
            invalid = torch.tensor([int(sorted(calls) != sorted(expected))], device=model.device)
            if bad_tails:
                invalid += torch.stack(bad_tails).sum()
            dist.all_reduce(invalid)
            if invalid.item():
                raise AssertionError(f"Unexpected FFN RS rows, copies or tail replicas: {calls}")
        if hidden.shape[:2] != ids.shape:
            raise AssertionError("Padded rows escaped into target hidden output")
        first = model.top1(hidden.index_select(1, ends).transpose(0, 1).contiguous())
        feed = first if reference_ids is None else reference_ids
        nxt = model.forward(Batch(model.layout, feed, rows, lengths))
        return ms.item(), (hidden, nxt, first, model.top1(nxt))

    _, reference = execute(False, audit=True)
    samples = {"base": [], "pad": []}
    columns = ["prefill_hidden", "continuation_hidden", "prefill_top1", "continuation_top1"]
    for turn in range(repeat + 1):
        for mode in ("base", "pad") if turn % 2 == 0 else ("pad", "base"):
            ms, outputs = execute(mode == "pad", reference[2], audit=turn == 0 and mode == "pad")
            # Bitwise BF16 comparison also detects a changed zero sign.
            mismatch = torch.stack(
                [
                    (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum()
                    if i < 2
                    else (a != b).sum()
                    for i, (a, b) in enumerate(zip(reference, outputs, strict=True))
                ]
            )
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            diff = mismatch.tolist()
            if any(diff):
                raise AssertionError(f"{name} {mode} differs: {dict(zip(columns, diff))}")
            if turn:
                samples[mode].append(ms)
            del outputs
    times = {k: median(v) for k, v in samples.items()}
    if not model.rank:
        print(
            json.dumps(
                {
                    "case": name,
                    "lengths": lengths,
                    "layers": len(model.layers),
                    "rs_rows": sizes,
                    "gate_rows": padded,
                    "tp_rows": aligned,
                    "eliminated_cat": len(eligible),
                    "avoided_copy_mib": sum(a * model.embed.size(-1) * 2 for _, a in eligible)
                    / 2**20,
                    "samples_ms": samples,
                    "median_ms": times,
                    "prefill_saving_pct": 100 * (1 - times["pad"] / times["base"]),
                    "max_differences": dict.fromkeys(columns, 0),
                    "peak_mib": int(torch.npu.max_memory_allocated() / (1 << 20)),
                }
            ),
            flush=True,
        )


@torch.inference_mode()
def run(args, device):
    if dist.get_world_size() != 4:
        raise ValueError("Requires TP4")
    workload = list(cases(args.inputs))
    slots = 4
    model = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=16385,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        kv_tokens=slots * 16640,
        gdn_backend="infer_ops",
        draft=args.mtp,
    )
    if not 0 <= args.layers <= len(model.layers):
        raise ValueError("Invalid layer count")
    if args.layers:
        model.layers = model.layers[: args.layers]
    gdn = [layer.attn for layer in model.layers if isinstance(layer.attn, Delta)]
    if not model.rs_gate16 or not gdn or any(a.qkv17 is None for a in gdn):
        raise RuntimeError("Gate16 and QKV17 must remain enabled for both modes")
    if not model.rs_gate_pad or not getattr(model, "rs_down_pad", False):
        raise RuntimeError("Expected patched RS prefill with both padding options")
    table = model.layout.blocks
    table.copy_(torch.arange(table.numel(), device=device, dtype=table.dtype).view(-1, slots).T)
    for name, prompts in workload:
        compare(model, name, prompts, args.repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--mtp", type=int, default=0, help="Match server state allocation")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Need at least one timed repeat")
    os.environ.update(
        HCCL_DETERMINISTIC="strict",
        QWEN_W8A8_PACKED="1",
        QWEN_OVERLAP_MIN_TOKENS="4096",
        QWEN_OVERLAP_SERIAL="0",
        QWEN_OVERLAP_TILE="1",
        QWEN_PREFILL_QUANT="1",
        QWEN_RS_PREFILL="1",
        QWEN_RS_WINDOW="0",
        QWEN_RS_GATE_PAD="1",
        QWEN_RS_DOWN_PAD="1",
        QWEN_GATE16="div",
        QWEN_QKV17="1",
        QWEN_P2P_PREFILL="0",
    )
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
