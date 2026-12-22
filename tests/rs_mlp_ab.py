"""TP4 RS prefill only. Check local Down, all BF16 positions and a continuation."""

import argparse
import json
import os
from collections import Counter
from contextlib import contextmanager, nullcontext
from itertools import accumulate, chain
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine import rs_prefill as rs
from qwen_engine.attention import Batch
from qwen_engine.bench import read_inputs
from qwen_engine.model import Model
from tests.gdn_pad_ab import cases


def emit(model, **data):
    if not model.rank:
        print(json.dumps(data), flush=True)


def mismatch(ref, out):
    counts = []
    for idx, (a, b) in enumerate(zip(ref, out, strict=True)):
        if (a.dtype, a.shape) != (b.dtype, b.shape):
            raise AssertionError("Unexpected shape or dtype")
        if idx < 2:
            if a.dtype != torch.bfloat16:
                raise AssertionError("Expected BF16 hidden")
            a, b = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        counts.append((a != b).sum())
    values = torch.stack(counts)
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return values.tolist()


def workloads(folder, names):
    result, digests = {}, {}
    if "b1" in names:
        digests["S2"], rows = read_inputs(folder, "S2")
        result["b1"] = [rows[0]["prompt"]]
    if set(names) & {"single", "packed"}:
        digests["S4"], rows = read_inputs(folder, "S4")
        result.update(cases([r["prompt"] for r in rows]))
    return digests, [(name, result[name]) for name in names]


def different(a, b):
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
        raise AssertionError("Expected same-shaped BF16 projections")
    return (a.view(torch.int16) != b.view(torch.int16)).any().int()


@contextmanager
def audit(model, ragged, *, case=None, mode=None):
    """Instrument one non-timed ring pass. Keep only scalar device errors."""
    ring = model.rs_mlp
    down = rs._down
    submit = rs._Half.submit
    hits, misses, tails = Counter(), Counter(), Counter()
    calls, errors = [], []
    layer_of = {id(layer.mlp.out): i for i, layer in enumerate(model.layers)}

    def checked_op(x, weight, scale, full):
        if full:
            raise AssertionError("Expected the two-bank ring")
        calls.append(x.size(0))
        return ring(x, weight, scale, full)

    def checked_down(owner, proj, x):
        count = len(calls)
        y = down(owner, proj, x)
        n = x.size(0)
        if len(calls) == count:
            misses[n] += 1
            if rs._eligible_down(x, proj):
                raise AssertionError("Bypassed supported Down")
        else:
            hits[n] += 1
            # Compare the rank-local result before RS can hide any differences.
            errors.append((("down", layer_of[id(proj)], n), different(y, proj(x))))
        return y

    def checked_submit(half, data, norm, following=None):
        submit(half, data, norm, following)
        if half.pad and (following is not None or norm is model.norm):
            n = half.batch.ids.numel()
            buf = half.partial
            if buf.size(0) != n + half.pad:
                raise AssertionError("Incorrect RS tail length")
            tails[half.pad] += 1
            last = buf[n - 1 : n].expand(half.pad, -1).contiguous()
            errors.append((("tail", len(calls), n), different(buf[n:], last)))

    with (
        patch.object(model, "rs_mlp", checked_op),
        patch.object(rs, "_down", checked_down),
        patch.object(rs._Half, "submit", checked_submit),
    ):
        yield
    # No host synchronization or extra collective between layers.
    failures = []
    if errors:
        values = torch.stack([v for _, v in errors]).tolist()
        failures = [item for (item, _), bad in zip(errors, values, strict=True) if bad]
    counts = [len(calls), sum(misses.values()), sum(tails.values())]
    bad = bool(failures or not calls or (ragged and not tails))
    stats = torch.tensor(
        [int(bad), *counts, *(-v for v in counts)], device=model.device, dtype=torch.int32
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    data = stats.tolist()
    if data[0] or any(a != -b for a, b in zip(data[1:4], data[4:], strict=True)):
        raise AssertionError(
            f"rank {model.rank}: invalid coverage or mismatch, {hits=} {misses=} "
            f"{tails=} first={failures[:4]}"
        )
    emit(
        model,
        phase="audit",
        case=case,
        mode=mode,
        ring_rows=hits,
        fallback_rows=misses,
        tail_lengths=tails,
        local_down_bitwise=True,
        tail_bitwise=True,
    )


def compare(model, name, prompts, repeat):
    sizes = list(map(len, prompts))
    rows = list(reversed(range(len(sizes))))
    ids = torch.tensor([list(chain.from_iterable(prompts))], device=model.device, dtype=torch.long)
    ends = torch.tensor(list(accumulate(sizes)), device=model.device, dtype=torch.long) - 1
    ring = model.rs_mlp
    modes = ("base", "ring")
    reference = None
    samples = {m: [] for m in modes}
    emit(model, phase="begin", case=name, sizes=sizes, modes=modes)

    def execute(mode, inspect=False):
        model.rs_mlp = ring if mode == "ring" else None
        check = audit(model, name != "b1", case=name, mode=mode) if inspect else nullcontext()
        with check:
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter()
            batch = Batch(
                model.layout,
                ids,
                rows,
                [0] * len(sizes),
                prefill=True,
                lengths=sizes if len(sizes) > 1 else None,
            )
            hidden = model.forward(batch)
            torch.npu.synchronize()
            elapsed = (perf_counter() - start) * 1000
        ms = torch.tensor([elapsed], device=model.device)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        if hidden.shape[:2] != ids.shape:
            raise AssertionError("Padding escaped from prefill")
        top = model.top1(hidden.index_select(1, ends).transpose(0, 1).contiguous())
        feed = top if reference is None else reference[2]
        nxt = model.forward(Batch(model.layout, feed, rows, sizes))
        outputs = hidden, nxt, top, model.top1(nxt)
        if reference is None:
            bad = torch.stack([(~torch.isfinite(x)).any().int() for x in (hidden, nxt)])
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if any(bad.tolist()):
                raise AssertionError("Non-finite reference outputs")
        else:
            errors = mismatch(reference, outputs)
            if any(errors):
                raise AssertionError(
                    f"{name} {mode}: prefill, next, top1, next_top1 differ {errors}"
                )
        return ms.item(), outputs

    try:
        _, reference = execute("base")
        # Audit separately so reference GEMMs and comparisons never enter timings.
        execute("ring", inspect=True)
        for turn in range(repeat + 1):
            shift = turn % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                ms, out = execute(mode)
                del out
                if turn:
                    samples[mode].append(ms)
            emit(
                model,
                phase="timed" if turn else "warmup",
                case=name,
                matched=True,
                turn=turn,
                ms={k: v[-1] for k, v in samples.items() if v},
            )
    finally:
        model.rs_mlp = ring
    times = {k: median(v) for k, v in samples.items()}
    saved = {"ring_vs_base": 100 * (1 - times["ring"] / times["base"])}
    emit(
        model,
        phase="summary",
        case=name,
        layers=len(model.layers),
        sizes=sizes,
        samples_ms=samples,
        median_ms=times,
        saved_pct=saved,
        max_bad_words={"hidden": 0, "next": 0, "top1": 0, "next_top1": 0},
        peak_mib=torch.npu.max_memory_allocated() // 2**20,
    )


@torch.inference_mode()
def run(args, device):
    if dist.get_world_size() != 4:
        raise ValueError("Requires TP4")
    digests, inputs = workloads(args.inputs, args.cases)
    model = Model(
        args.model,
        device=device,
        slots=args.slots,
        max_length=75808,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        kv_tokens=args.kv_tokens,
        gdn_backend="infer_ops",
        draft=args.mtp,
    )
    if model.rs_mlp is None:
        raise ValueError("Expected the MLP22 dispatcher")
    if args.layers:
        model.layers = model.layers[: args.layers]
    visible = (20481 + 127) // 128
    blocks = model.layout.blocks
    # At most two live prompts. Include the continuation page on both slots.
    blocks[:2, :visible].copy_(
        torch.arange(2 * visible, device=device, dtype=blocks.dtype).view(-1, 2).T
    )
    emit(
        model,
        phase="setup",
        sha256=digests,
        layers=len(model.layers),
        slots=args.slots,
        mtp=args.mtp,
        stride=model.rs_slice,
        window=model.rs_window,
        order=model.rs_order,
        parallel=model.rs_parallel,
        three_min=model.rs_three_min,
        prefill_qk=os.getenv("QWEN_PREFILL_QK", "0"),
        gate_pad=model.rs_gate_pad,
        down_pad=model.rs_down_pad,
        gdn_pad=model.rs_gdn_pad,
    )
    for name, prompts in inputs:
        compare(model, name, prompts, args.repeat)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument(
        "--cases", nargs="+", choices=("b1", "single", "packed"), default=["b1", "single", "packed"]
    )
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--kv-tokens", type=int, default=147456)
    p.add_argument("--mtp", type=int, default=7)
    p.add_argument("--layers", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    if args.slots < 2 or args.kv_tokens < 75904 or args.kv_tokens % 128:
        p.error("Expected >=2 slots and at least 75904 page-aligned KV tokens")
    if len(set(args.cases)) != len(args.cases) or args.repeat < 1 or not 0 <= args.layers <= 64:
        p.error("Expected distinct cases, positive repeats and 0..64 layers")
    return args


def main():
    args = parse()
    os.environ.update(HCCL_DETERMINISTIC="strict", QWEN_RS_PREFILL="1", QWEN_RS_MLP="1")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
