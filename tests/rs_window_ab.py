"""Sweep TP4 RS schedules on a single model. Uses complete prompts by default.

Example: torchrun --standalone --nproc-per-node 4 -m tests.rs_window_ab
    --model /model --inputs /inputs --repeat 2 --profile
Spec syntax is outer[/window[/s]][:p|:g|:pg]. Outer is a scheduler token
budget. Window is the previous RS budget. /s selects stagger, :g opts into
Gate16, :p creates a second process group and alternating side streams.
"""

import argparse
import json
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch, Delta
from qwen_engine.model import Model
from qwen_engine.rs_prefill import _Half, _windows

DEFAULT = {
    4: [
        "16384",
        "32768/16384",
        "32768/16384/s",
        "16384/8192",
        "16384/8192/s",
        "20480",
        "40960/20480/s",
    ],
    1: ["16384", "20480/16384", "20480/16384/s", "20480/10240", "20480/10240/s", "20480"],
}


@dataclass(frozen=True)
class Plan:
    label: str
    calls: tuple
    reference: tuple
    budget: int
    order: str
    gate: bool
    parallel: bool

    @classmethod
    def parse(cls, text, ids, threshold):
        n, length = ids.shape
        sizes, sep, flags = text.partition(":")
        if sep and flags not in ("g", "p", "pg", "gp"):
            raise ValueError(f"Invalid flags: {text}")
        fields = sizes.split("/")
        if len(fields) > 3 or (len(fields) == 3 and fields[2] != "s"):
            raise ValueError(f"Invalid schedule: {text}")
        outer = int(fields[0])
        budget = int(fields[1]) if len(fields) > 1 else 0
        if outer <= 0 or outer % (128 * n) or budget < 0 or budget % 256:
            raise ValueError(f"Use aligned chunk and window sizes: {text}")
        width = outer // n
        calls, ref = [], []
        for start in range(0, length, width):
            stop = min(length, start + width)
            calls.append((start, stop))
            b = SimpleNamespace(ids=ids[:, start:stop], rows=tuple(range(n)), sizes=None)
            windows = _windows(b, budget)
            if budget and b.ids.numel() > budget and len(windows) == 1:
                raise ValueError(f"Window fallback would hide the candidate: {text}")
            ref.extend((start + i, start + j) for i, j in windows)
        if min((j - i) * n for i, j in ref) < threshold:
            raise ValueError(f"Short tail would bypass RS: {text}")
        return cls(
            text,
            tuple(calls),
            tuple(ref),
            budget,
            "stagger" if len(fields) == 3 else "wave",
            "g" in flags,
            "p" in flags,
        )


@contextmanager
def wait_events():
    """Measure only main stream exposure to final side-stream readiness.

    This extra pass is kept separate from timings. The interval can include
    host gaps and profiler overhead. It does not measure aggregate HCCL time.
    """
    events = []
    take, submit = _Half.take, _Half.submit

    def mark(h, data, norm, following=None):
        h.target = (
            "final"
            if norm is h.model.norm
            else "mlp"
            if following is None
            else "delta"
            if isinstance(following, Delta)
            else "full"
        )
        return submit(h, data, norm, following)

    def traced(h):
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record(h.main)
        values = take(h)
        b.record(h.main)
        events.append((h.target, h.batch.ids.numel(), a, b))
        return values

    with patch.object(_Half, "take", traced), patch.object(_Half, "submit", mark):
        yield events


def emit(model, **data):
    if model.rank == 0:
        print(json.dumps(data), flush=True)


def compare(model, prompts, plans, args):
    n, length = prompts.shape
    rows = list(reversed(range(n)))
    modes = [Plan.parse(name, prompts, model.overlap_threshold) for name in plans]
    if not modes or modes[0].gate or modes[0].parallel or len(set(plans)) != len(plans):
        raise ValueError("First plan must be a clean RS control")
    hook = model.rs_gate16
    if any(mode.gate for mode in modes) and not hook:
        raise ValueError("Set QWEN_GATE16 to a verified mode before using :g")
    data = {
        (i, j): prompts[:, i:j].contiguous()
        for mode in modes
        for i, j in mode.calls + mode.reference
    }
    continuation = Batch(model.layout, prompts[:, :1].contiguous(), rows, [length] * n)

    def execute(mode, *, serial=False, warm=False):
        model.rs_prefill = "serial" if serial else "1"
        model.rs_order = "wave" if serial else mode.order
        model.rs_window = 0 if serial else mode.budget
        model.rs_gate16 = None if serial or not mode.gate else hook
        model.rs_parallel = not serial and mode.parallel
        if warm and mode.gate:
            hits = Counter()
            impl, formula = hook

            def gate_call(q, *values):
                hits[q.size(0)] += 1
                return impl.run(q, *values)

            model.rs_gate16 = SimpleNamespace(eligible=impl.eligible, run=gate_call), formula
        calls = mode.reference if serial else mode.calls
        dist.barrier()
        torch.npu.synchronize()
        start = perf_counter()
        parts = []
        for begin, end in calls:
            b = Batch(model.layout, data[begin, end], rows, [begin] * n, prefill=True)
            parts.append(model.forward(b))
        torch.npu.synchronize()
        ms = torch.tensor([(perf_counter() - start) * 1000], device=prompts.device)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        if warm and mode.gate:
            if not hits:
                raise AssertionError(f"{mode.label} never used Gate16")
            results[mode.label]["gate16_calls_by_rows"] = dict(hits)
        out = torch.cat(parts, 1) if len(parts) > 1 else parts[0]
        h = model.forward(continuation)
        return ms.item(), (out, h, model.top1(out[:, -1:]), model.top1(h))

    def mismatch(a, b):
        diff = torch.stack([(x != y).sum() for x, y in zip(a, b, strict=True)])
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        return diff.tolist()

    refs = {}
    results = {}
    for mode in modes:
        if mode.reference not in refs:
            _, ref = execute(mode, serial=True)
            refs[mode.reference] = ref
        base = mismatch(refs[modes[0].reference], refs[mode.reference])
        results[mode.label] = {
            "calls": [(j - i) * n for i, j in mode.calls],
            "virtual": [(j - i) * n for i, j in mode.reference],
            "vs_control_serial": base,
            "gate16": os.getenv("QWEN_GATE16") if mode.gate else None,
            "parallel": mode.parallel,
            "max_vs_own_serial": [0] * 4,
            "samples_ms": [],
        }
    emit(
        model,
        batch=n,
        length=length,
        layers=len(model.layers),
        plans=plans,
        diff_order=["prefill_hidden", "next_hidden", "last_top1", "next_top1"],
    )

    def check(mode, out):
        stats = results[mode.label]
        diff = mismatch(out, refs[mode.reference])
        if any(diff):
            raise AssertionError(f"{mode.label} differs from same-window serial RS: {diff}")
        stats["max_vs_own_serial"] = [max(a, b) for a, b in zip(stats["max_vs_own_serial"], diff)]

    try:
        for turn in range(args.repeat + 1):
            for mode in modes if not turn % 2 else reversed(modes):
                ms, out = execute(mode, warm=not turn)
                check(mode, out)
                del out
                if turn:
                    results[mode.label]["samples_ms"].append(ms)
            if turn:
                emit(
                    model,
                    batch=n,
                    turn=turn,
                    latest_ms={k: round(v["samples_ms"][-1], 3) for k, v in results.items()},
                )
        if args.profile:
            for mode in modes:
                with wait_events() as events:
                    ms, out = execute(mode)
                    check(mode, out)
                    del out
                    torch.npu.synchronize()
                if not events:
                    raise AssertionError(f"{mode.label} never exercised RS")
                waits, waits_by_rows = Counter(), Counter()
                for key, row_count, a, b in events:
                    ms_wait = a.elapsed_time(b)
                    waits[key] += ms_wait
                    waits_by_rows[row_count] += ms_wait
                results[mode.label].update(
                    profile_span_ms=ms,
                    rank0_wait_ms=dict(waits),
                    rank0_waits=len(events),
                    rank0_wait_ms_by_rows=dict(waits_by_rows),
                )
        control = median(results[modes[0].label]["samples_ms"])
        for record in results.values():
            t = median(record["samples_ms"])
            record.update(
                median_ms=t,
                saved_pct=100 * (1 - t / control),
                exact_vs_control=not any(record["vs_control_serial"]),
            )
        emit(
            model,
            batch=n,
            tokens_per_row=length,
            layers=len(model.layers),
            results=results,
            peak_mib=int(torch.npu.max_memory_allocated() / (1 << 20)),
        )
    finally:
        model.rs_gate16 = hook


@torch.inference_mode()
def run(args, device):
    with (args.inputs / "synthetic_20k300.jsonl").open(encoding="utf8") as f:
        prompts = torch.tensor([json.loads(next(f))["prompt"] for _ in range(4)], device=device)
    if prompts.shape != (4, 20480) or dist.get_world_size() != 4:
        raise ValueError("Requires TP4 and the four complete frozen 20k prompts")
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
        compare(model, prompts[:n], args.b1 if n == 1 else args.b4, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, choices=[1, 4], default=[4, 1])
    parser.add_argument("--b1", nargs="+", default=DEFAULT[1])
    parser.add_argument("--b4", nargs="+", default=DEFAULT[4])
    parser.add_argument("--layers", type=int, default=0, help="Short-stack screening only")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--mtp", type=int, default=0, help="Match server state allocation")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("At least one timed repetition is required")
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    os.environ.setdefault("QWEN_W8A8_PACKED", "1")
    os.environ.setdefault("QWEN_OVERLAP_MIN_TOKENS", "4096")
    os.environ["QWEN_PREFILL_QUANT"] = "1"
    os.environ["QWEN_RS_PREFILL"] = "1"
    os.environ["QWEN_RS_WINDOW"] = "0"
    os.environ["QWEN_RS_ORDER"] = "wave"
    os.environ["QWEN_GDN_GROUP_TOKENS"] = "8192"
    flags = "".join(
        s.partition(":")[2] for n in args.batches for s in (args.b4 if n == 4 else args.b1)
    )
    os.environ["QWEN_RS_PARALLEL"] = "1" if "p" in flags else "0"
    if "g" not in flags:
        os.environ["QWEN_GATE16"] = "0"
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
