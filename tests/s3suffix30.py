"""S3 singleton dispatch A/B for post-prompt draft graphs in one TP4 process.

Run with the S3 environment including the exact-width short graph range.
The first two passes over every prompt are untimed. Only aggregate numbers
are printed. No graph capture, verification or decode is in the timing.
"""

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus
from tests.mm22_ab import AuditRunner
from tests.prefill_suffix_ab import Trial
from tests.s3check29 import BATCH, GROUPS, generate, load, reserve

CHUNK = 20480
SCHEDULE = (0, 1, 1, 0)


def as_bits(x):
    return x.contiguous().to(device="cpu", copy=True).view(torch.uint8)


class Audit(AuditRunner):
    def __init__(self, model):
        super().__init__(model)
        self.first = None
        self.seen = 0

    def prefill(self, rows, ids, starts, *a, **kw):
        out = super().prefill(rows, ids, starts, *a, **kw)
        if rows != [self.seen] or starts != [0] or out is None or len(out) != 1:
            raise ValueError("Only fresh whole requests in single-row dispatches")
        self.seen += 1
        if self.seen == BATCH:
            # Includes guard pages and unused space. CPU copies and instrumentation
            # occur only in the discarded audit passes.
            mtp = self.model.predictor.attn
            self.first = (as_bits(self.pending), as_bits(mtp.k), as_bits(mtp.v))
        return out


def instrument(stack, model):
    counts = Counter()

    def counted(kind, fn):
        def observe(*args, **kwargs):
            counts[kind] += 1
            return fn(*args, **kwargs)

        return observe

    for (kind, n, w), g in model.graphs.items():
        if n == 1 and kind in ("short", "prefill_draft"):
            stack.enter_context(patch.object(g, "replay", counted(kind, g.replay)))
    return counts


def prefill(dispatch, rows):
    times = []
    for i, row in enumerate(rows):
        start = perf_counter()
        dispatch.prefill([i], [0], [row["prompt"]], False)
        times.append(1000 * (perf_counter() - start))
    return times


def play(model, rows, mode, audit, full=False):
    Trial(CHUNK, mode).apply(model)
    reserve(model, rows)
    runner = Audit(model) if audit else Runner(model)
    dispatch = Dispatch(runner)
    if audit:
        model.predictor.attn.k.fill_(-19)
        model.predictor.attn.v.fill_(23)
    torch.npu.synchronize()
    dist.barrier()
    out = None
    times = []
    with ExitStack() as stack:
        calls = instrument(stack, model) if audit else None
        # Complete any initial graph instrumentation before the first command.
        dist.barrier()
        if model.rank:
            dispatch.follow()
        else:
            try:
                if full and audit:
                    out = generate(dispatch, rows)
                else:
                    times = prefill(dispatch, rows)
                    if audit:
                        out = dispatch.decode(list(range(BATCH)))
            finally:
                dispatch.stop()
    torch.npu.synchronize()
    dist.barrier()
    if audit:
        short = sum(("short", 1, len(row["prompt"])) in model.graphs for row in rows)
        if calls["short"] != short or calls["prefill_draft"] != mode * BATCH:
            raise RuntimeError("Missing or unexpected graph hits")
        if runner.first is None or not runner.packets:
            raise RuntimeError("Missing first packet or decode")
        first = runner.first
        record = runner.finish()
    else:
        first = (as_bits(runner.pending),)
        record = None
    return first, record, out, times


def same_record(base, candidate):
    names = ("first_packets", "draft_k", "draft_v")
    a, x, u, _ = base
    b, y, v, _ = candidate
    if len(a) != 3 or len(b) not in (1, 3):
        raise ValueError("Missing initial state")
    flags = {n: torch.equal(p, q) for n, p, q in zip(names, a, b)}
    if len(b) == 3:
        flags.update({k: x[k] == y[k] for k in x})
        flags["emitted"] = u == v
    return flags


def require_equal(model, base, other):
    flags = same_record(base, other)
    status = torch.tensor(list(map(int, flags.values())), dtype=torch.int32, device=model.device)
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    failed = [k for k, passed in zip(flags, status.tolist(), strict=True) if not passed]
    if failed:
        raise RuntimeError("TP4 mismatch in " + ", ".join(failed))


def stats(times):
    if len(times) != 4 or not times[0] or any(len(x) != len(times[0]) for x in times):
        raise ValueError("Need four equal nonempty samples")
    a, b, c, d = times
    savings = [(x + y - u - v) * 0.5 for x, u, v, y in zip(a, b, c, d, strict=True)]
    return {
        "requests": len(savings),
        "modes": SCHEDULE,
        "total_ms": [sum(t) for t in times],
        "control_ms": mean([sum(a), sum(d)]),
        "suffix_ms": mean([sum(b), sum(c)]),
        "saved_ms": sum(savings),
        "median_saved_ms": median(savings),
        "improved": sum(x > 0 for x in savings),
    }


def sweep(model, groups, full):
    refs = []
    counts = Counter()
    for rows, _ in groups:
        control = play(model, rows, 0, True, full)
        enabled = play(model, rows, 1, True, full)
        require_equal(model, control, enabled)
        first, record, out, _ = control
        # Retain only first-packet bytes for the timing rechecks.
        refs.append(((first[0], None, None), None, None, None))
        counts.update(
            requests=len(rows),
            short_prefills=sum(("short", 1, len(row["prompt"])) in model.graphs for row in rows),
            rows_checked=len(rows),
            first_columns=BATCH * 8,
            verification_packets=record["packets"],
            verification_positions=record["positions"],
        )
        if full and not model.rank:
            counts.update(delivered_positions=sum(map(len, out)))
        del first, control, enabled
    if not model.rank:
        print(
            json.dumps(dict(phase="s3_suffix_audit", full=full, all_ranks_bitwise=True, **counts)),
            flush=True,
        )
    passes = []
    for index, mode in enumerate(SCHEDULE, 1):
        elapsed = []
        for (rows, _), ref in zip(groups, refs, strict=True):
            trial = play(model, rows, mode, False)
            require_equal(model, ref, trial)
            elapsed.extend(trial[-1])
        if not model.rank:
            print(
                json.dumps(
                    {
                        "phase": "s3_suffix_dispatch",
                        "index": index,
                        "suffix": mode,
                        "requests": len(elapsed),
                        "ms": sum(elapsed),
                    }
                ),
                flush=True,
            )
            passes.append(elapsed)
    if not model.rank:
        print(json.dumps(dict(phase="s3_suffix_summary", **stats(passes))), flush=True)


@torch.inference_mode()
def run(args, device):
    groups = load(args)
    model = Model(
        args.model,
        device=device,
        slots=BATCH,
        max_length=75808,
        kv_tokens=196608,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if model.tp != 4 or model.mtp_steps != 7 or not model.layout.pooled or model.expand:
        raise ValueError("Use S3 MTP7 TP4 with paged KV")
    capture(model, list(range(1, BATCH + 1)))
    if not all(("short", 1, n) in model.graphs for n in range(48, 160)):
        raise ValueError("Missing short prefill graphs")
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
    with dispatch_cpus(model):
        sweep(model, groups, args.full)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--groups", type=int, default=GROUPS, choices=range(1, GROUPS + 1))
    p.add_argument(
        "--full",
        action="store_true",
        help="Audit complete fixed cohorts through EOS or length cap instead of just one verification.",
    )
    args = p.parse_args()
    expected = {
        "QWEN_SHORT_RANGE": "48-159",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_GRAPH_CHAIN": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_MTP_WINDOW": "2048",
        "QWEN_FIA_ROWS": "20",
        "QWEN_FIA_STEP": "2",
        "HCCL_DETERMINISTIC": "strict",
        "QWEN_DRAFT_OVERLAP": "0",
    }
    for name, value in expected.items():
        if os.getenv(name, "0") != value:
            p.error("Need " + name + "=" + value)
    os.environ["QWEN_GRAPH_PREFILL_SUFFIX"] = "1"
    with worker_cpus():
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
