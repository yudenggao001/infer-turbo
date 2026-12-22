"""Same-instance TP4 S4 replay at a fixed lag after each released slot."""

import argparse
import json
import math
import os
from collections import Counter, deque
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.coalesce_ab import Arrivals, checked_trial, report
from tests.s4pack_replay import MODES, env, joined_modes, settings
from tests.stream_profile import continuous

ORDERED = {
    "control": ("shortest", "fifo", 0, 2, 1, True, False),
    "prefill": ("shortest", "fifo", 0, 2, 1, True, True),
    "hold": ("shortest", "fifo", 0, 2, 1, False, True),
    "fair": ("tier", "tier", 64, 1, 2, False, True),
    "joined": ("tier", "tier", 64, 1, 2, False, True),
    "tier": ("tier", "tier", 32, 2, 1, False, True),
    "fairbase": ("tier", "tier", 64, 1, 2, False, False),
    "tierbase": ("tier", "tier", 32, 2, 1, False, False),
}
ORDERED["full"] = ORDERED["joined"]


class Drive:
    """Replay relative first arrivals. A completed slot reopens after one owner step."""

    def __init__(self, flow, lag):
        self.flow = flow
        self.lag = lag
        self.extra = {}
        n, total = CASES["S4"].concurrency, CASES["S4"].requests
        order, times = flow["order"], flow["arrivals_ms"]
        if (
            sorted(order) != list(range(total))
            or sorted(order[:n]) != list(range(n))
            or len(times) != n
            or sorted(times) != times
            or times[0] != 0
            or any(not math.isfinite(x) or x > 64 for x in times)
            or lag not in (0, 1)
        ):
            raise ValueError("Invalid fixed stream")

    def __call__(self, owner, jobs):
        n = owner.slots
        order = self.flow["order"]
        arrivals = self.flow["arrivals_ms"]
        owner.incoming = Arrivals(jobs[i] for i in order[:n])
        next_job, step = n, 0
        pending = deque()
        start = monotonic()
        for idx, at in zip(order[:n], arrivals, strict=True):
            jobs[idx].created = start + at / 1000
        while owner.finished < len(jobs):
            before = owner.finished
            while pending and (pending[0][0] <= step or not owner.live):
                _, job = pending.popleft()
                owner.incoming.put_nowait(job)
            owner.step(block=True)
            # The same rule applies to both modes. No extra delay is injected
            # if there are no other live requests to process.
            for _ in range(owner.finished - before):
                if next_job < len(order):
                    job = jobs[order[next_job]]
                    job.created = monotonic()
                    pending.append((step + self.lag + 1, job))
                    next_job += 1
            step += 1
        elapsed = monotonic() - start
        if pending or next_job != len(jobs):
            raise RuntimeError("Lost a replacement")
        self.shapes = list(owner.shapes)
        self.extra = {
            "prefill_batches": dict(Counter(len(x) for _, x in owner.shapes)),
            "decode_calls": sum(owner.decodes.values()),
            "active_rows": sum(k * v for k, v in owner.decodes.items()),
            "full_refill_decodes": sum(job.full_waits for job in jobs),
            "full_refill_heads": sum(job.full_waits > 0 for job in jobs),
        }
        return elapsed


def check_env(ordered=False):
    overridden = joined_modes(1)["joined"] if ordered else {}
    for key, expected in env().items():
        if key in overridden:
            continue
        if os.getenv(key, "0") != expected:
            raise ValueError(f"Need {key}={expected} in the S4 environment")
    for key, expected in (("QWEN_MTP_WINDOW", "16384"), ("QWEN_GRAPH_PREFILL_SUFFIX", "1")):
        if os.getenv(key) != expected:
            raise ValueError(f"Need {key}={expected} in the S4 environment")


def compare(reference, samples):
    bad = []
    changed_finish = 0
    for a, b in zip(reference, samples, strict=True):
        if a["id"] != b["id"]:
            raise RuntimeError("Scoring order changed")
        aa, bb = a["ids"], b["ids"]
        if aa != bb:
            bad.append(
                next((i for i, (x, y) in enumerate(zip(aa, bb)) if x != y), min(len(aa), len(bb)))
            )
        changed_finish += int(a["finish"] != b["finish"])
    return {"first_changed_position": min(bad, default=None), "different_finish": changed_finish}


def score_and_keep(rows, tokenizer, result, reference):
    # The scorer consumes the token IDs. Keep a copy outside the timed region.
    saved = [s.copy() for s in result[1]]
    prior, stats = report(rows, tokenizer, result, reference)
    return saved, prior, stats


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    check_env(args.ordered)
    digest, rows = read_inputs(args.inputs, "S4")
    replay = json.loads(args.flows.read_bytes())
    if digest != replay["input_sha256"]:
        raise ValueError("Input digest differs from the recorded workload")
    selected = args.rounds or list(range(1, len(replay["flows"]) + 1))
    if any(not 1 <= n <= len(replay["flows"]) for n in selected):
        raise ValueError("Select an existing recording")
    n = CASES["S4"].concurrency
    m = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        kv_tokens=196608,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if m.mtp_steps != 7 or m.expand:
        raise ValueError("Use S4 MTP7")
    capture(m, list(range(1, n + 1)))
    if any(("prefill_draft", i, 7) not in m.graphs for i in range(1, n + 1)):
        raise RuntimeError("Missing prefill graph")
    ops = [
        (l.attn, l.attn.prefill_qk)
        for l in m.layers
        if getattr(l.attn, "prefill_qk", None) is not None
    ]
    if args.ordered and len(ops) != 16:
        raise ValueError("Enable prefill QK")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json")) if not m.rank else None
    warm = [{"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True} for r in rows[:n]]
    for number in selected:
        flow = replay["flows"][number - 1]
        baseline = None
        reference = None
        for mode in args.modes:
            if args.ordered:
                os.environ["QWEN_JOIN_DECODE"] = str(int(mode in ("joined", "full")))
                os.environ["QWEN_REFILL_FULL_ROUNDS"] = str(
                    args.full_rounds if mode == "full" else 0
                )
                initial, refill, cap, burst, first, pair, pre = ORDERED[mode]
                os.environ.update(QWEN_DECODE_BURST=str(burst), QWEN_DECODE_FIRST_ROUNDS=str(first))
                for layer, op in ops:
                    layer.prefill_qk = op if pre else None
                os.environ.update(settings("both" if pair else "hold"))
                os.environ.update(
                    QWEN_COALESCE_ORDER=initial,
                    QWEN_REFILL_ORDER=refill,
                    QWEN_BURST_MAX_TOKENS=str(cap),
                )
                m.overlap_threshold = 4096
            else:
                os.environ.update(settings("control" if mode == "lower" else mode))
                m.overlap_threshold = 2048 if mode == "lower" else 4096
            driver = Drive(flow, args.lag)
            runner = Runner(m)
            dispatch = Dispatch(runner)
            dist.barrier()
            if m.rank:
                dispatch.follow()
            else:
                try:
                    continuous(runner, warm, 20480, n)
                    torch.npu.synchronize()
                    result = checked_trial(dispatch, rows, 20480, "original", 0, 1, driver)
                finally:
                    dispatch.stop()
                samples, prior, stats = score_and_keep(rows, tokenizer, result, reference)
                if reference is None:
                    baseline = samples
                    reference = prior
                observed = flow["control"]
                same_control = (
                    stats["prefill_shapes_sha256"] == observed["prefill_shapes_sha256"]
                    and {str(k): v for k, v in stats["decode_calls_by_batch"].items()}
                    == observed["decode_calls_by_batch"]
                )
                print(
                    json.dumps(
                        {
                            "case": "S4",
                            "mode": mode,
                            "full_rounds": args.full_rounds if mode == "full" else 0,
                            "flow": number,
                            "lag": args.lag,
                            "data_sha256": digest,
                            "matches_trace_shapes_and_histogram": same_control,
                            **stats,
                            **driver.extra,
                            **compare(baseline, samples),
                        }
                    ),
                    flush=True,
                )
            torch.npu.synchronize()
            dist.barrier()
    if args.audit_last:
        from tests.s4_teacher import audit

        audit(m, rows, driver.shapes if not m.rank else None, samples if not m.rank else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "flows"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rounds", nargs="+", type=int)
    p.add_argument("--lag", type=int, choices=(0, 1), default=1)
    p.add_argument("--audit-last", action="store_true")
    p.add_argument("--full-rounds", type=int, choices=range(1, 13), default=10)
    p.add_argument("--modes", nargs="+", choices=sorted(set(MODES) | set(ORDERED) | {"lower"}))
    p.add_argument(
        "--ordered",
        action="store_true",
        help="Replay output-budget scheduling with optional prefill QK",
    )
    args = p.parse_args()
    if args.modes is None:
        args.modes = (
            ["control", "prefill", "hold", "fair", "tier", "fairbase", "tierbase", "control"]
            if args.ordered
            else ["control", "both", "control"]
        )
    if set(args.modes) - (set(ORDERED) if args.ordered else set(MODES) | {"lower"}):
        p.error("Choose modes for the requested scheduling experiment")
    if args.modes[0] != "control" and not (
        args.ordered and args.modes[0] == "joined" and set(args.modes) <= {"joined", "full"}
    ):
        p.error("Start with control or compare joined and full starting with joined")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
