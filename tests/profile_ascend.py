"""Profile the first concurrent wave on TP4. Diagnostic timing only, no HTTP throughput.

torchrun --standalone --nproc-per-node=4 -m tests.profile_ascend \
    --model /model --inputs ../inputs --output ../profile.json

Optional --trace-dir writes separate NPU traces for one prefill and decode per
case in a second pass. Event times are rank-zero stream intervals, including
waits. The target, verification and draft intervals nest inside each dispatch.
"""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine import model as engine
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.scheduler import Dispatch, Request, Scheduler


@contextmanager
def measure(record, key):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    record[key] = (start, end)


class TimedDispatch(Dispatch):
    def __init__(self, runner):
        super().__init__(runner)
        self.calls = []

    def wrap(self, method, key):
        def timed(*args, **kwargs):
            with measure(self.calls[-1], key):
                return method(*args, **kwargs)

        return timed

    @contextmanager
    def instrument(self):
        with ExitStack() as stack:

            def watch(obj, name, key):
                stack.enter_context(patch.object(obj, name, self.wrap(getattr(obj, name), key)))

            watch(self.model, "forward", "target_ms")
            watch(self.model, "propose", "mtp_ms")
            if self.model.direct:
                watch(self.model, "refresh", "refresh_ms")
                watch(self.runner.lookup, "direct", "direct_ms")
            if self.runner.lookup:
                watch(
                    self.runner, "_extend" if self.model.expand else "_lookup_packet", "lookup_ms"
                )
            if self.model.post_lead:
                watch(self.runner, "_stage_post", "post_lead_ms")
            watch(engine, "verify", "verify_ms")
            for (kind, _, _), graph in self.model.graphs.items():
                if kind in ("target", "short"):
                    watch(graph, "replay", "target_ms")
            yield

    def prefill(self, rows, starts, ids, more):
        lengths = [len(row) - int(more) for row in ids]
        call = {
            "phase": "prefill",
            "batch": len(rows),
            "width": lengths[0] if len(set(lengths)) == 1 else None,
            "lengths": lengths,
            "more": more,
        }
        self.calls.append(call)
        with measure(call, "dispatch_ms"):
            out = super().prefill(rows, starts, ids, more)
        self._post_hits(call, rows)
        return out

    def _post_hits(self, call, rows):
        # These next-packet lookups may be discarded on EOS, cancellation,
        # slot reuse or a change to narrow width. Count actual accepts below.
        if "post_lead_ms" in call:
            call["post_hits"] = sum(bool(self.runner.lookup.post[row]) for row in rows)

    def decode(self, rows):
        call = {"phase": "decode", "batch": len(rows)}
        if self.runner.lookup and not self.model.expand:
            # Capture the previous proposals before the next call overwrites them.
            call["proposed_lengths"] = [self.runner.lookup.lengths[row] for row in rows]
            call["lead_lengths"] = [self.runner.lookup.leads[row] for row in rows]
        self.calls.append(call)
        with measure(call, "dispatch_ms"):
            out = super().decode(rows)
        self._post_hits(call, rows)
        call["width"] = self.runner.last_width
        if self.model.direct:
            # Skips generate the NEXT packet. Current accepts may include
            # direct and MTP rows together after cancellations or admissions.
            call["skipped_chain"] = self.runner.last_skipped
        if self.model.row_lookup:
            # Replaced packets already incurred MTP cost. These flags
            # describe the current verification, not next-step skip votes.
            call["row_replaced"] = [self.runner.row_replaced[row] for row in rows]
        if self.model.expand:
            # Dynamic tails are selected only once the active rows are known.
            call["proposed_lengths"] = [self.runner.lookup.lengths[row] for row in rows]
            call["lead_lengths"] = [self.runner.lookup.leads[row] for row in rows]
        # Count the mandatory target separately from matched draft positions.
        # The scheduler can truncate the packet on EOS or the output limit.
        call["verified_lengths"] = list(map(len, out))
        return out

    def resolve(self):
        for call in self.calls:
            for key, value in call.items():
                if key.endswith("_ms"):
                    start, end = value
                    call[key] = start.elapsed_time(end)
            call["draft_ms"] = sum(
                call.get(key, 0)
                for key in ("mtp_ms", "lookup_ms", "refresh_ms", "direct_ms", "post_lead_ms")
            )


def summarize(calls, draft, mtp_steps=None):
    if mtp_steps is None:
        mtp_steps = draft
    result = {}
    for phase in ("prefill", "decode"):
        rows = [call for call in calls if call["phase"] == phase]
        data = result[phase] = {"calls": len(rows)}
        for name in ("dispatch_ms", "target_ms", "draft_ms", "mtp_ms", "lookup_ms", "verify_ms"):
            data[name] = sum(r.get(name, 0) for r in rows)
        post = [r for r in rows if "post_lead_ms" in r]
        if post:
            data["post_lead_ms"] = sum(r["post_lead_ms"] for r in post)
            data["post_rows"] = sum(r["batch"] for r in post)
            data["post_hits"] = sum(r["post_hits"] for r in post)
        if phase == "prefill":
            data["prompt_tokens"] = sum(
                sum(r["lengths"]) if "lengths" in r else r["batch"] * r["width"] for r in rows
            )
        elif rows:
            lengths = [n for r in rows for n in r["verified_lengths"]]
            data["first_dispatch_ms"] = rows[0]["dispatch_ms"]
            data["mean_dispatch_ms"] = data["dispatch_ms"] / len(rows)
            data["mean_verified_tokens_per_row"] = mean(lengths)
            data["accepted_drafts"] = sum(lengths) - len(lengths)
            data["proposed_drafts"] = sum(
                sum(r["proposed_lengths"])
                if "proposed_lengths" in r
                else len(r["verified_lengths"]) * draft
                for r in rows
            )
            data["width_calls"] = {
                w: sum(r.get("width", draft + 1) == w for r in rows)
                for w in sorted({r.get("width", draft + 1) for r in rows})
            }
            data["padded_drafts"] = (
                sum(len(r["verified_lengths"]) * (r.get("width", draft + 1) - 1) for r in rows)
                - data["proposed_drafts"]
            )
            leads = [
                n
                for r in rows
                for n in r.get("lead_lengths", [mtp_steps] * len(r["verified_lengths"]))
            ]
            data["computed_mtp"] = len(lengths) * mtp_steps
            if "row_replaced" in rows[0]:
                replaced = [
                    (proposed, n - 1)
                    for r in rows
                    for copy, proposed, n in zip(
                        r["row_replaced"], r["proposed_lengths"], r["verified_lengths"], strict=True
                    )
                    if copy
                ]
                data["row_packets"] = len(replaced)
                data["row_wide_packets"] = sum(p > mtp_steps for p, _ in replaced)
                data["row_narrow_packets"] = len(replaced) - data["row_wide_packets"]
                data["discarded_mtp"] = len(replaced) * mtp_steps
                data["proposed_row"] = sum(p for p, _ in replaced)
                data["accepted_row"] = sum(n for _, n in replaced)
            if "skipped_chain" in rows[0]:
                direct = [
                    (proposed, n - 1)
                    for r in rows
                    for lead, proposed, n, replaced_row in zip(
                        r["lead_lengths"],
                        r["proposed_lengths"],
                        r["verified_lengths"],
                        r.get("row_replaced", [False] * len(r["verified_lengths"])),
                        strict=True,
                    )
                    if not lead and not replaced_row
                ]
                data["direct_packets"] = len(direct)
                data["proposed_direct"] = sum(p for p, _ in direct)
                data["accepted_direct"] = sum(n for _, n in direct)
                data["computed_mtp"] -= len(direct) * mtp_steps
                data["skipped_chains"] = sum(r["skipped_chain"] for r in rows)
                data["skipped_rows"] = sum(r["batch"] for r in rows if r["skipped_chain"])
                for key in ("refresh_ms", "direct_ms"):
                    data[key] = sum(r.get(key, 0) for r in rows)
            data["proposed_mtp"] = sum(leads)
            data["accepted_mtp"] = sum(
                min(n - 1, lead) for n, lead in zip(lengths, leads, strict=True)
            )
            data["proposed_lookup"] = data["proposed_drafts"] - data["proposed_mtp"]
            data["accepted_lookup"] = data["accepted_drafts"] - data["accepted_mtp"]
            data["accepted_fraction"] = (
                data["accepted_drafts"] / data["proposed_drafts"]
                if data["proposed_drafts"]
                else None
            )
    return result


class WaveScheduler(Scheduler):
    def _emit(self, rows, chunks):
        # Sample first-token availability before the same scheduling step
        # decodes other requests. Jobs can outlive their physical slots.
        now = perf_counter()
        for row in rows:
            job = self.live[row]
            if not job.generated:
                job.first_ready = now
            elif job.generated == 1:
                job.first_decode_gap_ms = (now - job.first_ready) * 1000
        super()._emit(rows, chunks)


def make_wave(dispatch, chunk, rows):
    scheduler = WaveScheduler(dispatch, chunk)
    jobs = []
    for r in rows:
        if len(r["prompt"]) + r["max_tokens"] > dispatch.model.max_length:
            raise ValueError("Request exceeds the context window")
        job = Request(r["prompt"], r["max_tokens"], r["ignore_eos"])
        scheduler.incoming.put_nowait(job)
        jobs.append(job)
    return scheduler, jobs


def wave(runner, rows, chunk, steps):
    dispatch = TimedDispatch(runner)
    scheduler, jobs = make_wave(dispatch, chunk, rows)
    with dispatch.instrument():
        torch.npu.synchronize()
        begin = perf_counter()
        while not all(job.generated for job in jobs):
            scheduler.step()
        # Ragged prompts may already have decoded while another row was prefilling.
        for _ in range(steps):
            if not scheduler.live:
                break
            scheduler.step()
        torch.npu.synchronize()
        wall = (perf_counter() - begin) * 1000
        dispatch.resolve()
    return {
        "prompt_lengths": [len(job.prompt) for job in jobs],
        "first_token_wall_ms": [(job.first_ready - begin) * 1000 for job in jobs],
        "first_decode_gap_ms": [getattr(job, "first_decode_gap_ms", None) for job in jobs],
        "first_decode_swaps": scheduler.first_decode_swaps,
        "emitted_tokens": [job.generated for job in jobs],
        "wave_wall_ms": wall,
        "summary": summarize(dispatch.calls, runner.model.draft, runner.model.mtp_steps),
        "calls": dispatch.calls,
    }


def trace_wave(runner, rows, chunk, folder):
    import torch_npu.profiler as prof

    scheduler, jobs = make_wave(Dispatch(runner), chunk, rows)
    for phase in ("prefill", "decode"):
        if phase == "decode":
            while not all(job.generated for job in jobs):
                scheduler.step()
            if not scheduler.live:
                return
        torch.npu.synchronize()
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=prof.tensorboard_trace_handler(str(folder / phase)),
        ) as profiler:
            scheduler.step()
            torch.npu.synchronize()
            profiler.step()


def capture_batches(slots, cases):
    """Honor the service slot limit without shrinking a workload's concurrency."""
    if not 1 <= slots <= 8:
        raise ValueError("Expected 1..8 service slots")
    for name in cases:
        if CASES[name].concurrency > slots:
            raise ValueError(f"{name} needs at least {CASES[name].concurrency} slots")
    return list(range(1, slots + 1))


def run(args, device):
    batches = capture_batches(args.slots, args.cases)
    model = engine.Model(
        args.model,
        device=device,
        slots=args.slots,
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16 if args.ssm == "bf16" else torch.float32,
        gdn_backend="infer_ops",
    )
    capture(model, batches)
    runner = engine.Runner(model)
    dispatch = Dispatch(runner)
    if model.rank:
        return dispatch.follow()
    result = {
        "tp": model.tp,
        "slots": args.slots,
        "chunk": args.chunk,
        "mtp": model.mtp_steps,
        "draft_width": model.draft,
        "kv_tokens": args.kv_tokens,
        "lookup": model.lookup,
        "lookup_width": model.draft - model.mtp_steps,
        "ssm": args.ssm,
        "steps": args.steps,
        "options": {
            k: os.environ[k]
            for k in (
                "HCCL_DETERMINISTIC",
                "QWEN_P2P_PREFILL",
                "QWEN_BF16_NZ",
                "QWEN_DRAFT_INDEX",
                "QWEN_FLAT_TOP1",
                "QWEN_GDN_FRESH",
                "QWEN_GDN_GROUP_TOKENS",
                "QWEN_GDN_SPLIT",
                "QWEN_HEAD_ALIGN",
                "QWEN_HEAD_TILE",
                "QWEN_LOOKUP_EXPAND_BATCH",
                "QWEN_LOOKUP_EXPAND_PERCENT",
                "QWEN_LOOKUP_STREAK",
                "QWEN_LOOKUP_MID",
                "QWEN_LOOKUP_MID_AFTER",
                "QWEN_COALESCE_ORDER",
                "QWEN_MTP_TRIM",
                "QWEN_MTP_WINDOW",
                "QWEN_MTP_LATE_WINDOW",
                "QWEN_MTP_PREFILL_GRAPH",
                "QWEN_GRAPH_PREFILL_SUFFIX",
                "QWEN_PREFILL_QK",
                "QWEN_RS_MLP",
                "QWEN_MM22",
                "QWEN_FIA_STEP",
                "QWEN_FIA_ROWS",
                "QWEN_QK_ROPE",
                "QWEN_GRAPH_INPUTS",
                "QWEN_GRAPH_CHAIN",
                "QWEN_LOCAL_CONTROL",
                "QWEN_LOOKUP",
                "QWEN_LOOKUP_EXPAND",
                "QWEN_LOOKUP_DIRECT",
                "QWEN_LOOKUP_DIRECT_FULL",
                "QWEN_LOOKUP_POST_LEAD",
                "QWEN_LOOKUP_ROW",
                "QWEN_LOOKUP_WINDOW",
                "QWEN_LOOKUP_ANCHOR",
                "QWEN_SHORT_RANGE",
                "QWEN_MTP_STEPS",
                "QWEN_MTP_TAIL",
                "QWEN_DECODE_BURST",
                "QWEN_DECODE_FIRST_MIN_TOKENS",
                "QWEN_DECODE_FIRST_ROUNDS",
                "QWEN_MTP_INT8",
                "QWEN_MTP_VOCAB",
                "QWEN_MTP_P2P",
                "QWEN_MTP_PREFILL_KV",
                "QWEN_PACKED_PREFILL",
                "QWEN_PREFILL_BALANCE",
                "QWEN_PREFILL_FIXED_TILE",
                "QWEN_GDN_FULL",
                "QWEN_SEQUENCE_MIN_TOKENS",
                "QWEN_OVERLAP_MIN_TOKENS",
                "QWEN_OVERLAP_SERIAL",
                "QWEN_OVERLAP_TILE",
                "QWEN_PREFILL_QUANT",
                "QWEN_RESIDUAL_ROWS",
                "QWEN_PACKED_RESIDUAL_ROWS",
                "QWEN_P2P20_MODE",
                "QWEN_RS_GATE_PAD",
                "QWEN_RS_DOWN_PAD",
                "QWEN_RS_GDN_PAD",
                "QWEN_RS_WINDOW",
                "QWEN_RS_SLICE",
                "QWEN_RS_THREE_MIN",
                "QWEN_RS_PARALLEL",
                "QWEN_RS_ORDER",
                "QWEN_RS_PREFILL",
                "QWEN_GATE16",
                "QWEN_GATE16_2048",
                "QWEN_QKV17_2048",
                "QWEN_GATE18",
                "QWEN_QKV17",
                "QWEN_P2P_DECODE",
                "QWEN_P2P_QUANT",
                "QWEN_W8A8_PACKED",
                "QWEN_AB_DIRECT",
            )
            if k in os.environ
        },
        "cases": {},
    }
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for case in args.cases:
            digest, rows = read_inputs(args.inputs, case)
            all_rows = rows
            rows = rows[: CASES[case].concurrency]
            # Warm the same batch size, without collecting events or a trace.
            warm = [{"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True} for r in rows]
            scheduler, _ = make_wave(dispatch, args.chunk, warm)
            scheduler.step()
            scheduler.step()
            if args.continuous:
                from .stream_profile import continuous

                data = {
                    "summary": continuous(runner, all_rows, args.chunk, CASES[case].concurrency)
                }
            else:
                data = wave(runner, rows, args.chunk, args.steps)
            data["data_sha256"] = digest
            result["cases"][case] = data
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(case, json.dumps(data["summary"]), flush=True)
            if args.trace_dir:
                trace_wave(runner, rows, args.chunk, args.trace_dir / case)
    finally:
        dispatch.stop()


def main():
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run all requests with immediate replacement, synchronizing after every dispatch",
    )
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument(
        "--slots", type=int, default=8, help="Service slots to allocate and capture"
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--kv-tokens", type=int, default=196608)
    parser.add_argument("--mtp", type=int, default=5)
    parser.add_argument("--ssm", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if args.chunk < 1 or args.steps < 1:
        parser.error("--chunk and --steps must be positive")
    try:
        capture_batches(args.slots, args.cases)
    except ValueError as exc:
        parser.error(str(exc))
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        with torch.inference_mode():
            run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
