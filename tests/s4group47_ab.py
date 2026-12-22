"""S4 .28 TP4 full replay. Compare either target FIA groups or prefill variants in a single resident model."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus

GROUPS = {"base": (), "b34": (3, 4), "b58": (5, 6, 7, 8), "b38": (3, 4, 5, 6, 7, 8)}
PREFILL = ("repeat", "pad", "parallel", "both")
GROUPS.update({key: tuple(range(1, 9)) for key in PREFILL})
CHUNK = 20480


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "flows"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--rounds", type=int, nargs="+", default=[1], help="One-based fixed flows")
    p.add_argument("--groups", choices=list(GROUPS)[1:], nargs="+", default=["b34"])
    p.add_argument("--repeat", type=int, default=1, help="Timed sweeps after all audits")
    p.add_argument("--pairwise", action="store_true", help="Use separate ABBA for each variant")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--pad-check", action="store_true", help="Run five untimed S4 packet audits")
    args = p.parse_args(argv)
    if args.pad_check:
        args.groups = ["pad"]
    if args.repeat < 1 or len(set(args.groups)) != len(args.groups):
        p.error("Select distinct variants and a positive repeat count")
    if len({v in PREFILL for v in args.groups}) > 1:
        p.error("Choose either prefill modes or target group widths")
    return args


def schedule(groups, pairwise):
    if pairwise:
        return [["base", g, g, "base"] for g in groups]
    return [["base", *groups, *reversed(groups), "base"]] if groups else []


def validate_env():
    from tests.s4pack_ab import check_env
    from tests.s4pack_replay import joined_modes

    check_env(ordered=True)
    expected = {
        **joined_modes(10)["full"],
        "QWEN_DRAFT_OVERLAP": "0",
        "QWEN_FIA_NARROW": "0",
        "QWEN_FIA_WIDE": "0",
        "QWEN_FIA_STEP": "2",
        "QWEN_FIA_ROWS": "20",
        "QWEN_GRAPH_CHAIN": "1",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_PREFILL_QK": "1",
        "QWEN_OVERLAP_MIN_TOKENS": "4096",
        "HCCL_DETERMINISTIC": "strict",
    }
    for key, value in expected.items():
        if os.getenv(key, "0") != value:
            raise ValueError(f"Use S4 .28 with {key}={value}")


def capture_one(model, n, stream, decode_graph):
    """Only this target is being captured. Draft and prefill never see the override."""
    key = ("target", n, 8)
    step, narrow = model.fia_step, model.fia_narrow
    try:
        if n in (3, 4):
            model.fia_narrow = 4
        else:
            model.fia_step = 4
        return decode_graph(model, *key, stream, model.graphs[key].update)
    finally:
        model.fia_step, model.fia_narrow = step, narrow


def capture_variants(model, groups):
    import torch

    from qwen_engine.graphs import DecodeGraph
    from tests.wide41_ab import verify_shape

    affected = sorted({n for g in groups for n in GROUPS[g]}, reverse=True)
    base, alt = {}, {}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for n in affected:
            key = ("target", n, 8)
            base[key] = model.graphs[key]
            verify_shape(base[key], n, 8, 2)
            alt[key] = capture_one(model, n, stream, DecodeGraph)
            verify_shape(alt[key], n, 8, 4)
    torch.npu.synchronize()
    return base, alt


def select(model, banks, group):
    if banks is None:
        if group not in ("base", *PREFILL):
            raise ValueError("Unknown prefill mode")
        model.rs_parallel = group in ("parallel", "both")
        model.rs_attn_pad = group in ("pad", "both")
        return
    # Restore *all* affected entries, including those used only by the last mode.
    base, alt = banks
    for key in base:
        model.graphs[key] = alt[key] if key[1] in GROUPS[group] else base[key]


def instrument(dispatch):
    """Owner host time, including command dispatch. No additional per-step fences."""
    ms = Counter()
    prefill, decode = dispatch.prefill, dispatch.decode

    def timed_prefill(*args):
        t = perf_counter()
        result = prefill(*args)
        ms[0] += (perf_counter() - t) * 1000
        return result

    def timed_decode(rows):
        t = perf_counter()
        result = decode(rows)
        ms[len(rows)] += (perf_counter() - t) * 1000
        return result

    dispatch.prefill, dispatch.decode = timed_prefill, timed_decode
    return ms


def play(model, rows, warm, flow, audit, *, packets=None):
    import torch
    import torch.distributed as dist

    from qwen_engine.model import Runner
    from qwen_engine.scheduler import Dispatch
    from tests.coalesce_ab import checked_trial
    from tests.mm22_ab import AuditRunner
    from tests.s4pack_ab import Drive
    from tests.stream_profile import continuous

    # Keep warm-up out of both rank digests and all clocks.
    runner = Runner(model)
    dispatch = Dispatch(runner)
    dist.barrier()
    if model.rank:
        dispatch.follow()
    else:
        try:
            continuous(runner, warm, CHUNK, len(warm))
        finally:
            dispatch.stop()
    torch.npu.synchronize()
    dist.barrier()

    if packets is not None:
        from tests.s4pack_trace import packet_runner

        runner = packet_runner(model, packets)
    else:
        runner = AuditRunner(model) if audit else Runner(model)
    dispatch = Dispatch(runner)
    drive = Drive(flow, lag=1)
    result = None
    dist.barrier()
    if model.rank:
        dispatch.follow()
    else:
        ms = instrument(dispatch)
        try:
            result = checked_trial(dispatch, rows, CHUNK, "original", 0, 1, drive)
        finally:
            del dispatch.decode, dispatch.prefill
            dispatch.stop()
        result[2].update(drive.extra)
        result[2].update(
            prefill_ms=ms.pop(0), decode_ms=sum(ms.values()), decode_ms_by_batch=dict(ms)
        )
    torch.npu.synchronize()
    dist.barrier()
    check = runner.finish() if audit else {}
    return result, check


def evaluate(rows, tokenizer, result, check, reference):
    from tests.s4pack_ab import score_and_keep

    samples, _, stats = score_and_keep(rows, tokenizer, result, None)
    del stats["matching_requests"]
    values = {
        **check,
        "output": [(s["id"], s["ids"], s["finish"]) for s in samples],
        "prefill": stats["prefill_shapes_sha256"],
        "batches": stats["decode_calls_by_batch"],
        "suffix": stats["suffix_replays_by_batch"],
        "waits": (stats["full_refill_heads"], stats["full_refill_decodes"]),
    }
    if check and (
        check["packets"] != stats["decode_calls"]
        or check["positions"] != 8 * stats["active_rows"]
        or not check["packets"]
    ):
        raise ValueError("Incomplete target verification audit")
    if reference is None:
        reference = values
    equal = {k: reference[k] == v for k, v in values.items()}
    return reference, equal, stats


def summarize(samples, group):
    def one(key):
        series = samples[key]
        total_ms = 1000 * sum(v["wall_s"] for v in series)
        return {
            "total_ms": total_ms / len(series),
            "tok_s": sum(v["output_tokens"] for v in series) * 1000 / total_ms,
            "affected_calls": mean(
                sum(v["decode_calls_by_batch"].get(n, 0) for n in GROUPS[group]) for v in series
            ),
            "affected_ms": mean(
                sum(v["decode_ms_by_batch"].get(n, 0) for n in GROUPS[group]) for v in series
            ),
            **{
                k: mean(v[k] for v in series)
                for k in ("prefill_ms", "decode_ms", "ttft_ms", "tpot_ms", "quality_pct")
            },
        }

    a, b = one("base"), one(group)
    return {
        "base": a,
        "variant": b,
        "ratio": b["tok_s"] / a["tok_s"],
        "saved_ms": {k: a[k] - b[k] for k in a if k.endswith("_ms")},
    }


def sweep(model, banks, args, rows, warm, flow, number, tokenizer):
    import torch
    import torch.distributed as dist

    reference = None
    usable = []

    def trial(group, audit, **meta):
        nonlocal reference
        select(model, banks, group)
        memory_fields = {}
        if banks is None:
            from tests.pace44_ab import memory

            torch.npu.reset_peak_memory_stats()
            before = torch.npu.memory_stats()["num_alloc_retries"]
        result, check = play(model, rows, warm, flow, audit)
        if banks is None:
            memory_fields = memory(model, before)
        ok, stats = True, None
        if not model.rank:
            reference, equal, stats = evaluate(rows, tokenizer, result, check, reference)
            hits = sum(stats["decode_calls_by_batch"].get(n, 0) for n in GROUPS[group])
            ok = all(equal.values()) and (group == "base" or hits > 0)
            data = dict(
                phase="audit" if audit else "time",
                flow=number,
                mode=group,
                hits=hits,
                ok=ok,
                equal=equal,
                **memory_fields,
                **meta,
            )
            if audit:
                # Host copying and hashing every column makes audit timings unsuitable.
                data.update(positions=check["positions"], packets=check["packets"])
                data.update(
                    {
                        k: stats[k]
                        for k in (
                            "prefill_calls",
                            "decode_calls_by_batch",
                            "output_tokens",
                            "quality_pct",
                            "full_refill_decodes",
                            "full_refill_heads",
                        )
                    }
                )
            else:
                data.update(stats)
            print(json.dumps(data), flush=True)
        passed = torch.tensor([int(ok)], device=model.device, dtype=torch.int32)
        dist.broadcast(passed, 0)
        if not passed.item():
            if not audit or group == "base":
                raise RuntimeError("Invalid control or changed timed stream")
            return False, stats
        return True, stats

    trial("base", True)
    for group in args.groups:
        if trial(group, True)[0]:
            if group != "repeat":
                usable.append(group)
        elif group == "repeat":
            raise RuntimeError("Control was not repeatable")
    if not usable:
        raise RuntimeError("No variant passed audit with matching trajectory and output")
    if args.audit_only:
        return
    samples = {g: {"base": [], g: []} for g in usable}
    for repeat in range(1, args.repeat + 1):
        for plan in schedule(usable, args.pairwise):
            for i, group in enumerate(plan, 1):
                _, stats = trial(group, False, repeat=repeat, index=i, sweep=plan)
                for candidate in set(plan) - {"base"}:
                    if group in samples[candidate]:
                        samples[candidate][group].append(stats)
        if not model.rank:
            for group in usable:
                print(
                    json.dumps(
                        dict(
                            phase="summary",
                            flow=number,
                            mode=group,
                            repeats=repeat,
                            **summarize(samples[group], group),
                        )
                    ),
                    flush=True,
                )


def run(args, device):
    import torch
    from tokenizers import Tokenizer

    from qwen_engine.bench import CASES, read_inputs
    from qwen_engine.graphs import capture
    from qwen_engine.model import Model
    from tests.s4pack_ab import Drive

    digest, rows = read_inputs(args.inputs, "S4")
    replay = json.loads(args.flows.read_bytes())
    if digest != replay["input_sha256"]:
        raise ValueError("Input digest differs from the recorded workload")
    flows = replay["flows"]
    for number in args.rounds:
        if not 1 <= number <= len(flows):
            raise ValueError("Select an existing fixed flow")
        Drive(flows[number - 1], lag=1)
    n = CASES["S4"].concurrency
    prefill = args.groups[0] in PREFILL
    parallel = any(g in ("parallel", "both") for g in args.groups)
    if prefill:
        os.environ["QWEN_RS_PARALLEL"] = "1" if parallel else "0"
    model = Model(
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
    if model.mtp_steps != 7 or model.direct or model.expand or model.fia_step != 2:
        raise ValueError("Expected S4 .28 MTP7 with step 2")
    capture(model, list(range(1, n + 1)))
    for i in range(1, n + 1):
        if ("prefill_draft", i, 7) not in model.graphs or ("early", i, 8) in model.graphs:
            raise ValueError("Need prefix suffix graphs without early draft")
        if model.graphs["draft", i, 8].bound_target is not None:
            raise ValueError("Cannot reuse a draft tied to a target graph")
    if prefill and not (model.rs_parallel == parallel and model.rs_order == "wave"):
        raise ValueError("Need consistent gather groups and wave order")
    banks = None if prefill else capture_variants(model, args.groups)
    if not model.rank:
        print(
            json.dumps(
                {
                    "phase": "config",
                    "case": "S4",
                    "sha256": digest,
                    "lag": 1,
                    "full_rounds": 10,
                    "extra_targets": 0 if banks is None else len(banks[1]),
                    "groups": args.groups,
                    "pairwise": args.pairwise,
                }
            ),
            flush=True,
        )
    tokenizer = None if model.rank else Tokenizer.from_file(str(args.model / "tokenizer.json"))
    warm = [{"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True} for r in rows[:n]]
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
    with dispatch_cpus(model):
        for number in args.rounds:
            if args.pad_check:
                from tests.s4pack_trace import trace

                trace(model, rows, warm, flows[number - 1], tokenizer)
            else:
                sweep(model, banks, args, rows, warm, flows[number - 1], number, tokenizer)


def main():
    args = options()
    with worker_cpus():
        validate_env()
        import torch
        import torch.distributed as dist
        import torch_npu  # noqa: F401

        device = f"npu:{int(os.environ['LOCAL_RANK'])}"
        torch.npu.set_device(device)
        torch.npu.config.allow_internal_format = True
        dist.init_process_group("hccl")
        try:
            if dist.get_world_size() != 4:
                raise ValueError("Require TP4")
            with torch.inference_mode():
                run(args, device)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
