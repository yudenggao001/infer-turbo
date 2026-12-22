"""Sweep the narrow MTP rollout or prefill window on a frozen workload. Never emit IDs."""

import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from qwen_engine.weights import Weights
from tests.stream_profile import StreamStats, continuous


def observed(runner, rows, chunk, n):
    # The scheduler can interleave or reuse slots. Associate output with
    # the original job, and drop bonus tokens beyond its stop boundary.
    index = {id(r["prompt"]): i for i, r in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("Distinct request buffers required")
    outputs = [[] for _ in rows]
    emit = StreamStats._emit

    def record(self, slots, packets):
        jobs = [self.live[s] for s in slots]
        counts = [j.generated for j in jobs]
        emit(self, slots, packets)
        for job, before, packet in zip(jobs, counts, packets, strict=True):
            outputs[index[id(job.prompt)]].extend(packet[: job.generated - before])

    with patch.object(StreamStats, "_emit", record):
        stats = continuous(runner, rows, chunk, n)
    for y, r in zip(outputs, rows, strict=True):
        if not y or len(y) > r["max_tokens"]:
            raise ValueError("Invalid output length")
        if len(y) != r["max_tokens"] and (
            r.get("ignore_eos", True) or y[-1] not in runner.model.cfg.stop_ids
        ):
            raise ValueError("Incomplete output")
    return outputs, stats


def compare(outputs, reference):
    if len(outputs) != len(reference):
        raise ValueError("Different request counts")
    first = []
    for actual, expected in zip(outputs, reference, strict=True):
        if len(actual) != len(expected):
            raise ValueError("Different generation lengths")
        first.append(next((i for i, t in enumerate(actual) if t != expected[i]), None))
    return {
        "positions": sum(map(len, outputs)),
        "matching_requests": first.count(None),
        "first_differences": first,
        "max_token_share": max(max(Counter(y).values()) / len(y) for y in outputs),
    }


def parse_lookup(text):
    direct, row, pct, lead = map(int, text.split("/"))
    if not (8 <= direct <= 16 and (row == 0 or 8 <= row <= 16)):
        raise ValueError("Require 8..16 for direct and zero or 8..16 for individual rows")
    if not 0 <= pct <= 100 or not 0 <= lead <= 16:
        raise ValueError("Threshold must be 0..100 and lead match must be 0..16")
    return direct, row, pct, lead


def lookup_configs(model, policies):
    # The graphs see the same narrow and wide shapes. Only the selection
    # between them and the proposed continuations change across replays.
    current = model.direct, model.row_lookup, model.expand_percent, model.post_lead
    for i, policy in enumerate([current, *policies, current]):
        model.direct, model.row_lookup, model.expand_percent, model.post_lead = policy
        yield model.mtp_steps, None, i == 0


def capture_plan(configs):
    # Only rank zero stores the reference outputs. Base collective graph
    # capture exclusively on the common launch sequence, never on local data.
    previous = None
    for steps, window in configs:
        yield steps, window, steps != previous
        previous = steps


def parse_draft(text):
    vocab, window = map(int, text.split("/"))
    if vocab < 4 or vocab % 4 or window < 256 or window % 128:
        raise ValueError("Use TP4 vocabulary / paged MTP context")
    return vocab, window


def draft_configs(model, path, proposals):
    # All ranks clear old graphs before replacing either captured tensor.
    source = Weights(path, model.device, torch.bfloat16, model.rank, model.tp)
    name = "embed_tokens" if getattr(model.cfg, "tie_word_embeddings", False) else "lm_head"
    original = (model.draft_vocab, model.draft_window.tokens)
    for vocab, window in [original, *proposals]:
        if vocab > model.cfg.vocab_size or window > model.max_length:
            raise ValueError("Draft projection or context out of bounds")
        torch.npu.synchronize()
        dist.barrier()
        model.graphs.clear()
        gc.collect()
        if model.draft_vocab != vocab:
            model.draft_head = source.proposal_prefix(name, vocab)
            model.draft_vocab = vocab
        model.draft_window = DraftWindow(model.layout, window)
        yield model.mtp_steps, None, True


def cohort(rows, concurrency, offset, limit):
    """Use a contiguous, disjoint validation set without changing request order."""
    end = offset + limit if limit else len(rows)
    if offset < 0 or end > len(rows) or end - offset < concurrency:
        raise ValueError("Need a complete wave within the frozen input set")
    return rows[offset:end]


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    rows = cohort(rows, n, args.offset, args.limit)
    slots = max(n, 2)
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=31,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (m.mtp_steps == 7 and m.expand and m.direct and m.lookup and m.fia_rows == 20):
        raise ValueError("Use the dynamic S5 MTP7 configuration as the starting point")
    reference = None
    if args.windows:
        if m.rs_prefill != "1" or any(w < 0 or w % 256 for w in args.windows):
            raise ValueError("Use RS prefill and windows that are multiples of 256")
        configs = [(7, w) for w in args.windows]
    else:
        configs = [(k, None) for k in dict.fromkeys([7, *args.steps])]
    plans = capture_plan(configs)
    if args.lookup:
        plans = lookup_configs(m, args.lookup)
    if args.drafts:
        if m.draft_window is None or os.getenv("QWEN_MTP_INT8") != "1":
            raise ValueError("Use a windowed INT8 draft")
        plans = draft_configs(m, args.model, args.drafts)
    for steps, window, recapture in plans:
        torch.npu.synchronize()
        dist.barrier()
        if window is not None:
            m.rs_window = window
        if recapture:
            m.graphs.clear()
            gc.collect()
            m.mtp_steps = steps
            os.environ["QWEN_MTP_STEPS"] = str(steps)
            capture(m, list(range(1, slots + 1)))
        runner = Runner(m)
        dispatch = Dispatch(runner)
        dist.barrier()
        if m.rank:
            dispatch.follow()
        else:
            try:
                warm = [
                    {"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True}
                    for r in rows[:n]
                ]
                continuous(runner, warm, args.chunk, n)
                outputs, stats = observed(runner, rows, args.chunk, n)
                if reference is None:
                    reference = outputs
                print(
                    json.dumps(
                        {
                            "case": args.case,
                            "data_sha256": digest,
                            "requests": len(rows),
                            "offset": args.offset,
                            "concurrency": n,
                            "chunk": args.chunk,
                            "narrow_steps": steps,
                            "lookup_policy": [
                                m.direct,
                                m.row_lookup,
                                m.expand_percent,
                                m.post_lead,
                            ],
                            "rs_window": window,
                            "draft_vocab": m.draft_vocab,
                            "draft_context": m.draft_window.tokens if m.draft_window else None,
                            "vs_mtp7": compare(outputs, reference),
                            "summary": stats,
                        }
                    ),
                    flush=True,
                )
            finally:
                dispatch.stop()
        del dispatch, runner
        torch.npu.synchronize()
        dist.barrier()


def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S5"], default="S5")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    sweep = p.add_mutually_exclusive_group()
    sweep.add_argument(
        "--windows", type=int, nargs="+", help="Compare RS windows to the first one at fixed MTP7"
    )
    sweep.add_argument(
        "--drafts", nargs="+", type=parse_draft, help="Compare draft vocab/window to the original"
    )
    sweep.add_argument(
        "--lookup", nargs="+", type=parse_lookup, help="direct/row/percent/post-lead"
    )
    sweep.add_argument("--steps", type=int, choices=range(1, 16), nargs="+", default=[5, 9, 11, 15])
    p.add_argument("--kv-tokens", type=int, default=98304)
    p.add_argument("--chunk", type=int, default=20480)
    args = p.parse_args()
    if args.limit and args.limit < CASES[args.case].concurrency:
        p.error("Supply at least one wave")
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Require TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
