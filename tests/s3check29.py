"""S3 fixed cohorts, fresh singleton prefill and same-prefix greedy replay.

Run on an idle TP4 job using the unmodified S3 serve environment and a
single-round S3 client JSON. Only aggregate counts are printed. No timings.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs, score_round, summarize, token_ids
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, PagePool, Request
from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus
from tests.long_parity import single

CASE = CASES["S3"]
BATCH = CASE.concurrency
GROUPS = CASE.requests // BATCH
LIMIT = 2048


def load(args):
    digest, rows = read_inputs(args.inputs, "S3")
    source = json.loads(args.candidate.read_bytes())
    cfg, old = source["config"], source["cases"]["S3"]
    tokenizer = args.model / "tokenizer.json"
    if (
        not 0 <= args.start < args.start + args.groups <= GROUPS
        or digest != old["data_sha256"]
        or not cfg["rounds"] == len(old["rounds"]) == 1
        or cfg["tp"] != 4
        or cfg["hardware"] != "910B4"
        or cfg["checkpoint"] != "Qwen3.6-27B-W8A8"
        or cfg["tokenizer_sha256"] != hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        or summarize("S3", old["rounds"]) != old["summary"]
    ):
        raise ValueError("Expected matching S3 candidate, tokenizer and frozen inputs")
    measured = old["rounds"][0]["samples"]
    for row, sample in zip(rows, measured, strict=True):
        if (
            sample["id"] != row["id"]
            or not re.fullmatch("[0-9a-f]{64}", sample["output_sha256"])
            or sample["score"] not in (0, 1)
            or sample["finish"] not in ("stop", "length")
            or sample["output_tokens"] > row["max_tokens"]
            or sample["finish"] == "length"
            and sample["output_tokens"] != row["max_tokens"]
            or len(row["prompt"]) > 20480
        ):
            raise ValueError("Invalid S3 sample or request order")
    return [
        (rows[i : i + BATCH], measured[i : i + BATCH])
        for i in range(args.start * BATCH, (args.start + args.groups) * BATCH, BATCH)
    ]


def reserve(model, rows):
    pool = PagePool(model.layout)
    for i, row in enumerate(rows):
        request = Request(row["prompt"], row["max_tokens"])
        if (
            not 0 < request.limit <= LIMIT
            or len(request.prompt) + request.limit > model.max_length
            or row["ignore_eos"]
            or not pool.reserve(i, request)
        ):
            raise ValueError("Invalid S3 group or insufficient KV pages")
    model.layout.blocks.copy_(pool.table)


def generate(dispatch, rows):
    out = [[] for _ in rows]
    stops = dispatch.model.cfg.stop_ids

    def append(i, packet):
        if not packet:
            raise ValueError("No progress on a live slot")
        for token in packet:
            out[i].append(token)
            if token in stops or len(out[i]) == rows[i]["max_tokens"]:
                return False
        return True

    active = []
    for i, row in enumerate(rows):
        (first,) = dispatch.prefill([i], [0], [row["prompt"]], False)
        if append(i, first):
            active.append(i)
    while active:
        packets = dispatch.decode(active)
        active = [i for i, src in zip(active, packets, strict=True) if append(i, src)]
    return out


def speculate(model, rows):
    # Only the owner chooses live slots and EOS cuts. Propagate full, trimmed
    # candidates once per group before the independent single-step pass.
    dispatch = Dispatch(Runner(model))
    packet = torch.zeros((len(rows), LIMIT + 1), dtype=torch.int32, device=model.device)
    if model.rank:
        dispatch.follow()
    else:
        try:
            output = generate(dispatch, rows)
            packet.copy_(
                torch.tensor(
                    [[len(y), *y, *([0] * (LIMIT - len(y)))] for y in output], dtype=torch.int32
                )
            )
        finally:
            dispatch.stop()
    if model.tp > 1:
        dist.broadcast(packet, 0)
    seq = []
    for row, (n, *tokens) in zip(rows, packet.tolist(), strict=True):
        y = tokens[:n]
        if (
            not 1 <= n <= row["max_tokens"]
            or not token_ids(y)
            or max(y) >= model.cfg.vocab_size
            or any(t in model.cfg.stop_ids for t in y[:-1])
            or n < row["max_tokens"]
            and y[-1] not in model.cfg.stop_ids
        ):
            raise ValueError("Invalid candidate or stop boundary")
        seq.append(y)
    return seq


def check(model, rows, seq, graphs):
    # Never move a request to another slot after a row has reached EOS.
    fresh = Runner(model)
    steps = max(map(len, seq))
    tokens = torch.zeros(steps, model.layout.slots, dtype=torch.long)
    bad = torch.zeros(len(rows), steps, dtype=torch.int32)
    lengths = []
    for i, (row, y) in enumerate(zip(rows, seq, strict=True)):
        tokens[: len(y), i] = torch.tensor(y)
        prompt = torch.tensor([row["prompt"]], device=model.device, dtype=torch.long)
        lengths.append(prompt.size(1))
        [[first]] = fresh.prefill([i], prompt, [0])
        bad[i, 0] = int(first != y[0])
    tokens = tokens.to(model.device)
    for pos in range(1, steps):
        active = [i for i, y in enumerate(seq) if pos < len(y)]
        graph = graphs[len(active)]
        # Force the candidate's previous token even if a prior argmax differed.
        b = graph.inputs.stage(
            tokens[pos - 1, :, None],
            active,
            [lengths[i] + pos - 1 for i in active],
            [1] * len(active),
        )
        _, pred = graph.replay(b)
        for i, v in zip(active, pred.flatten().tolist(), strict=True):
            if v != seq[i][pos]:
                bad[i, pos] = 1
    if model.tp > 1:
        bad = bad.to(model.device)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        bad = bad.cpu()
    return {
        "positions": sum(map(len, seq)),
        "single_steps": steps - 1,
        "matching_requests": int((bad.sum(1) == 0).sum()),
        "mismatches": int(bad.sum()),
        "first_token_mismatches": int(bad[:, 0].sum()),
    }


def quality(model, rows, seq, measured, tokenizer):
    samples = [
        {"text": "", "ids": ids, "finish": "stop" if ids[-1] in model.cfg.stop_ids else "length"}
        for ids in seq
    ]
    scored = score_round(CASE, rows, samples, None, tokenizer)["samples"]
    pairs = list(zip(scored, measured, strict=True))
    return {
        "http_matches": sum(a["output_sha256"] == b["output_sha256"] for a, b in pairs),
        "http_matched_positions": sum(
            a["output_tokens"] for a, b in pairs if a["output_sha256"] == b["output_sha256"]
        ),
        "http_tokens": sum(x["output_tokens"] for x in measured),
        "http_correct": int(sum(x["score"] for x in measured)),
        "score_equal": sum(a["score"] == b["score"] for a, b in pairs),
        "finish_equal": sum(a["finish"] == b["finish"] for a, b in pairs),
        "correct": int(sum(x["score"] for x in scored)),
        "repetitive": sum(x["repetitive"] for x in scored),
        "capped": sum(x["finish"] == "length" for x in scored),
    }


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    groups = load(args)
    tokenizer = (
        Tokenizer.from_file(str(args.model / "tokenizer.json")) if not dist.get_rank() else None
    )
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
        raise ValueError("Use S3 MTP7 TP4, with paged KV")
    batches = list(range(1, BATCH + 1))
    capture(model, batches)
    if not all(("short", 1, n) in model.graphs for n in range(48, 160)):
        raise ValueError("Missing S3 exact-width prefill graphs")
    # Capture calls touch the real cache. All slots are scratch at startup.
    table = model.layout.blocks
    table.zero_()
    table[:, 0].copy_(torch.arange(BATCH, dtype=table.dtype, device=device))
    graphs = {n: single(model, n) for n in reversed(batches)}
    if any(g.inputs is None for g in graphs.values()):
        raise ValueError("Single-step graph inputs required")
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
    totals = Counter()
    with dispatch_cpus(model):
        for i, (rows, measured) in enumerate(groups, args.start + 1):
            reserve(model, rows)
            seq = speculate(model, rows)
            stats = check(model, rows, seq, graphs)
            stats.update(
                requests=len(rows),
                short_prefills=sum(("short", 1, len(r["prompt"])) in model.graphs for r in rows),
            )
            if not model.rank:
                stats.update(quality(model, rows, seq, measured, tokenizer))
                print(json.dumps({"phase": "s3_group", "group": i, **stats}), flush=True)
            totals.update(stats)
    if not model.rank:
        print(
            json.dumps(
                {
                    "phase": "s3_teacher",
                    "start": args.start,
                    "groups": args.groups,
                    "fia_step": args.fia_step,
                    **totals,
                }
            ),
            flush=True,
        )
    if totals["mismatches"]:
        raise AssertionError("Same-prefix single-step target mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--start", type=int, default=0, help="Zero-based cohort")
    p.add_argument("--groups", type=int, default=GROUPS, choices=range(1, GROUPS + 1))
    p.add_argument(
        "--fia-step",
        type=int,
        default=2,
        choices=(1, 2),
        help="Require the same FIA step as the corresponding S3 HTTP service",
    )
    args = p.parse_args()
    expected = {
        "QWEN_SHORT_RANGE": "48-159",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_MTP_WINDOW": "2048",
        "QWEN_FIA_ROWS": "20",
        "QWEN_FIA_STEP": str(args.fia_step),
        "HCCL_DETERMINISTIC": "strict",
    }
    for name, val in expected.items():
        if os.getenv(name) != val:
            p.error("Expected S3 setting " + name + "=" + val)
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
