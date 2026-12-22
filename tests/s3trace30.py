"""Continuous S3 singleton-prefill replay. Keep packet boundaries and outputs in memory.

Use the tested QWEN_SHORT_SINGLE=1 service environment on an idle TP4 job.
The next frozen request is ready at the first admission after a release.
No HTTP arrival trace, timing claim, sampling change or token log.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import token_ids
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus
from tests.long_parity import single
from tests.s3check29 import BATCH, GROUPS, LIMIT, load, quality


class Watch:
    """In-memory call order. Never print physical pages, slot order or requests."""

    def __init__(self, wire, rows):
        self.wire, self.model, self.rows = wire, wire.model, rows
        self.calls = []
        self.next_row = 0

    def update_blocks(self, table):
        # Snapshot the CPU table now, before the scheduler reuses its pages.
        self.calls.append(("pages", tuple(tuple(r) for r in table.tolist())))
        self.wire.update_blocks(table)

    def prefill(self, slots, starts, data, more):
        if (
            len(slots) != 1
            or starts != [0]
            or more
            or self.next_row >= len(self.rows)
            or data != [self.rows[self.next_row]["prompt"]]
        ):
            raise ValueError("Expected complete fresh singleton prompts in frozen order")
        self.calls.append(("prefill", tuple(slots)))
        self.next_row += 1
        return self.wire.prefill(slots, starts, data, more)

    def decode(self, slots):
        self.calls.append(("decode", tuple(slots)))
        return self.wire.decode(slots)


def serve(wire, rows):
    """Closed loop, up to eight live requests. Use the actual service scheduler."""
    watched = Watch(wire, rows)
    queue = Scheduler(watched, 20480)
    if (
        not getattr(queue, "short_single", False)
        or queue.initial_order != "fifo"
        or queue.refill_order != "fifo"
        or queue.coalesce
        or queue.slots != BATCH
        or not queue.pool
        or getattr(wire.model, "lookup_streak", 0)
    ):
        raise ValueError("Expected FIFO S3 scheduler with eight paged slots and SHORT_SINGLE")
    jobs = [Request(r["prompt"], r["max_tokens"]) for r in rows]
    cursor = 0
    while cursor < len(jobs) or queue.live:
        if queue.deferred or not queue.incoming.empty():
            raise ValueError("S3 admission deferred")
        # No server timer or synthetic token counts. A refill enters only at the
        # next real Scheduler.step(), and keeps the scheduler's slot selection.
        end = min(len(jobs), cursor + BATCH - len(queue.live))
        for job in jobs[cursor:end]:
            queue.incoming.put_nowait(job)
        cursor = end
        start = len(watched.calls)
        queue.step()
        if not any(kind in ("prefill", "decode") for kind, _ in watched.calls[start:]):
            raise ValueError("Stalled scheduler")
    if (
        watched.next_row != len(rows)
        or queue.deferred
        or not queue.incoming.empty()
        or queue.pool.owned
    ):
        raise ValueError("Incomplete service replay")
    outputs = []
    for job in jobs:
        packets, finish = [], None
        while not job.events.empty():
            packet, reason = job.events.get_nowait()
            if finish or not packet or len(packet) > 8 or not token_ids(packet):
                raise ValueError("Invalid committed S3 packet")
            packets.append(packet)
            finish = reason
        if (
            not packets
            or len(packets[0]) != 1
            or sum(map(len, packets)) != job.generated
            or finish not in ("stop", "length")
        ):
            raise ValueError("Unfinished S3 output")
        outputs.append(packets)
    return outputs, watched.calls


def encode(outputs):
    records = []
    for packets in outputs:
        tokens = [t for packet in packets for t in packet]
        counts = list(map(len, packets))
        if (
            not 1 <= len(tokens) <= LIMIT
            or not counts
            or counts[0] != 1
            or not 1 <= min(counts) <= max(counts) <= 8
        ):
            raise ValueError("Invalid packet counts")
        records.append(
            [
                len(tokens),
                len(counts),
                *tokens,
                *([0] * (LIMIT - len(tokens))),
                *counts,
                *([0] * (LIMIT - len(counts))),
            ]
        )
    return torch.tensor(records, dtype=torch.int32)


def decode(rows, cfg, packet):
    if packet.shape != (len(rows), 2 + 2 * LIMIT):
        raise ValueError("Incomplete broadcast")
    sequences, boundaries = [], []
    for row, record in zip(rows, packet.tolist(), strict=True):
        n, k = record[:2]
        tokens = record[2 : 2 + n]
        counts = record[2 + LIMIT : 2 + LIMIT + k]
        if (
            not 1 <= k <= n <= row["max_tokens"] <= LIMIT
            or len(counts) != k
            or counts[0] != 1
            or not 1 <= min(counts) <= max(counts) <= 8
            or sum(counts) != n
            or not token_ids(tokens)
            or max(tokens) >= cfg.vocab_size
            or any(t in cfg.stop_ids for t in tokens[:-1])
            or (n < row["max_tokens"] and tokens[-1] not in cfg.stop_ids)
        ):
            raise ValueError("Invalid S3 output or stop boundary")
        sequences.append(tokens)
        boundaries.append(counts)
    return sequences, boundaries


def generate(model, rows):
    dispatch = Dispatch(Runner(model))
    packet = torch.zeros((len(rows), 2 + 2 * LIMIT), dtype=torch.int32, device=model.device)
    calls = None
    if model.rank:
        dispatch.follow()
    else:
        try:
            outputs, calls = serve(dispatch, rows)
            packet.copy_(encode(outputs))
        except ValueError:
            if model.tp <= 1:
                raise
            # Followers exit their control loop before checking the sentinel.
            packet.zero_()
        finally:
            dispatch.stop()
    if model.tp > 1:
        dist.broadcast(packet, 0)
    sequences, counts = decode(rows, model.cfg, packet)
    return sequences, counts, calls


class Teacher:
    """Replay the original admissions, releases, pages and delivered packet lengths.

    Within a verified packet, each ordinary step uses only rows that have
    a committed token at that offset. Never move an active row to another slot.
    """

    def __init__(self, model, graphs, sequences, counts):
        self.model, self.graphs, self.runner = model, graphs, Runner(model)
        self.sequences, self.counts = sequences, counts
        self.next_row, self.steps = 0, 0
        self.owner, self.prompt = {}, {}
        self.pos, self.index = [0] * len(counts), [0] * len(counts)
        self.bad = torch.zeros((len(counts), LIMIT), dtype=torch.int32)

    def update_blocks(self, table):
        # All ranks drive the same FIFO with the same committed outputs.
        self.model.layout.blocks.copy_(table)

    def prefill(self, slots, starts, data, more):
        (s,) = slots
        old = self.owner.get(s)
        if old is not None and self.pos[old] != len(self.sequences[old]):
            raise ValueError("Early slot reuse")
        i = self.next_row
        self.next_row += 1
        self.owner[s], self.prompt[s] = i, len(data[0])
        ids = torch.tensor(data, device=self.model.device, dtype=torch.long)
        [[first]] = self.runner.prefill(slots, ids, starts)
        expected = self.sequences[i][0]
        self.bad[i, 0] = int(first != expected)
        self.pos[i], self.index[i] = 1, 1
        return [[expected]]

    def decode(self, slots):
        owners = [self.owner[s] for s in slots]
        packets = []
        # Stage the complete physical-slot table even for a ragged substep.
        source = torch.zeros((8, BATCH), dtype=torch.long)
        for s, i in zip(slots, owners, strict=True):
            p = self.pos[i]
            n = self.counts[i][self.index[i]]
            seq = self.sequences[i]
            packets.append(seq[p : p + n])
            source[:n, s] = torch.tensor(seq[p - 1 : p + n - 1])
        tokens = source.to(self.model.device)
        for col in range(max(map(len, packets))):
            active = [s for s, y in zip(slots, packets, strict=True) if col < len(y)]
            starts = [self.prompt[s] + self.pos[self.owner[s]] - 1 + col for s in active]
            graph = self.graphs[len(active)]
            b = graph.inputs.stage(tokens[col, :, None], active, starts, [1] * len(active))
            _, pred = graph.replay(b)
            for s, actual in zip(active, pred.flatten().tolist(), strict=True):
                i = self.owner[s]
                p = self.pos[i] + col
                self.bad[i, p] = int(actual != self.sequences[i][p])
            self.steps += 1
        for i, y in zip(owners, packets, strict=True):
            self.pos[i] += len(y)
            self.index[i] += 1
        # Feed original outputs to the scheduler even when argmax disagreed.
        return packets


def inspect_replay(model, rows, sequences, counts, calls, graphs):
    teacher = Teacher(model, graphs, sequences, counts)
    outputs, replay = serve(teacher, rows)
    if (
        teacher.pos != list(map(len, sequences))
        or teacher.index != list(map(len, counts))
        or any([len(p) for p in group] != ns for group, ns in zip(outputs, counts, strict=True))
    ):
        raise ValueError("Teacher did not consume every committed packet")
    bad = teacher.bad.to(model.device)
    if model.tp > 1:
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if not model.rank and replay != calls:
        raise ValueError("Teacher changed the dispatch order, physical slots or page mapping")
    batches = Counter(len(slots) for op, slots in replay if op == "decode")
    return bad.cpu(), {
        "single_steps": teacher.steps,
        "prefill_calls": teacher.next_row,
        "block_updates": sum(op == "pages" for op, _ in replay),
        "decode_calls": sum(batches.values()),
        "decode_batches": dict(sorted(batches.items())),
    }


def report(model, rows, sequences, measured, tokenizer, bad):
    stats = quality(model, rows, sequences, measured, tokenizer)
    # Compare complete outputs, then intersect with teacher agreement. Never
    # assign coverage from a matching score, length, prefix or stop alone.
    hit = torch.tensor(
        [
            hashlib.sha256(json.dumps(seq).encode()).hexdigest() == prev["output_sha256"]
            for seq, prev in zip(sequences, measured, strict=True)
        ]
    )
    sizes = torch.tensor(list(map(len, sequences)))
    errors = bad.sum(1)
    exact = hit & (errors == 0)
    if int(hit.sum()) != stats["http_matches"] or any(
        ok and len(seq) != prev["output_tokens"]
        for ok, seq, prev in zip(hit.tolist(), sequences, measured, strict=True)
    ):
        raise ValueError("Inconsistent HTTP output digest or length")
    return {
        **stats,
        "requests": len(rows),
        "positions": int(sizes.sum()),
        "short_prefills": sum(("short", 1, len(r["prompt"])) in model.graphs for r in rows),
        "matching_requests": int((errors == 0).sum()),
        "mismatches": int(errors.sum()),
        "first_token_mismatches": int(bad[:, 0].sum()),
        "http_matched_mismatches": int(errors[hit].sum()),
        "http_verified_requests": int(exact.sum()),
        "http_verified_positions": int(sizes[exact].sum()),
        "http_match_pct": 100 * stats["http_matches"] / len(rows),
        "http_matched_position_pct": 100 * stats["http_matched_positions"] / stats["http_tokens"],
        "http_verified_request_pct": 100 * int(exact.sum()) / len(rows),
        "http_verified_position_pct": 100 * int(sizes[exact].sum()) / stats["http_tokens"],
    }


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    groups = load(args)
    rows = [r for items, _ in groups for r in items]
    measured = [x for _, items in groups for x in items]
    if any(r["ignore_eos"] or not 1 <= r["max_tokens"] <= LIMIT or not r["prompt"] for r in rows):
        raise ValueError("Require S3 prompts with EOS and valid caps")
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
        raise ValueError("Expected S3 MTP7 TP4 with paged KV")
    batches = list(range(1, BATCH + 1))
    capture(model, batches)
    if not all(("short", 1, n) in model.graphs for n in range(48, 160)):
        raise ValueError("Missing S3 short graphs")
    table = model.layout.blocks
    table.zero_()
    table[:, 0].copy_(torch.arange(BATCH, dtype=table.dtype, device=device))
    graphs = {n: single(model, n) for n in reversed(batches)}
    if any(g.inputs is None for g in graphs.values()):
        raise ValueError("Single-step graph inputs required")
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
    with dispatch_cpus(model):
        sequences, counts, calls = generate(model, rows)
        if not model.rank:
            print(
                json.dumps(
                    {
                        "phase": "s3_refill_candidate",
                        **quality(model, rows, sequences, measured, tokenizer),
                    }
                ),
                flush=True,
            )
        bad, stats = inspect_replay(model, rows, sequences, counts, calls, graphs)
    if not model.rank:
        print(
            json.dumps(
                {
                    "phase": "s3_refill",
                    "start": args.start,
                    "groups": args.groups,
                    "fia_step": model.fia_step,
                    "admission": "frozen_fifo_immediate",
                    **stats,
                    **report(model, rows, sequences, measured, tokenizer, bad),
                }
            ),
            flush=True,
        )
    if bad.any():
        raise AssertionError("Same-prefix target mismatch in singleton refill replay")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--groups", type=int, default=GROUPS, choices=range(1, GROUPS + 1))
    args = p.parse_args()
    for key, options in {
        "QWEN_SHORT_SINGLE": ("1",),
        "QWEN_SHORT_RANGE": ("48-159",),
        "QWEN_GRAPH_INPUTS": ("1",),
        "QWEN_PACKED_PREFILL": ("1",),
        "QWEN_MTP_WINDOW": ("2048",),
        "QWEN_FIA_ROWS": ("20",),
        "QWEN_FIA_STEP": ("1", "2"),
        "HCCL_DETERMINISTIC": ("strict",),
    }.items():
        if os.getenv(key) not in options:
            p.error(f"Expected S3 setting {key} in {options}")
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
