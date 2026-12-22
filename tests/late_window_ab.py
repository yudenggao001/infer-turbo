"""Compare MTP draft attention windows with unchanged width-8 target graphs."""

import argparse
import gc
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import DecodeGraph, capture_prefill_suffix
from tests import prefill_stream_ab as stream
from tests import stream_profile


@dataclass(frozen=True)
class Trial:
    window: int
    late: str = "0"
    chunk: int = 20480

    @staticmethod
    def parse(text):
        fields = list(map(int, text.split("/")))
        if len(fields) not in (1, 3):
            raise ValueError("Use window or window/early_steps/late_window")
        w = fields[0]
        if w < 256 or w % 128:
            raise ValueError("Use whole 128-token pages")
        if len(fields) == 1:
            return Trial(w)
        _, after, end = fields
        if not (1 <= after < 7 and 256 <= end < w and not end % 128):
            raise ValueError("Need a shorter second window and at least one late step")
        return Trial(w, f"{after}/{end}")

    def apply(self, m):
        if (
            m.expand
            or m.lookup
            or m.draft != 7
            or m.mtp_steps != 7
            or not m.trim_history
            or self.window > m.max_length
            or any(k[0] == "prime" for k in m.graphs)
        ):
            raise ValueError("Use static MTP7, trimmed history and no singleton prompt graph")
        old = m.draft_window
        prev = f"{old.after}/{old.short.tokens}" if old.short is not None else "0"
        if (old.tokens, prev) == (self.window, self.late):
            return
        # Reuse every target graph, weight, slot and scheduler setting. Only
        # replace draft readers after draining both compute and update streams.
        torch.npu.synchronize()
        dist.barrier()
        for key in list(m.graphs):
            if key[0] in ("draft", "prefill_draft"):
                del m.graphs[key]
        gc.collect()
        m.draft_window = DraftWindow(m.layout, self.window, late=self.late, steps=m.mtp_steps)
        batches = sorted((k[1] for k in m.graphs if k[0] == "target"), reverse=True)
        if not batches:
            raise RuntimeError("Missing target graphs")
        # No request survives a trial boundary. Use distinct scratch pages
        # for capture on all ranks, as in the model constructor.
        blocks = m.layout.blocks
        blocks.zero_()
        blocks[:, 0] = torch.arange(m.layout.slots, device=m.device, dtype=blocks.dtype)
        run, update = torch.npu.Stream(), torch.npu.Stream()
        torch.npu.synchronize()
        with torch.npu.stream(run):
            for n in batches:
                key = ("draft", n, 8)
                m.graphs[key] = DecodeGraph(m, *key, run, update)
            capture_prefill_suffix(m, batches, run, update)
        torch.npu.synchronize()
        dist.barrier()


def compare(reference, current):
    groups = {"unchanged_prefill": Counter(), "changed_prefill": Counter()}
    for (prior, expected), (path, out) in zip(reference, current, strict=True):
        group = groups["unchanged_prefill" if path == prior else "changed_prefill"]
        group["requests"] += 1
        group["first_token_matches"] += int(expected[0] == out[0])
        group["all_outputs_match"] += int(expected == out)
    return groups


class Audit:
    def __init__(self, waves):
        self.waves = waves
        self.reference = None
        self.failed = False
        self.run = stream.observed

    def observe(self, runner, rows, chunk, n):
        positions = {id(row["prompt"]): i for i, row in enumerate(rows)}
        paths = [[] for _ in rows]
        counts = [0] * len(rows)
        lengths = Counter()
        step = stream_profile.StreamStats.step
        waves = self.waves

        def admit(scheduler, **kwargs):
            if not waves or not scheduler.live:
                return step(scheduler, **kwargs)
            # Diagnostic only. The next group must wait for this entire wave
            # to leave. Arrival-latency statistics then include queueing.
            slots = scheduler.slots
            try:
                scheduler.slots = 0
                return step(scheduler, **kwargs)
            finally:
                scheduler.slots = slots

        class Timed(stream_profile.SyncDispatch):
            def index(self, slots):
                return tuple(positions[id(self.stats.live[r].prompt)] for r in slots)

            def prefill(self, slots, starts, ids, more):
                jobs = self.index(slots)
                sizes = tuple(len(x) - int(more) for x in ids)
                group = (jobs, tuple(slots), tuple(starts), sizes, more)
                for j, pos in enumerate(jobs):
                    paths[pos].append((group, j))
                return super().prefill(slots, starts, ids, more)

            def decode(self, slots):
                jobs = self.index(slots)
                packets = super().decode(slots)
                for j, packet in zip(jobs, packets, strict=True):
                    lengths[len(packet)] += 1
                    counts[j] += 1
                return packets

        with (
            patch.object(stream_profile, "SyncDispatch", Timed),
            patch.object(stream_profile.StreamStats, "step", admit),
        ):
            outputs, summary = self.run(runner, rows, chunk, n)
        current = list(zip(paths, outputs, strict=True))
        if self.reference is None:
            self.reference = current
        groups = compare(self.reference, current)
        exact = groups["unchanged_prefill"]
        passed = (
            all(paths)
            and exact["requests"] == exact["all_outputs_match"]
            and (not waves or not groups["changed_prefill"]["requests"])
        )
        self.failed |= not passed
        d = summary["decode_by_batch"].values()
        calls = sum(int(x["calls"]) for x in d)
        verified = sum(int(x["verified"]) for x in d)
        emitted = sum(int(x["emitted"]) for x in d)
        summary["sync_tok_s"] = 1000 * sum(map(len, outputs)) / summary["synchronized_wall_ms"]
        summary["decode_ms"] = sum(x["ms"] for x in d)
        summary["draft_audit"] = {
            "waves": waves,
            "vs_first": groups,
            "same_shape_check_passed": passed,
            "calls": calls,
            "row_calls": sum(counts),
            "slowest_request_calls": max(counts),
            "verified_packet_lengths": dict(lengths),
            "verified_before_stop": verified,
            "emitted_after_stop": emitted,
            "accepted_before_stop": [
                sum(v for n, v in lengths.items() if n > i) for i in range(1, 8)
            ],
            "emitted_per_row_call": emitted / max(1, sum(counts)),
            "ms_per_call": summary["decode_ms"] / max(1, calls),
        }
        return outputs, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--kv-tokens", type=int, default=196608)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--waves", action="store_true", help="Fixed-wave sensitivity check only")
    p.add_argument(
        "--windows",
        nargs="+",
        type=Trial.parse,
        default=[Trial(2048), Trial(4096), Trial(8192), Trial(8192, "2/2048"), Trial(2048)],
    )
    args = p.parse_args()
    args.case, args.mtp, args.drafts = "S4", 7, None
    if args.limit and args.limit < stream.CASES[args.case].concurrency:
        p.error("Need a complete first wave")
    if args.windows[0] != Trial(2048):
        p.error("Start with 2048")
    args.plans = args.windows
    os.environ["QWEN_MTP_WINDOW"] = "2048"
    os.environ["QWEN_MTP_LATE_WINDOW"] = "0"
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        audit = Audit(args.waves)
        with patch.object(stream, "observed", audit.observe):
            stream.measure(args, device)
        bad = torch.tensor([int(audit.failed)], device=device, dtype=torch.int32)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise RuntimeError("Unchanged target prefill diverged, or wave partition changed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
