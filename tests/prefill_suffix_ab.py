"""Synchronized TP4 comparison of eager and captured post-prompt MTP steps.

Run with the regular service flags for the case. Capture is enabled once. All
trials share weights, target and decode graphs. Neither text nor IDs are logged.
"""

import argparse
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from tests import prefill_stream_ab as stream


@dataclass(frozen=True)
class Trial:
    chunk: int
    suffix: int

    def apply(self, m):
        if not hasattr(m, "_suffix_trials"):
            m._suffix_trials = {k: v for k, v in m.graphs.items() if k[0] == "prefill_draft"}
            if not m._suffix_trials:
                raise ValueError("Missing post-prompt draft graphs")
        for key, graph in m._suffix_trials.items():
            if self.suffix:
                m.graphs[key] = graph
            else:
                m.graphs.pop(key, None)


class Audit:
    def __init__(self):
        self.run = stream.observed
        self.reference = None
        self.failed = False

    def observe(self, runner, rows, chunk, n):
        m = runner.model
        orig = m.propose
        events = []
        hits = Counter()

        def record(*args, **kwargs):
            if not kwargs.get("prefill") or kwargs.get("prime_only"):
                return orig(*args, **kwargs)
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            start.record()
            packet = orig(*args, **kwargs)
            stop.record()
            # Keep the full proposal even if the graph storage is replayed.
            events.append((start, stop, tuple(map(tuple, args[2:5])), packet.clone()))
            return packet

        def watch(fn, batch):
            def counted(*args, **kwargs):
                hits[batch] += 1
                return fn(*args, **kwargs)

            return counted

        enabled = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(m, "propose", record))
            for (kind, batch, _), g in m.graphs.items():
                if kind == "prefill_draft":
                    enabled = True
                    stack.enter_context(patch.object(g, "replay", watch(g.replay, batch)))
            outputs, summary = self.run(runner, rows, chunk, n)
        times = [start.elapsed_time(stop) for start, stop, _, _ in events]
        packets = [(key, packet.tolist()) for _, _, key, packet in events]
        if self.reference is None:
            self.reference = (outputs, packets)
        previous, proposals = self.reference
        same = sum(a == b for a, b in zip(outputs, previous, strict=True))
        ok = (
            packets == proposals
            and same == len(rows)
            and bool(events)
            and (not enabled or sum(hits.values()) == len(events))
        )
        self.failed |= not ok
        summary["prefill_suffix"] = {
            "enabled": enabled,
            "calls": len(events),
            "replays_by_batch": dict(hits),
            "proposal_ms": sum(times),
            "first_proposal_ms": times[0] if times else None,
            "same_prefill_rows_and_all_drafts": proposals == packets,
            "matching_outputs": same,
            "passed": ok,
        }
        summary["sync_tok_s"] = 1000 * sum(map(len, outputs)) / summary["synchronized_wall_ms"]
        summary["decode_ms"] = sum(b["ms"] for b in summary["decode_by_batch"].values())
        return outputs, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=("S2", "S3", "S4", "S5"), default="S4")
    p.add_argument("--mtp", type=int, default=7)
    p.add_argument("--chunk", type=int, default=20480)
    p.add_argument("--kv-tokens", type=int, default=196608)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--modes", nargs="+", type=int, choices=(0, 1), default=[0, 1, 0])
    args = p.parse_args()
    if args.limit and args.limit < stream.CASES[args.case].concurrency:
        p.error("Supply a complete first wave")
    if args.modes[0] or 1 not in args.modes:
        p.error("Start with 0 and include 1")
    args.plans = [Trial(args.chunk, mode) for mode in args.modes]
    args.drafts = None
    os.environ["QWEN_GRAPH_PREFILL_SUFFIX"] = "1"
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        audit = Audit()
        with patch.object(stream, "observed", audit.observe):
            stream.measure(args, device)
        flag = torch.tensor([int(audit.failed)], device=device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            raise RuntimeError("Missing replays or mismatching dispatches, drafts or outputs")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
