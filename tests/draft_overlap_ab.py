"""Time the target-to-proposal gap on TP4 without profiler or raw output logging."""

import argparse
import json
import os
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.rollout_ab import cohort, observed
from tests.stream_profile import continuous


class Timeline:
    """Bracket the actual graph enqueues on rank zero's dispatch stream."""

    def __init__(self):
        self.records = []

    @contextmanager
    def collect(self, model, enabled):
        def wrap(graph, key, label):
            def replay():
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                if label == "target":
                    self.records.append({"shape": key})
                if self.records[-1]["shape"] != key:
                    raise AssertionError("Target and draft geometry differ")
                self.records[-1][label] = start, end

            return SimpleNamespace(replay=replay)

        with ExitStack() as stack:
            if enabled:
                for (kind, n, width), g in model.graphs.items():
                    if kind not in ("target", "draft", "early", "refresh") or width != 8:
                        continue
                    key = f"{n}x{width}"
                    stack.enter_context(patch.object(g, "graph", wrap(g.graph, key, kind)))
                    if kind == "early":
                        tail = wrap(g.draft.graph, key, "draft")
                        stack.enter_context(patch.object(g.draft, "graph", tail))
            yield

    def resolve(self):
        totals = defaultdict(lambda: defaultdict(list))
        for rec in self.records:
            tag = rec["shape"] + ("_direct" if "draft" not in rec else "")
            start, target = rec["target"]
            first = rec.get("early") or rec.get("draft") or rec["refresh"]
            last = rec.get("draft", first)
            gap = target.elapsed_time(first[0])
            extra = first[1].elapsed_time(last[0]) if first is not last else 0.0
            group = totals[tag]
            group["target"].append(start.elapsed_time(target))
            group["before_first"].append(gap)
            group["after_prefix"].append(extra)
            group["uncovered"].append(gap + extra)
            group["first_graph"].append(first[0].elapsed_time(first[1]))
            group["post_target"].append(target.elapsed_time(last[1]))
            group["total"].append(start.elapsed_time(last[1]))
        return {
            shape: {
                "calls": len(metrics["total"]),
                **{
                    name: {"mean_ms": mean(values), "median_ms": median(values)}
                    for name, values in metrics.items()
                },
            }
            for shape, metrics in totals.items()
        }


def select(model, early, enabled):
    for key, graph in early.items():
        if enabled:
            model.graphs[key] = graph
        else:
            model.graphs.pop(key, None)


def audit(model, jobs, early):
    """Compare full physical draft cache, guard pages, ragged counts and packets."""
    rows = [3, 1, 0, 2]
    prompts = [torch.tensor([r["prompt"]], device=model.device) for r in jobs[:4]]
    table = torch.zeros_like(model.layout.blocks)
    pages = (max(x.size(1) for x in prompts) + 128 + model.layout.block - 1) // model.layout.block
    if pages * 4 > model.layout.num_blocks or pages > table.size(1):
        raise ValueError("Not enough physical pages for the four-row audit")
    ids = torch.arange(pages * 4, device=model.device, dtype=table.dtype)
    table[:4, :pages].copy_(ids.view(pages, 4).T)
    model.layout.blocks.copy_(table)
    k, v = model.predictor.attn.k, model.predictor.attn.v
    packets = []
    widths = [8, 32, 8, 8] if model.expand else [8] * 4
    for enabled in (False, True):
        select(model, early, enabled)
        r = Runner(model)
        k.fill_(-19)
        v.fill_(23)
        for row, prompt in zip(rows, prompts, strict=True):
            r.prefill([row], prompt, [0])
        for i, width in enumerate(widths):
            active = rows[i:] + rows[:i]
            out = r.decode(active, width=width)
            state = (out, r.positions.copy(), r.counts.copy(), r.last_skipped)
            pending = r.pending[:4].cpu()
            cache = [x.cpu().view(torch.uint8) for x in (k, v)]
            if not enabled:
                packets.append((state, pending, cache))
                continue
            ref, tokens, saved = packets[i]
            bad = [
                state != ref,
                not torch.equal(tokens, pending),
                *[not torch.equal(a, b) for a, b in zip(saved, cache, strict=True)],
            ]
            flags = torch.tensor(bad, dtype=torch.int32, device=model.device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            if flags.any().item():
                raise AssertionError(f"step {i} state,pending,K,V differences {flags.tolist()}")


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    rows = cohort(rows, n, 0, args.limit)
    os.environ["QWEN_DRAFT_OVERLAP"] = "0" if args.gap_only else "1"
    m = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        kv_tokens=147456 if args.case == "S2" else 196608,
        draft=31 if args.case == "S2" else 7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    capture(m, list(range(1, n + 1)))
    early = {k: v for k, v in m.graphs.items() if k[0] == "early"}
    if not args.gap_only:
        if len(early) != n:
            raise AssertionError("Missing early graphs")
        audit(m, rows, early)
    reference = None
    modes = [False] if args.gap_only else [False, True, True, False]
    for enabled in modes:
        select(m, early, enabled)
        runner = Runner(m)
        dispatch = Dispatch(runner)
        dist.barrier()
        bad = torch.zeros(1, device=m.device, dtype=torch.int32)
        if m.rank:
            dispatch.follow()
        else:
            try:
                warm = [
                    {"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True}
                    for r in rows[:n]
                ]
                continuous(runner, warm, 20480, n)
                timeline = Timeline()
                with timeline.collect(m, not args.no_events):
                    outputs, stats = observed(runner, rows, 20480, n)
                if reference is None:
                    reference = outputs
                if outputs != reference:
                    bad.fill_(1)
                print(
                    json.dumps(
                        {
                            "case": args.case,
                            "sha256": digest,
                            "requests": len(rows),
                            "overlap": enabled,
                            "audit": not args.gap_only,
                            "positions": sum(map(len, outputs)),
                            "same_outputs": outputs == reference,
                            "rank0_intervals": timeline.resolve(),
                            "decode_by_batch": stats["decode_by_batch"],
                        }
                    ),
                    flush=True,
                )
            finally:
                dispatch.stop()
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            raise AssertionError("Nonidentical generation")
        torch.npu.synchronize()
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--case", choices=["S2", "S4"], default="S2")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gap-only", action="store_true", help="Works with unmodified 0.1.24")
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()
    import torch_npu  # noqa: F401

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
