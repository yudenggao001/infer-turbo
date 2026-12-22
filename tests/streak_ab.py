"""TP4 S2 comparison of static and confirmed-history expansion. Never export token IDs."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model
from qwen_engine.scheduler import Dispatch
from tests.mid_ab import Counted, measure


class Votes(Counted):
    def reset_stats(self):
        super().reset_stats()
        self.votes = defaultdict(Counter)

    def decode_width(self, rows):
        width = super().decode_width(rows)
        # Audit both control and candidate with the same host-only counters.
        # Under TP4 this method is called only on the dispatching rank.
        n = len(rows)
        stats = self.votes[n]
        hits = sum(
            self.direct_pending[r] or self.lookup.matches(r, self.model.row_lookup) for r in rows
        )
        static = n <= self.model.expand_batch and hits >= max(
            1, (n * self.model.expand_percent + 99) // 100
        )
        wide = width == self.model.draft + 1
        stats["calls"] += 1
        stats["static_eligible"] += int(static)
        stats["wide"] += int(wide)
        stats["mixed_wide"] += int(wide and hits < n)
        stats["suppressed"] += int(static and not wide)
        stats["extra_target_positions"] += n * (width - self.model.mtp_steps - 1)
        return width


def policy(text):
    pct, streak = map(int, text.split("/"))
    if not 0 <= pct <= 100 or not 0 <= streak <= 31:
        raise ValueError("Expected expansion percent 0..100 / confirmed draft count 0..31")
    return pct, streak


@torch.inference_mode()
def run(args, device):
    digest, all_rows = read_inputs(args.inputs, "S2")
    rows = all_rows[args.offset : args.offset + args.limit]
    n = CASES["S2"].concurrency
    model = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        kv_tokens=147456,
        draft=31,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (
        model.direct
        and model.row_lookup
        and model.mtp_steps == 7
        and not model.post_lead
        and model.fia_rows == 20
        and model.fia_step == 2
        and model.align_head
        and model.decode_widths(n) == (8, 32)
    ):
        raise ValueError("Use the S2 7/31 configuration with QWEN_LOOKUP_ROW and no mid policy")
    capture(model, list(range(1, n + 1)))
    control = (model.expand_percent, 0)
    reference = None
    for index, (pct, streak) in enumerate([control, *args.policies, control]):
        model.expand_percent, model.lookup_streak = pct, streak
        runner = Votes(model)
        runner.reset_stats()
        dispatch = Dispatch(runner)
        torch.npu.synchronize()
        dist.barrier()
        failed = True
        try:
            if model.rank:
                dispatch.follow()
            else:
                try:
                    outputs, metrics = measure(runner, rows, args.chunk, n, reference)
                    if reference is None:
                        reference = outputs
                    failed = metrics["parity"]["matching_requests"] != len(rows)
                    print(
                        json.dumps(
                            {
                                "case": "S2",
                                "data_sha256": digest,
                                "requests": len(rows),
                                "offset": args.offset,
                                "concurrency": n,
                                "chunk": args.chunk,
                                "index": index,
                                "direct": model.direct,
                                "row": model.row_lookup,
                                "percent": pct,
                                "streak": streak,
                                "votes_by_batch": dict(sorted(runner.votes.items())),
                                **metrics,
                            }
                        ),
                        flush=True,
                    )
                finally:
                    dispatch.stop()
        finally:
            status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
            dist.broadcast(status, 0)
        if status.item():
            raise AssertionError("Incomplete or differing position(s) in TP4 A/B")
        del dispatch, runner
        torch.npu.synchronize()
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=20480)
    parser.add_argument(
        "--policies",
        nargs="+",
        type=policy,
        default=[(75, 0), (50, 7), (50, 14)],
        help="expansion percent / fully confirmed history guesses",
    )
    args = parser.parse_args()
    case = CASES["S2"]
    if not args.limit:
        args.limit = case.requests - args.offset
    if args.offset < 0 or not case.concurrency <= args.limit <= case.requests - args.offset:
        parser.error("Specify a valid S2 interval containing at least one wave")
    if args.chunk <= 0:
        parser.error("Chunk must be positive")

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
