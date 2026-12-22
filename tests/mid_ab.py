"""Compare 8/32 with 8/16/32 verification on one TP4 model. Never export token IDs."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.rollout_ab import compare, observed
from tests.stream_profile import continuous


class Counted(Runner):
    """Count actual verified proposals separately from scheduler-truncated output."""

    def reset_stats(self):
        self.reads = 0
        self.by_width = defaultdict(Counter)

    def _read_pending(self, rows):
        self.reads += 1
        return super()._read_pending(rows)

    def decode(self, rows, *, width=None):
        packets = super().decode(rows, width=width)
        counts = self.by_width[self.last_width]
        counts["calls"] += 1
        counts["next_mtp_chains"] += int(not self.last_skipped)
        for row, packet in zip(rows, packets, strict=True):
            accepted = len(packet) - 1
            proposals = self.lookup.lengths[row]
            lead = self.lookup.leads[row]
            if lead:
                counts["mtp_rows"] += 1
                counts["proposed_mtp"] += lead
                counts["accepted_mtp"] += min(lead, accepted)
                counts["tail_rows"] += int(proposals > lead)
                counts["proposed_tail"] += proposals - lead
                counts["accepted_tail"] += max(0, accepted - lead)
            else:
                kind = "row" if self.row_replaced[row] else "direct"
                counts[f"{kind}_rows"] += 1
                counts[f"proposed_{kind}"] += proposals
                counts[f"accepted_{kind}"] += accepted
        return packets


def parse_policy(text):
    minimum, after = map(int, text.split("/"))
    if not (1 <= minimum <= 16 and 0 <= after <= 7):
        raise ValueError("Expected suffix length 1..16 / previous acceptances 0..7")
    return minimum, after


def measure(runner, rows, chunk, concurrency, reference):
    warm = [
        {"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True}
        for r in rows[:concurrency]
    ]
    runner.reset_stats()
    continuous(runner, warm, chunk, concurrency)
    runner.reset_stats()
    outputs, summary = observed(runner, rows, chunk, concurrency)
    parity = compare(outputs, outputs if reference is None else reference)
    batches = summary["decode_by_batch"].values()
    calls = int(sum(s["calls"] for s in batches))
    decode_ms = sum(s["ms"] for s in batches)
    emitted = summary["outputs"]["all"]["emitted"]
    if emitted != parity["positions"] or calls != sum(c["calls"] for c in runner.by_width.values()):
        raise AssertionError("Profiling counters disagree")
    return outputs, {
        "parity": parity,
        "calls": calls,
        "decode_ms": decode_ms,
        "decode_emitted_per_call": sum(s["emitted"] for s in batches) / calls,
        "prefill_ms": summary["prefill"]["ms"],
        "synchronized_wall_ms": summary["synchronized_wall_ms"],
        "mid_leader_copies": runner.reads,
        "by_width": dict(sorted(runner.by_width.items())),
        "decode_by_batch": summary["decode_by_batch"],
    }


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    concurrency = CASES[args.case].concurrency
    if args.limit:
        rows = rows[: args.limit]
    slots = max(2, concurrency)
    kv = args.kv_tokens or (147456 if args.case == "S2" else 98304)
    # Only the width selector changes between runs. Allocate all graphs once.
    # No live requests span a policy change.
    os.environ["QWEN_LOOKUP_MID"] = str(args.policies[0][0])
    os.environ["QWEN_LOOKUP_MID_AFTER"] = "0"
    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        kv_tokens=kv,
        draft=31,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (
        m.direct
        and m.mtp_steps == 7
        and m.fia_rows == 20
        and m.fia_step == 2
        and m.align_head
        and m.decode_widths(concurrency) == (8, 16, 32)
    ):
        raise ValueError("Start from the complete 0.1.22 S2 or S5 MTP7 configuration")
    capture(m, list(range(1, slots + 1)))
    reference = None
    for index, (minimum, after) in enumerate([(0, 0), *args.policies, (0, 0)]):
        m.mid_min, m.mid_after = minimum, after
        runner = Counted(m)
        runner.reset_stats()
        dispatch = Dispatch(runner)
        torch.npu.synchronize()
        dist.barrier()
        failed = True
        try:
            if m.rank:
                dispatch.follow()
            else:
                try:
                    outputs, metrics = measure(runner, rows, args.chunk, concurrency, reference)
                    if reference is None:
                        reference = outputs
                    failed = metrics["parity"]["matching_requests"] != len(rows)
                    print(
                        json.dumps(
                            {
                                "case": args.case,
                                "data_sha256": digest,
                                "requests": len(rows),
                                "concurrency": concurrency,
                                "chunk": args.chunk,
                                "kv_tokens": kv,
                                "index": index,
                                "lookup": [m.direct, m.row_lookup, m.expand_percent, m.post_lead],
                                "mid": [minimum, after],
                                **metrics,
                            }
                        ),
                        flush=True,
                    )
                finally:
                    dispatch.stop()
        finally:
            # All ranks exit together on the first mismatch. No rank can start
            # connecting LocalControl for the next policy after a failed replay.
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
    parser.add_argument("--case", choices=["S5", "S2"], default="S5")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--chunk", type=int, default=20480)
    parser.add_argument(
        "--policies",
        type=parse_policy,
        nargs="+",
        default=[(4, 0), (4, 2)],
        help="minimum suffix length / previous confirmed guesses",
    )
    args = parser.parse_args()
    case = CASES[args.case]
    if args.limit and not case.concurrency <= args.limit <= case.requests:
        parser.error("Supply at least one wave and at most the frozen request count")
    if args.chunk <= 0 or (args.kv_tokens is not None and args.kv_tokens <= 0):
        parser.error("chunk and kv-tokens must be positive")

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
