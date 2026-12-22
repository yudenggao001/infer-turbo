"""Measure prefill choices together with downstream greedy decode on fixed inputs."""

import argparse
import gc
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs, score_round
from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.rollout_ab import observed
from tests.stream_profile import continuous


@dataclass(frozen=True)
class Plan:
    chunk: int
    window: int
    first: int
    parallel: int
    fused_qk: int
    stride: int = 0
    wave: int = 0
    three_min: int = 0
    burst: int = 0

    @staticmethod
    def parse(text):
        fields = list(map(int, text.split("/")))
        if len(fields) not in (5, 7, 9):
            raise ValueError(
                "Expected chunk/window/first/parallel/fused_qk[/stride/wave[/three_min/burst]]"
            )
        p = Plan(*fields)
        if (
            not 4096 <= p.chunk <= 32768
            or p.chunk % 128
            or not 0 <= p.window <= p.chunk
            or p.window % 256
        ):
            raise ValueError("Invalid block boundaries")
        if p.first < 0 or p.parallel not in (0, 1) or p.fused_qk not in (0, 1):
            raise ValueError("Invalid preset")
        if p.stride and (not 4096 <= p.stride <= 10240 or p.stride % 128):
            raise ValueError("Bad singleton slice")
        if p.wave not in (0, 1):
            raise ValueError("Bad schedule")
        if p.three_min and not 9216 <= p.three_min <= 29952:
            raise ValueError("Invalid three-way threshold")
        if p.burst < 0:
            raise ValueError("Negative decode burst")
        return p

    def apply(self, m):
        if self.parallel and not hasattr(m, "rs_gather"):
            raise ValueError("Load with QWEN_RS_PARALLEL=1")
        m.rs_three_min = self.three_min
        os.environ["QWEN_DECODE_BURST"] = str(self.burst)
        m.rs_window = self.window
        m.rs_slice = self.stride
        m.rs_order = "wave" if self.wave else "stagger"
        m.rs_parallel = bool(self.parallel)
        os.environ["QWEN_DECODE_FIRST_MIN_TOKENS"] = str(self.first)
        heads = [layer.attn.fused_qk for layer in m.layers if getattr(layer.attn, "fused_qk", None)]
        if len(heads) != 16:
            raise ValueError("Use QWEN_QK_ROPE=decode on a 64-layer hybrid model")
        for op in heads:
            op.prefill = bool(self.fused_qk)


def quality(name, rows, outputs, tokenizer):
    ids = [{"ids": seq, "text": ""} for seq in outputs]
    result = score_round(CASES[name], rows, ids, 0, tokenizer)["samples"]
    return {
        "score_pct": 100 * mean(s["score"] for s in result) if not CASES[name].output_len else None,
        "alerts": sum(s["repetitive"] for s in result),
        "capped": sum(len(o) == r["max_tokens"] for o, r in zip(outputs, rows, strict=True)),
    }


def parse_draft(text):
    steps, window = map(int, text.split("/"))
    if steps not in range(1, 8) or window < 256 or window % 128:
        raise ValueError("Use MTP steps 1..7 and a paged context")
    return steps, window


def combinations(args):
    if not args.drafts:
        yield from ((p, None) for p in args.plans)
        return
    if args.mtp != 7 or len(args.plans) != 1 or args.case != "S4":
        raise ValueError("A draft sweep needs a single S4 prefill plan at --mtp 7")
    for draft in args.drafts:
        yield args.plans[0], draft


def recapture(m, steps, window, n):
    if m.expand or m.draft != 7 or not m.trim_history or window > m.max_length:
        raise ValueError("Need a static width-8 target and windowed draft history")
    torch.npu.synchronize()
    dist.barrier()
    m.graphs.clear()
    gc.collect()
    m.draft_window = DraftWindow(m.layout, window)
    m.mtp_steps, m.lookup = steps, steps < m.draft
    os.environ["QWEN_MTP_STEPS"] = str(steps)
    capture(m, list(range(1, n + 1)))


@torch.inference_mode()
def measure(args, device):
    digest, rows = read_inputs(args.inputs, args.case)
    if args.limit:
        rows = rows[: args.limit]
    n = CASES[args.case].concurrency
    m = Model(
        args.model,
        device=device,
        slots=max(n, 2),
        max_length=75808,
        kv_tokens=args.kv_tokens,
        draft=args.mtp,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if m.rs_prefill != "1":
        raise ValueError("Use overlapped RS prefill")
    tokenizer = None
    if not m.rank and not CASES[args.case].output_len:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if not args.drafts:
        capture(m, list(range(1, max(n, 2) + 1)))
    ref = None
    for cfg, draft in combinations(args):
        cfg.apply(m)
        if draft:
            recapture(m, *draft, n)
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
                continuous(runner, warm, cfg.chunk, n)
                outputs, stats = observed(runner, rows, cfg.chunk, n)
                if ref is None:
                    ref = outputs
                metrics = quality(args.case, rows, outputs, tokenizer)
                result = {
                    "case": args.case,
                    "data_sha256": digest,
                    "plan": asdict(cfg),
                    "mtp": args.mtp,
                    "draft_steps": m.mtp_steps,
                    "draft_window": m.draft_window.tokens if m.draft_window else None,
                    "requests": len(rows),
                    "matching_first": sum(a == b for a, b in zip(outputs, ref, strict=True)),
                    **metrics,
                    "summary": stats,
                }
                print(json.dumps(result), flush=True)
            finally:
                dispatch.stop()
        del runner, dispatch
        torch.npu.synchronize()
        dist.barrier()


def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2", "S4", "S5"], required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--drafts", nargs="+", type=parse_draft)
    p.add_argument("--plans", nargs="+", type=Plan.parse, required=True)
    p.add_argument("--mtp", type=int, choices=[7, 31], default=7)
    p.add_argument("--kv-tokens", type=int, default=196608)
    args = p.parse_args()
    if args.limit and args.limit < CASES[args.case].concurrency:
        p.error("Supply at least one wave")
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        measure(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
