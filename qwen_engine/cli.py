"""Rank-zero front end for offline generation and continuous batching."""

import argparse
import os
import time
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer

from .model import Model, Runner


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["generate", "serve"])
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "npu"], default="npu")
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--slots", type=int, default=1)
    p.add_argument(
        "--kv-tokens",
        type=int,
        help="Total paged KV token budget across all live requests (serve only)",
    )
    p.add_argument(
        "--chunk", type=int, default=2048, help="Total prefill tokens per scheduling step"
    )
    p.add_argument(
        "--mtp",
        type=int,
        default=0,
        help="Total draft width. QWEN_MTP_STEPS selects the MTP lead length. "
        "Use QWEN_LOOKUP=1 for lookup only. Remaining positions use request-local suffixes.",
    )
    p.add_argument("--dspark", type=Path, help="Qwen3 DSpark directory with reduced LM head")
    p.add_argument(
        "--dspark-tokens", type=int, default=None, help="Parallel proposal count (default 5)"
    )
    p.add_argument("--gdn", choices=["auto", "infer_ops", "torch"], default="auto")
    p.add_argument("--ssm", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--nd", action="store_true", help="Disable NZ prepacking of INT8 weights")
    p.add_argument(
        "--graph-batches",
        type=int,
        nargs="+",
        default=[],
        help="Capture NPU decode for these exact batch sizes",
    )
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--name", default="qwen36")
    args = p.parse_args()
    if args.dspark is not None:
        if args.mtp or args.dspark_tokens is not None and args.dspark_tokens < 1:
            p.error("--dspark requires positive --dspark-tokens and --mtp 0")
        args.mtp = args.dspark_tokens or 5
    elif args.dspark_tokens is not None:
        p.error("--dspark-tokens requires --dspark")
    if args.kv_tokens is not None and args.command != "serve":
        p.error("--kv-tokens is for the continuous batching server")
    if args.chunk < 1 or args.max_tokens < 1 or not 0 < args.port <= 65535:
        p.error("invalid chunk size, token count or port")
    return args


def generate(runner, tokenizer, args):
    model = runner.model
    tokens = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not tokens or len(tokens) + args.max_tokens > args.max_length:
        raise ValueError("Empty prompt or prompt + output exceeds max-length")
    start = time.perf_counter()
    for i in range(0, len(tokens), args.chunk):
        end = min(i + args.chunk, len(tokens))
        ids = torch.tensor([tokens[i:end]], device=model.device)
        next_ids = torch.tensor([[tokens[end]]], device=model.device) if end < len(tokens) else None
        result = runner.prefill([0], ids, [i], next_ids)
    first = time.perf_counter()
    output = []
    steps = 0
    while True:
        for t in result[0]:
            output.append(t)
            if len(output) == args.max_tokens or (not args.ignore_eos and t in model.cfg.stop_ids):
                if model.rank == 0:
                    print(tokenizer.decode(output))
                    print(
                        f"prompt={len(tokens)} output={len(output)} steps={steps} ttft={first - start:.4f}s total={time.perf_counter() - start:.4f}s"
                    )
                return
        steps += 1
        result = runner.decode([0])


def configure_collectives(args):
    """Set before HCCL initialization. A fixed seed cannot fix reduction order."""
    if args.device != "npu" or not args.mtp or int(os.getenv("WORLD_SIZE", "1")) <= 1:
        return
    mode = os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    if mode.lower() != "strict" and int(os.getenv("RANK", "0")) == 0:
        warnings.warn(
            "Use HCCL_DETERMINISTIC=strict for TP speculation. Explicit "
            f"HCCL_DETERMINISTIC={mode} can change predictions with verification width.",
            RuntimeWarning,
        )


def main():
    args = arguments()
    configure_collectives(args)
    device = args.device
    if device == "npu":
        import torch_npu  # noqa: F401

        device = f"npu:{int(os.getenv('LOCAL_RANK', '0'))}"
        torch.npu.set_device(device)
        torch.npu.config.allow_internal_format = not args.nd
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="hccl" if args.device == "npu" else "gloo")
    try:
        with torch.inference_mode():
            tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
            model = Model(
                args.model,
                device=device,
                slots=args.slots,
                max_length=args.max_length,
                draft=args.mtp,
                dspark=args.dspark,
                dtype=torch.bfloat16 if args.device == "npu" else torch.float32,
                ssm_dtype=torch.bfloat16 if args.ssm == "bf16" else torch.float32,
                gdn_backend=args.gdn,
                nz=not args.nd,
                kv_tokens=args.kv_tokens,
            )
            runner = Runner(model)
            if args.graph_batches:
                from .graphs import capture

                capture(model, args.graph_batches)
            if model.rank == 0:
                print(
                    f"Loaded {len(model.layers)} layers, TP={model.tp}, "
                    f"draft_width={model.draft}, MTP={model.mtp_steps}, "
                    f"lookup_width={model.draft - model.proposal_steps if model.lookup else 0}, "
                    f"DSpark={model.proposal_steps if model.dspark else 0}, device={device}",
                    flush=True,
                )
            if args.command == "generate":
                generate(runner, tokenizer, args)
            else:
                from .server import serve
                from .startup import startup_collection

                startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
                serve(runner, tokenizer, args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
