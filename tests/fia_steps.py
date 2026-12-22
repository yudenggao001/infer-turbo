"""Compare S1 speculative decoding paths on one TP4 model. No teacher or HTTP.

Install only this file in tests/ and run under the verified S1 environment:
torchrun --standalone --nproc-per-node=4 -m tests.fia_steps \
  --model "$MODEL" --inputs "$INPUTS" --candidate "$PRIOR_S1"
"""

import argparse
import gc
import json
import os
import time
import weakref
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.graphs import DecodeGraph, capture
from qwen_engine.model import Model, Runner
from tests.long_parity import cases

WIDTH = 16
STEPS = (1, 2, 4, 8, 16)


def emit(**info):
    if dist.get_rank() == 0:
        print(json.dumps(info), flush=True)


def barrier():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def measure(fn):
    barrier()
    start = time.perf_counter()
    result = fn()
    torch.npu.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def slowest(device, *values):
    t = torch.tensor(values, device=device, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return [round(v, 3) for v in t.tolist()]


def check_graphs(model, n, step):
    """Check the real task arguments at capture and after the last replay."""
    layers = model.cfg.layer_types.count("full_attention")
    if model.layout.capture is not None or not layers or model.fia_step != step:
        raise RuntimeError("Target capture was not finalized")
    for batch in range(1, n + 1):
        target = model.graphs["target", batch, WIDTH]
        draft = model.graphs["draft", batch, WIDTH]
        b = target.b
        ends = list(range(step, batch * WIDTH + 1, step))
        pad = max(0, model.fia_rows - len(ends))
        ends += [batch * WIDTH] * pad
        visible = [s + col for s in b.starts for col in range(step, WIDTH + 1, step)] + [0] * pad
        if (
            target.inputs is None
            or target.inputs.batch is not b
            or not target.inputs.target
            or target.verification is None
            or b.accepted is None
            or b.fia_step != step
            or b.ids.shape != (batch, WIDTH)
            or len(target.tasks) != layers
            or draft.inputs is None
            or draft.inputs.target
            or len(draft.tasks) != model.mtp_steps
            or getattr(draft.b, "fia_step", 0)
        ):
            raise RuntimeError(f"Unexpected decode graph B={batch}, step={step}")
        for _, _, kw, trim in target.tasks:
            if (
                trim is not None
                or kw["actual_seq_lengths"] != ends
                or kw["actual_seq_lengths_kv"] != visible
                or kw["block_table"] is not b.fia_table
                or kw["block_table"].size(0) != len(ends)
                or kw["sparse_mode"] != (0 if step == 1 else 3)
                or (kw["atten_mask"] is None) != (step == 1)
            ):
                raise RuntimeError(f"Unexpected FIA metadata B={batch}, step={step}")


def release_targets(model, n):
    # No runner or output tensor from the previous pass survives this point.
    refs = [weakref.ref(model.graphs.pop(("target", b, WIDTH))) for b in range(1, n + 1)]
    gc.collect()
    if any(ref() is not None for ref in refs):
        raise RuntimeError("Previous target graph is still referenced")


def switch(model, n, step, stream):
    # measure() drains all streams and all ranks before releasing any graph.
    # No graph captures share pools. Keep the original draft graphs and
    # their update stream. Never reinitialize the SHMEM rings or generations.
    os.environ["QWEN_FIA_STEP"] = str(step)
    model.fia_step = step
    if step == 1:
        capture(model, list(range(1, n + 1)))
    else:
        release_targets(model, n)
        update = model.graphs["draft", n, WIDTH].update
        with torch.npu.stream(stream):
            # Warm only the target on unoccupied scratch slots. Subsequent
            # start=0 prefill overwrites all visible KV and fresh GDN state.
            ids = torch.zeros((n, 1), device=model.device, dtype=torch.long)
            model.forward(Batch(model.layout, ids, list(range(n)), [0] * n))
            for batch in range(n, 0, -1):
                key = ("target", batch, WIDTH)
                model.graphs[key] = DecodeGraph(model, *key, stream, update)
        torch.npu.synchronize()
    check_graphs(model, n, step)


def table_for(model, n, length, tokens):
    layout = model.layout
    block = layout.block
    stride = (length + tokens + block - 1 + 2 * model.draft) // block
    if stride * n > layout.num_blocks or stride > layout.blocks.size(1):
        raise ValueError("Insufficient page capacity")
    table = torch.zeros_like(layout.blocks)
    table[:n, :stride].copy_(
        torch.arange(n * stride, device=model.device, dtype=table.dtype).view(n, stride)
    )
    return table, stride


class Comparison:
    """Own only in-memory reference IDs. Candidate packets are compared online."""

    def __init__(self, n, tokens, reference=None):
        self.tokens = tokens
        self.reference = reference
        self.sequences = [[] for _ in range(n)] if reference is None else None
        self.lengths = [0] * n
        self.first = [None] * n
        self.mismatches = 0
        self.steps = 0
        self.batches = Counter()

    def append(self, rows, packets, *, prefill=False):
        if not prefill:
            self.steps += 1
            self.batches[len(rows)] += 1
        for i, packet in zip(rows, packets, strict=True):
            offset = self.lengths[i]
            real = packet[: self.tokens - offset]
            if not real:
                raise ValueError("Empty accepted packet for a live request")
            if self.reference is None:
                self.sequences[i].extend(real)
            else:
                expected = self.reference[i][offset : offset + len(real)]
                for pos, (value, want) in enumerate(zip(real, expected, strict=True), offset):
                    if value != want:
                        self.mismatches += 1
                        if self.first[i] is None:
                            self.first[i] = {
                                "row": i,
                                "index": pos,
                                "spec_step": self.steps,
                            }
            self.lengths[i] += len(real)

    def decode(self, runner, agree, interval):
        while True:
            active = [i for i, size in enumerate(self.lengths) if size < self.tokens]
            # Verified IDs and packet lengths are TP-global. Stop only at
            # collective checkpoints so a local discrepancy cannot skip HCCL.
            if not active or self.steps % interval == 0:
                agree(bool(self.mismatches), not active)
                if self.mismatches or not active:
                    return
            self.append(active, runner.decode(active))

    def stats(self):
        first = min(
            (p for p in self.first if p is not None),
            key=lambda p: (p["spec_step"], p["index"], p["row"]),
            default=None,
        )
        full = min(self.lengths) == self.tokens
        return {
            "complete": full,
            "matches_step1": None if self.reference is None else full and not self.mismatches,
            "positions": sum(self.lengths),
            "per_row": self.lengths,
            "spec_steps": self.steps,
            "steps_by_batch": dict(self.batches),
            "observed_mismatches": self.mismatches if self.reference is not None else None,
            "first_divergence": first,
            "first_indices": [p["index"] if p else None for p in self.first],
        }


def agree(device, failed, done):
    flags = torch.tensor([int(failed), int(done)], dtype=torch.int32, device=device)
    dist.all_reduce(flags)
    if any(v not in (0, dist.get_world_size()) for v in flags.tolist()):
        raise RuntimeError("Ranks disagree on the comparison state")


def trial(model, prompts, args, reference):
    runner = Runner(model)
    state = Comparison(len(prompts), args.tokens, reference)

    def prefill():
        return [runner.prefill([i], ids, [0])[0] for i, ids in enumerate(prompts)]

    first, prefill_ms = measure(prefill)
    state.append(range(len(prompts)), first, prefill=True)
    _, decode_ms = measure(
        lambda: state.decode(runner, lambda a, b: agree(model.device, a, b), args.check_every)
    )
    return state, prefill_ms, decode_ms


@torch.inference_mode()
def run(args, device):
    selected = cases(args)
    n = len(selected)
    prompts = [torch.tensor([x["prompt"]], device=device) for x, _ in selected]
    if n != args.batch or any(x.shape != (1, 8192) for x in prompts):
        raise ValueError("This comparison requires the original S1 prompts")
    model = Model(
        args.model,
        device=device,
        slots=8,
        max_length=75808,
        kv_tokens=147456,
        draft=15,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if (
        model.expand
        or model.direct
        or model.mtp_steps != 2
        or model.fia_rows != 20
        or not model.align_head
    ):
        raise ValueError("Expected the verified S1 MTP2 + lookup configuration")
    table, stride = table_for(model, n, prompts[0].size(1), args.tokens)
    stream = torch.npu.Stream()
    reference = None
    drafts = None
    results = []
    steps = list(dict.fromkeys((1, *args.steps)))
    emit(
        phase="setup",
        steps=steps,
        tokens=args.tokens,
        batch=n,
        offset=args.offset,
        stride=stride,
        old_alerts=[x["repetitive"] for _, x in selected],
        check_every=args.check_every,
    )
    for step in steps:
        _, capture_ms = measure(lambda step=step: switch(model, n, step, stream))
        current = tuple(id(model.graphs["draft", i, WIDTH]) for i in range(1, n + 1))
        if drafts is not None and drafts != current:
            raise RuntimeError("Draft graph changed between trials")
        drafts = current
        model.layout.blocks.copy_(table)
        state, pre_ms, dec_ms = trial(model, prompts, args, reference)
        check_graphs(model, n, step)
        if not torch.equal(model.layout.blocks.cpu(), table.cpu()):
            raise RuntimeError("Page assignments changed")
        capture_ms, pre_ms, dec_ms, mib = slowest(
            device, capture_ms, pre_ms, dec_ms, torch.npu.memory_allocated() / 2**20
        )
        info = state.stats()
        if step == 1:
            reference = state.sequences
            info["max_token_share"] = [max(Counter(row).values()) / len(row) for row in reference]
        ok = info["complete"] and not info["observed_mismatches"]
        results.append(step if ok else None)
        emit(
            phase="result",
            fia_step=step,
            capture_ms=capture_ms,
            prefill_ms=pre_ms,
            decode_ms=dec_ms,
            alloc_mib=mib,
            **info,
            ms_per_step=round(dec_ms / state.steps, 4) if ok else None,
            decode_tokens_s=round((info["positions"] - n) * 1000 / dec_ms, 3) if ok else None,
        )
    emit(
        phase="summary",
        reference=1,
        equal_steps=[s for s in results[1:] if s],
        rejected_steps=[s for s, result in zip(steps, results, strict=True) if result is None],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "candidate", "inputs"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--batch", type=int, choices=range(1, 9), default=4)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--steps", type=int, nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--check-every", type=int, default=16)
    args = p.parse_args()
    if not 2 <= args.tokens <= 8192 or args.check_every < 1:
        p.error("Expected tokens in [2,8192] and a positive check interval")
    os.environ.update(QWEN_FIA_STEP="1", QWEN_FIA_ROWS="20", QWEN_HEAD_ALIGN="1")
    for name, value in {
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_GRAPH_CHAIN": "1",
        "QWEN_MTP_STEPS": "2",
        "QWEN_SHORT_RANGE": "0",
        "HCCL_DETERMINISTIC": "strict",
    }.items():
        if os.environ.setdefault(name, value) != value:
            p.error(f"S1 expects {name}={value}")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Expected local TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
