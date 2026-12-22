"""S1 paired TP4 verification. Keep 8192-token rows live during short checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from tests import long_parity as long
from tests import s3par54 as ab

BATCH, WIDTH, LIMIT = 8, 16, 8192


def reserve(m, rows):
    # Match long_parity for the *full* S1 generation even if only its first
    # 1152 targets will be compared. No change in physical KV assignment.
    stride = (LIMIT * 2 + 127 + 2 * m.draft) // 128
    if len(rows) != BATCH or stride * BATCH > m.layout.num_blocks:
        raise ValueError("Expected eight S1 rows fitting the KV pool")
    m.layout.blocks.zero_()
    table = m.layout.blocks[:BATCH, :stride]
    table.copy_(torch.arange(table.numel(), device=m.device, dtype=table.dtype).reshape_as(table))


def trace(m, rows, tokens):
    reserve(m, rows)
    runner = Runner(m)
    inputs = [torch.tensor([row["prompt"]], device=m.device) for row in rows]
    outputs = long.run_prefill(runner, inputs, 0)
    packets = []
    while min(map(len, outputs)) < tokens:
        # Never shrink the cohort at the diagnostic cutoff. Only the real
        # EOS-ignored request limit can release a slot.
        slots = [i for i, y in enumerate(outputs) if len(y) < LIMIT]
        starts = [runner.positions[i] for i in slots]
        counts = [runner.counts[i] for i in slots]
        accepted = runner.decode(slots)
        props = m.graphs["target", len(slots), WIDTH].verification[1].tolist()
        packets.append(ab.Packet(slots, starts, counts, props, accepted))
        for s, chunk in zip(slots, accepted, strict=True):
            outputs[s].extend(chunk)
    # Check the complete recorded packet sequence before cropping for scoring.
    coords = ab.mapping(rows, [x[:LIMIT] for x in outputs], packets)
    return [x[:tokens] for x in outputs], packets, coords


def process(m, selected, singles, banks, group, args):
    rows = [x for x, _ in selected]
    seq, packets, coords = trace(m, rows, args.tokens)
    ref = ab.teacher(m, rows, seq, singles)
    stats = ab.diff(m, rows, seq, coords, seq, ref, "control")
    if args.tokens == LIMIT:
        stats["http_matches"] = sum(
            hashlib.sha256(json.dumps(x).encode()).hexdigest() == sample["output_sha256"]
            for x, (_, sample) in zip(seq, selected, strict=True)
        )
    ab.emit(m, "original", "control", group, packets=len(packets), **stats)
    for mode in args.modes:
        bank = banks[mode]
        sizes = range(1, BATCH + 1) if mode in args.natural else {len(p.slots) for p in packets}
        missing = sorted(set(sizes) - bank.keys())
        if missing:
            bank.update(ab.capture_bank(m, mode, missing))
        forced = ab.paired(m, rows, seq, packets, bank)
        stats = ab.diff(m, rows, seq, coords, forced, ref, mode)
        changed = sum(
            a != b for x, y in zip(seq, forced, strict=True) for a, b in zip(x, y, strict=True)
        )
        ab.emit(m, "paired", mode, group, changed_from_original=changed, **stats)
        if mode in args.natural:
            with patch.dict(m.graphs, {("target", n, WIDTH): g for n, g in bank.items()}):
                new, repeated, where = trace(m, rows, args.tokens)
            teacher = ref if seq == new else ab.teacher(m, rows, new, singles)
            stats = ab.diff(m, rows, new, where, new, teacher, mode)
            same = sum(x == y for x, y in zip(seq, new, strict=True))
            ab.emit(m, "natural", mode, group, packets=len(repeated), same_as_control=same, **stats)


@torch.inference_mode()
def run(args, device):
    groups = long.slices(args)
    m = Model(
        args.model,
        device=device,
        slots=BATCH,
        max_length=75808,
        kv_tokens=147456,
        draft=15,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (
        m.tp == 4
        and m.layout.pooled
        and m.mtp_steps == 2
        and m.lookup
        and not m.expand
        and m.fia_step == 2
        and m.fia_rows == 20
        and m.p2p is not None
        and 128 in getattr(m, "packed_residual_rows", ())
    ):
        raise ValueError("Expected the S1 MTP2 + lookup, packed residual TP4 environment")
    sizes = list(range(1, BATCH + 1))
    capture(m, sizes)
    singles = {BATCH: long.single(m, BATCH)}
    # Scope S1-specific geometry and KV assignment to this offline check.
    # No service code or production feature flags are modified.
    with patch.object(ab, "W", WIDTH), patch.object(ab.source, "reserve", reserve):
        banks = {k: {} for k in args.modes}
        banks["control"] = ab.capture_bank(m, "control", sizes)
        for i, selected in enumerate(groups, args.offset // BATCH + 1):
            process(m, selected, singles, banks, i, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--offset", type=int, default=32, choices=range(0, 64, BATCH))
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=1152)
    parser.add_argument(
        "--modes", nargs="+", choices=list(ab.MODES), default=["control", "fia1", "unpacked", "p2p"]
    )
    parser.add_argument("--natural", nargs="+", choices=list(ab.MODES), default=[])
    parser.set_defaults(case="S1", batch=BATCH)
    args = parser.parse_args()
    if not 1 <= args.tokens <= LIMIT or not set(args.natural) <= set(args.modes):
        parser.error("Use 1..8192 tokens and select natural passes from --modes")
    for key, expected in (
        ("QWEN_GRAPH_INPUTS", "1"),
        ("QWEN_GRAPH_CHAIN", "1"),
        ("HCCL_DETERMINISTIC", "strict"),
    ):
        if os.getenv(key) != expected:
            parser.error(f"Require {key}={expected}")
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
