"""S3: target-graph A/B at the exact same candidate prefixes, no token logging.

No model reload. Candidate lookahead and previous acceptance counts are held
fixed for paired replays. Optional natural passes recompute all acceptances.
"""

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.graphs import DecodeGraph, capture
from qwen_engine.model import Model, Runner
from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus
from tests import s3check29 as source
from tests.long_parity import single

B = source.BATCH
W = 8
MODES = {
    "control": (2, "default"),
    "fia1": (1, "default"),
    "fia4": (4, "default"),
    "unpacked": (2, "unpacked"),
    "p2p": (2, "p2p"),
    "p2p1": (1, "p2p"),
    "hccl": (2, "hccl"),
}


@dataclass(repr=False)
class Packet:
    slots: list
    starts: list
    counts: list
    proposals: list
    accepted: list


def trace(m, rows):
    packets = []

    class Record(Runner):
        def decode(self, slots, *, width=None):
            starts = [self.positions[i] for i in slots]
            counts = [self.counts[i] for i in slots]
            emitted = super().decode(slots, width=width)
            graph = m.graphs["target", len(slots), W]
            if graph.verification is None:
                raise ValueError("Need chained target packets")
            proposals = graph.verification[1].tolist()
            packets.append(Packet(list(slots), starts, counts, proposals, emitted))
            return emitted

    source.reserve(m, rows)
    with patch.object(source, "Runner", Record):
        seq = source.speculate(m, rows)
    return seq, packets


def mapping(rows, seq, packets):
    # A packet with K accepted predictions includes K-1 accepted proposals
    # and the last prediction from the target. EOS/caps can truncate it.
    coords = [[None] * len(x) for x in seq]
    seen = [1] * len(rows)
    prior = [1] * len(rows)
    for k, p in enumerate(packets, 1):
        if p.slots != [i for i, n in enumerate(seen) if n < len(seq[i])]:
            raise ValueError("Speculative cohort changed")
        for r, (s, start, count, ids, out) in enumerate(
            zip(p.slots, p.starts, p.counts, p.proposals, p.accepted, strict=True)
        ):
            pos = seen[s]
            n = min(len(out), len(seq[s]) - pos)
            if (
                start != len(rows[s]["prompt"]) + pos - 1
                or count != prior[s]
                or len(ids) != W
                or not 1 <= len(out) <= W
                or not n
                or seq[s][pos : pos + n] != out[:n]
                or seq[s][pos - 1 : pos + n - 1] != ids[:n]
            ):
                raise ValueError("Inconsistent committed prefix, starts or previous acceptance")
            for col in range(n):
                coords[s][pos + col] = (k, r, col, len(p.slots), start, count, len(out))
            prior[s] = len(out)
            seen[s] += n
    if seen != list(map(len, seq)):
        raise ValueError("Incomplete candidate trace")
    return coords


def prefill(m, rows):
    runner = Runner(m)
    return [
        runner.prefill([s], torch.tensor([x["prompt"]], device=m.device, dtype=torch.long), [0])[0]
        for s, x in enumerate(rows)
    ]


def teacher(m, rows, seq, graphs):
    source.reserve(m, rows)
    ref = prefill(m, rows)
    steps = max(map(len, seq))
    tokens = torch.zeros(steps, m.layout.slots, dtype=torch.long)
    for s, x in enumerate(seq):
        tokens[: len(x), s] = torch.tensor(x)
    tokens = tokens.to(m.device)
    for pos in range(1, steps):
        active = [s for s, x in enumerate(seq) if pos < len(x)]
        g = graphs[len(active)]
        starts = [len(rows[s]["prompt"]) + pos - 1 for s in active]
        b = g.inputs.stage(tokens[pos - 1, :, None], active, starts, [1] * len(active))
        _, pred = g.replay(b)
        for s, v in zip(active, pred.flatten().tolist(), strict=True):
            ref[s].append(v)
    return ref


def paired(m, rows, seq, packets, graphs):
    # Re-evaluate all verified packets using the *recorded* previous GDN
    # cursor. Each stage still writes the same candidate prefix to KV and GDN.
    source.reserve(m, rows)
    out = prefill(m, rows)
    for p in packets:
        g = graphs[len(p.slots)]
        host = torch.zeros(m.layout.slots, W, dtype=torch.long)
        host[p.slots] = torch.tensor(p.proposals, dtype=torch.long)
        b = g.inputs.stage(host.to(m.device), p.slots, p.starts, p.counts)
        _, pred = g.replay(b)
        for s, y, v in zip(p.slots, p.accepted, pred.tolist(), strict=True):
            n = min(len(y), len(seq[s]) - len(out[s]))
            out[s].extend(v[:n])
    return out


def reducer(m, t, kind="default"):
    if kind == "hccl" or m.p2p is None:
        return "hccl"
    if kind == "p2p" or t not in getattr(m, "residual_rows", ()):
        return "p2p"
    if kind == "unpacked" or t not in getattr(m, "packed_residual_rows", ()):
        return "shard"
    return "packed_shard"


def diff(m, rows, seq, coords, actual, ref, mode):
    if not list(map(len, actual)) == list(map(len, seq)) == list(map(len, ref)):
        raise ValueError("Incomplete target replay")
    step, kind = MODES[mode]
    bad = torch.zeros(len(rows), max(map(len, seq)), dtype=torch.int32)
    for s, (a, b) in enumerate(zip(actual, ref, strict=True)):
        bad[s, : len(a)] = torch.tensor(
            [int(x != y) for x, y in zip(a, b, strict=True)], dtype=torch.int32
        )
    if m.tp > 1:
        bad = bad.to(m.device)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        bad = bad.cpu()
    errors = []
    positions = sorted((p, s) for s, p in bad.nonzero().tolist())
    for pos, s in positions[:8]:
        prefix = len(rows[s]["prompt"]) + pos
        record = {"row": s, "generated_before": pos, "prefix_tokens": prefix}
        if pos:
            k, r, col, n, start, count, accepted = coords[s][pos]
            batch = sum(len(x) > pos for x in seq)
            record.update(
                packet=k,
                packet_row=r,
                column=col,
                packet_start=start,
                previous_accepted=count,
                accepted=accepted,
                target_batch=n,
                target_step=step,
                target_logical_rows=max(m.fia_rows, n * W // step),
                target_reduce=reducer(m, n * W, kind),
                single_batch=batch,
                single_step=1,
                single_logical_rows=max(m.fia_rows, batch),
                single_reduce=reducer(m, batch),
            )
        else:
            record.update(prefill=True, target_batch=1, single_batch=1)
        errors.append(record)
    return {
        "positions": sum(map(len, seq)),
        "mismatches": len(positions),
        "matching_requests": len(rows) - len({i for _, i in positions}),
        "first_differences": errors,
    }


@contextmanager
def configure(m, mode):
    step, kind = MODES[mode]
    with (
        patch.object(m, "fia_step", step),
        patch.object(m, "residual_rows", frozenset() if kind == "p2p" else m.residual_rows),
        patch.object(
            m, "packed_residual_rows", frozenset() if kind == "unpacked" else m.packed_residual_rows
        ),
        patch.object(m, "p2p", None if kind == "hccl" else m.p2p),
    ):
        yield


def verify(g, n, step):
    b = g.b
    if (
        g.inputs is None
        or g.verification is None
        or b.ids.shape != (n, W)
        or b.fia_step != step
        or len(g.tasks) != 16
        or b.fia_table.size(0) != max(20, n * W // step)
    ):
        raise ValueError("Unexpected captured S3 target shape")
    for _, _, kw, trim in g.tasks:
        if (
            kw["sparse_mode"] != (0 if step == 1 else 3)
            or trim is not None
            or kw["block_table"] is not b.fia_table
            or kw["actual_seq_lengths"] != b.fia_ends
        ):
            raise ValueError("Unexpected captured S3 attention metadata")


def capture_bank(m, mode, sizes):
    step, _ = MODES[mode]
    if mode == "control":
        graphs = {n: m.graphs["target", n, W] for n in sizes}
    else:
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        graphs = {}
        with configure(m, mode), torch.npu.stream(stream):
            for n in sorted(set(sizes), reverse=True):
                update = m.graphs["target", n, W].update
                graphs[n] = DecodeGraph(m, "target", n, W, stream, update)
        torch.npu.synchronize()
    for n, g in graphs.items():
        verify(g, n, step)
    return graphs


def emit(m, phase, mode, group, **kw):
    if not m.rank:
        print(json.dumps({"phase": phase, "mode": mode, "group": group, **kw}), flush=True)


def process(m, rows, measured, singles, banks, group, args, tokenizer):
    seq, packets = trace(m, rows)
    coords = mapping(rows, seq, packets)
    ref = teacher(m, rows, seq, singles)
    control = diff(m, rows, seq, coords, seq, ref, "control")
    if not m.rank:
        control.update(source.quality(m, rows, seq, measured, tokenizer))
    emit(m, "original", "control", group, packets=len(packets), **control)
    for mode in args.modes:
        sizes = list(range(1, B + 1)) if args.natural else sorted({len(p.slots) for p in packets})
        needed = [n for n in sizes if n not in banks[mode]]
        if needed:
            banks[mode].update(capture_bank(m, mode, needed))
        bank = banks[mode]
        forced = paired(m, rows, seq, packets, bank)
        outcome = diff(m, rows, seq, coords, forced, ref, mode)
        changed = sum(
            x != y for a, b in zip(seq, forced, strict=True) for x, y in zip(a, b, strict=True)
        )
        emit(m, "paired", mode, group, changed_from_original=changed, **outcome)
        if args.natural:
            # Use the original MTP proposal graphs. They are independent of
            # target pointers when QWEN_DRAFT_OVERLAP and lookup are off.
            with patch.dict(m.graphs, {("target", n, W): g for n, g in bank.items()}):
                new, trace2 = trace(m, rows)
            m2 = mapping(rows, new, trace2)
            ref2 = ref if new == seq else teacher(m, rows, new, singles)
            outcome = diff(m, rows, new, m2, new, ref2, mode)
            if not m.rank:
                outcome.update(source.quality(m, rows, new, measured, tokenizer))
            emit(
                m,
                "natural",
                mode,
                group,
                packets=len(trace2),
                same_as_control=sum(a == b for a, b in zip(new, seq, strict=True)),
                **outcome,
            )


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    groups = source.load(args)
    tokenizer = (
        Tokenizer.from_file(str(args.model / "tokenizer.json")) if not dist.get_rank() else None
    )
    m = Model(
        args.model,
        device=device,
        slots=B,
        max_length=75808,
        kv_tokens=196608,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if (
        m.tp != 4
        or m.mtp_steps != 7
        or not m.layout.pooled
        or m.expand
        or m.lookup
        or m.fia_rows != 20
        or m.fia_step != 2
        or m.fia_narrow
        or m.p2p is None
        or not getattr(m, "packed_residual_rows", None)
    ):
        raise ValueError("Use the original S3 MTP7 TP4 settings")
    sizes = list(range(1, B + 1))
    capture(m, sizes)
    if not all(("short", 1, n) in m.graphs for n in range(48, 160)):
        raise ValueError("Missing S3 exact-width prefill graphs")
    if any(
        ("early", n, W) in m.graphs or m.graphs["draft", n, W].bound_target is not None
        for n in sizes
    ):
        raise ValueError("This experiment needs independent target and MTP graphs")
    table = m.layout.blocks
    table.zero_()
    table[:, 0].copy_(torch.arange(B, dtype=table.dtype, device=device))
    singles = {n: single(m, n) for n in reversed(sizes)}
    if any(g.inputs is None or g.b.fia_step != 1 for g in singles.values()):
        raise ValueError("Expected one-query unmasked target graphs")
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), m.rank)
    banks = {mode: {} for mode in args.modes}
    banks["control"] = capture_bank(m, "control", sizes)
    with dispatch_cpus(m):
        for i, (rows, measured) in enumerate(groups, args.start + 1):
            process(m, rows, measured, singles, banks, i, args, tokenizer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--start", type=int, default=5, help="Zero-based first cohort, default 5 selects group 6"
    )
    p.add_argument("--groups", type=int, default=1, choices=range(1, source.GROUPS + 1))
    p.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=["control", "fia1", "fia4", "unpacked", "p2p"],
    )
    p.add_argument(
        "--natural", action="store_true", help="Also re-run natural MTP after each forced replay"
    )
    args = p.parse_args()
    expected = {
        "QWEN_SHORT_RANGE": "48-159",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_GRAPH_CHAIN": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_MTP_WINDOW": "2048",
        "QWEN_FIA_ROWS": "20",
        "QWEN_FIA_STEP": "2",
        "HCCL_DETERMINISTIC": "strict",
        "QWEN_DRAFT_OVERLAP": "0",
    }
    for name, val in expected.items():
        if os.getenv(name, "0") != val:
            p.error("Expected S3 setting " + name + "=" + val)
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
