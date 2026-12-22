"""Inspect exact and grouped S3 prefill independently from speculative decoding.

Run on an idle TP4 process. No timings are meaningful while caches are
poisoned and full prompt hidden tensors are copied to host. Only aggregate
statistics are printed. Holding the output prefix fixed across conditions
isolates changes in the target from changes in MTP proposals.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Batch
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from qwen_engine.startup import dispatch_cpus, startup_collection, worker_cpus
from tests.long_parity import single
from tests.s3check29 import BATCH, GROUPS, LIMIT, load, quality, reserve

# Both controls use different cache contents, including unused positions.
# The second pair replay checks the natural pair prefix in addition to isolating
# stale-cache sensitivity under an identical forced prefix.
CONTROL = ("repeat_single", "repeat_group", "eager_vs_graph")
FIELDS = (
    "prompt_words",
    "tail_words",
    "first",
    "next",
    "next_words",
)


def plans(rows, width):
    if not 1 <= width <= len(rows):
        raise ValueError("Invalid prefill width")
    return [list(range(i, min(i + width, len(rows)))) for i in range(0, len(rows), width)]


def classify(lengths, indices):
    lens = [lengths[i] for i in indices]
    if len(lens) == 1:
        shape = "singleton"
    elif len(set(lens)) > 1:
        shape = "packed"
    else:
        shape = "rectangular"
    return f"{shape}_{'p2p' if sum(lens) <= 160 else 'hccl'}"


def schedule(lengths, indices):
    """Use the same rectangular-or-flat decision as Dispatch.prefill."""
    sizes = [lengths[i] for i in indices]
    return sizes if len(set(sizes)) > 1 else None


def prefill_batches(model, rows, plan, *, use_graph=True):
    lengths = [len(row["prompt"]) for row in rows]
    tails = [None] * len(rows)
    first = [None] * len(rows)
    for indices in plan:
        sizes = schedule(lengths, indices)
        original = [rows[i]["prompt"] for i in indices]
        payload = original if sizes is None else [[k for seq in original for k in seq]]
        ids = torch.tensor(payload, dtype=torch.long, device=model.device)
        b = Batch(model.layout, ids, indices, [0] * len(indices), prefill=True, lengths=sizes)
        graph = (
            model.graphs.get(("short", 1, ids.size(1))) if use_graph and len(indices) == 1 else None
        )
        h = model.forward(b) if graph is None else graph.replay(b)
        if sizes is not None:
            end = torch.tensor([n - 1 for n in b.cumulative], device=model.device, dtype=torch.long)
            last = h[0].index_select(0, end).unsqueeze(1)
        else:
            last = h[:, -1:]
        ids = model.top1(last).flatten().tolist()
        raw = h.contiguous().cpu().view(torch.int16)
        parts = raw.unbind(0) if sizes is None else raw[0].split(sizes)
        for i, words, token in zip(indices, parts, ids, strict=True):
            tails[i] = words
            first[i] = token
    if any(z is None for z in tails) or any(t is None for t in first):
        raise ValueError("Incomplete prefill")
    return tails, first


def seed(model, rows, value):
    # reserve() allocates in ascending page order from a new PagePool. Touch
    # all its reserved pages, including slack and all draft positions.
    layout = model.layout
    n = sum(
        (len(row["prompt"]) + row["max_tokens"] + 2 * layout.draft + layout.block - 1)
        // layout.block
        for row in rows
    )
    if n > layout.num_blocks:
        raise ValueError("Physical reservation exceeds capacity")
    for layer in [*model.layers, model.predictor]:
        attn = layer.attn
        if hasattr(attn, "k"):
            attn.k[:n].fill_(value)
            attn.v[:n].fill_(value)
        else:
            attn.history.fill_(value)
            attn.state.fill_(value)
    torch.npu.synchronize()


def target(model, rows, plan, teacher, graph, value, *, eager=False, hccl=False):
    """Fresh target only. Identical Bx1 decode graph and inputs for every mode."""
    if hccl and not eager:
        raise ValueError("Captured P2P graphs cannot be switched at replay")
    seed(model, rows, value)
    with patch.object(model, "p2p_prefill", False) if hccl else nullcontext():
        prompt, first = prefill_batches(model, rows, plan, use_graph=not eager)
    active = list(range(len(rows)))
    lengths = [len(row["prompt"]) for row in rows]
    bad = []
    tokens = []
    # teacher is [depth,B]. Never advance a completed sequence.
    for pos in range(teacher.size(0) - 1):
        b = graph.inputs.stage(
            teacher[pos, :, None], active, [s + pos for s in lengths], [1] * len(rows)
        )
        h, pred = graph.replay(b)
        tokens.append(pred.flatten().tolist())
        bad.append(h.contiguous().cpu().view(torch.int16).reshape(len(rows), -1))
    return prompt, torch.tensor([first, *tokens]).T.contiguous(), torch.stack(bad, 1)


def differences(a, b):
    aa, ta, ha = a
    ab, tb, hb = b
    if ta.shape != tb.shape or ha.shape != hb.shape or len(aa) != len(ab):
        raise ValueError("Different replay shape")
    out = []
    for i, (x, y) in enumerate(zip(aa, ab, strict=True)):
        if x.shape != y.shape:
            raise ValueError("Different prompt length")
        changed = x != y
        out.append(
            [
                int(changed.sum()),
                int(changed[-1].sum()),
                int(ta[i, 0] != tb[i, 0]),
                int((ta[i, 1:] != tb[i, 1:]).sum()),
                int((ha[i] != hb[i]).sum()),
            ]
        )
    return torch.tensor(out, dtype=torch.int32)


def aggregate(diff, labels, depth):
    report = defaultdict(Counter)
    for label, row in zip(labels, diff.tolist(), strict=True):
        for name in ("all", label):
            c = report[name]
            c.update(requests=1, positions=depth)
            for key, count in zip(FIELDS, row, strict=True):
                c[key + "_changed_requests"] += int(count > 0)
                c[key + "_diff"] += count
    return dict(report)


def natural(dispatch, rows, plan):
    """Freeze admissions, exact EOS and per-row cap. No replacement slots."""
    tokens = [[] for _ in rows]
    stops = dispatch.model.cfg.stop_ids

    def append(i, packet):
        if not packet:
            raise ValueError("No live progress")
        for t in packet:
            tokens[i].append(t)
            if t in stops or len(tokens[i]) == rows[i]["max_tokens"]:
                return False
        return True

    active = []
    for indices in plan:
        result = dispatch.prefill(
            indices, [0] * len(indices), [rows[i]["prompt"] for i in indices], False
        )
        for i, first in zip(indices, result, strict=True):
            if append(i, first):
                active.append(i)
    while active:
        packets = dispatch.decode(active)
        active = [i for i, seq in zip(active, packets, strict=True) if append(i, seq)]
    return tokens


def produce(model, rows, plan):
    seed(model, rows, 0.125)
    dispatch = Dispatch(Runner(model))
    packet = torch.zeros((len(rows), LIMIT + 1), device=model.device, dtype=torch.int32)
    if model.rank:
        dispatch.follow()
    else:
        try:
            output = natural(dispatch, rows, plan)
            packet.copy_(
                torch.tensor(
                    [[len(row), *row, *([0] * (LIMIT - len(row)))] for row in output],
                    dtype=torch.int32,
                )
            )
        finally:
            dispatch.stop()
    dist.broadcast(packet, 0)
    seq = [y[:n] for n, *y in packet.tolist()]
    for r, y in zip(rows, seq, strict=True):
        if (
            not 1 <= len(y) <= r["max_tokens"]
            or min(y) < 0
            or max(y) >= model.cfg.vocab_size
            or any(t in model.cfg.stop_ids for t in y[:-1])
            or len(y) < r["max_tokens"]
            and y[-1] not in model.cfg.stop_ids
        ):
            raise ValueError("Generated invalid stop boundary")
    return seq


def lengths(a, b):
    result = Counter()
    for x, y in zip(a, b, strict=True):
        result.update(
            requests=1,
            same_output=int(x == y),
            same_length=int(len(x) == len(y)),
            single_tokens=len(x),
            group_tokens=len(y),
            single_over_1k=int(len(x) > 1024),
            group_over_1k=int(len(y) > 1024),
            shorter=int(len(y) < len(x)),
            longer=int(len(y) > len(x)),
            extra_tokens=max(len(y) - len(x), 0),
            fewer_tokens=max(len(x) - len(y), 0),
        )
    return result


def by_shape(a, b, labels):
    report = {}
    for label in ("all", *sorted(set(labels))):
        indices = [i for i, k in enumerate(labels) if label == "all" or k == label]
        report[label] = lengths([a[i] for i in indices], [b[i] for i in indices])
    return report


def group(model, rows, measured, args, tokenizer, graph):
    reserve(model, rows)
    one, many = plans(rows, 1), plans(rows, args.width)
    lens = [len(r["prompt"]) for r in rows]
    labels = [classify(lens, idx) for idx in many for _ in idx]
    a, b = produce(model, rows, one), produce(model, rows, many)
    depth = min(args.depth, min(map(len, a)), min(map(len, b)))
    if depth < 2:
        raise ValueError("Need a nontrivial teacher prefix on every row")
    common = torch.tensor(
        [y[:depth] for y in a], dtype=torch.long, device=model.device
    ).T.contiguous()
    alternate = torch.tensor(
        [y[:depth] for y in b], dtype=torch.long, device=model.device
    ).T.contiguous()

    result = {}
    exact = target(model, rows, one, common, graph, 0.125)
    repeat = target(model, rows, one, common, graph, -0.125)
    result["repeat_single"] = differences(exact, repeat)
    eager = target(model, rows, one, common, graph, 0.125, eager=True)
    result["eager_vs_graph"] = differences(eager, exact)
    hccl = target(model, rows, one, common, graph, 0.125, eager=True, hccl=True)
    result["hccl_vs_eager"] = differences(hccl, eager)
    combined = target(model, rows, many, common, graph, 0.125)
    result["group_vs_graph"] = differences(combined, exact)
    result["group_vs_hccl"] = differences(combined, hccl)
    second = target(model, rows, many, common, graph, -0.125)
    result["repeat_group"] = differences(combined, second)

    # Speculation against each arm's own forced prefix. Never compare a
    # shifted speculative answer to predictions on the other arm's prefix.
    own = (
        combined
        if torch.equal(common.cpu(), alternate.cpu())
        else target(model, rows, many, alternate, graph, 0.125)
    )
    bad = torch.stack([exact[1] != common.T.cpu(), own[1] != alternate.T.cpu()]).to(
        model.device, torch.int32
    )
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    errors = bad.cpu()
    data = torch.stack(list(result.values())).to(model.device)
    dist.all_reduce(data, op=dist.ReduceOp.MAX)
    data = data.cpu()
    summary = {
        "requests": len(rows),
        "positions": depth * len(rows),
        "single_teacher_mismatches": int(errors[0].sum()),
        "group_teacher_mismatches": int(errors[1].sum()),
        "short_graphs": sum(("short", 1, n) in model.graphs for n in lens),
    }
    detail = {k: aggregate(v, labels, depth) for k, v in zip(result, data, strict=True)}
    failed = bool(errors.any()) or any(
        detail[k]["all"][field + "_diff"] for k in CONTROL for field in FIELDS
    )
    if not model.rank:
        summary.update(
            {
                "controls_ok": not failed,
                "changes": by_shape(a, b, labels),
                "single": quality(model, rows, a, measured, tokenizer),
                "grouped": quality(model, rows, b, measured, tokenizer),
                "comparisons": detail,
            }
        )
    return summary, failed


def merge(summaries):
    totals = Counter()
    length_stats = defaultdict(Counter)
    counts = defaultdict(lambda: defaultdict(Counter))
    quality_stats = defaultdict(Counter)
    for r in summaries:
        totals.update({k: v for k, v in r.items() if type(v) is int})
        for k in ("single", "grouped"):
            quality_stats[k].update(r[k])
        for name, stats in r["changes"].items():
            length_stats[name].update(stats)
        for cond, labels in r["comparisons"].items():
            for label, stats in labels.items():
                counts[cond][label].update(stats)
    return {
        **totals,
        "controls_ok": all(r["controls_ok"] for r in summaries),
        "changes": length_stats,
        **quality_stats,
        "comparisons": counts,
    }


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    groups = load(args)
    tokenizer = (
        Tokenizer.from_file(str(args.model / "tokenizer.json")) if not dist.get_rank() else None
    )
    model = Model(
        args.model,
        device=device,
        slots=BATCH,
        max_length=75808,
        kv_tokens=196608,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if (
        model.tp != 4
        or model.mtp_steps != 7
        or not model.layout.pooled
        or model.expand
        or not model.p2p_prefill
    ):
        raise ValueError("Expected S3, TP4, MTP7, P2P prefill and paged KV")
    batches = list(range(1, BATCH + 1))
    capture(model, batches)
    if not all(("short", 1, n) in model.graphs for n in range(48, 160)):
        raise ValueError("Missing short graphs")
    table = model.layout.blocks
    table.zero_()
    table[:, 0].copy_(torch.arange(BATCH, dtype=table.dtype, device=device))
    graph = single(model, BATCH)
    if graph.inputs is None:
        raise ValueError("Need graph input staging")
    startup_collection(os.getenv("QWEN_GC_STARTUP", "off"), model.rank)
    reports = []
    failed = False
    with dispatch_cpus(model):
        for number, (rows, measured) in enumerate(groups, args.start + 1):
            stats, invalid = group(model, rows, measured, args, tokenizer, graph)
            reports.append(stats)
            failed |= invalid
            if not model.rank:
                print(
                    json.dumps(
                        {
                            "phase": "cohort",
                            "cohort": number,
                            "controls_ok": not invalid,
                            **stats["changes"]["all"],
                            "single_teacher_mismatches": stats["single_teacher_mismatches"],
                            "group_teacher_mismatches": stats["group_teacher_mismatches"],
                        }
                    ),
                    flush=True,
                )
    if not model.rank:
        print(
            json.dumps(
                {
                    "phase": "s3_prefill",
                    "width": args.width,
                    "groups": args.groups,
                    "max_depth": args.depth,
                    **merge(reports),
                }
            ),
            flush=True,
        )
    if failed:
        raise AssertionError("Cache seed, eager/graph or same-prefix single-step control differed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "candidate"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--groups", type=int, default=GROUPS, choices=range(1, GROUPS + 1))
    p.add_argument("--width", type=int, choices=range(2, BATCH + 1), default=2)
    p.add_argument("--depth", type=int, default=16, choices=range(2, 129))
    args = p.parse_args()
    for key, value in {
        "QWEN_SHORT_RANGE": "48-159",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_MTP_WINDOW": "2048",
        "QWEN_FIA_ROWS": "20",
        "QWEN_FIA_STEP": "2",
        "HCCL_DETERMINISTIC": "strict",
        "QWEN_P2P_PREFILL": "1",
    }.items():
        if os.getenv(key) != value:
            p.error(f"Need {key}={value}")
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
