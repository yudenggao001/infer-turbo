"""Offline same-prefix target audit of a complete S4 replay. No token logs."""

import json
from itertools import chain, groupby

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, TASK_LIMITS, token_ids
from qwen_engine.model import Runner
from qwen_engine.scheduler import PagePool, Request
from tests.long_parity import single

_CASE = CASES["S4"]
_LIMIT = max(TASK_LIMITS.values())


def _encode(rows, shapes, samples):
    # One fixed-size record per original request, in *dispatch* order.
    by_length = {len(row["prompt"]): i for i, row in enumerate(rows)}
    if not len(rows) == len(samples) == len(by_length) == _CASE.requests:
        raise ValueError("Expected the full S4 round with distinct input lengths")
    records = []
    for group, (more, lengths) in enumerate(shapes, 1):
        if more or not 1 <= len(lengths) <= _CASE.concurrency:
            raise ValueError("Expected complete prompts and nonempty prefill groups")
        for n in lengths:
            index = by_length.get(n)
            if index is None:
                raise ValueError("Unknown prefill length")
            sample = samples[index]
            if "id" in sample and sample["id"] != rows[index]["id"]:
                raise ValueError("Candidate rows are out of order")
            ids = sample["ids"]
            if not token_ids(ids) or not 1 <= len(ids) <= _LIMIT:
                raise ValueError("Invalid output length or type")
            records.append([group, index, n, len(ids), *ids, *([0] * (_LIMIT - len(ids)))])
    if sorted(r[1] for r in records) != list(range(_CASE.requests)):
        raise ValueError("Every S4 request must appear exactly once")
    return records


def _waves(m, rows, records):
    """Preserve whole original prefill calls. Never split them to fill a teacher batch."""
    layout = m.layout
    if (
        not layout.pooled
        or layout.slots < _CASE.concurrency
        or len(rows) != _CASE.requests
        or sorted(r[1] for r in records) != list(range(_CASE.requests))
    ):
        raise ValueError("Expected the S4 paged layout and complete request order")
    waves, wave, used, pages = [], [], 0, 0
    for expected, (number, members) in enumerate(groupby(records, key=lambda r: r[0]), 1):
        group, need = [], 0
        for _, index, n, count, *tokens in members:
            row = rows[index]
            limit = row["max_tokens"]
            if (
                number != expected
                or len(row["prompt"]) != n
                or not n
                or n + limit > m.max_length
                or not 1 <= count <= limit <= _LIMIT
            ):
                raise ValueError("Invalid prefill record or output count")
            ids = tokens[:count]
            if len(ids) != count or min(ids) < 0 or max(ids) >= m.cfg.vocab_size:
                raise ValueError("Invalid generated token")
            stops = () if row["ignore_eos"] else m.cfg.stop_ids
            if any(t in stops for t in ids[:-1]) or (count < limit and ids[-1] not in stops):
                raise ValueError("Incomplete output or invalid stop boundary")
            group.append((index, ids))
            need += (n + limit + 2 * layout.draft + layout.block - 1) // layout.block
        if len(group) > _CASE.concurrency or need > layout.num_blocks:
            raise ValueError("Prefill group does not fit the S4 allocation")
        if used + len(group) > _CASE.concurrency or pages + need > layout.num_blocks:
            waves.append(wave)
            wave, used, pages = [], 0, 0
        wave.append(group)
        used += len(group)
        pages += need
    return [*waves, wave]


def _distribute(m, rows, shapes, samples):
    # A malformed owner input still participates in the fixed collectives:
    # all-zero records fail validation on every rank before any model work.
    packet = torch.zeros((_CASE.requests, 4 + _LIMIT), device=m.device, dtype=torch.int32)
    if not m.rank:
        try:
            records = torch.tensor(_encode(rows, shapes, samples), dtype=torch.int32)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError, RuntimeError):
            records = None
        if records is not None:
            packet.copy_(records)
    dist.broadcast(packet, 0)
    try:
        waves = _waves(m, rows, packet.tolist())
    except (ValueError, KeyError, TypeError, IndexError):
        waves = None
    invalid = torch.tensor([int(waves is None)], device=m.device, dtype=torch.int32)
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if invalid.item():
        raise ValueError("S4 audit requires complete, ordered, unsplit prompts and valid outputs")
    return waves


def _steps(wave):
    sizes = [len(ids) for _, ids in chain.from_iterable(wave)]
    for pos in range(1, max(sizes)):
        yield pos, [slot for slot, n in enumerate(sizes) if n > pos]


def _check_wave(m, rows, wave, graphs, bad):
    selected = list(chain.from_iterable(wave))
    pool = PagePool(m.layout)
    # Staging is indexed by stable physical slot even as rows finish. Only
    # still-active rows are gathered by the ordinary one-query target graph.
    tokens = torch.zeros((_LIMIT, m.layout.slots), dtype=torch.long)
    starts = []
    for slot, (index, ids) in enumerate(selected):
        row = rows[index]
        if not pool.reserve(slot, Request(row["prompt"], row["max_tokens"])):
            raise AssertionError("Page accounting disagrees with admission")
        starts.append(len(row["prompt"]))
        tokens[: len(ids), slot] = torch.tensor(ids)
    m.layout.blocks.copy_(pool.table)
    tokens = tokens.to(m.device)
    runner = Runner(m)
    begin = 0
    for group in wave:
        slots = list(range(begin, begin + len(group)))
        sizes = [starts[s] for s in slots]
        flat = list(chain.from_iterable(rows[i]["prompt"] for i, _ in group))
        ids = torch.tensor([flat], device=m.device, dtype=torch.long)
        first = runner.prefill(
            slots, ids, [0] * len(slots), lengths=sizes if len(group) > 1 else None
        )
        for (index, out), [actual] in zip(group, first, strict=True):
            bad[index][0] = int(actual != out[0])
        begin += len(group)

    steps = 0
    for pos, active in _steps(wave):
        graph = graphs[len(active)]
        # Even after a mismatch, force the recorded candidate's prefix. Do
        # not feed a teacher prediction or another row's outstanding packet.
        b = graph.inputs.stage(
            tokens[pos - 1, :, None],
            active,
            [starts[s] + pos - 1 for s in active],
            [1] * len(active),
        )
        _, predicted = graph.replay(b)
        for slot, actual in zip(active, predicted.flatten().tolist(), strict=True):
            index, out = selected[slot]
            bad[index][pos] = int(actual != out[pos])
        steps += 1
    return steps


@torch.inference_mode()
def audit(m, rows, shapes, samples):
    """Collective on every TP rank, strictly after the final measured dispatch.

    Pass the owner's shapes and unscored samples on rank zero and None, None
    elsewhere. The model must have no live requests: target and draft caches
    become scratch. The original block table and graph dictionary stay intact.
    """
    waves = _distribute(m, rows, shapes, samples)
    batches = sorted({len(active) for wave in waves for _, active in _steps(wave)}, reverse=True)
    bad = [[0] * _LIMIT for _ in rows]
    blocks = m.layout.blocks
    saved = blocks.clone()
    try:
        # Capture warms the same target KV and GDN buffers. Do it before the
        # first real prefill, with distinct scratch pages for all warmup rows.
        blocks.zero_()
        blocks[:, 0].copy_(torch.arange(m.layout.slots, dtype=blocks.dtype, device=m.device))
        graphs = {n: single(m, n) for n in batches}
        if any(g.inputs is None for g in graphs.values()):
            raise ValueError("S4 audit needs QWEN_GRAPH_INPUTS=1")
        steps = sum(_check_wave(m, rows, wave, graphs, bad) for wave in waves)
    finally:
        blocks.copy_(saved)

    mask = torch.tensor(bad, dtype=torch.int32, device=m.device)
    dist.all_reduce(mask, op=dist.ReduceOp.MAX)
    indices = [[i for i, x in enumerate(flags) if x] for flags in mask.tolist()]
    total = sum(map(len, indices))
    report = {
        "phase": "s4_teacher",
        "requests": len(rows),
        "waves": len(waves),
        "prefill_calls": sum(map(len, waves)),
        "single_steps": steps,
        "positions": sum(len(ids) for wave in waves for group in wave for _, ids in group),
        "matching_requests": sum(not x for x in indices),
        "first_token_mismatches": sum(0 in x for x in indices),
        "mismatches": total,
        "per_row": list(map(len, indices)),
        "first_indices": [x[:8] for x in indices],
    }
    if not m.rank:
        print(json.dumps(report), flush=True)
    if total:
        raise AssertionError("S4 replay differs from same-prefix single-step target predictions")
    return report
