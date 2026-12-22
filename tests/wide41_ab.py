"""Compare grouped 8/32-column paged attention with a fixed .27 TP4 trajectory."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import DecodeGraph, EarlyDraft, RefreshGraph, capture
from qwen_engine.model import Model, Runner
from qwen_engine.startup import dispatch_cpus
from tests.mm22_ab import AuditRunner, execute, summarize


def verify_shape(graph, n, width, step):
    b = graph.b
    if b.fia_step != step or len(graph.tasks) != 16 or b.ids.shape != (n, width):
        raise ValueError("Wrong verification graph")
    for _, _, kw, trim in graph.tasks:
        if trim is not None or kw["block_table"] is not b.fia_table or kw["sparse_mode"] != 3:
            raise ValueError("Wrong FIA arguments")
        if kw["actual_seq_lengths"] != b.fia_ends:
            raise ValueError("Wrong grouped lengths")


def alternate(m, mode):
    specs = [(8, 4), (32, 8)] if mode == "both" else [(8, 4)] if mode == "narrow" else [(32, 8)]
    # A refresh or early graph must retain its matching target's input buffers.
    keys = [
        (kind, n, w)
        for n in (3, 4)
        for w, _ in specs
        for kind in ("target", "refresh", "early")
        if kind != "early" or w == 8
    ]
    saved = {k: m.graphs[k] for k in keys}
    graphs = {"control": saved, mode: {}}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        configure(m, mode)
        for n in (4, 3):
            for w, group in specs:
                update = m.graphs["draft", n, w].update
                tg = DecodeGraph(m, "target", n, w, stream, update)
                graphs[mode]["target", n, w] = tg
                graphs[mode]["refresh", n, w] = RefreshGraph(m, tg, stream)
                if w == 8:
                    graphs[mode]["early", n, w] = EarlyDraft(m, tg, n, w, stream, update)
                verify_shape(tg, n, w, group)
                verify_shape(saved["target", n, w], n, w, 2)
    torch.npu.synchronize()
    configure(m, "control")
    return graphs


def configure(m, mode):
    m.fia_wide = 8 if mode in ("wide", "both") else 0
    m.fia_narrow = 4 if mode in ("narrow", "both") else 0


def change(m, graphs, mode):
    torch.npu.synchronize()
    dist.barrier()
    configure(m, mode)
    m.graphs.update(graphs[mode])
    for kind, n, w in graphs[mode]:
        if kind != "target" and m.graphs[kind, n, w].target is not m.graphs["target", n, w]:
            raise AssertionError("Inactive target reference")


def summary(stats):
    b = stats["decode_by_batch"]
    by = {}
    for n in (3, 4):
        row = b.get(n, b.get(str(n), {}))
        by[str(n)] = {
            k: row.get(k, 0)
            for k in ["width_8_calls", "width_8_ms", "width_32_calls", "width_32_ms"]
        }
    return {**summarize(stats), "widths": by}


@torch.inference_mode()
def run(args, device):
    _, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    slots = max(2, n)
    if args.limit:
        if not n <= args.limit <= len(rows):
            raise ValueError("Select at least one wave and no more than the complete stream")
        rows = rows[: args.limit]

    m = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        draft=31,
        kv_tokens=args.kv_tokens,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if (
        m.fia_wide
        or m.fia_narrow
        or not m.direct
        or m.expand_batch != 4
        or m.fia_step != 2
        or m.fia_rows != 20
    ):
        raise ValueError("Use the .27 defaults without an override")
    capture(m, list(range(1, slots + 1)))
    graphs = alternate(m, args.group)
    reference = None
    with dispatch_cpus(m):
        for mode in ("control", args.group):
            change(m, graphs, mode)
            checker = AuditRunner(m)
            result = execute(checker, rows, n, 20480, 1)
            check = checker.finish()
            ok = True
            if m.rank == 0:
                digest, stats = result[0]
                if reference is None:
                    reference = (digest, check)
                flags = {k: (check[k] == reference[1][k]) for k in check}
                flags["output"] = digest == reference[0]
                ok = all(flags.values())
                print(
                    json.dumps(
                        {
                            "phase": "audit",
                            "mode": mode,
                            "n": len(rows),
                            "positions": check["positions"],
                            "equal": flags,
                            "packets": check["packets"],
                            "widths": summary(stats)["widths"],
                        }
                    ),
                    flush=True,
                )
            bad = torch.tensor([int(not ok)], device=m.device, dtype=torch.int32)
            dist.broadcast(bad, 0)
            if bad.item():
                raise ValueError("Grouping changed target audit or complete output")
        if args.audit_only:
            return
        for mode in ("control", args.group, args.group, "control"):
            bad.zero_()
            change(m, graphs, mode)
            result = execute(Runner(m), rows, n, 20480, 1)
            if not m.rank:
                digest, stats = result[0]
                if digest != reference[0]:
                    bad.fill_(1)
                print(
                    json.dumps(
                        dict(
                            phase="time",
                            mode=mode,
                            same_output=digest == reference[0],
                            **summary(stats),
                        )
                    ),
                    flush=True,
                )
            dist.broadcast(bad, 0)
            if bad.item():
                raise ValueError("Timed stream output mismatch")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=["S2"], default="S2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--group", choices=("wide", "narrow", "both"), default="both")
    p.add_argument("--kv-tokens", type=int, default=147456)
    p.add_argument("--audit-only", action="store_true")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if os.environ.get("HCCL_DETERMINISTIC") != "strict":
        raise ValueError("Use strict HCCL")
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
