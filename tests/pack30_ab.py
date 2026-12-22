"""One TP4 S2 instance. Independently audit each configuration before timing it."""

import argparse
import gc
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import Attention, Delta
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from tests.mm22_ab import AuditRunner, encoded, execute, summarize


def physical(m):
    """All physical rows on this rank, including unused pages and MTP history."""
    yield m.layout.blocks
    yield m.layout.pages
    for layer in [*m.layers, m.predictor]:
        a = layer.attn
        if isinstance(a, Attention):
            yield a.k
            yield a.v
        elif isinstance(a, Delta):
            yield a.state
            yield a.history
        else:
            raise TypeError("Unexpected attention type")


def store(h, tensor):
    # Hash exact CPU words in bounded staging space, including signed zeros.
    h.update(encoded([str(tensor.dtype), list(tensor.shape)]))
    words = tensor.detach().contiguous().flatten()
    for part in words.split(64 * 1024 * 1024 // words.element_size()):
        h.update(memoryview(part.cpu().view(torch.uint8).numpy()))


def seed(m):
    m.layout.blocks.zero_()
    m.layout.blocks[:, 0] = torch.arange(m.layout.slots, device=m.device, dtype=torch.int32)
    for layer in [*m.layers, m.predictor]:
        a = layer.attn
        if isinstance(a, Attention):
            a.k.fill_(-13)
            a.v.fill_(17)
        else:
            a.state.fill_(0.125)
            a.history.fill_(-0.125)


class Checker(AuditRunner):
    def __init__(self, m):
        super().__init__(m)
        self.pending.zero_()
        self.seen = set()
        self.before = hashlib.sha256()
        self.after = hashlib.sha256()
        self.deltas = [layer.attn for layer in m.layers if isinstance(layer.attn, Delta)]
        self.routes = Counter()
        self.prefills = 0

    def prefill(self, rows, ids, starts, next_ids=None, *, lengths=None):
        m = self.model
        if (
            len(rows) != 1
            or ids.shape != (1, 20480)
            or starts != [0]
            or next_ids is not None
            or lengths
        ):
            raise ValueError("Expected full 20K singletons")
        row = rows[0]
        start = row * (m.draft + 1)
        if row in self.seen:
            # Before a slot is reused, include both previous physical banks.
            for a in self.deltas:
                store(self.after, a.state[start : start + 32])
                store(self.after, a.history[start : start + 32])
        self.seen.add(row)
        forward = m.forward
        hits = []

        def checked(b):
            h = forward(b)
            if b.prefill:
                hits.append(True)
                # RS_LAST intentionally leaves the middle unmaterialized.
                if getattr(b, "rs_last", None):
                    store(self.before, h[:, :128])
                    store(self.before, h[:, -4096:])
                else:
                    store(self.before, h)
            return h

        with patch.object(m, "forward", checked):
            output = super().prefill(rows, ids, starts)
        if len(hits) != 1:
            raise RuntimeError("Missing long prefill")
        self.prefills += 1
        self.before.update(encoded([rows, starts, output]))
        store(self.before, self.pending[row])
        for a in self.deltas:
            store(self.before, a.history[start])
            store(self.before, a.state[start])
        return output

    def decode(self, rows, *, width=None):
        out = super().decode(rows, width=width)
        self.routes[f"{len(rows)}x{self.last_width}"] += 1
        store(self.trace, self.pending)
        return out

    def finish(self):
        audit = super().finish()
        for t in physical(self.model):
            store(self.after, t)
        # Byte equality is checked locally for that rank, not across differently
        # sharded KV caches. A single discrepancy fails all four ranks.
        audit["retained_prefill_and_states"] = self.before.digest()
        audit["physical_caches"] = self.after.digest()
        return audit


def vote(model, bad, reason):
    fail = torch.tensor([int(bad)], device=model.device, dtype=torch.int32)
    dist.all_reduce(fail)
    if fail.item():
        raise RuntimeError(reason)


@torch.inference_mode()
def run(args, device):
    digest, rows = read_inputs(args.inputs, "S2")
    if not 8 <= args.limit <= len(rows):
        raise ValueError("Choose between 8 and the complete stream")
    rows = rows[: args.limit]
    n = CASES["S2"].concurrency
    m = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        draft=31,
        kv_tokens=147456,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (
        m.mtp_steps == 7
        and m.expand
        and m.direct
        and m.rs_last
        and m.rs_plan is not None
        and m.draft_window.tokens == 4096
        and m.trim_history
    ):
        raise ValueError("Use the .25 S2 configuration, with plan and last enabled")
    layers = [layer.attn for layer in m.layers if isinstance(layer.attn, Delta)]
    if len(layers) != 48 or not all(x.pack30 is not None for x in layers):
        raise ValueError("Load QWEN_PACK30 before this test")
    packers = [x.pack30 for x in layers]

    class Inspect:
        def __init__(self, packer):
            self.packer = packer
            self.hits = 0

        def __call__(self, *args):
            result = self.packer(*args)
            if result is not None:
                self.hits += 1
            return result

    reference = None
    for mode in args.modes:
        torch.npu.synchronize()
        dist.barrier()
        m.graphs.clear()
        gc.collect()
        enable = mode == "pack"
        probes = [Inspect(q) for q in packers]
        for attn, probe in zip(layers, probes, strict=True):
            attn.pack30 = probe if enable else None
        seed(m)
        capture(m, list(range(1, n + 1)))
        seed(m)
        pack_hits = sum(p.hits for p in probes)
        vote(
            m, enable and any(p.hits == 0 for p in probes), "No capture hits on one or more layers"
        )
        checker = Checker(m)
        result = execute(checker, rows, n, 20480, 1)
        audit = checker.finish()
        if not m.rank:
            audit["output"] = result[0][0]
        if reference is None:
            reference = audit
        changed = [key for key in reference if reference[key] != audit[key]]
        if changed:
            print(json.dumps({"mode": mode, "rank": m.rank, "different": changed}), flush=True)
        vote(m, bool(changed), "Rank-local audit disagrees with the control")
        routes = dict(checker.routes)
        vote(m, checker.prefills != len(rows) or not routes.get("4x8"), "Incomplete S2 replay")
        del checker
        timed = execute(Runner(m), rows, n, 20480, args.repeat)
        bad = any(output != reference["output"] for output, _ in timed)
        vote(m, bad, "Uninstrumented output diverged")
        if not m.rank:
            print(
                json.dumps(
                    {
                        "case": "S2",
                        "mode": mode,
                        "data_sha256": digest,
                        "requests": len(rows),
                        "all_ranks_bitwise": True,
                        "verification_positions": audit["positions"],
                        "routes": routes,
                        "capture_packs": pack_hits,
                        "timings": [summarize(stats) for _, stats in timed],
                    }
                ),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--modes",
        choices=["0", "pack"],
        nargs="+",
        default=["0", "pack", "0"],
    )
    args = p.parse_args()
    if (
        "pack" not in args.modes
        or args.modes[0] != "0"
        or args.modes[-1] != "0"
        or len(args.modes) < 3
        or args.repeat < 1
    ):
        p.error("Use a candidate between two controls")
    if os.getenv("HCCL_DETERMINISTIC") != "strict" or os.getenv("QWEN_GRAPH_CHAIN") != "1":
        p.error("Use strict HCCL and chained target graphs")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
