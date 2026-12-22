"""One 910B4, one TP4 rank's attention. Run python -m tests.fa3_rows.

Every W1 reference makes one real query per request per call and advances
its KV bound by one. No flattened W8/W16 call supplies the reference.
Only synthetic Q/K/V are used. No model weights, TP or cache writes.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from .fia_rows import BLOCK, DIM, HEADS, Fixed, emit, fixture


def contexts(n, sweep):
    # Previously sensitive ragged lengths, page boundaries and mixed contexts.
    cases = [
        [8235, 8296, 8239, 8279, 149, 20480, 8476, 9908],
        [9465, 8944, 8740, 9842, 8960, 8959, 8961, 8945],
        [127, 128, 129, 113, 124, 120, 255, 250],
        [8191, 16377, 8200, 8184, 8209, 1023, 4095, 327],
        [20480, 20463, 20464, 20479, 20473, 20471, 20466, 20469],
    ]
    if sweep:
        cases.extend([[s + i for s in cases[0]] for i in range(1, 128)])
    return [c[:n] for c in cases]


class FA3:
    """One fixed address per shape. Tiling runs once outside graph replay."""

    def __init__(self, data, splits, ops):
        self.q, k, v, self.table, _ = data
        self.batch, self.width = self.q.shape[:2]
        self.k, self.v = k.view(-1, BLOCK, 1, DIM), v.view(-1, BLOCK, 1, DIM)
        self.lens = self.table.new_empty(self.batch)
        self.meta = None
        self.ops = ops
        self.shared = {
            "cache_seqlens": self.lens,
            "cu_seqlens_q": torch.arange(
                0,
                self.q.size(0) * self.width + 1,
                self.width,
                dtype=torch.int32,
                device=self.q.device,
            ),
            "max_seqlen_q": self.width,
            "causal": True,
            "num_splits": splits,
        }

    def prepare(self, lengths):
        self.lens.copy_(lengths)
        tile = self.ops.get_scheduler_metadata(
            batch_size=self.batch,
            max_seqlen_k=self.table.size(1) * BLOCK,
            num_heads_q=HEADS,
            num_heads_kv=1,
            headdim=DIM,
            qkv_dtype=self.q.dtype,
            page_size=BLOCK,
            **self.shared,
        )
        if self.meta is None:
            self.meta = tile.clone()
        else:
            if tile.shape != self.meta.shape or tile.dtype != self.meta.dtype:
                raise RuntimeError("FA3 changed its metadata contract")
            self.meta.copy_(tile)

    def forward(self, q):
        out = self.ops.flash_attn_with_kvcache(
            q.flatten(0, 1).contiguous(),
            self.k,
            self.v,
            page_table=self.table,
            scheduler_metadata=self.meta,
            softmax_scale=DIM**-0.5,
            **self.shared,
        )
        if out.dtype != self.q.dtype or out.shape != (self.batch * self.width, HEADS, DIM):
            raise AssertionError("unexpected FA3 output")
        return out.view_as(q)

    def run(self, starts, q=None):
        self.prepare(self.table.new_tensor([s + self.width for s in starts]))
        return self.forward(self.q if q is None else q)


def plan(data, name, ops):
    if name.startswith("fa3_"):
        return FA3(data, int(name.partition("_")[2]), ops)
    step = 1 if name == "fia_step1" else data[0].size(1)
    return Fixed(data, 0 if name == "fia_stock" else 20, 0, step)


def columns(data, starts, name, ops):
    q = data[0]
    row = plan((q[:, :1].contiguous(), *data[1:]), name, ops)
    parts = []
    for i in range(q.size(1)):
        x = q[:, i : i + 1].contiguous()
        positions = [s + i for s in starts]
        if isinstance(row, FA3):
            parts.append(row.run(positions, x))
        else:
            row.q = x
            parts.append(row.run(positions))
    return torch.cat(parts, dim=1)


def reference(data, starts, name, ops, single):
    own = columns(data, starts, name, ops)
    if not single or len(starts) == 1:
        return own, None
    q, k, v, table, mask = data
    isolated = torch.cat(
        [
            columns((q[i : i + 1], k, v, table[i : i + 1], mask), [s], name, ops)
            for i, s in enumerate(starts)
        ]
    )
    return own, isolated


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError("comparison shape or dtype mismatch")
    bad = a != b
    return torch.stack(
        (
            bad.sum().float(),
            bad.flatten(2).any(-1).sum().float(),
            (a.float() - b.float()).abs().amax(),
        )
    )


def report(pairs):
    x = torch.stack(pairs).cpu()
    return {
        "bad_elements": int(x[:, 0].sum()),
        "bad_positions": int(x[:, 1].sum()),
        "bad_cases": int((x[:, 0] != 0).sum()),
        "max_abs": float(x[:, 2].max()),
    }


def timed(fn, args):
    fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.repeat):
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        for _ in range(args.iters):
            fn()
        b.record()
        b.synchronize()
        samples.append(1000 * a.elapsed_time(b) / args.iters)
    return {"us": median(samples), "samples_us": samples}


def measure(p, starts, eager, args):
    # FIA graph tasks keep their original host-side lengths for this timing.
    # FA3 metadata updates happen outside capture and service all 16 layers.
    is_fa = isinstance(p, FA3)
    a = starts[args.time_case]
    for _ in range(2):
        p.run(a)
    torch.npu.synchronize()

    def invoke():
        return p.forward(p.q) if is_fa else p.run(a)

    result = {}
    if not args.eager:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            out = invoke()
        result["replay"] = timed(graph.replay, args)
        diffs = []
        # Vary FA3's actual lengths at replay, retaining pointers to all buffers.
        fixed = is_fa and p.shared["num_splits"] > 0
        checks = list(range(min(len(starts), 5))) if fixed else []
        result["metadata_switch"] = fixed
        for ix in [args.time_case, *checks, args.time_case]:
            if is_fa:
                p.prepare(p.table.new_tensor([s + p.width for s in starts[ix]]))
            graph.replay()
            diffs.append(compare(out, eager[ix]))
        result["replay_vs_eager"] = report(diffs)
    else:
        result["eager"] = timed(invoke, args)
    if is_fa:
        lengths = p.table.new_tensor([s + p.width for s in a])
        result["prepare_per_packet"] = timed(lambda: p.prepare(lengths), args)
    return result


def probe(data, args, ops):
    n = len(data[0])
    starts = contexts(n, args.sweep)
    assert all(i + data[0].size(1) <= 20736 for v in starts for i in v)
    modes = ["fia_step1", "fia_rows20", "fia_stock"]
    if ops is not None:
        modes += [f"fa3_{k}" for k in dict.fromkeys(args.splits)]
    canonical = [reference(data, x, "fia_step1", ops, args.single) for x in starts]
    if not torch.stack([torch.isfinite(y).all() for y, _ in canonical]).all().item():
        raise RuntimeError("reference contains non-finite elements")
    for mode in modes:
        refs = (
            canonical
            if mode in ("fia_step1", "fia_rows20")
            else [reference(data, x, mode, ops, args.single) for x in starts]
        )
        for w in sorted({1, *args.widths}):
            d = (data[0][:, :w].contiguous(), *data[1:])
            p = plan(d, mode, ops)
            outputs = [p.run(x) for x in starts]
            comparisons = {
                "own_w1": [compare(y, r[0][:, :w]) for y, r in zip(outputs, refs, strict=True)],
                "fia20_w1": [
                    compare(y, r[0][:, :w]) for y, r in zip(outputs, canonical, strict=True)
                ],
            }
            if args.single and n > 1:
                comparisons["isolated_w1"] = [
                    compare(y, r[1][:, :w]) for y, r in zip(outputs, refs, strict=True)
                ]
            rec = {
                "n": n,
                "w": w,
                "mode": mode,
                "positions": len(starts) * n * w,
                "checks": {k: report(v) for k, v in comparisons.items()},
            }
            if not torch.stack([torch.isfinite(y).all() for y in outputs]).all().item():
                raise RuntimeError(f"{mode} contains non-finite elements")
            if not args.no_time:
                rec.update(measure(p, starts, outputs, args))
            emit(**rec)
            yield rec
            del p, outputs


@torch.inference_mode()
def main(args):
    import torch_npu

    torch.npu.set_device(f"npu:{args.device}")
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(2)
    ops = None
    if not args.fia_only:
        import flash_attn_npu_3 as ops

    header = {
        "torch": str(torch.__version__),
        "torch_npu": str(getattr(torch_npu, "__version__", "unknown")),
        "fa3": getattr(ops, "__version__", None),
        "seed": args.seed,
        "timing_starts": contexts(8, False)[args.time_case],
        "repeat": args.repeat,
        "iters": args.iters,
        "sweep": args.sweep,
        "time_case": args.time_case,
        "single": args.single,
        "device": args.device,
    }
    emit(**header)
    rows = []
    with torch.npu.stream(torch.npu.Stream()):
        for n in args.sizes:
            data = fixture(f"npu:{args.device}", n, max(args.widths), 20720, args.seed, True)
            if ops is not None:
                # Complete AICPU scheduler registration before graph capture.
                torch.npu.synchronize()
                q = data[0][:, :1].contiguous()
                warm = FA3((q, *data[1:]), args.splits[0], ops)
                warm.prepare(warm.table.new_ones((n,)))
                torch.npu.synchronize()
                first = warm.forward(q)
                torch.npu.synchronize()
                del warm, first
            rows.extend(probe(data, args, ops))
            del data
    if args.output:
        args.output.write_text(json.dumps({"setup": header, "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sizes", type=int, choices=range(1, 9), nargs="+", default=[4])
    parser.add_argument("--widths", type=int, choices=[8, 16], nargs="+", default=[8, 16])
    parser.add_argument("--splits", type=int, nargs="+", default=[1])
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=518)
    parser.add_argument("--time-case", type=int, choices=range(5), default=0)
    parser.add_argument("--single", action="store_true", help="also compare isolated B1/W1")
    parser.add_argument("--sweep", action="store_true", help="also scan +1..127 page offsets")
    parser.add_argument("--fia-only", action="store_true")
    parser.add_argument("--no-time", action="store_true", help="skip timing and graph replay")
    parser.add_argument("--eager", action="store_true", help="time eager calls, skip graph replay")
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if min(opts.splits) < 0 or min(opts.repeat, opts.iters) < 1:
        parser.error("splits must be nonnegative, repeat and iters must be positive")
    main(opts)
