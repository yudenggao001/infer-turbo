"""One-NPU BF16 GDN projection screen. No service paths or collectives are changed."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from qwen_engine.weights import Weights

SIZES = (1, 8, 16, 24, 32, 40, 48, 64, 96, 128)
CASES = ("normal", "small", "wide", "spikes")
OUT = ("nd", "mm", "nt", "nz")
AB = ("nd", "nt", "kn_nz", "pad_nd", "pad_nt", "pad_nz", "pair_nz")


def emit(**data):
    print(json.dumps(data, sort_keys=True), flush=True)


def shape(m):
    if m > 64 and not m % 32:
        return m // 32, 32
    if not m % 8:
        return m // 8, 8
    return 1, m


def activation(kind, m, case, seed):
    batch, width = shape(m)
    k = 1536 if kind == "out" else 5120
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, width, k, generator=rng)
    if case == "small":
        x.mul_(0.013)
    elif case == "wide":
        scale = torch.randint(-10, 7, x.shape, generator=rng)
        x.mul_(2.0**scale)
    elif case == "spikes":
        # Alternate small terms and BF16 values close to powers of two.
        x.mul_(0.00037)
        x[..., ::32] = 8.0
        x[..., 1::32] = -7.96875
        x[..., 4::32] = 0.0
        x[..., 5::32] = -0.0
        if m >= 8:
            x.view(m, k)[0].zero_()
    elif case != "normal":
        raise ValueError(case)
    return x.bfloat16()


def nz(weight):
    import torch_npu

    return torch_npu.npu_format_cast(weight.contiguous(), 29)


def layout(kind, mode, weight):
    if mode not in (AB if kind == "ab" else OUT):
        raise ValueError((kind, mode))
    if mode == "nz":
        return nz(weight)
    if mode.startswith("pad"):
        weight = F.pad(weight, (0, 0, 0, 8))
    elif mode == "pair_nz":
        # Separate 16-channel aligned regions. Only 12+12 channels are consumed.
        weight = F.pad(weight.view(2, 12, 5120), (0, 0, 0, 4)).view(32, 5120)
    if mode in ("nd", "mm"):
        return weight
    if mode == "pad_nd":
        return weight.t()
    kn = weight.t().contiguous()
    return nz(kn) if mode.endswith("_nz") else kn


def project(kind, mode, x, weight):
    rows = x.flatten(0, 1)
    m = rows.size(0)
    if kind == "out":
        if mode in ("nd", "nz"):
            return (F.linear(x, weight),)
        y = torch.mm(rows, weight if mode == "nt" else weight.t())
        return (y.view(*x.shape[:2], 5120),)
    # Match Delta.project_ab with QWEN_AB_DIRECT=1. Keep the exact original
    # tile sizes for every candidate; in particular 128 = 48 + 48 + 32.
    if m <= 48 and mode == "nd":
        y = F.linear(x, weight).view(m, 24)
    else:
        kn = weight.t() if mode == "nd" else weight
        if m <= 48:
            y = torch.mm(rows, kn)
        else:
            y = rows.new_empty(m, kn.size(1))
            for src, dst in zip(rows.split(48), y.split(48), strict=True):
                torch.mm(src, kn, out=dst)
    # Include the two contiguous copies used by gdn._mega, including the
    # strided 32-channel variants. Do not time an unused padded projection.
    if mode == "pair_nz":
        a, b = y[:, :12], y[:, 16:28]
    else:
        a, b = y[:, :24].chunk(2, dim=-1)
    return a.contiguous(), b.contiguous()


def weight_set(reader, layers, kind, modes):
    weights = {mode: [] for mode in modes}
    for idx in layers:
        p = f"layers.{idx}.linear_attn."
        if kind == "ab":
            proj = reader.project((p + "in_proj_a", 0), (p + "in_proj_b", 0))
            expected = (24, 5120)
        else:
            proj = reader.project((p + "out_proj", 1))
            expected = (5120, 1536)
        w = proj.weight
        if proj.scale is not None or w.shape != expected or w.dtype != torch.bfloat16:
            raise ValueError("Expected original TP4 BF16 projection")
        for mode in modes:
            weights[mode].append(layout(kind, mode, w))
    return weights


def words(outputs):
    # Return one contiguous row per layer for an exact signed-zero-aware audit.
    return torch.cat([y.flatten() for out in outputs for y in out]).view(len(outputs), -1).cpu()


def compare(expected, found):
    if (
        expected.shape != found.shape
        or expected.dtype != found.dtype
        or expected.dtype != torch.bfloat16
    ):
        raise AssertionError("Unexpected shape/dtype")
    if not torch.isfinite(expected).all() or not torch.isfinite(found).all():
        raise AssertionError("Nonfinite projection")
    neq = expected.view(torch.int16) != found.view(torch.int16)
    bad = int(neq.sum())
    return {
        "diff": bad,
        "bad_layers": int(neq.any(1).sum()),
        "max_abs": float((expected.float() - found.float()).abs().amax()) if bad else 0.0,
    }


@dataclass
class Call:
    kind: str
    mode: str
    xs: list
    weights: list
    graph: object = None
    output: object = None

    def eager(self):
        return [
            project(self.kind, self.mode, x, w) for x, w in zip(self.xs, self.weights, strict=True)
        ]

    def capture(self):
        self.eager()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=torch.npu.current_stream()):
            self.output = self.eager()
        self.replay()
        torch.npu.synchronize()

    def replay(self):
        self.graph.replay()
        return self.output


def time_modes(calls, phase, rounds, repeat):
    keys = list(calls)
    count = len(calls["nd"].xs)
    samples = {key: [] for key in keys}
    for r in range(rounds + 1):
        offset = r % len(keys)
        for key in keys[offset:] + keys[:offset]:
            fn = calls[key].replay if phase == "graph" else calls[key].eager
            s, e = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            s.record()
            for _ in range(repeat):
                fn()
            e.record()
            e.synchronize()
            if r:
                samples[key].append(1000 * s.elapsed_time(e) / (repeat * count))
    return samples


def screen(args, rank, layers, kind, weights, m, device):
    def inputs(case):
        return [
            activation(kind, m, case, args.seed + 1009 * i + 17 * rank + 37 * m).to(device)
            for i in layers
        ]

    xs = inputs("normal")
    calls = {k: Call(kind, k, xs, ws) for k, ws in weights.items()}
    stages = ["eager"] if args.timing == "eager" else ["eager", "graph"]
    if "graph" in stages:
        for call in calls.values():
            call.capture()
    audits = {stage: {} for stage in stages}
    totals = dict.fromkeys(calls, 0)
    for case in CASES:
        for x, fresh in zip(xs, inputs(case), strict=True):
            x.copy_(fresh)
        expected = words(calls["nd"].eager())
        for stage in stages:
            checks = {}
            for key, call in calls.items():
                out = call.eager() if stage == "eager" else call.replay()
                checks[key] = compare(expected, words(out))
                totals[key] += checks[key]["diff"]
            audits[stage][case] = checks
    if totals["nd"]:
        raise AssertionError(f"Nonrepeatable baseline for {kind} M={m}")
    for x, fresh in zip(xs, inputs("normal"), strict=True):
        x.copy_(fresh)
    torch.npu.synchronize()
    samples = {}
    for phase in stages:
        if args.timing == "both" or args.timing == phase:
            samples[phase] = time_modes(calls, phase, args.rounds, args.repeat)
    med = {stage: {k: median(v) for k, v in data.items()} for stage, data in samples.items()}
    exact = [k for k, n in totals.items() if n == 0]
    emit(
        phase="screen",
        kind=kind,
        rank=rank,
        rows=m,
        shape=shape(m),
        layers=len(layers),
        diff=totals,
        exact=exact,
        median_us=med,
        audit=audits,
        samples_us=samples,
    )
    return totals, med


def report(records):
    # A nonzero mismatch on any checked layer, rank, range, or graph replay
    # rejects that mode at this row count. This is not a service allowlist.
    for (kind, m), values in records.items():
        exact = [k for k in values[0][0] if all(errors[k] == 0 for errors, _ in values)]
        gains = {}
        for stage in values[0][1]:
            gains[stage] = {
                mode: min(v[stage]["nd"] - v[stage][mode] for _, v in values)
                for mode in exact
                if mode != "nd"
            }
        emit(
            phase="summary",
            kind=kind,
            rows=m,
            shards=len(values),
            exact=exact,
            worst_saving_us=gains,
        )


@torch.inference_mode()
def run(args):
    import torch_npu  # noqa: F401

    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    records = {}
    for rank in args.ranks:
        reader = Weights(args.model, device, torch.bfloat16, rank=rank, tp=4)
        layers = [i for i, t in enumerate(reader.cfg.layer_types) if t == "linear_attention"]
        if args.rotate > len(layers):
            raise ValueError("Too few linear attention layers")
        layers = layers[: args.rotate]
        emit(
            phase="setup", rank=rank, layers=layers, timing=args.timing, seed=args.seed, cases=CASES
        )
        for kind in args.kinds:
            modes = args.ab_modes if kind == "ab" else args.out_modes
            weights = weight_set(reader, layers, kind, modes)
            with torch.npu.stream(torch.npu.Stream()):
                torch.npu.synchronize()
                for m in args.rows:
                    data = screen(args, rank, layers, kind, weights, m, device)
                    records.setdefault((kind, m), []).append(data)
            torch.npu.synchronize()
            del weights
        del reader
    report(records)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--ranks", type=int, nargs="+", choices=range(4), default=[0])
    p.add_argument("--rows", type=int, nargs="+", default=list(SIZES))
    p.add_argument("--kinds", nargs="+", choices=["ab", "out"], default=["out", "ab"])
    p.add_argument("--ab-modes", nargs="+", choices=AB, default=list(AB))
    p.add_argument("--out-modes", nargs="+", choices=OUT, default=list(OUT))
    p.add_argument("--rotate", type=int, default=6)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--seed", type=int, default=601)
    p.add_argument("--timing", choices=("graph", "eager", "both"), default="graph")
    args = p.parse_args()
    if min(args.rotate, args.rounds, args.repeat, *args.rows) < 1:
        p.error("All counts must be positive")
    for values in (args.ranks, args.rows, args.kinds, args.ab_modes, args.out_modes):
        if len(set(values)) != len(values):
            p.error("Repeated choices")
    if "nd" not in args.out_modes or "nd" not in args.ab_modes:
        p.error("Keep nd in both controls")
    return args


if __name__ == "__main__":
    run(parse())
