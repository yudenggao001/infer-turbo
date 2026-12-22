"""Read-only S4 control replay. Infer decode rounds, never labels or generated IDs."""

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from qwen_engine.scheduler import Request, Scheduler


@dataclass(frozen=True)
class Demand:
    length: int
    limit: int
    rounds: int
    produced: int


def recover(rows, trace, result):
    """Match a complete prompt to its projected last event using relative HTTP latency."""
    events = trace["events"]
    samples = result["samples"]
    if len(samples) != len(rows) or not trace["summary"]["complete"]:
        raise ValueError("Need complete matching trace and HTTP round")
    inputs = {length: (limit, sample) for (length, limit), sample in zip(rows, samples)}
    if len(inputs) != len(rows):
        raise ValueError("Anonymous replay requires unique input lengths")
    work, spans, start_order, first = {}, [], {}, {}
    for i, e in enumerate(events):
        if e["phase"] != "prefill":
            continue
        if e["final_rows"] != e["batch"]:
            raise ValueError("Only whole prompts are supported")
        for length, rank in zip(e["sizes"], e["first_eight_ranks"], strict=True):
            start_order[length] = len(start_order)
            if rank is not None:
                first[length] = rank
            limit, sample = inputs[length]
            goal = e["start_ms"] + e["host_ms"] + sample["last_ms"] - sample["ttft_ms"]
            # A concurrently dispatched decode excludes this step's new prompt.
            j = i + 1
            if events[j]["phase"] == "decode" and events[j]["waiting_decode"]:
                j += 1
            choices = [
                (abs(op["start_ms"] + op["host_ms"] - goal), k)
                for k, op in enumerate(events)
                if k >= j and op["phase"] == "decode"
            ]
            err, end = min(choices)
            if err >= 10 or length in work:
                raise ValueError("Ambiguous prompt-to-decode correspondence")
            n = sum(op["phase"] == "decode" for op in events[j : end + 1])
            work[length] = Demand(length, limit, n, sample["output_tokens"])
            spans.append((j, end))
    if len(work) != len(rows) or any(
        sum(lo <= j <= hi for lo, hi in spans) != e["batch"]
        for j, e in enumerate(events)
        if e["phase"] == "decode"
    ):
        raise ValueError("Recovered work differs from actual active-row counts")
    # Zero-based ordinals express the fixed stimulus only. Within a simultaneous
    # refill, use the order of first observed service as one feasible arrival order.
    n = trace["summary"]["initial_admitted"]
    if n != 8 or sorted(first.values()) != list(range(1, n + 1)):
        raise ValueError("Expected a complete initial cohort")
    original = [length for length, _ in rows]
    order = sorted(range(n), key=lambda i: first[original[i]])
    for _, count in sorted(Counter(end for _, end in spans).items()):
        idx = len(order)
        order.extend(
            sorted(range(idx, min(idx + count, len(rows))), key=lambda i: start_order[original[i]])
        )
    return [work[original[i]] for i in order], order


def metrics(jobs, total):
    def p95(values):
        return sorted(values)[math.ceil(0.95 * len(values)) - 1]

    ttft = [j.first - j.created for j in jobs]
    tpot = [(j.last - j.first) / (j.demand.produced - 1) for j in jobs if j.demand.produced > 1]
    return [round(x, 2) for x in (total, mean(ttft), p95(ttft), mean(tpot), p95(tpot))]


def cost(shape):
    # Interpolation only. Sub-threshold eager work has a higher fixed cost.
    n = sum(shape)
    if n < 4096:
        return 120 + 0.076 * n
    if n < 8192:
        return 310 + 0.035 * n
    return 45 + 0.057 * n - 10 * (len(shape) - 1)


class Counterfactual:
    """One frozen, anonymous service trace. Request lengths determine no model tokens."""

    def __init__(self, trace, demands, order):
        self.order = order
        self.arrivals = [v["ms"] for v in trace["summary"]["first_eight"]]
        events = trace["events"]
        self.known = {tuple(e["sizes"]): e["host_ms"] for e in events if e["phase"] == "prefill"}
        self.decode_ms = {
            b: mean(e["host_ms"] for e in events if e["phase"] == "decode" and e["batch"] == b)
            for b in range(1, 9)
        }
        self.reference = [
            tuple(e["sizes"]) if e["phase"] == "prefill" else e["batch"] for e in events
        ]
        self.demands = demands
        self.delay = trace["summary"]["first_dispatch_ms"]
        self.slots = trace["summary"]["initial_admitted"]
        self.model = SimpleNamespace(
            layout=SimpleNamespace(slots=self.slots, pooled=False),
            cfg=SimpleNamespace(q4=False, num_experts=0, stop_ids={-1}),
            draft=7,
            mtp_kv=object(),
            overlap_threshold=4096,
        )

    def prefill(self, rows, starts, data, more):
        if more or any(starts):
            raise ValueError("This workload must prefill whole prompts")
        shape = tuple(map(len, data))
        self.timeline.append(shape)
        self.now += self.known.get(shape, cost(shape))
        for r in rows:
            self.owner.live[r].first = self.now
        return [[0] for _ in rows]

    def decode(self, rows):
        self.timeline.append(len(rows))
        self.now += self.decode_ms[len(rows)]
        outputs = []
        for r in rows:
            j = self.owner.live[r]
            # Preserve observed total work, not any particular speculative proposals.
            j.steps += 1
            left = j.demand.produced - j.generated
            count = (left + j.demand.rounds - j.steps) // (j.demand.rounds - j.steps + 1)
            if not 1 <= count <= 8:
                raise ValueError("Invalid accepted-token count")
            done = j.steps == j.demand.rounds
            outputs.append([0] * (count - 1) + [-1 if done else 0])
            if done:
                j.last = self.now
                self.finished += 1
        return outputs

    def run(self, lag=1):
        self.owner = Scheduler(self, 20480)
        self.now = self.delay
        self.timeline = []
        self.finished = 0
        jobs = [Request(range(d.length), d.limit) for d in self.demands]
        for j, d in zip(jobs, self.demands):
            j.demand, j.steps = d, 0
        ready = [0] * self.slots
        times = list(self.arrivals)
        step, queued = 0, 0
        while self.finished < len(jobs):
            if step > 1000:
                raise RuntimeError("No progress")
            before = self.finished
            while queued < min(len(jobs), len(ready)) and ready[queued] <= step:
                jobs[queued].created = times[queued]
                self.owner.incoming.put_nowait(jobs[queued])
                queued += 1
            self.owner.step()
            for _ in range(self.finished - before):
                ready.append(step + 1 + lag)
                times.append(self.now)
            step += 1
        if self.owner.live or queued != len(jobs):
            raise RuntimeError("Incomplete simulation")
        return metrics(jobs, self.now)


def load(args):
    rows = [
        (r["input_tokens"], r["max_tokens"])
        for r in map(json.loads, (args.inputs / "longbench24.jsonl").read_bytes().splitlines())
    ]
    results = json.loads(args.http.read_bytes())["cases"]["S4"]["rounds"]
    traces = list(map(json.loads, args.trace.read_bytes().splitlines()))
    return [
        Counterfactual(t, *recover(rows, t, result))
        for t, result in zip(traces, results, strict=True)
    ]


def env():
    return {
        "QWEN_COALESCE_MS": "64",
        "QWEN_COALESCE_ORDER": "shortest",
        "QWEN_DECODE_BURST": "2",
        "QWEN_DECODE_FIRST_MIN_TOKENS": "1",
        "QWEN_DECODE_FIRST_ROUNDS": "1",
        "QWEN_PACKED_PREFILL": "1",
        "QWEN_PREFILL_BALANCE": "1",
        "QWEN_PREFILL_FIXED_TILE": "0",
    }


MODES = {"control": (0, 0), "hold": (2, 0), "pair": (0, 1), "both": (2, 1)}


def settings(mode):
    hold, pair = MODES[mode]
    return {"QWEN_PREFILL_REFILL": str(hold), "QWEN_PREFILL_PAIR": str(pair)}


def joined_modes(full_rounds):
    base = {
        **settings("hold"),
        "QWEN_COALESCE_ORDER": "tier",
        "QWEN_REFILL_ORDER": "tier",
        "QWEN_JOIN_DECODE": "1",
        "QWEN_DECODE_BURST": "1",
        "QWEN_DECODE_FIRST_ROUNDS": "2",
        "QWEN_BURST_MAX_TOKENS": "64",
        "QWEN_REFILL_FULL_ROUNDS": "0",
    }
    return {"joined": base, "full": {**base, "QWEN_REFILL_FULL_ROUNDS": str(full_rounds)}}


def counts(timeline):
    dec = Counter(x for x in timeline if isinstance(x, int))
    shapes = [(False, x) for x in timeline if isinstance(x, tuple)]
    return {
        "prefill_calls": len(shapes),
        "prefill_batches": dict(Counter(len(x) for _, x in shapes)),
        "prefill_shapes_sha256": sha256(json.dumps(shapes).encode()).hexdigest(),
        "decode_calls_by_batch": dict(dec),
        "decode_calls": sum(dec.values()),
        "active_rows": sum(k * v for k, v in dec.items()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "http", "trace"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--flows", type=Path)
    p.add_argument("--joined", action="store_true", help="Use the 0.1.27 S4 control")
    p.add_argument("--full-rounds", type=int, choices=range(1, 13), default=10)
    p.add_argument("--lag", type=int, choices=(0, 1), nargs="+", default=[1])
    args = p.parse_args()
    flows = []
    modes = joined_modes(args.full_rounds) if args.joined else {m: settings(m) for m in MODES}
    with patch.dict(os.environ, env()):
        for number, sim in enumerate(load(args), 1):
            for lag in args.lag:
                for mode, options in modes.items():
                    with patch.dict(os.environ, options):
                        vals = sim.run(lag)
                    if mode in ("control", "joined"):
                        base = vals
                        if lag and sim.timeline != sim.reference:
                            raise ValueError("Control differs from observed event sequence")
                        if lag:
                            flows.append(
                                {
                                    "order": sim.order,
                                    "arrivals_ms": sim.arrivals,
                                    "control": counts(sim.timeline),
                                }
                            )
                    changed = [
                        x for x in sim.timeline if isinstance(x, tuple) and x not in sim.known
                    ]
                    print(
                        json.dumps(
                            {
                                "round": number,
                                "lag": lag,
                                "mode": mode,
                                "est_ms": vals,
                                "delta_ms": [round(x - y, 2) for x, y in zip(vals, base)],
                                "new_shape_rows": sum(map(len, changed)),
                                **counts(sim.timeline),
                            }
                        )
                    )
    if args.flows:
        if not flows:
            p.error("Export requires lag 1 with a matching control")
        digest = sha256((args.inputs / "longbench24.jsonl").read_bytes()).hexdigest()
        args.flows.write_text(
            json.dumps({"input_sha256": digest, "flows": flows}, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
