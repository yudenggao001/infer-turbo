"""Reconstruct one three-lane TP4 RS target prefill from one rank's kernel_details.csv."""

import argparse
import csv
import io
import itertools
import json
import statistics
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    name: str

    @property
    def ns(self):
        return self.end - self.start


def read_rows(source):
    """Convert epoch-scale microsecond stamps to integer ns without a float roundtrip."""
    rows = csv.reader(source)
    fields = [v.strip().lower() for v in next(rows)]
    if "op name" in fields:
        cols = ("op name", "task start time(us)", "task duration(us)")
    else:
        cols = ("name", "start time(us)", "duration(us)")
    name, start, duration = map(fields.index, cols)
    result = []
    for i, row in enumerate(rows, 2):
        if not row:
            continue
        t = int(Decimal(row[start].strip()) * 1000)
        d = int(Decimal(row[duration].strip()) * 1000)
        if d < 0:
            raise ValueError(f"Negative duration on CSV record {i}")
        result.append(Span(t, t + d, row[name].strip().lower()))
    return sorted(result, key=lambda e: e.start)


def read(path, match):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return read_rows(f)
    with tarfile.open(path) as archive:
        files = [
            m
            for m in archive
            if m.isfile()
            and match in m.name
            and Path(m.name).name.startswith("kernel_details")
            and m.name.endswith(".csv")
        ]
        if len(files) != 1:
            raise ValueError("Choose one kernel_details CSV using --member")
        with io.TextIOWrapper(archive.extractfile(files[0]), encoding="utf-8-sig", newline="") as f:
            return read_rows(f)


def schedule(layers, order):
    jobs = [(s, lane) for s in range(layers * 2) for lane in range(3)]
    if order == "stagger":
        jobs.sort(key=lambda x: (x[0] * 3 + 2 * x[1], x[0]))
    return jobs


def marker(e):
    for part, code in (
        ("qkv17_mixed", "qkv"),
        ("gate16_mixed", "gate"),
        ("mlp22_down", "ring"),
        ("xllmw8a8quantmatmul", "int8"),
        ("aclnnmatmul_matmulv3common", "out"),
    ):
        if part in e.name:
            return code
    return None


@dataclass
class Job:
    stage: int
    lane: int
    kind: str
    dep: int
    side: int
    start: int
    first: Span
    last: Span
    rs: Span
    norm: Span | None
    ab: Span | None
    gathers: list

    @property
    def ready(self):
        return self.gathers[-1].end


def reconstruct(events, order="auto", layers=64):
    """Fail closed on partial windows, mismatched operator names or different schedules."""
    rs = [e for e in events if "hcom_reducescatter" in e.name]
    if layers < 4 or layers % 4 or len(rs) != 6 * layers:
        raise ValueError(f"Expected one full window with {6 * layers} RS, saw {len(rs)}")
    ag = [e for e in events if "hcom_allgather" in e.name and e.start >= rs[0].start]
    core = [e for e in events if marker(e)]
    rms = [e for e in events if e.name in ("rmsnorm", "aclnnrmsnorm")]
    norms = [
        e
        for e in events
        if "gammaaddrmsnormquant" in e.name and rs[0].start <= e.start < rs[-1].end
    ]
    # The first GDN layer's three narrow projections are on the compute stream.
    ab = [e for e in events if "aclnnmatmul_matmulcommon_" in e.name][3:]
    if len(core) < len(rs) * 2 or len(rms) < 3 or len(norms) != len(rs) - 3:
        raise ValueError("Incomplete QKV17, Gate16, output or normalization markers")
    if order == "auto":
        order = "stagger" if marker(core[4]) == "gate" else "wave"
    by_stage, sides, jobs = {}, {}, []
    gi = ni = bi = 0
    for i, (s, lane) in enumerate(schedule(layers, order)):
        kind = "ffn" if s % 2 else "fia" if s // 2 % 4 == 3 else "gdn"
        first, last = core[2 * i : 2 * i + 2]
        expected = {
            "ffn": ("gate", ("int8", "ring")),
            "gdn": ("qkv", ("out",)),
            "fia": ("int8", ("int8",)),
        }[kind]
        if marker(first) != expected[0] or marker(last) not in expected[1]:
            raise ValueError(f"Main kernel sequence disagrees at stage {s}, lane {lane}")
        start = first.start if s else rms[lane].start
        final = s == layers * 2 - 1
        dual = kind == "ffn" and not final and (s // 2 + 1) % 4 != 3
        n = 1 if final else 2 + int(dual)
        gathers = ag[gi : gi + n]
        if len(gathers) != n or (dual and bi >= len(ab)):
            raise ValueError("Missing all-gather or local A/B projection")
        norm, proj = None if final else norms[ni], ab[bi] if dual else None
        gi, ni, bi = gi + n, ni + int(not final), bi + int(dual)
        dep = by_stage.get((s - 1, lane), -1)
        side = sides.get(lane % 2, -1)
        # Verify every edge used by the timing model, including the independent
        # communicator for gathers and fixed same-side stream serialization.
        serial = [first, last, rs[i]] + ([norm] if norm else []) + gathers
        if (
            start > first.start
            or any(a.end > b.start for a, b in itertools.pairwise(serial))
            or (proj and (norm.end > proj.start or proj.end > gathers[-1].start))
            or (i and jobs[-1].last.end > start)
            or (i and jobs[-1].rs.end > rs[i].start)
            or (i and jobs[-1].ready > gathers[0].start)
            or (dep >= 0 and jobs[dep].ready > start)
            or (side >= 0 and jobs[side].ready > rs[i].start)
        ):
            raise ValueError(f"Invalid timing or unsupported dependency at stage {s}, lane {lane}")
        jobs.append(Job(s, lane, kind, dep, side, start, first, last, rs[i], norm, proj, gathers))
        by_stage[s, lane] = sides[lane % 2] = i
    return order, jobs


def intersect(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def partition(jobs):
    """Attribute only the idle main-stream interval still blocked on the preceding lane write."""
    rows = []
    base = jobs[0].start
    for i, j in enumerate(jobs):
        prev = jobs[i - 1].last.end if i else j.start
        prev_rs = jobs[i - 1].rs.end if i else j.start
        side = jobs[j.side].ready if j.side >= 0 else j.start
        dep = jobs[j.dep] if j.dep >= 0 else None
        # Split each blocked interval at the producer's own task boundaries.
        # A running collective can itself include queueing or cross-rank skew.
        stall = max(0, dep.ready - prev) if dep else 0
        queue = max(0, dep.rs.start - prev) if dep else 0
        reduce = intersect(prev, j.start, dep.rs.start, dep.rs.end) if dep else 0
        gamma = intersect(prev, j.start, dep.rs.end, dep.gathers[0].start) if dep else 0
        gather = max(0, dep.ready - max(prev, dep.gathers[0].start)) if dep else 0
        on_ag = sum(intersect(prev, j.start, e.start, e.end) for e in dep.gathers) if dep else 0
        if queue + reduce + gamma + gather != stall:
            raise AssertionError("Wait intervals did not partition exactly")
        rows.append(
            {
                "index": i,
                "stage": j.stage,
                "layer": j.stage // 2,
                "lane": j.lane,
                "kind": j.kind,
                "dependency": j.dep,
                "first_ns": j.start - base,
                "main_ns": j.last.end - j.start,
                "rs_start_ns": j.rs.start - base,
                "rs_ns": j.rs.ns,
                "local_ns": j.gathers[0].start - j.rs.end,
                "ag_span_ns": j.ready - j.gathers[0].start,
                "same_stream_delay_ns": max(0, side - max(j.last.end, prev_rs)),
                "gap_ns": j.start - prev,
                "blocked_ns": stall,
                "other_ns": j.start - prev - stall,
                "waiting_for_launch_ns": queue,
                "waiting_for_rs_ns": reduce,
                "waiting_before_ag_ns": gamma,
                "waiting_for_ag_ns": gather,
                "within_ag_calls_ns": on_ag,
                "between_ag_calls_ns": gather - on_ag,
            }
        )
    return rows


def replay(jobs, *, rs_cap=0, independent=False):
    """Frozen service times only. Preserve measured slack after the latest dependency."""
    ends, reduced, ready = [], [], []
    base = jobs[0].start
    for i, j in enumerate(jobs):
        delay = j.start - max(
            jobs[i - 1].last.end if i else base, jobs[j.dep].ready if j.dep >= 0 else base
        )
        start = max(ends[-1] if i else base, ready[j.dep] if j.dep >= 0 else base) + delay
        ends.append(start + j.last.end - j.start)
        lag = j.rs.start - max(
            j.last.end,
            jobs[i - 1].rs.end if i else base,
            jobs[j.side].ready if j.side >= 0 else base,
        )
        rs = (
            max(
                ends[i],
                reduced[-1] if i else base,
                ready[j.side] if j.side >= 0 and not independent else base,
            )
            + lag
        )
        reduced.append(rs + (min(j.rs.ns, rs_cap) if rs_cap else j.rs.ns))
        # Local norm can run while the preceding AG drains. Keep both the
        # measured local completion delay and the previous AG's serial edge.
        ag = max(reduced[-1] + j.gathers[0].start - j.rs.end, ready[-1] if i else base)
        ready.append(ag + j.ready - j.gathers[0].start)
    return ready[-1] - base


def ms(value):
    return round(value / 1e6, 6)


def summarize(events, *, order="auto", layers=64, cap_us=4000):
    if cap_us <= 0:
        raise ValueError("Require a positive RS sensitivity cap")
    order, jobs = reconstruct(events, order, layers)
    rows = partition(jobs)
    span = jobs[-1].ready - jobs[0].start
    drain = jobs[-1].ready - jobs[-1].last.end
    if replay(jobs) != span or sum(r["main_ns"] + r["gap_ns"] for r in rows) + drain != span:
        raise AssertionError("Trace accounting did not close")
    keys = (
        "main",
        "gap",
        "blocked",
        "other",
        "waiting_for_launch",
        "waiting_for_rs",
        "waiting_before_ag",
        "waiting_for_ag",
        "within_ag_calls",
        "between_ag_calls",
        "same_stream_delay",
    )
    sums = {k: ms(sum(r[k + "_ns"] for r in rows)) for k in keys}
    top = sorted((r for r in rows if r["blocked_ns"]), key=lambda r: -r["blocked_ns"])
    leading = [
        {
            "consumer": r["index"],
            "producer": r["dependency"],
            "layer": r["layer"],
            "blocked_ms": ms(r["blocked_ns"]),
            "rs_ms": ms(jobs[r["dependency"]].rs.ns),
        }
        for r in top[:10]
    ]
    cap = cap_us * 1000
    clipped = replay(jobs, rs_cap=cap)
    # Endpoint co-execution is descriptive. It does not estimate causal speedup.
    overlap = defaultdict(list)
    for j in jobs:
        for role, op in (("first", j.first), ("last", j.last)):
            busy = sum(intersect(op.start, op.end, k.rs.start, k.rs.end) for k in jobs)
            level = "low" if 5 * busy <= op.ns else "high" if 5 * busy >= 4 * op.ns else "mid"
            overlap[f"{j.kind}_{role}_{marker(op)}_{level}"].append(op.ns)
    streams = {
        "rs": [j.rs for j in jobs],
        "ag": [e for j in jobs for e in j.gathers],
        "gamma": [j.norm for j in jobs if j.norm],
        "ab": [j.ab for j in jobs if j.ab],
    }
    # These per-stream totals may overlap and must not be added together.
    by_stream = {
        k: {
            "sum_ms": ms(sum(e.ns for e in seq)),
            "during_main_stage_ms": ms(
                sum(intersect(e.start, e.end, j.start, j.last.end) for e in seq for j in jobs)
            ),
        }
        for k, seq in streams.items()
    }
    report = {
        "order": order,
        "layers": layers,
        "counts": {
            "stages": len(jobs),
            "rs": len(jobs),
            "ag": sum(len(j.gathers) for j in jobs),
            "gamma": sum(j.norm is not None for j in jobs),
            "ab": sum(j.ab is not None for j in jobs),
            "markers": dict(Counter(marker(j.last) for j in jobs)),
        },
        "span_ms": ms(span),
        "final_drain_ms": ms(drain),
        "totals_ms": sums,
        "overlap": by_stream,
        "largest_dependency_gaps": leading,
        "sensitivity": {
            "rs_cap_us": cap_us,
            "rs_count_above_cap": sum(j.rs.ns > cap for j in jobs),
            "with_cap_ms": ms(clipped),
            "capped_wait_plus_drain_ms": ms(
                clipped - sum(r["main_ns"] + r["other_ns"] for r in rows)
            ),
            "without_same_stream_edge_ms": ms(replay(jobs, independent=True)),
            "with_cap_without_same_stream_edge_ms": ms(replay(jobs, rs_cap=cap, independent=True)),
        },
        "kernel_by_rs_overlap": {
            k: {"n": len(v), "median_us": statistics.median(v) / 1000}
            for k, v in sorted(overlap.items())
        },
    }
    return report, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--member", default="", help="Unique CSV substring in a tar archive")
    p.add_argument("--layers", type=int, default=64)
    p.add_argument("--order", choices=["auto", "wave", "stagger"], default="auto")
    p.add_argument("--cap-us", type=int, default=4000)
    p.add_argument("--stages", type=Path, help="New CSV for relative stage times")
    args = p.parse_args()
    report, rows = summarize(
        read(args.input, args.member), order=args.order, layers=args.layers, cap_us=args.cap_us
    )
    if args.stages:
        with args.stages.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
