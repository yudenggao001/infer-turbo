"""Offline per-trace report. Run python tools/kernel_report.py traces --output kernels.json."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path


def traces(paths):
    files = set()
    for path in paths:
        candidates = path.rglob("*.csv") if path.is_dir() else [path]
        found = {p for p in candidates if p.name.startswith(("kernel_details", "op_summary"))}
        if not found:
            raise ValueError(f"No kernel_details*.csv or op_summary*.csv under {path}")
        files.update(found)

    def run(path):
        # The two exports for one torch_npu trace describe the same tasks.
        return next((p for p in path.parents if p.name.endswith("_ascend_pt")), path.parent)

    detailed = {run(p) for p in files if p.name.startswith("kernel_details")}
    for path in sorted(files):
        if path.name.startswith("kernel_details") or run(path) not in detailed:
            yield path


def task_type(kind, name):
    # CANN Level0 often exports a literal N/A in Type, even for ACL graphs.
    op = name if kind in ("", "N/A") else kind
    if op.lower().startswith("hcom_"):
        return op.split("__")[0].rstrip("_")
    return op


def timeline(events, comm_only=None, runs=None):
    """Partition the observed span by active task types, counting each instant once."""
    if not events:
        return None
    counts = [0, 0]
    active = Counter()
    totals = [Decimal(0)] * 4
    last = min(events)[0]
    for stamp, group, change, op in sorted(events):
        state = int(counts[0] > 0) + 2 * int(counts[1] > 0)
        totals[state] += stamp - last
        if comm_only is not None and state == 2 and stamp > last:
            # Never split one interval pro rata across simultaneous collectives.
            key = next(iter(active)) if len(active) == 1 else "mixed"
            comm_only[key] += stamp - last
            if runs is not None:
                if runs and runs[-1][0] == key and runs[-1][2] == last:
                    runs[-1] = (key, runs[-1][1], stamp)
                else:
                    runs.append((key, last, stamp))
        if group:
            active[op] += change
            if not active[op]:
                del active[op]
        counts[group] += change
        last = stamp
    names = ("gap_ms", "other_only_ms", "comm_only_ms", "overlap_ms")
    return {k: round(float(t / 1000), 6) for k, t in zip(names, totals, strict=True)}


def summarize(path):
    times, counts = Counter(), Counter()
    communication = 0.0
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [col.strip().lower() for col in next(reader)]
        if "op type" in header:
            columns = ("op type", "op name", "task type", "task duration(us)")
        else:
            columns = ("type", "name", "accelerator core", "duration(us)")
        kind, name, core, duration = map(header.index, columns)
        stamp = next(
            (
                header.index(key)
                for key in ("start time(us)", "task start time(us)")
                if key in header
            ),
            None,
        )
        events = []
        for row in reader:
            try:
                us = float(row[duration])
                if not math.isfinite(us) or us < 0:
                    raise ValueError
            except (ValueError, IndexError):
                skipped += 1
                continue
            op = task_type(row[kind].strip(), row[name].strip())
            counts[op] += 1
            times[op] += us
            is_comm = row[core].strip().upper() == "COMMUNICATION" or bool(
                re.search("hccl|hcom", op + " " + row[name], re.IGNORECASE)
            )
            if is_comm:
                communication += us
            if stamp is not None:
                try:
                    # CANN exports fractional microseconds even at epoch-scale times.
                    begin = Decimal(row[stamp].strip())
                    if not begin.is_finite():
                        raise ValueError
                    end = begin + Decimal(row[duration].strip())
                    events.extend(((begin, int(is_comm), 1, op), (end, int(is_comm), -1, op)))
                except (InvalidOperation, ValueError, IndexError):
                    # A partial timeline would mistake missing tasks for idle gaps.
                    stamp = None
    total = sum(times.values())
    if not total:
        raise ValueError(f"No positive task duration in {path}")
    labels = re.findall(r"(?<![a-z0-9])(s[1-5]|prefill|decode)(?![a-z0-9])", str(path).lower())
    exposed = Counter()
    runs = []
    intervals = timeline(events, exposed, runs) if stamp is not None else None
    longest = sorted(runs, key=lambda entry: entry[2] - entry[1], reverse=True)[:5]
    return {
        "source": str(path),
        "case": next((s.upper() for s in reversed(labels) if s.startswith("s")), None),
        "phase": next((s for s in reversed(labels) if not s.startswith("s")), None),
        "count": sum(counts.values()),
        "skipped_rows": skipped,
        "total_ms": round(total / 1000, 6),
        "hccl_ms": round(communication / 1000, 6),
        "hccl_pct": round(100 * communication / total, 3),
        "timeline": intervals,
        "comm_only_by_type_ms": (
            {op: round(float(t / 1000), 6) for op, t in exposed.most_common()}
            if intervals is not None
            else None
        ),
        "longest_comm_only": (
            [{"type": op, "ms": round(float((b - a) / 1000), 6)} for op, a, b in longest]
            if intervals is not None
            else None
        ),
        "top10": [
            {
                "type": op,
                "count": counts[op],
                "total_ms": round(us / 1000, 6),
                "pct": round(100 * us / total, 3),
            }
            for op, us in times.most_common(10)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "note": (
            "Each file is separate. Percentages use summed task duration, including overlapping "
            "streams. HCCL includes COMMUNICATION, hcom and hccl rows. These shares do not "
            "measure exposed communication latency or wall-clock speedup. Timeline values "
            "partition the observed span using task intervals. Fused P2P belongs to other. "
            "Comm-only time is counted once per interval, with simultaneous distinct "
            "collectives grouped as mixed. It includes waits and is not a speedup estimate. "
            "Gaps cover intervals without exported tasks, including possible profiler overhead."
        ),
        "reports": [summarize(path) for path in traces(args.paths)],
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
