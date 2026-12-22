"""Offline per-trace report. Run python tools/kernel_report.py traces --output kernels.json."""

import argparse
import csv
import json
import math
import re
from collections import Counter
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
            if row[core].strip().upper() == "COMMUNICATION" or re.search(
                "hccl|hcom", op + " " + row[name], re.IGNORECASE
            ):
                communication += us
    total = sum(times.values())
    if not total:
        raise ValueError(f"No positive task duration in {path}")
    labels = re.findall(r"(?<![a-z0-9])(s[1-5]|prefill|decode)(?![a-z0-9])", str(path).lower())
    return {
        "source": str(path),
        "case": next((s.upper() for s in reversed(labels) if s.startswith("s")), None),
        "phase": next((s for s in reversed(labels) if not s.startswith("s")), None),
        "count": sum(counts.values()),
        "skipped_rows": skipped,
        "total_ms": round(total / 1000, 6),
        "hccl_ms": round(communication / 1000, 6),
        "hccl_pct": round(100 * communication / total, 3),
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
            "measure exposed communication latency or wall-clock speedup."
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
