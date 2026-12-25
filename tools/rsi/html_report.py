"""Build the offline comparison page from the verified measurements."""

import json
from pathlib import Path

from .measurements import PRIMARY, rows
from .policy import FULL, RESULTS, ROOT, check_prefix, quality, read
from .publish import validate_trace


def report_data():
    data = {"rows": list(rows()), "accuracy": {}, "profile": {}, "tasks": {}}
    for label, key in (("原生", "native"), ("MTP", "qweninfer")):
        data["tasks"][label] = {
            k: t["score"] for k, t in FULL[key]["longbench_v1"]["tasks"].items()
        }
    for v, node in PRIMARY.items():
        if not (RESULTS / f"{v}.json").is_file():
            continue
        a = read(RESULTS / f"{v}-full-accuracy.json")
        lb = a["dspark"]["longbench_v1"]
        q = quality(a["dspark"]["gsm8k"], lb)
        data["accuracy"][v] = dict(
            q,
            positions=check_prefix(a["same_prefix"]),
            truncated=lb["truncated"],
            empty=lb["empty"],
        )
        data["tasks"][v] = {k: t["score"] for k, t in lb["tasks"].items()}
        prof = data["profile"][v] = {}
        for k, t in read(RESULTS / f"{v}-profiling.json")["cases"].items():
            validate_trace(k, t)
            c = t["counts"]
            totals = [c.get(p + "_emitted", 0) for p in ("dspark", "mtp", "history")]
            prof[k] = {
                "node": node,
                "time": t["synchronized_wall_ms"],
                "pre": t["prefill"]["ms"],
                "calls": c["calls"],
                "dspark": c["decode_dspark"],
                "accept": c["dspark_verified"] / c["dspark_proposed"],
                "tokens": totals + [c["corrections"] + t["requests"]],
            }
    return data


def build():
    page = Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    blob = json.dumps(
        report_data(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    (ROOT / "RSI-910B4.html").write_text(
        page.replace("<!--MEASUREMENTS-->", blob), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
