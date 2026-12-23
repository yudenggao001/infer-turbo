"""Score a complete run in source order. Only aggregated results may be shared."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean

from qwen_engine.bench import answer


def digest(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def summary(records):
    return {
        "count": len(records),
        "input_tokens": sum(r["length"] for r in records),
        "max_input": max(r["length"] for r in records),
        "max_raw": max(r["raw"] for r in records),
        "truncated": sum(r["raw"] != r["length"] for r in records),
        "output_tokens": sum(r["out"] for r in records),
        "capped": sum(r["finish"] == "length" for r in records),
        "empty": sum(not r["text"].strip() for r in records),
    }


def gsm(pred):
    rows = [json.loads(line) for line in Path("test.jsonl").read_bytes().splitlines()]
    require(len(rows) == len(pred) == 1319, "Expected 1319 GSM8K examples")
    correct = invalid = capped_correct = 0
    for i, r in enumerate(rows):
        x = pred[f"gsm8k:{i}"]
        truth = answer(r["answer"])
        require(truth is not None and x["limit"] == 2048, "Invalid reference or cap")
        guess = answer(x["text"])
        invalid += guess is None
        correct += guess == truth
        capped_correct += guess == truth and x["finish"] == "length"
    return {
        "correct": correct,
        "invalid": invalid,
        "capped_correct": capped_correct,
        "accuracy_pct": round(100 * correct / len(rows), 4),
        "data_sha256": digest("test.jsonl"),
    }


def final_answer(text):
    """Strip one leading reasoning block. Never score an unfinished trace as an answer."""
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return text, "plain"
    _, closed, tail = stripped.partition("</think>")
    if not closed:
        return "", "unfinished"
    return tail.lstrip(), "closed"


def longbench(pred):
    # Use reviewed copies of the official LongBench v1 evaluation files.
    for filename, expected in {
        "eval.py": "1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721",
        "metrics.py": "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
    }.items():
        require(digest(filename) == expected, "Unexpected official scorer revision")
    sys.path.insert(0, str(Path.cwd()))
    from eval import dataset2metric, scorer

    tasks = {}
    limits = json.loads(Path("dataset2maxlen.json").read_bytes())
    require(len(limits) == 21 and set(limits) == set(dataset2metric), "Task list mismatch")
    with zipfile.ZipFile("data.zip") as z:
        for task, limit in limits.items():
            rec = []
            refs = []
            classes = None
            for i, line in enumerate(z.open(f"data/{task}.jsonl")):
                ref = json.loads(line)
                x = pred[f"{task}:{i}"]
                require(x["limit"] == limit, "Unexpected task cap")
                refs.append(ref["answers"])
                classes = ref["all_classes"]
                rec.append(x)
            raw = [x["text"] for x in rec]
            answers, states = zip(*(final_answer(text) for text in raw), strict=True)
            raw_score = scorer(task, raw, refs, classes)
            value = (
                raw_score
                if states.count("plain") == len(raw)
                else scorer(task, answers, refs, classes)
            )
            tasks[task] = dict(
                score=value,
                raw_score=raw_score,
                closed=states.count("closed"),
                unfinished=states.count("unfinished"),
                empty_after_extraction=sum(not text.strip() for text in answers),
                metric=dataset2metric[task].__name__,
                cap=limit,
                **summary(rec),
            )
            print(task, len(rec), value, flush=True)
    require(
        sum(t["count"] for t in tasks.values()) == len(pred) == 4750, "Expected 4750 predictions"
    )
    return {
        "macro": round(mean(t["score"] for t in tasks.values()), 4),
        "raw_macro": round(mean(t["raw_score"] for t in tasks.values()), 4),
        "extraction": "leading-think-v1",
        "tasks": tasks,
        "sha256": {
            f: digest(f)
            for f in [
                "data.zip",
                "dataset2prompt.json",
                "dataset2maxlen.json",
                "metrics.py",
                "eval.py",
            ]
        },
    }


def main(mode):
    name = mode + ".pred.jsonl"
    pred = {}
    with open(name, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            require(r["id"] not in pred, "Duplicate prediction")
            require(
                0 < r["out"] <= r["limit"] and r["length"] + r["limit"] <= 75808, "Invalid length"
            )
            require(
                r["finish"] == "stop" or (r["finish"] == "length" and r["out"] == r["limit"]),
                "Invalid finish reason",
            )
            pred[r["id"]] = r
    report = dict(
        pred_sha256=digest(name),
        **summary(pred.values()),
        **{"gsm": gsm, "lb": longbench}[mode](pred),
    )
    Path(mode + ".summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k not in ("tasks", "sha256")})


if __name__ == "__main__":
    main(sys.argv[1])
