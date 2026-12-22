"""Run identical, frozen token-ID workloads against two completion servers."""

import argparse
import hashlib
import http.client
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import NamedTuple
from urllib.parse import urlsplit


class Case(NamedTuple):
    dataset: str
    concurrency: int
    requests: int
    prompt_len: int | None
    output_len: int | None


CASES = {
    "S1": Case("synthetic_8k8k", 8, 64, 8192, 8192),
    "S2": Case("synthetic_20k300", 4, 32, 20480, 300),
    "S3": Case("gsm8k64", 8, 64, None, None),
    "S4": Case("longbench24", 8, 24, None, None),
    "S5": Case("synthetic_20k300", 1, 8, 20480, 300),
}
TASK_LIMITS = {
    "qasper": 128,
    "hotpotqa": 32,
    "passage_count": 32,
    "trec": 64,
    "lcc": 64,
    "gov_report": 512,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_ids(value):
    return isinstance(value, list) and all(type(t) is int and t >= 0 for t in value)


def answer(text):
    """Frozen GSM8K scoring uses the last #### and a normalized decimal."""
    _, marker, tail = text.rpartition("####")
    tail = tail.replace(",", "").replace("$", "").replace("**", "").strip()
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\.?", tail)
    return Decimal(match[1]) if marker and match else None


def words(text):
    return re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", text.lower())).split()


def longbench_score(task, text, reference):
    """Subset diagnostics using the local validation rules, in [0, 1]."""
    first_line = text.strip().partition("\n")[0].strip()
    if task == "trec":
        return float(words(first_line) == words(reference))
    if task == "lcc":
        return SequenceMatcher(None, first_line, reference.strip(), autojunk=False).ratio()
    if task == "passage_count":
        numbers = re.findall(r"\d+", text)
        return numbers.count(reference.strip()) / max(1, len(numbers))
    prediction, target = words(text), words(reference)
    if task in ("qasper", "hotpotqa"):
        if not prediction and not target:
            return 1.0
        overlap = sum((Counter(prediction) & Counter(target)).values())
    elif task == "gov_report":
        # Word-level longest common subsequence using one previous row.
        row = [0] * (len(target) + 1)
        for token in prediction:
            prev, row = row, [0]
            for j, other in enumerate(target):
                row.append(prev[j] + 1 if token == other else max(row[-1], prev[j + 1]))
        overlap = row[-1]
    else:
        raise ValueError(f"Unsupported task {task}")
    return 2 * overlap / max(1, len(prediction) + len(target))


def read_inputs(folder, name):
    case = CASES[name]
    raw = (folder / f"{case.dataset}.jsonl").read_bytes()
    # S5 reuses the first eight S2 prompts in the exact same order.
    rows = [json.loads(line) for line in raw.splitlines()[: case.requests]]
    require(
        len(rows) == len({r["id"] for r in rows}) == case.requests,
        f"{name}: wrong or duplicate IDs",
    )
    for r in rows:
        prompt = r["prompt"]
        require(prompt and token_ids(prompt), f"{name}: expected non-empty token IDs")
        require(r.get("input_tokens", len(prompt)) == len(prompt), f"{name}: input length mismatch")
        require(r["ignore_eos"] is (case.output_len is not None), f"{name}: wrong EOS policy")
        if case.output_len:
            require(
                len(prompt) == case.prompt_len and r["max_tokens"] == case.output_len,
                f"{name}: wrong synthetic lengths",
            )
        elif name == "S3":
            require(
                r["max_tokens"] == 2048 and answer(r["reference_answer"]) is not None,
                "S3: invalid token limit or missing numeric reference",
            )
        else:
            require(
                r["max_tokens"] == TASK_LIMITS[r["task"]] and r["reference_answers"],
                "S4: invalid task limit or missing references",
            )
    if name == "S4":
        require(
            Counter(r["task"] for r in rows) == {t: 4 for t in TASK_LIMITS},
            "S4: expected four examples per task",
        )
    return hashlib.sha256(raw).hexdigest(), rows


@contextmanager
def post(server, path, payload):
    address = urlsplit(server)
    require(
        address.scheme in ("http", "https")
        and address.hostname
        and not address.username
        and not address.query
        and not address.fragment,
        "Invalid server URL",
    )
    connect = (
        http.client.HTTPSConnection if address.scheme == "https" else http.client.HTTPConnection
    )
    connection = connect(address.hostname, address.port, timeout=900)
    try:
        connection.request(
            "POST",
            address.path.rstrip("/") + path,
            json.dumps(payload),
            {"Content-Type": "application/json", "Connection": "close"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(512)!r}")
            yield response
    finally:
        connection.close()


def request(url, model, row, warmup=False):
    cap = min(64, row["max_tokens"]) if warmup else row["max_tokens"]
    fixed = warmup or row["ignore_eos"]
    payload = {
        "model": model,
        "prompt": row["prompt"],
        "max_tokens": cap,
        "ignore_eos": fixed,
        "temperature": 0,
        "seed": 42,
        "repetition_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    ids, texts = [], []
    usage = finish = first = last = None
    start = perf_counter()
    with post(url, "/v1/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            elapsed = (perf_counter() - start) * 1000
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            require(not event.get("error"), str(event.get("error")))
            usage = event.get("usage") or usage
            for part in event.get("choices", []):
                chunk = part.get("token_ids") or []
                if chunk:
                    require(
                        token_ids(chunk) and not finish,
                        "Unexpected token IDs after finish or bad IDs",
                    )
                    if first is None:
                        first = elapsed
                    last = elapsed
                    ids.extend(chunk)
                texts.append(part.get("text") or "")
                finish = part.get("finish_reason") or finish
        else:
            raise ValueError("Stream ended before [DONE]")
    require(
        usage
        and usage["prompt_tokens"] == len(row["prompt"])
        and usage["completion_tokens"] == len(ids)
        and 0 < len(ids) <= cap,
        "Token usage mismatch",
    )
    require(
        (finish == "length" and len(ids) == cap) or (finish == "stop" and not fixed),
        "Invalid finish reason or truncated generation",
    )
    return {
        "id": row["id"],
        "ttft_ms": first,
        "last_ms": last,
        "finish": finish,
        "ids": ids,
        "text": "".join(texts),
    }


def measure(url, model, case, rows, tokenizer=None):
    with ThreadPoolExecutor(case.concurrency) as pool:
        list(pool.map(lambda r: request(url, model, r, True), rows[: case.concurrency]))
        with post(url, "/reset_prefix_cache", {}) as response:
            require(json.load(response).get("success") is True, "Cache reset failed")
        start = perf_counter()
        samples = list(pool.map(lambda r: request(url, model, r), rows))
        wall = perf_counter() - start
    # Do not include scoring, local decoding or writing results in the timed interval.
    return score_round(case, rows, samples, wall, tokenizer)


def score_round(case, rows, samples, wall, tokenizer=None):
    if not case.output_len and tokenizer is None:
        require(any(s["text"] for s in samples), "S3/S4 need text or --tokenizer")
    for item, sample in zip(rows, samples):
        ids, text = sample.pop("ids"), sample.pop("text")
        sample["output_tokens"] = len(ids)
        sample["output_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        sample["repetitive"] = len(ids) >= 32 and max(Counter(ids).values()) >= 0.9 * len(ids)
        if not case.output_len:
            if tokenizer is not None:
                text = tokenizer.decode(ids, skip_special_tokens=True)
            if "reference_answer" in item:
                sample["score"] = float(answer(text) == answer(item["reference_answer"]))
            else:
                sample["score"] = max(
                    longbench_score(item["task"], text, str(ref))
                    for ref in item["reference_answers"]
                )
    return {"wall_s": wall, "samples": samples}


def summarize(name, rounds):
    case = CASES[name]
    samples = [s for r in rounds for s in r["samples"]]
    wall = sum(r["wall_s"] for r in rounds)
    for r in rounds:
        require(
            0 < r["wall_s"] < math.inf
            and len(r["samples"]) == case.requests
            and len({s["id"] for s in r["samples"]}) == case.requests,
            f"{name}: incomplete round",
        )
    for sample in samples:
        n = sample["output_tokens"]
        require(
            type(n) is int
            and n > 0
            and (n == case.output_len if case.output_len else 0 <= sample["score"] <= 1),
            f"{name}: invalid output length or score",
        )
        require(0 <= sample["ttft_ms"] <= sample["last_ms"] < math.inf, f"{name}: invalid timings")
    total = sum(s["output_tokens"] for s in samples)
    tpot = [
        (s["last_ms"] - s["ttft_ms"]) / (s["output_tokens"] - 1)
        for s in samples
        if s["output_tokens"] > 1
    ]
    ttft = [s["ttft_ms"] for s in samples]

    def p95(values):
        return sorted(values)[math.ceil(0.95 * len(values)) - 1]

    return {
        "output_tokens": total,
        "requests": len(samples),
        "wall_s": wall,
        "tok_s": total / wall,
        "requests_s": len(samples) / wall,
        "ttft_ms": mean(ttft),
        "p95_ttft_ms": p95(ttft),
        "tpot_ms": mean(tpot) if tpot else None,
        "p95_tpot_ms": p95(tpot) if tpot else None,
        "repetitive": sum(s["repetitive"] for s in samples),
        "capped": sum(s["finish"] == "length" for s in samples),
        "quality_pct": None if case.output_len else 100 * mean(s["score"] for s in samples),
    }


def run(args):
    require(args.tp > 0 and args.rounds > 0, "TP and rounds must be positive")
    require(len(set(args.cases)) == len(args.cases), "Duplicate cases")
    require(not args.output.exists(), f"Result file already exists: {args.output}")
    workloads = {name: read_inputs(args.inputs, name) for name in args.cases}
    tokenizer = tokenizer_sha256 = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        path = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
        tokenizer_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        tokenizer = Tokenizer.from_file(str(path))
    results = {}
    config = {
        "checkpoint": args.checkpoint,
        "hardware": args.hardware,
        "tp": args.tp,
        "rounds": args.rounds,
        "model": args.model,
        "tokenizer_sha256": tokenizer_sha256,
        "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for name, (digest, items) in workloads.items():
        rounds = []
        for i in range(args.rounds):
            print(f"{name} {i + 1}/{args.rounds}", flush=True)
            rounds.append(measure(args.url, args.model, CASES[name], items, tokenizer))
        summary = summarize(name, rounds)
        print(json.dumps(summary), flush=True)
        results[name] = {"data_sha256": digest, "rounds": rounds, "summary": summary}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump({"config": config, "cases": results}, f, indent=2, allow_nan=False)


def compare(baseline, candidate):
    config = baseline["config"]
    require(config == candidate["config"], "Mismatched hardware, model, TP, rounds or client")
    require(
        baseline["cases"] and baseline["cases"].keys() == candidate["cases"].keys(),
        "Cases differ or missing",
    )
    results = {}
    for name, a in baseline["cases"].items():
        b = candidate["cases"][name]
        require(a["data_sha256"] == b["data_sha256"], f"{name}: datasets differ")
        require(
            len(a["rounds"]) == len(b["rounds"]) == config["rounds"] > 0, f"{name}: rounds differ"
        )
        left, right = (summarize(name, side["rounds"]) for side in (a, b))
        exact = 0
        for x, y in zip(a["rounds"], b["rounds"]):
            for p, q in zip(x["samples"], y["samples"]):
                require(p["id"] == q["id"], f"{name}: input order differs")
                exact += p["output_sha256"] == q["output_sha256"]
        speedup = right["tok_s"] / left["tok_s"]
        quality = (
            None if CASES[name].output_len else (right["quality_pct"] >= left["quality_pct"] > 0)
        )
        results[name] = {
            "baseline": left,
            "candidate": right,
            "speedup": speedup,
            "throughput_2x": speedup >= 2,
            "exact_sequences": exact,
            "quality_preserved": quality,
        }
    complete = results.keys() == CASES.keys() and config["hardware"] == "910B4"
    passed = all(
        r["throughput_2x"] and r["quality_preserved"] is not False for r in results.values()
    )
    return {
        "mode": "same_client",
        "config": config,
        "cases": results,
        "selected_pass": passed,
        "all_910b4_pass": complete and passed,
    }


def read_json(path):
    return json.loads(path.read_bytes())


def history_round(arm, name, digest, rows, client_sha, suite_sha):
    """Read one original off1/off2 run. Never execute archived scripts."""
    case = CASES[name]
    folder = arm / name
    meta = read_json(folder / "summary.json")
    require(
        meta["valid"]
        and meta["checks"]
        and all(meta["checks"].values())
        and meta["round"] == int(arm.name[-1])
        and meta["ok"] == meta["formal_requests_started"] == case.requests
        and meta["case"]["concurrency"] == case.concurrency
        and meta["case"]["dataset"] == case.dataset
        and meta["seed"] == 42
        and meta["temperature"] == 0
        and meta["model"] == "qwen36"
        and meta["kv_allocation"]["tp"] == 4
        and meta["cache_policy"] == "reset_after_warmup_before_each_round"
        and meta["counters"]["vllm:num_preemptions_total"] == 0
        and meta["selected_ids"] == [item["id"] for item in rows]
        and meta["data_sha256"] == digest
        and meta["client_sha256"] == client_sha
        and meta["suite_sha256"] == suite_sha
        and meta["server_command_sha256"]
        == hashlib.sha256((arm / "command.json").read_bytes()).hexdigest(),
        f"{folder}: incompatible or invalid historical run",
    )
    records = map(json.loads, (folder / "responses.jsonl").read_bytes().splitlines())
    formal = [r for r in records if not r["warmup"]]
    by_id = {r["source_id"]: r for r in formal}
    require(len(by_id) == len(formal) == case.requests, f"{folder}: incomplete history")
    samples = []
    for item in rows:
        r = by_id[item["id"]]
        ids = r["output_ids"]
        require(
            r["status"] == "OK"
            and r["done"]
            and token_ids(ids)
            and r["ignore_eos"] is item["ignore_eos"]
            and r["input_tokens"] == r["usage"]["prompt_tokens"] == len(item["prompt"])
            and r["usage"]["completion_tokens"] == len(ids)
            and 0 < len(ids) <= r["max_tokens"] == item["max_tokens"]
            and (
                (r["finish_reason"] == "length" and len(ids) == item["max_tokens"])
                or (r["finish_reason"] == "stop" and not item["ignore_eos"])
            ),
            f"{folder}: invalid history for {item['id']}",
        )
        samples.append(
            {
                "id": item["id"],
                "ttft_ms": r["ttft_s"] * 1000,
                "last_ms": r["last_token_s"] * 1000,
                "finish": r["finish_reason"],
                "ids": ids,
                "text": r["output_text"],
            }
        )
    require(
        sum(len(r["ids"]) for r in samples) == meta["total_output_tokens"],
        f"{folder}: inconsistent token totals",
    )
    return score_round(case, rows, samples, meta["wall_s"])


def history(root, inputs, candidate=None):
    """Historical V2 evidence is always descriptive, even if the ratio exceeds 2."""
    config = {"checkpoint": "Qwen3.6-27B-W8A8", "hardware": "910B4", "tp": 4}
    if candidate is not None:
        require(
            candidate["cases"] and config.items() <= candidate["config"].items(),
            "Historical reference requires Qwen3.6-27B-W8A8 on 910B4 TP4",
        )
    arms = [root / "off1", root / "off2"]
    for arm in arms:
        workers = read_json(arm / "startup-paths.json")["results"]
        command = read_json(arm / "command.json")
        require(
            (arm / "status").read_text().strip() == "0"
            and len(workers) == 4
            and {w["rank"] for w in workers} == set(range(4))
            and all(not w["loaded"] and ".v2." in w["runner"] for w in workers)
            and command[command.index("--quantization") + 1] == "ascend"
            and json.loads(command[command.index("--speculative-config") + 1])
            == {"method": "mtp", "num_speculative_tokens": 5}
            and json.loads(command[command.index("--compilation-config") + 1])["cudagraph_mode"]
            == "FULL_DECODE_ONLY",
            f"{arm}: expected an unmodified V2 baseline with MTP5",
        )
    frozen = root / "frozen"
    client_sha = hashlib.sha256((frozen / "bench.py").read_bytes()).hexdigest()
    (suite_path,) = (frozen / "runs").glob("*/suite.json")
    suite_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    results = {}
    for name in CASES if candidate is None else candidate["cases"]:
        digest, rows = read_inputs(inputs or (frozen / "data" / "inputs"), name)
        rounds = [history_round(arm, name, digest, rows, client_sha, suite_sha) for arm in arms]
        reference = summarize(name, rounds)
        result = {
            "baseline": reference,
            "target_2x_tok_s": 2 * reference["tok_s"],
            "data_sha256": digest,
        }
        if candidate is not None:
            trial = candidate["cases"][name]
            require(
                trial["data_sha256"] == digest
                and len(trial["rounds"]) == candidate["config"]["rounds"] > 0
                and all(
                    [s["id"] for s in r["samples"]] == [i["id"] for i in rows]
                    for r in trial["rounds"]
                ),
                f"{name}: historical inputs differ",
            )
            current = summarize(name, trial["rounds"])
            result.update(
                candidate=current, speedup_vs_history=current["tok_s"] / reference["tok_s"]
            )
        results[name] = result
    return {
        "mode": "historical_reference_only",
        "baseline_config": config,
        "baseline_rounds": 2,
        "baseline_client_sha256": client_sha,
        "suite_sha256": suite_sha,
        "candidate_config": candidate["config"] if candidate else None,
        "cases": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--inputs", type=Path, required=True)
    runner.add_argument("--url", required=True)
    runner.add_argument("--hardware", required=True, help="Declared device model, e.g. 910B4")
    runner.add_argument(
        "--checkpoint", required=True, help="Exact checkpoint revision and quantization"
    )
    runner.add_argument("--tp", required=True, type=int)
    runner.add_argument("--model", required=True, help="Served model name")
    runner.add_argument("--tokenizer", type=Path, help="Local tokenizer for S3/S4 scoring")
    runner.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    runner.add_argument("--rounds", type=int, default=2)
    runner.add_argument("--output", type=Path, required=True)
    diff = sub.add_parser("compare")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    prior = sub.add_parser("history", help="Read archived V2 off1/off2 results without inference")
    prior.add_argument("evidence", type=Path)
    prior.add_argument("candidate", nargs="?", type=Path)
    prior.add_argument("--inputs", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
        return 0
    if args.command == "history":
        report = history(
            args.evidence, args.inputs, read_json(args.candidate) if args.candidate else None
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    report = compare(read_json(args.baseline), read_json(args.candidate))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["selected_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
