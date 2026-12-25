"""Evidence checks shared by archived replay and independent wheel trials."""

import hashlib
import json
import math
from pathlib import Path

from qwen_engine.bench import CASES, require, summarize
from tools.evaluation.dspark_gate import evaluate

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TIMES = ("ttft_ms", "tpot_ms", "p95_ttft_ms", "p95_tpot_ms")
MTP = "0.1.31"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
        return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


NATIVE = read(RESULTS / "vllm-ascend-0.30.0-mtp5.json")["cases"]
FULL = read(RESULTS / "0.1.31-native-full-comparison.json")
CONFIG = read(RESULTS / "0.1.31.json")["candidate_config"]


def check_prefix(cases):
    require(set(cases) == set(CASES), "expected five prefix checks")
    for name, row in cases.items():
        require(
            row.get("case", name) == name
            and type(row["positions"]) is int
            and row["positions"] > 0
            and type(row["mismatches"]) is int
            and row["mismatches"] == 0,
            f"{name}: invalid or divergent prefix check",
        )
    return sum(row["positions"] for row in cases.values())


def quality(gsm, lb):
    require(type(gsm["correct"]) is int, "invalid GSM8K count")
    return dict(evaluate(gsm, lb, FULL["native"]), correct=gsm["correct"], macro=lb["macro"])


def verify(name, case, config):
    require(
        all(
            config[k] == CONFIG[k]
            for k in ("checkpoint", "hardware", "tp", "model", "tokenizer_sha256")
        ),
        f"{name}: hardware, model, TP or tokenizer changed",
    )
    require(case["data_sha256"] == NATIVE[name]["data_sha256"], f"{name}: inputs changed")
    x = case["candidate"]
    rounds = config["rounds"]
    require(
        type(rounds) is int and rounds >= 1 and x["requests"] == CASES[name].requests * rounds,
        f"{name}: request count mismatch",
    )
    for key in ("output_tokens", "wall_s", "tok_s", *TIMES):
        require(
            type(x[key]) in (float, int) and math.isfinite(x[key]) and x[key] > 0,
            f"{name}: invalid {key}",
        )
    if CASES[name].output_len:
        require(
            x["output_tokens"] == CASES[name].output_len * x["requests"],
            f"{name}: truncated output",
        )
    else:
        require(0 <= x["quality_pct"] <= 100, f"{name}: invalid subset score")
    require(
        math.isclose(x["output_tokens"] / x["wall_s"], x["tok_s"], rel_tol=1e-8),
        f"{name}: inconsistent throughput",
    )
    return x


def fresh_case(name, raw, ids, expected_client, rounds):
    """Never accept a benchmark's precomputed summary as a new measurement."""
    config = raw["config"]
    require(
        config["client_sha256"] == expected_client
        and config["rounds"] == rounds
        and list(raw["cases"]) == [name],
        f"{name}: unexpected client or mixed run",
    )
    case = raw["cases"][name]
    measurements = case["rounds"]
    require(
        len(measurements) == rounds
        and all([s["id"] for s in item["samples"]] == ids for item in measurements),
        f"{name}: incomplete or reordered requests",
    )
    x = summarize(name, measurements)
    return verify(name, dict(case, candidate=x), config)


def archive(version):
    data = read(RESULTS / f"{version}.json")
    require(
        set(data["cases"]) == set(CASES) and data["candidate_config"] == CONFIG,
        "inconsistent archive",
    )
    return {k: verify(k, data["cases"][k], CONFIG) for k in CASES}


def decide(acc, measure, best, route):
    """Call measure only after BOTH quality checks. A trial never promotes itself."""
    if not acc["passed"]:
        return {"status": "reject_accuracy", "quality": acc, "next": "定位全量评测中的差异样本"}
    current = measure()
    require(set(current) == set(best) == set(CASES), "incomplete benchmark")
    comparison = {}
    guards, regressions, faster = [], [], []
    for k in CASES:
        x, previous, native = current[k], best[k], NATIVE[k]["baseline"]
        ratio = x["tok_s"] / native["tok_s"]
        gain = x["tok_s"] / previous["tok_s"] - 1
        comparison[k] = {
            "metrics": x,
            "native_x": ratio,
            "gain_vs_best": gain,
            "latency_drop_vs_native": {t: 1 - x[t] / native[t] for t in TIMES},
            "latency_drop_vs_best": {t: 1 - x[t] / previous[t] for t in TIMES},
        }
        if ratio < 2:
            guards.append(f"{k}: <2x")
        if gain < 0 or (route == "dspark" and gain == 0):
            guards.append(f"{k}: throughput vs best")
        if gain > 0:
            faster.append(k)
        if x["repetitive"] or (k in ("S3", "S4") and x["quality_pct"] < native["quality_pct"]):
            guards.append(f"{k}: repetition or subset quality")
        regressions.extend(f"{k}: {t}" for t in TIMES if x[t] > previous[t])
    if not faster:
        guards.append("no throughput improvement")
    priority = min(CASES, key=lambda k: comparison[k]["gain_vs_best"])
    if guards:
        status = "keep_best"
        if any("subset quality" in guard for guard in guards):
            todo = "先检查重复输出和逐题得分差异，再做速度归因。"
        else:
            focus = {
                "S1": "核对长回答的每轮有效产出、历史命中与验证宽度",
                "S2": "分离四路长输入的预填充耗时、通信等待和草稿开销",
                "S3": "检查短图命中率、自然停止长度与请求完成率",
                "S4": "对齐预填充和解码时间线，检查短回答等待及 P95",
                "S5": "统计单路首候选拒绝、每轮产出与各草稿路径调用次数",
            }
            todo = f"优先剖析 {priority}，{focus[priority]}。"
    elif regressions:
        status, todo = "review_latency", f"先复核时延回退 {regressions[0]}"
    else:
        status, todo = "eligible", "用同一候选独立复测，确认后才可更新最佳版本"
    return {
        "status": status,
        "quality": acc,
        "cases": comparison,
        "guards": guards,
        "latency_regressions": regressions,
        "faster": faster,
        "next": todo,
    }


def replay():
    parity = read(RESULTS / "0.1.31-parity.json")
    samples = [r for g in parity.values() for r in g["parity"]]
    require(
        len(parity) == 5
        and samples
        and all(
            r["graph_trace_equal"]
            and r["single_step_top1_matches"] == r["single_step_positions"] > 0
            for r in samples
        ),
        "bad MTP audit",
    )
    anchor = FULL["qweninfer"]
    q = quality(anchor["gsm8k"], anchor["longbench_v1"])
    require(q["passed"], "invalid MTP reference")
    best = archive(MTP)
    records = {}
    for version in ("0.1.32", "0.1.33", "0.1.34"):
        a = read(RESULTS / f"{version}-full-accuracy.json")
        count = check_prefix(a["same_prefix"])
        q2 = quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
        verdict = decide(q2, lambda v=version: archive(v), best, "dspark")
        records[version] = dict(verdict, positions=count, reuse=a.get("accuracy_reuse"))
    for record in sorted(RESULTS.glob("0.1.*-full-accuracy.json")):
        version = record.name.removesuffix("-full-accuracy.json")
        if int(version.split(".")[-1]) < 35:
            continue
        a = read(record)
        count = check_prefix(a["same_prefix"])
        acc = quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
        if version == "0.1.35":
            audit = read(RESULTS / "0.1.35-checks.json")
            require(
                audit["wheel_sha256"] == a["wheel_sha256"]
                and audit["gsm8k"] == a["dspark"]["gsm8k"]
                and a["reconstructed_inputs"] == FULL["checks"]["inputs"],
                "0.1.35 source or input mismatch",
            )
        if not acc["passed"]:
            verdict = decide(acc, None, best, "dspark")
        elif (RESULTS / f"{version}.json").exists():
            data = read(RESULTS / f"{version}.json")
            require(data["wheel_sha256"] == a["wheel_sha256"], "wheel mismatch")
            metrics = {k: verify(k, data["cases"][k], data["candidate_config"]) for k in CASES}
            verdict = decide(acc, lambda m=metrics: m, best, "dspark")
        else:
            verdict = {
                "status": "awaiting_http",
                "quality": acc,
                "next": "两项精度通过，等待完整五场独立 HTTP 结果。",
            }
        records[version] = dict(verdict, positions=count, reuse=a.get("accuracy_reuse"))
    return {
        "mode": "archived_replay_only",
        "reference": MTP,
        "quality": q,
        "positions": sum(r["single_step_positions"] for r in samples),
        "records": records,
    }
