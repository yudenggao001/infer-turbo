"""Generate per-version HTTP latency comparisons from validated history reports."""

import csv
import json
import math
import re
from pathlib import Path

METRICS = ("ttft_ms", "tpot_ms", "p95_ttft_ms", "p95_tpot_ms")


def improvement(baseline, candidate):
    """Return percent less time and reciprocal-time speedup, without early rounding."""
    if any(x is not None and (not math.isfinite(x) or x < 0) for x in (baseline, candidate)):
        raise ValueError("Invalid latency")
    if baseline in (None, 0) or candidate is None:
        return None, None
    return 100 * (1 - candidate / baseline), baseline / candidate if candidate else None


def rows(folder):
    paths = [p for p in folder.glob("*.json") if re.fullmatch(r"\d+\.\d+\.\d+", p.stem)]
    reference = {}
    frozen = folder / "vllm-ascend-0.30.0-mtp5.json"
    has_archive = frozen.exists()
    if has_archive:
        history = json.loads(frozen.read_bytes())
        config = history["baseline_config"]
        for case, pair in history["cases"].items():
            reference[case] = (
                {key: config[key] for key in ("checkpoint", "hardware", "tp")},
                history["suite_sha256"],
                history["baseline_client_sha256"],
                pair["data_sha256"],
                pair["baseline"],
            )
    for path in sorted(paths, key=lambda p: tuple(map(int, p.stem.split("."))), reverse=True):
        doc = json.loads(path.read_bytes())
        if doc["mode"] != "historical_reference_only" or doc["baseline_rounds"] != 2:
            raise ValueError(f"{path}: expected two rounds of archived HTTP data")
        for case, pair in sorted(doc["cases"].items()):
            base, new = pair["baseline"], pair["candidate"]
            source = (
                doc["baseline_config"],
                doc["suite_sha256"],
                doc["baseline_client_sha256"],
                pair["data_sha256"],
                base,
            )
            if (has_archive and case not in reference) or source != reference.setdefault(
                case, source
            ):
                raise ValueError(f"{path}: {case} reference changed")
            result = {"version": path.stem, "case": case}
            for name, series in (("baseline", base), ("candidate", new)):
                result[f"{name}_requests"] = series["requests"]
                result[f"{name}_tokens_per_request"] = series["output_tokens"] / series["requests"]
                result[f"{name}_quality_pct"] = series["quality_pct"]
                result[f"{name}_repetitive"] = series["repetitive"]
            for key in METRICS:
                result[f"baseline_{key}"], result[f"candidate_{key}"] = base[key], new[key]
                result[f"{key}_reduction_pct"], result[f"{key}_speedup"] = improvement(
                    base[key], new[key]
                )
            # Keep legacy CSV columns in place. Latency and throughput have
            # opposite directions and must use the same frozen HTTP run.
            before, after = base["tok_s"], new["tok_s"]
            if any(not math.isfinite(x) or x <= 0 for x in (before, after)):
                raise ValueError(f"{path}: {case} invalid token throughput")
            result["baseline_tok_s"] = before
            result["candidate_tok_s"] = after
            result["throughput_speedup"] = after / before
            for key in METRICS:
                a, b = base[key], new[key]
                result[f"{key}_saved"] = a - b if None not in (a, b) else None
            yield result


def number(x, fmt=".2f", unit=""):
    return "—" if x is None else format(x, fmt) + unit


def throughput_ratio(value):
    # Preserve the side of the 2x gate even for sub-millisecond margins.
    if value is not None and value != 2 and f"{value:.3f}" == "2.000":
        if f"{value:.6f}" == "2.000000":
            return f"{value!r}×"
        return f"{value:.6f}×"
    return number(value, ".3f", "×")


def report(data):
    lines = [
        "# HTTP 时延对照",
        "",
        "## 原生基线",
        "",
        (
            "**原生指未加载加速插件的 vLLM 0.30.0 + vLLM Ascend 0.30.0，使用 V2 执行器和 MTP 5 步。** "
            "模型为 Qwen3.6-27B-W8A8，四张 910B4，TP4，BF16 激活与 SSM 缓存，贪心采样。"
            "开启 `FULL_DECODE_ONLY`、分块预填充和前缀缓存，预热后清空前缀缓存。"
        ),
        "",
        (
            "各版本的吞吐、TTFT、TPOT 共用同一份[历史基线](BENCHMARK.md#离线读取历史基线)。"
            "合并 `off1`、`off2` 两轮正式请求，排除预热，未重跑原生。"
            "**`off` 表示关闭额外加速插件，两轮都启用了 MTP5。** "
            "QwenInfer 各版本测一轮，使用相同的模型、卡型、卡数、冻结输入和并发设置。"
        ),
        "",
        (
            "原生服务上限为 75,808 个上下文位置、每批 8 个请求和 32,768 个 token。"
            "[S1～S5 的实际并发](BENCHMARK.md#冻结输入)依次为 8、4、8、8、1。"
            "QwenInfer 可按场景调整分块、草稿和验证宽度，倍率反映各自完整服务配置的差异。"
        ),
        "",
        "| 场景 | 原生请求数 | 输出 token/s | TTFT 均值 ms | TTFT P95 ms | TPOT 均值 ms/token | TPOT P95 ms/token |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    # An optimization round may only cover a subset of the frozen suite.
    # rows() already verified that the reference never changes across versions.
    for case, row in sorted({item["case"]: item for item in data}.items()):
        cells = [case, str(row["baseline_requests"])]
        for key in ("tok_s", "ttft_ms", "p95_ttft_ms", "tpot_ms", "p95_tpot_ms"):
            cells.append(number(row["baseline_" + key]))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 统计方法",
        "",
        (
            "[两轮原生数据与启动配置](results/vllm-ascend-0.30.0-mtp5.json)中，"
            "`baseline` 为合并统计，`by_round` 为每轮按本页口径重算的指标。"
            "历史客户端在每轮内按线性插值计算 P95，原值另存于 `archived_interpolated_p95_ms`。"
            "本页对两侧统一使用下方的排序取值法。"
        ),
        "",
        "- TTFT 单位为 ms，从客户端发起请求计到第一个含 token ID 的流式响应块，包含排队。",
        "- TPOT 单位为 ms/token。每条至少输出两个 token 的请求，先用末块与首块之差除以输出 token 数减一，再按请求等权统计。一次返回多个 token 时，不能据此推断逐个 token 的到达间隔。",
        "- 均值为算术平均，P95 取升序第 `ceil(0.95 × N)` 项。S5 两边的 P95 都是样本最大值。",
        "- 降幅为 `(1 − 本版时延 / 原生时延) × 100%`，负值表示变慢。加速比为原生时延除以本版时延，按未舍入数值计算。吞吐倍率单列在[迭代记录](ITERATIONS.md)。",
        "- 实测主机和 HTTP 客户端不同，数据用于历史对照。S3、S4 自然结束，输出长度会变化，特别短的回复会放大调度等待对 TPOT 的影响。质量告警和未达标版本一并展示，缺测场景不补值。",
        "",
        "[下载各版本明细 CSV](results/latency.csv) · [测试方法和限制](BENCHMARK.md)",
        "",
        "CSV 同行提供吞吐和时延。以 `_saved` 结尾的列为原生减去本版的时延，负值表示增加。吞吐倍率 `throughput_speedup` 为本版输出 token/s 除以原生输出 token/s。",
        "",
    ]
    for version in dict.fromkeys(row["version"] for row in data):
        subset = [row for row in data if row["version"] == version]
        lines += [f"## [{version}](results/{version}.json)", ""]
        for prefix, title in (("", "均值"), ("p95_", "P95")):
            lines += [
                f"**{title}**",
                "",
                "| 场景 | TTFT 原生 → 本版 | 降幅 | 加速比 | TPOT 原生 → 本版 | 降幅 | 加速比 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for row in subset:
                cells = [row["case"]]
                for name in ("ttft_ms", "tpot_ms"):
                    key = prefix + name
                    cells.extend(
                        [
                            number(row["baseline_" + key])
                            + " → "
                            + number(row["candidate_" + key]),
                            number(row[key + "_reduction_pct"], ".1f", "%"),
                            number(row[key + "_speedup"], ".3f", "×"),
                        ]
                    )
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        lines += [
            "| 场景 | 输出 token/s 原生 → 本版 | 吞吐倍率 | 请求数 原生 → 本版 | 平均输出 token 原生 → 本版 | 得分 原生 → 本版 | 本版重复告警数 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in subset:
            cells = [
                row["case"],
                number(row["baseline_tok_s"]) + " → " + number(row["candidate_tok_s"]),
                throughput_ratio(row["throughput_speedup"]),
            ]
            for k in ("requests", "tokens_per_request", "quality_pct"):
                fmt = "d" if k == "requests" else ".2f"
                a, b = (row[s + "_" + k] for s in ("baseline", "candidate"))
                cells.append(
                    "—" if a is None and b is None else f"{number(a, fmt)} → {number(b, fmt)}"
                )
            cells.append(str(row["candidate_repetitive"]))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    folder = Path(__file__).resolve().parents[1]
    data = list(rows(folder / "results"))
    if not data:
        raise ValueError("No HTTP comparisons found")
    (folder / "LATENCY.md").write_text(report(data), encoding="utf8", newline="\n")
    with (folder / "results" / "latency.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
