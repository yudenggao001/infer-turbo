"""Regenerate the per-version 910B4 evidence report without starting model services."""

from qwen_engine.bench import CASES, require

from .measurements import PRIMARY, SECONDARY, rows
from .policy import FULL, MTP, RESULTS, ROOT, TIMES, archive, check_prefix, quality, read, verify
from .publish import validate_trace


def overview():
    panels = {}
    for row in rows():
        key = row["version"], row["node"], row["panel"]
        panels.setdefault(key, {})[row["case"]] = row
    labels = {"first": "首轮", "with_restarts": "独立启动", "fixed_three": "每场三轮"}
    table = [
        "## 五场吞吐相对 MTP 的变化",
        "",
        "S1、S3 使用纯 DSpark，S2、S4、S5 使用动态混合。每行来自同一版本、同一节点。正值表示超过 MTP。吞吐超过 MTP 的场数只看该行，不能把两个节点或不同版本的最快结果拼在一起。",
        "",
        "|版本|节点|口径|S1|S2|S3|S4|S5|超过 MTP|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (v, node, kind), obs in panels.items():
        cells = "|".join(f"{obs[k]['mtp_gain_pct']:+.3f}%" for k in CASES)
        wins = sum(obs[k]["mtp_gain_pct"] > 0 for k in CASES)
        table.append(f"|{v}|{node}|{labels[kind]}|{cells}|{wins}/5|")
    table.extend(
        [
            "",
            "“独立启动”合并 S2、S4、S5 的首轮和两次新启动，S1、S3 沿用各自首轮。“每场三轮”在每场新启动的服务上连续测三轮，单独统计。前两种口径包含相同首轮，不能重复计数。参见[精度、吞吐和时延 CSV](results/rsi-910b4.csv)。",
            "",
        ]
    )
    if ("0.1.37", "131", "fixed_three") in panels and ("0.1.37", "125", "fixed_three") in panels:
        table.extend(
            [
                "**0.1.37 的结论**　固定三轮中，131 的 15 次测量均超过历史 MTP。125 的 S2 合并吞吐 178.300 token/s，比 MTP 低 0.071%。两台设备各场合并吞吐均超过原生的 2 倍。首次启动、跨启动合并及连续三轮的差异表明，S2、S4、S5 的小幅领先不能视为跨节点保证。",
                "",
                "131 的五场平均 TTFT 与 TPOT 均有改善，但 S2、S5 的 P95 TPOT 分别增加 8.41% 和 0.04%。控制器将该组标记为 review_latency，未自动替代 MTP。两台机器的 LongBench 使用同一份分片合并评分，不代表两次独立精度评测。",
                "",
            ]
        )
    return table


def results():
    for f in sorted(RESULTS.glob("0.1.*-full-accuracy.json")):
        a = read(f)
        if int(f.name.split("-")[0].split(".")[-1]) >= 35:
            yield a


def ms(x):
    return " / ".join(f"{x[t]:.2f}" for t in TIMES)


def delta(x, ref):
    return " / ".join(f"{(1 - x[t] / ref[t]):+.2%}" for t in TIMES)


def fixed_table(v, p, base, path):
    if not path.exists():
        return []
    validation = read(path)
    outcome = validation["decision"]
    require(
        validation["identity"] == dict(p["identity"], rounds=3) and validation["version"] == v,
        "wrong fixed sweep",
    )
    lines = [
        "",
        f"### 节点 {validation['node']} 每场固定三轮验证",
        "",
        f"每场在新服务上连续测三轮。与前述独立启动分开统计，五个场景都按总输出除以总时间计算。[测量记录](results/{path.name})中有 {len(outcome['faster'])} / 5 场超过 MTP。",
        "",
        "|场景|三轮 token/s|合并 token/s|较 MTP|原生倍率|时延均值及 P95|较 MTP 时延降幅|",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for k in CASES:
        r = outcome["cases"][k]
        x = r["metrics"]
        runs = validation["rounds"][k]
        require(
            len(runs) == 3 and sum(m["output_tokens"] for m in runs) == x["output_tokens"],
            "incomplete fixed sweep",
        )
        speed = " / ".join(f"{m['tok_s']:.3f}" for m in runs)
        lines.append(
            f"|{k}|{speed}|{x['tok_s']:.3f}|{r['gain_vs_best']:+.3%}|{r['native_x']:.3f}×|{ms(x)}|{delta(x, base[k])}|"
        )
    s2 = outcome["cases"]["S2"]["metrics"]
    slow = validation["s2_slowest"]
    lines.extend(
        [
            "",
            f"S2 的 P95 TPOT 为 {s2['p95_tpot_ms']:.2f} ms/token，MTP 为 {base['S2']['p95_tpot_ms']:.2f} ms/token。每轮按 TPOT 降序排列，最慢三条的输入序号从 0 开始。",
            "",
            "|轮次|最慢|第二慢|第三慢|",
            "|---|---:|---:|---:|",
        ]
    )
    for i, run in enumerate(slow, 1):
        cols = "|".join(f"#{s['row']} · {s['tpot_ms']:.2f}" for s in run)
        lines.append(f"|{i}|{cols}|")
    lines.extend(
        [
            "",
            "96 个请求的 P95 是第 5 慢的请求。MTP 历史只有一轮，32 个请求的 P95 是第 2 慢。原始对照没有逐请求时间线，不能从这组数据断言具体算子导致时延回退。",
        ]
    )
    return lines


def report():
    base = archive(MTP)
    lines = [
        "# QwenInfer 在 910B4 上的 DSpark 迭代记录",
        "",
        (
            "模型为 Qwen3.6-27B-W8A8，使用 4 张 910B4 卡做张量并行。S1 至 S5 各自启动服务，逐场发送固定请求。"
            "原生性能引用 [vLLM Ascend 0.30.0 MTP5 两轮存档](results/vllm-ascend-0.30.0-mtp5.json)，"
            "竞争目标为 [QwenInfer 0.1.31 MTP](results/0.1.31.json)。本轮没有重新测量这两个对照。"
        ),
        "",
        *overview(),
        "## 判定方法",
        "",
        (
            "1. 同前缀目标预测零差异，GSM8K 全量至少答对 1,271 / 1,319，LongBench v1 全量 4,750 条、21 项宏平均至少 52.0043。"
            "GSM8K 按 S3 配置、LongBench 按 S4 配置执行。全量结果不代表每种场景配置都单独跑过两套数据集。"
        ),
        (
            "2. 精度达标后，按单场 HTTP 输出 token/s 严格大于 MTP 判断胜负。"
            "时延升降及原生倍率单列。自然停止的 S3、S4 同时报出输出总量和小样本分数。"
            "历史对比跨运行，微小优势需要独立复核。"
        ),
        (
            "3. 同步回放每轮等待设备完成，仅用于归因。解码调用统计下一包的准备路径，包含请求结束前未消费的包。"
            "提交统计扣除 EOS 和长度截断，另列目标修正位和每条请求的首 token。纯 DSpark 路径可复用请求内历史，不调用 MTP。"
        ),
        "",
        "|场景|并发|请求数|输入|输出|",
        "|---|---:|---:|---|---|",
    ]
    for k, c in CASES.items():
        lines.append(
            f"|{k}|{c.concurrency}|{c.requests}|{c.prompt_len or c.dataset}|{c.output_len or '自然停止'}|"
        )
    lines.extend(
        [
            "",
            "## 全量精度",
            "",
            "|版本|GSM8K 正确数|准确率|相对原生百分点|LongBench|相对原生分数|同前缀|判定|",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for label, key in (("原生", "native"), ("0.1.31 MTP", "qweninfer")):
        x = FULL[key]
        g, l = x["gsm8k"], x["longbench_v1"]
        lines.append(
            f"|[{label}](results/0.1.31-native-full-comparison.json)|{g['correct']}|{g['accuracy_pct']:.4f}%|"
            f"{100 * (g['correct'] - FULL['native']['gsm8k']['correct']) / 1319:+.4f}|{l['macro']:.4f}|"
            f"{l['macro'] - FULL['native']['longbench_v1']['macro']:+.4f}|—|对照|"
        )
    for a in results():
        v = a["version"]
        q = quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])
        lines.append(
            f"|[{v}](results/{v}-full-accuracy.json)|{q['correct']}|{q['correct'] / 1319:.4%}|{q['delta_gsm_pp']:+.4f}|"
            f"{q['macro']:.4f}|{q['delta_lb_points']:+.4f}|{check_prefix(a['same_prefix']):,} / 零差异|"
            f"{'通过' if q['passed'] else '拦截'}|"
        )
    lines.extend(
        [
            "",
            (
                "0.1.35 在评测机上已生成两份 LongBench 分片，分别有 2,350、2,400 条。本次核对合并内容、"
                "评测脚本和输入 token 指纹，离线复算得到 52.3981 分。沿用原生的答案提取规则，未经提取的分数见精度文件。"
            ),
        ]
    )
    all_versions = list(results())
    lines.extend(["", "### LongBench 分项", ""])
    native_lb = FULL["native"]["longbench_v1"]
    lb_docs = {"原生": native_lb, "MTP": FULL["qweninfer"]["longbench_v1"]}
    lb_docs.update({a["version"]: a["dspark"]["longbench_v1"] for a in all_versions})
    lines.extend(["|任务|题数|" + "|".join(lb_docs) + "|", "|---|---:|" + "---:|" * len(lb_docs)])
    for task, row in native_lb["tasks"].items():
        values = [f"{doc['tasks'][task]['score']:.2f}" for doc in lb_docs.values()]
        lines.append(f"|{task}|{row['count']}|" + "|".join(values) + "|")
    if "0.1.37" in lb_docs:
        lines.extend(
            [
                "",
                "0.1.37 的宏平均只比下限高 0.0624 分。相对 0.1.36，TREC 下降 3.00 分、LSHT 下降 2.50 分，两项合计使宏平均下降约 0.262 分。两版的分片方式和运行批次不同，这个差值不能单独归因于某一个算子。",
            ]
        )
    for a in reversed(all_versions):
        v = a["version"]
        if not (RESULTS / f"{v}.json").is_file():
            continue
        doc = read(RESULTS / f"{v}.json")
        p = read(RESULTS / f"{v}-profiling.json")
        require(
            a["wheel_sha256"] == doc["wheel_sha256"] == p["identity"]["wheel_sha256"]
            and quality(a["dspark"]["gsm8k"], a["dspark"]["longbench_v1"])["passed"],
            "invalid evidence",
        )
        wins = [k for k in CASES if doc["cases"][k]["candidate"]["tok_s"] > base[k]["tok_s"]]
        require(wins == doc["faster_than_mtp"], "invalid win count")
        node = PRIMARY.get(v, "未记录")
        notes = []
        if a.get("longbench_partitions"):
            parts = a["longbench_partitions"]
            require(
                [x["count"] for x in parts] == [2350, 2400]
                and all(x["identity"]["wheel_sha256"] == a["wheel_sha256"] for x in parts),
                "partition identity mismatch",
            )
            notes.append(
                "LongBench 使用节点 131 和 125 各自的 TP4 服务分别生成 2,350 条和 2,400 条。校验两份预测的摘要、样本 ID、输入指纹后合并评分。两个节点的卡没有组成 TP8。"
            )
        build = RESULTS / f"{v}-build.json"
        if build.exists():
            record = read(build)
            require(record["wheel_sha256"] == a["wheel_sha256"], "build identity mismatch")
            notes.append(
                f"[构建记录](results/{build.name})显示 {record['identical_bundle_files']} 个随包资产与父版本相同，复用原生算子二进制。"
            )
        lines.extend(
            [
                "",
                f"## {v}　节点 {node} 首轮 {len(wins)} / 5 场吞吐超过 MTP",
                "",
                f"[HTTP 汇总](results/{v}.json) · [同步回放](results/{v}-profiling.json) · [全量精度](results/{v}-full-accuracy.json)",
                "",
                f"节点 {node} 首次 HTTP 每场 {doc['candidate_config']['rounds']} 轮。wheel SHA-256 为 `{a['wheel_sha256']}`。",
                *[line for note in notes for line in ("", note)],
                "",
                "|场景|方案|原生 token/s|MTP token/s|候选 token/s|原生倍率|比 MTP|输出总量|子集分数|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in CASES:
            r = doc["cases"][k]
            x = verify(k, r, doc["candidate_config"])
            label = "动态混合" if validate_trace(k, p["cases"][k]) == "dynamic" else "纯 DSpark"
            score = "—" if x["quality_pct"] is None else f"{x['quality_pct']:.3f}"
            lines.append(
                f"|{k}|{label}|{r['baseline']['tok_s']:.3f}|{base[k]['tok_s']:.3f}|{x['tok_s']:.3f}|"
                f"{r['speedup_vs_history']:.3f}×|{r['speedup_vs_mtp'] - 1:+.3%}|{x['output_tokens']:,}|{score}|"
            )
        lines.extend(
            [
                "",
                "### 时延与降幅",
                "",
                (
                    "各列按平均 TTFT、平均 TPOT、P95 TTFT、P95 TPOT 排列。"
                    "TTFT 单位为 ms，TPOT 单位为 ms/token。降幅为正表示更快。"
                ),
                "",
                "|场景|原生|MTP|候选|相对原生降幅|相对 MTP 降幅|",
                "|---|---|---|---|---|---|",
            ]
        )
        for k, r in doc["cases"].items():
            x, b = r["candidate"], r["baseline"]
            lines.append(f"|{k}|{ms(b)}|{ms(base[k])}|{ms(x)}|{delta(x, b)}|{delta(x, base[k])}|")
        extra = RESULTS / f"{v}-confirmation.json"
        if extra.exists():
            record = read(extra)
            require(
                record["identity"] == p["identity"] and record["version"] == v, "wrong confirmation"
            )
            lines.extend(
                [
                    "",
                    "### 独立复核",
                    "",
                    f"首轮及另外两次独立启动的[全部测量]({extra.relative_to(ROOT).as_posix()})合并计算。吞吐为总输出量除以总时间，时延按请求汇总。",
                    "",
                    "|场景|三次 token/s|合并 token/s|较 MTP|原生倍率|合并时延|较 MTP 时延降幅|",
                    "|---|---|---:|---:|---:|---|---|",
                ]
            )
            for k, row in sorted(record["cases"].items()):
                first = row["measurements"][0]
                require(
                    first["run_sha256"] == doc["cases"][k]["run_sha256"]
                    and first["metrics"] == doc["cases"][k]["candidate"]
                    and len({x["run_sha256"] for x in row["measurements"]}) == 3,
                    "invalid repeat",
                )
                runs = " / ".join(f"{x['metrics']['tok_s']:.3f}" for x in row["measurements"])
                x = row["pooled"]
                lines.append(
                    f"|{k}|{runs}|{x['tok_s']:.3f}|{row['comparison']['mtp']['speedup'] - 1:+.3%}|"
                    f"{row['comparison']['native']['speedup']:.3f}×|{ms(x)}|{delta(x, base[k])}|"
                )
        replica = RESULTS / f"{v}-replica.json"
        if replica.exists():
            secondary = read(replica)
            other = SECONDARY.get(v, "未记录")
            require(secondary["identity"] == p["identity"], "inconsistent second device")
            lines.extend(
                [
                    "",
                    "### 另一节点独立复测",
                    "",
                    f"上文为节点 {node} 的结果。下表使用相同 wheel 在节点 {other} 的四张 910B4 上重新启动，复用同一份全量精度证据。[独立复测记录](results/{replica.name})保留各轮明细。两台机器的吞吐分别统计。",
                    "",
                    f"|场景|{other} 各轮 token/s|合并 token/s|较 MTP|原生倍率|时延均值及 P95|较 MTP 时延降幅|",
                    "|---|---|---:|---:|---:|---|---|",
                ]
            )
            for k in CASES:
                row = secondary["confirmation"].get(k)
                if row:
                    x = row["pooled"]
                    runs = " / ".join(f"{m['metrics']['tok_s']:.3f}" for m in row["measurements"])
                else:
                    x = secondary["first"]["cases"][k]["metrics"]
                    runs = f"{x['tok_s']:.3f}"
                lines.append(
                    f"|{k}|{runs}|{x['tok_s']:.3f}|{x['tok_s'] / base[k]['tok_s'] - 1:+.3%}|"
                    f"{x['tok_s'] / doc['cases'][k]['baseline']['tok_s']:.3f}×|{ms(x)}|{delta(x, base[k])}|"
                )
        for study in sorted(RESULTS.glob(f"{v}-validation-*.json")):
            lines.extend(fixed_table(v, p, base, study))
        lines.extend(
            [
                "",
                "### 哪部分耗时，谁提供了最终 token",
                "",
                "调用和提交三列均按 DSpark、MTP、历史续写排列。接受率按实际通过验证的 DSpark 候选数除以其提出数，计入停止截断前通过的候选。",
                "",
                "|场景|回放秒|预填充秒|预填充占比|解码轮数|调用分布|通过 / 提出|接受率|提交分布|目标修正|首 token|",
                "|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|",
            ]
        )
        for k, t in p["cases"].items():
            c = t["counts"]
            total, pre = t["synchronized_wall_ms"], t["prefill"]["ms"]
            names = ("dspark", "mtp", "history")
            dispatch = " / ".join(str(c.get("decode_" + s, 0)) for s in names)
            emitted = " / ".join(str(c.get(s + "_emitted", 0)) for s in names)
            lines.append(
                f"|{k}|{total / 1000:.2f}|{pre / 1000:.2f}|{pre / total:.1%}|{c['calls']}|{dispatch}|"
                f"{c['dspark_verified']} / {c['dspark_proposed']}|{c['dspark_verified'] / c['dspark_proposed']:.1%}|"
                f"{emitted}|{c['corrections']}|{t['requests']}|"
            )
        if v == "0.1.35":
            lines.extend(
                [
                    "",
                    (
                        "S4 预填充耗时 14.20 秒，约占 73.4%。多条请求合批时，每行都使用独立的前缀页和后缀。"
                        "先尝试在投影与跨卡聚合前去掉草稿不可见的行，目标模型依然处理所有输入。"
                        "S5 有 280 次 MTP 调用，另有 55 次整批历史续写。分别测试分片调度和后段 MTP 窗口，观察每轮有效产出。"
                    ),
                    "",
                    "S1 历史续写贡献 451,313 个 token，占同步回放输出的 86.1%。这个收益依赖重复片段，外推到自然语言生成时需要另行验证。",
                ]
            )
        if v == "0.1.36":
            lines.extend(
                [
                    "",
                    "0.1.36 把草稿侧的可见窗口提前到投影和跨卡收集之前。S4 的 227,417 行目标输入只需向 DSpark 提供 15,360 行，相应路径减少 93.25% 的行。目标模型仍读取全部输入。S4 还改了分片顺序，因而不能把整场增益全部算给投影。",
                    "",
                    "S5 采用更短的直接续写匹配和更长的追加匹配。单路历史续写能省去一部分草稿链，但全场只测 8 条请求。两台节点独立复核相对 MTP 的提升均不足 0.3%。",
                ]
            )
        if v == "0.1.37":
            lines.extend(
                [
                    "",
                    "S4 在预填充阶段用不同通信组执行规约和收集。每 4 层记录进度，主机仅等待上一组的进度点，限制尚未消费的中间张量。节点 125 的同进程开发对照中，单组首轮 18.58 秒，双组按层推进为 18.14 秒。两次都输出 2,599 个 token，解码 166 轮，DSpark 提交 103 个。收益主要出现在预填充，草稿接受率没有提高。",
                    "",
                    "S2 改为每 8 层记录进度，并减少 DSpark 可见范围外的投影。与 0.1.36 相比，同节点独立启动的合并吞吐在 131 上略升，在 125 上略降。不能据此断言该改动对 S2 有稳定收益。S1、S3、S5 配置沿用上一版。",
                    "",
                    "动态混合的收益不能全归给 DSpark。S2、S4、S5 回放中由 DSpark 直接提交的 token 分别占 1.17%、3.96%、4.00%。对照方案还包括不同的框架调度和算子调用。没有保持所有其他条件不变的草稿网络消融，无法单独估算其净收益。",
                ]
            )
        for k, t in p["cases"].items():
            c = t["counts"]
            if c.get("compact_dispatches"):
                lines.extend(
                    [
                        "",
                        (
                            f"{k} 共 {c['compact_dispatches']} 次预填充走紧凑路径。对应目标输入 "
                            f"{c['compact_target_rows']:,} 行，DSpark 实际接收 {c['compact_context_rows']:,} 行。"
                        ),
                    ]
                )
    for file in sorted(RESULTS.glob("0.1.*-trials.json")):
        trial = read(file)
        if trial.get("parent") not in ("0.1.35", "0.1.36") or not trial.get("selected"):
            continue
        parent = trial["parent"]
        v = trial["version"]
        failure = RESULTS / f"{v}-development-failures.json"
        lines.extend(
            [
                "",
                f"## {v} 开发试验",
                "",
                "以下同步回放仅用于筛选参数。只有通过全量精度门槛的独立 HTTP 成绩才参与胜负判定。",
                "",
                (
                    f"下表的参数以 [{parent} 配置](docs/evaluation/profiles/910b4-tp4-dspark-{parent}.json) 为参照，"
                    f"省略 QWEN_ 前缀。[完整试验记录](results/{file.name})包含逐项修改和文件指纹。"
                ),
                "",
            ]
        )
        for k, d in trial["selected"].items():
            if parent == "0.1.35":
                d = {"QWEN_DSPARK_COMPACT": "1", **d}
            desc = "，".join(f"{key.removeprefix('QWEN_')}={val}" for key, val in d.items())
            lines.append(f"- {k} 采用{desc or '上一版配置'}。")
        if failure.exists():
            lines.extend(
                [
                    "",
                    f"[未完成的开发试验]({failure.relative_to(ROOT).as_posix()})保留日志摘要，不计入选参。首次切换第二个通信组时 HCCL 申请 401 MiB 显存失败。重启后在各试验预热前释放未使用的缓存。",
                ]
            )
        if any(t.get("node") for t in trial["results"]):
            lines.extend(
                [
                    "",
                    "同场景按所在节点的父版耗时中位数归一化，排除发生显存分配重试的回放。入选依据为相同输出总量下相对耗时最低的配置，多个重复结果取中位数。",
                ]
            )
        lines.extend(
            [
                "",
                "显存分配重试次数取自 rank 0 的分配器。未采集时显示为 —。",
                "",
                "|场景|试验|预填充秒|解码轮数|DSpark 调用|输出 token|token/s|TTFT ms|TPOT ms/token|显存分配重试|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t in trial["results"]:
            retries = (t.get("rank0") or {}).get("retries")
            lines.append(
                f"|{t['case']}|{t.get('node', '131')} · {t['trial']}|{t['prefill_ms'] / 1000:.3f}|{t['calls']}|{t['dispatch']['dspark']}|"
                f"{t['emitted']}|{t['tok_s']:.2f}|{t['ttft_ms']:.2f}|{t['tpot_ms']:.2f}|{retries if retries is not None else '—'}|"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "RSI-910B4.md").write_text(report(), encoding="utf-8")
