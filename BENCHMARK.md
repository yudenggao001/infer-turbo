# S1～S5 吞吐与时延对照

以每个场景的**输出 token/s 达到 vLLM Ascend 的 2 倍**作为性能目标。历史对照直接读取存档，不启动基线服务。正式判断还要检查任务得分、异常重复、输出长度和请求时延。

见[各版本的时延对照](LATENCY.md)及[可筛选的 CSV](results/latency.csv)。新增正式结果后，在项目根目录运行 `python tools/latency_report.py`。脚本读取 `results/<版本号>.json`，校验各场景的原生统计和输入指纹，按请求均值及 P95 分别计算时延降幅和加速比。该步骤无须模型、数据集或设备。

## 五个场景分别测量

0.1.31 对每个场景分别启动服务，加载该场景的[参数和环境变量](profiles/910b4-tp4.json)。每轮只发送一个场景的请求，预热、清缓存、计时和结果汇总彼此独立。五个场景沿用同一版本和权重，各有自己的服务配置。S4 的长短请求均来自 LongBench 24 条子集。S5 复用 S2 前八条，另以并发 1 运行。

[客户端入口](qwen_engine/bench.py#L307-L338)按场景遍历。每次调用[测量函数](qwen_engine/bench.py#L227-L237)只传入一个场景和它的请求，单独建立线程池。吞吐、TTFT、TPOT 均在组内统计，不合并成一个跨场景倍率。

## 冻结输入

将 `INPUTS` 指向四个 JSONL 文件所在目录。每行含唯一 `id`、整数数组 `prompt`、整数 `max_tokens` 和布尔值 `ignore_eos`。固定长度场景设 `ignore_eos=true`，自然停止场景设为 `false`。客户端直接发送 token ID，保留冻结时的聊天模板和思考模式。

| 场景 | 输入文件 | 输入 token | 输出规则 | 并发 | 请求/轮 |
|---|---|---:|---|---:|---:|
| S1 | `synthetic_8k8k.jsonl` | 8192 | 固定 8192 | 8 | 64 |
| S2 | `synthetic_20k300.jsonl` | 20480 | 固定 300 | 4 | 32 |
| S3 | `gsm8k64.jsonl` | 按题 | 自然停止，上限 2048 | 8 | 64 |
| S4 | `longbench24.jsonl` | 按题 | 自然停止，保留各题上限 | 8 | 24 |
| S5 | S2 文件前 8 条 | 20480 | 固定 300 | 1 | 8 |

S3 还需 `reference_answer`，取最后一个 `####` 后的数值作归一化比较。S4 还需 `task` 和非空的 `reference_answers` 列表，六类各四题。Qasper、HotpotQA 分别限 128、32 token，计算词级 F1。Passage Count 限 32，统计命中数字占比。TREC 与 LCC 各限 64，分别比较首行类别和首行代码相似度。GovReport 限 512，计算词级最长公共子序列 F1。每题取参考答案中的最高分，再按题平均。这是冻结子集的历史评分规则，无法代表完整 LongBench。

不同模型如果词表、分词或模板有变，需用该模型重新生成输入，保留同一任务及长度规则，双方共用同一份文件。Qwen3.6 的历史吞吐只适用于同一模型和量化配置。

## 离线读取历史基线

`EVIDENCE` 指向含 `off1`、`off2`、`frozen` 的原始结果目录。两个目录分别保存一轮原生 vLLM Ascend 测量。支持的历史配置为 Qwen3.6-27B-W8A8、四张 910B4、TP4、BF16 激活和 SSM 缓存、V2、MTP 5 步、`FULL_DECODE_ONLY`、分块 Prefill 和前缀缓存。模型长度上限 75808，每批最多 8 个请求和 32768 token。存档版本为 vLLM 和 vLLM Ascend 0.30.0。

```bash
python -m qwen_engine.bench history "$EVIDENCE" --inputs "$INPUTS"
```

命令核对四个 rank 的 V2 加载记录、启动命令、历史客户端与套件摘要、各场景输入文件的 SHA256、并发和请求 ID，排除预热并校验完整输出。它读取 `summary.json` 的墙钟时间和 `responses.jsonl` 的逐条结果，重新计算基线及未舍入的 `target_2x_tok_s`。不会执行存档内的代码。若输入已在 `$EVIDENCE/frozen/data/inputs`，可省略 `--inputs`。

## 只测候选框架

按[项目说明](README.md)启动服务。全套负载的最大并发为 8，S2、S5 每条至少需要 20780 个上下文位置，请给推测解码留出额外空间，并核对实际显存预算。将 `URL` 设为服务根地址，`MODEL` 指向含 `tokenizer.json` 的同一模型目录。以下示例使用服务别名 `qwen36`。先单独确认 S5 时，在 `run` 末尾追加 `--cases S5 --rounds 1`，并使用单独的文件名。

```bash
mkdir -p runs
python -m qwen_engine.bench run \
  --url "$URL" --model qwen36 --inputs "$INPUTS" --tokenizer "$MODEL" \
  --checkpoint Qwen3.6-27B-W8A8 --hardware 910B4 --tp 4 \
  --output runs/candidate.json
python -m qwen_engine.bench history "$EVIDENCE" runs/candidate.json \
  --inputs "$INPUTS" > runs/historical-comparison.json
```

`history` 只对已测场景显示 `speedup_vs_history`。输出标注 `historical_reference_only`，没有验收通过标记。历史数据与当前服务的客户端、机器负载、轮数以及解码文本的方式可能不同。即使倍率超过 2，也应保留这一限制。

## 比较两份同客户端结果

如果已有两份由同一版 `run` 采集的 JSON，可直接执行

```bash
python -m qwen_engine.bench compare runs/baseline.json runs/candidate.json
```

`compare` 按各场景计算 `speedup`，校验请求顺序、输入摘要、模型、TP、硬件声明、客户端版本、分词器和轮数。选中场景要逐一达到 2 倍，且 S3、S4 在基线得分大于零时保持或提高得分，才会返回退出码 0。只有五个场景完整通过且硬件声明为 `910B4` 时，`all_910b4_pass` 才为真。硬件和检查点由操作者声明，仍需核实服务日志、实际卡数、精度和启动参数。避免其他任务抢占同一组卡，保留双方的版本、配置、峰值显存和抢占记录。

## 计时与诊断

- 默认每场景测两轮。每轮先按该场景并发预热首批，生成至多 64 token，再调用 `POST /reset_prefix_cache`。只有收到 `{"success":true}` 才进入正式计时。每个并发槽在请求完成后立即取下一条。
- 使用 `POST /v1/completions` 的 SSE 流，温度 0、种子 42、重复惩罚 1。服务需返回 `choices[].token_ids`、结束原因、最终 `usage` 和 `[DONE]`。多 token 事件按真实 ID 数计数。缺失终止标记、输出长度不符或请求失败会中止本次测量。
- 输出吞吐取各轮总输出 token 除以各轮正式墙钟时间之和。TTFT 从发送请求至首个带 token 的事件，TPOT 为首尾 token 时间差除以输出长度减一，排除单 token 请求。时延以毫秒表示，按请求平均，P95 取升序第 `ceil(0.95 × N)` 项。计时包含客户端和 HTTP 开销，排除预热、清缓存、离线解码、打分与落盘。
- `--tokenizer` 使用本地分词器解码 S3、S4 输出，省略时采用服务返回的文本。结果保存逐请求时间、长度、评分、输出 ID 摘要，省去原文。S3、S4 应同时查看 `requests_s`、长度上限命中数 `capped` 和得分，避免生成变长掩盖请求变慢。
- S1、S2、S5 没有标准答案。可检查 `exact_sequences` 和 `repetitive`，后者统计输出至少 32 token 且有单个 token 占比达到 90% 的请求数。吞吐达标本身无法证明数值等价。
