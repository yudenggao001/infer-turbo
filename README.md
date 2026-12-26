# QwenInfer

QwenInfer 是面向 Ascend 的独立 Qwen 文本推理引擎。它直接加载模型权重，管理请求、缓存和多卡通信，用目标模型批量验证草稿。运行时无需启动 vLLM 或 vLLM Ascend。本分支最新验证版本为 **0.1.37**，实测对象为 **Qwen3.6-27B-W8A8，单机 4 张 Ascend 910B4，TP4**。

[最新方案](#最新方案) · [全量精度](#全量精度) · [五场性能与时延](#五场性能与时延) · [运行](#运行) · [离线复核](#离线复核) · [历史版本与资料](#历史版本与资料)

**0.1.37 通过精度门槛。** GSM8K 准确率为 96.5125%（1,273 / 1,319），LongBench v1 得分 52.0667。两台机器分别按每场连续三轮汇总，各场输出吞吐为原生 vLLM Ascend 的 **2.018～2.884 倍**。

**与已有 QwenInfer MTP 相比，S1、S3 的收益最明确。** S1 在两台机器上提升 14.29%～17.83%，S3 提升 9.93%～12.56%。节点 131 五场吞吐全部领先，但 S2 的 P95 TPOT 增加 8.41%。节点 125 有四场领先，S2 低 0.071%。因此仍保留 MTP 对照，尚未将 0.1.37 自动提升为默认方案。

[完整验证报告](RSI-910B4.md) · [交互报告（下载后打开）](RSI-910B4.html) · [逐场指标 CSV](results/rsi-910b4.csv) · [实测配置](docs/evaluation/profiles/910b4-tp4-dspark-0.1.37.json) · [构建记录](results/0.1.37-build.json)

## 最新方案

原生对照已开启多 token 预测（MTP5）。QwenInfer 进一步利用 Qwen 的混合注意力状态、草稿可见窗口和同一请求中的重复片段，减少每个输出 token 需要执行的目标模型轮次，并缩短长输入的预填充时间。下文的性能倍率衡量整套引擎与配置的差异，单项优化的证据另列。

### 一次生成如何执行

1. **加载模型并准备执行图。** [权重加载器](qwen_engine/weights.py) 按 TP 切分权重，合并 QKV 和前馈投影。W8A8 路径保留 INT8 权重，逐 token 计算激活尺度。[图管理器](qwen_engine/graphs.py) 按批量捕获验证和草稿执行图，解码时更新槽位、页表和有效长度，减少重复下发算子的开销。
2. **接收请求并分配状态。** [HTTP 服务](qwen_engine/server.py) 接收 `/v1/completions` 的文本或 token ID。[调度器](qwen_engine/scheduler.py) 在 rank 0 分配请求槽位和 KV 页，按输入与输出预算准入。各 rank 执行同一批指令。长提示词可以分块处理，结束或取消后释放槽位和页。
3. **读完提示词，输出首个 token。** [目标模型](qwen_engine/model.py) 在 [GQA](qwen_engine/attention.py) 层写入分页 KV，在 [GDN](qwen_engine/gdn.py) 层维护每条请求的卷积历史和递归状态。[分片预填充](qwen_engine/rs_prefill.py) 将计算与 TP 通信交错执行。目标模型处理完整输入，草稿模型只需投影可见的特征行。最后一个分块产生首个 token。
4. **准备下一批候选。** [DSpark](qwen_engine/dspark.py) 从目标特征和当前 token 并行预测多个位置。Qwen 自带的 MTP 层则逐步预测。[历史续写](qwen_engine/lookup.py) 在本请求已知的 token 中查找匹配后缀，提取其后的片段。各场景对这三种候选来源的选择见下表。
5. **一次验证，按连续命中长度提交。** [Runner.decode](qwen_engine/model.py) 用目标模型的完整词表检查候选。例如七个候选中第三个出错，本轮只返回前两个和目标模型给出的第三个 token。七个都对时可以前进八位。下一轮选择对应的 GDN 状态并覆盖被拒绝位置的 KV，直到触发停止条件。流式请求通过 SSE 收到已确认的输出。

### 五个场景如何选草稿

| 场景 | 每条输入 → 输出（token） | 并发 | 请求/轮 | 0.1.37 草稿策略 |
|---|---|---:|---:|---|
| S1 | 8,192 → 8,192 | 8 | 64 | 纯 DSpark，可复用长历史片段 |
| S2 | 20,480 → 300 | 4 | 32 | 动态混合，路由阈值 7 |
| S3 | GSM8K 子集 → 自然停止，最多 2,048 | 8 | 64 | 纯 DSpark |
| S4 | LongBench 子集 → 自然停止，保留各题上限 | 8 | 24 | 动态混合，路由阈值 6 |
| S5 | S2 前八条，20,480 → 300 | 1 | 8 | 动态混合，路由阈值 8 |

“纯 DSpark”表示不调用 MTP，允许请求内历史续写。动态混合首包由 MTP 生成。后续在没有直接命中历史续写时，[路由函数](qwen_engine/model.py) 将每条请求当轮提交数截到最多 8，再取批内平均。达到阈值时下一轮走 DSpark，否则走 MTP。切换路径时持续更新 MTP 缓存。固定用 MTP 校准前一至两位的实验另见[草稿方案对照](DSPARK35.md)。

### 哪些优化带来了收益

- **长输出减少验证轮次。** 节点 125 的 S1 回放中，524,288 个输出 token 有 451,313 个来自请求内历史，占 86.1%。这类收益依赖文本重复程度。S3 未用历史续写，DSpark 提出的 27,314 个候选中有 19,038 个通过验证，接受率为 69.7%。
- **长输入减少无用投影。** S2、S4 回放中预填充占总时间的 68.3% 和 71.4%。[紧凑投影](qwen_engine/draft_window.py) 在草稿投影前筛选可见行。S2 的目标输入共 655,360 行，DSpark 只接收 20,480 行。0.1.37 将 S2 的分片进度记录间隔从 4 层调到 8 层，两节点尚未观察到一致的吞吐增益。
- **S4 减少通信等待。** 0.1.37 将 ReduceScatter 和 AllGather 分到两个通信组，按层推进分片，每 4 层记录进度，主机只等待前一个进度点。同进程对照中，回放从 18.58 秒缩短到 18.14 秒，两次都输出 2,599 个 token，解码 166 轮，DSpark 均贡献 103 个 token。这次主要改变了算子调用与调度，沿用原有算子二进制。

以上数字来自[同步回放](results/0.1.37-profiling.json)和[开发对照](results/0.1.37-trials.json)，仅用于定位耗时。S2、S4、S5 中 DSpark 直接贡献的输出分别占 1.17%、3.96%、4.00%，其余来自 MTP、历史续写及目标模型。不能将动态混合的端到端增益全部归给 DSpark。S1、S3、S5 的配置沿用 0.1.36。

## 全量精度

先核对五场相同前缀下的目标模型首选 token，再核对两套全量数据。相对原生，GSM8K 最多下降 **0.5 个百分点**，LongBench v1 最多下降 **0.5 分**。对应下限为答对 1,271 题和宏平均 52.0043 分。

| 版本与原始记录 | GSM8K 正确数 | 准确率 | 较原生（百分点） | LongBench v1 | 较原生（分） |
|---|---:|---:|---:|---:|---:|
| [原生 vLLM Ascend](results/0.1.31-native-full-comparison.json) | 1,277 / 1,319 | 96.8158% | — | 52.5043 | — |
| [0.1.31 MTP](results/0.1.31-native-full-comparison.json) | 1,273 / 1,319 | 96.5125% | -0.3033 | 52.3881 | -0.1162 |
| [0.1.35](results/0.1.35-full-accuracy.json) | 1,273 / 1,319 | 96.5125% | -0.3033 | 52.3981 | -0.1062 |
| [0.1.36](results/0.1.36-full-accuracy.json) | 1,273 / 1,319 | 96.5125% | -0.3033 | 52.5643 | +0.0600 |
| [0.1.37](results/0.1.37-full-accuracy.json) | 1,273 / 1,319 | 96.5125% | -0.3033 | 52.0667 | -0.4376 |

0.1.37 五场合计抽检 **7,132 个位置，差异为零**。LongBench 仅高出下限 0.0624 分，较 0.1.36 下降 0.4976 分，TREC 和 LSHT 分别下降 3.00 和 2.50 分。[逐任务得分](RSI-910B4.md#longbench-分项)可用于复核。

- **GSM8K** 用 S3 配置跑全量 1,319 题，提取最后一个 `####` 后的数值。
- **LongBench v1** 用 S4 配置跑 21 项共 4,750 条，按任务等权平均。与原生统一去除开头闭合的 `<think>` 段，未闭合按空答案处理。0.1.37 在节点 131 和 125 各生成 2,350 和 2,400 条，核对输入指纹与样本 ID 后合并评分，两节点共用这份结果。

全量精度覆盖上述两组配置。下文 S3 的 64 题和 S4 的 24 条仅用于测量性能。

## 五场性能与时延

五场**分开测试**。每场按[固定输入与并发](BENCHMARK.md)独立启动对应配置的服务，在该服务上连续测三轮。两个节点分别汇总，不跨节点挑选最快结果。对照沿用[原生 vLLM Ascend 0.30.0 MTP5 两轮存档](results/vllm-ascend-0.30.0-mtp5.json)和[QwenInfer 0.1.31 MTP 单轮存档](results/0.1.31.json)，未重测基线。

### HTTP 输出吞吐

单位为 token/s，取三轮输出 token 总数除以三轮总耗时。括号中为较 0.1.31 MTP 的变化，最后两列为各节点相对原生的倍率。

| 场景 | 原生 | MTP | 131（较 MTP） | 125（较 MTP） | 131 / 原生 | 125 / 原生 |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 775.979 | 1604.531 | 1890.639 (+17.831%) | 1833.871 (+14.293%) | 2.436× | 2.363× |
| S2 | 88.284 | 178.427 | 179.452 (+0.575%) | 178.300 (-0.071%) | 2.033× | 2.020× |
| S3 | 423.172 | 1084.291 | 1220.451 (+12.558%) | 1191.944 (+9.928%) | 2.884× | 2.817× |
| S4 | 69.903 | 140.866 | 141.630 (+0.543%) | 141.096 (+0.163%) | 2.026× | 2.018× |
| S5 | 59.156 | 121.316 | 122.252 (+0.772%) | 122.028 (+0.586%) | 2.067× | 2.063× |

[节点 131](results/0.1.37-validation-131.json) 的 15 次测量均超过 MTP。[节点 125](results/0.1.37-validation-125.json) 的 S2 三轮合并后为 178.300 token/s，略低于 MTP 的 178.427。另按[独立启动复核](RSI-910B4.md#五场吞吐相对-mtp-的变化)，S2、S4、S5 合并首轮和两次新启动，S1、S3 沿用首轮，131 仍有 5 场领先，125 只有 2 场领先。小幅差距对运行条件敏感。

### 首 token 与后续 token 时延

表中每格依次为 **TTFT（ms）/ TPOT（ms/token）**，越低越好。TTFT 衡量等到首个 token 的时间，TPOT 衡量后续每个 token 的平均耗时。三轮请求合并后计算均值和 P95。

| 均值 | 原生 | MTP | 131 | 125 |
|---|---:|---:|---:|---:|
| S1 | 1713.28 / 9.97 | 919.42 / 4.61 | 755.49 / 3.95 | 773.76 / 4.07 |
| S2 | 3392.59 / 33.89 | 1511.91 / 17.38 | 1500.20 / 17.30 | 1453.06 / 17.60 |
| S3 | 546.41 / 14.55 | 132.72 / 6.75 | 106.23 / 6.04 | 109.55 / 6.19 |
| S4 | 5337.48 / 158.24 | 2383.58 / 37.07 | 2375.66 / 36.41 | 2385.77 / 36.45 |
| S5 | 2410.17 / 8.90 | 1183.18 / 4.31 | 1174.42 / 4.28 | 1178.06 / 4.28 |

| P95 | 原生 | MTP | 131 | 125 |
|---|---:|---:|---:|---:|
| S1 | 5690.81 / 10.97 | 3047.11 / 6.42 | 2592.14 / 5.90 | 2680.30 / 6.09 |
| S2 | 8846.12 / 55.43 | 3528.96 / 27.41 | 3519.40 / 29.72 | 3530.28 / 27.60 |
| S3 | 1028.44 / 17.37 | 336.55 / 7.72 | 279.99 / 7.15 | 287.78 / 7.30 |
| S4 | 11839.22 / 391.80 | 6764.07 / 105.50 | 6292.55 / 100.72 | 6324.42 / 102.07 |
| S5 | 2420.52 / 11.16 | 1188.34 / 5.89 | 1178.06 / 5.90 | 1180.98 / 5.91 |

节点 131 的五场平均 TTFT 和 TPOT 均低于 MTP，但 S2 的 P95 TPOT 从 27.41 升至 29.72 ms/token，S5 也增加 0.04%。S2 的 P95 分别来自 MTP 的 32 条和本版的 96 条请求。控制器对 131 给出 `review_latency`，对 125 给出 `keep_best`。[逐项时延降幅和每轮数据](RSI-910B4.md)可核对均值与尾部的差异。

<details>
<summary>逐场查看 TTFT 和 TPOT 相对原生及 MTP 的降幅</summary>

每格依次为 TTFT / TPOT。降幅按 1 − 本版时延 ÷ 对照时延计算，正数表示时延缩短，负数表示时延增加。百分比用未舍入的时延计算。

| 节点 | 场景 | 均值较原生 | P95 较原生 | 均值较 MTP | P95 较 MTP |
|---|---|---:|---:|---:|---:|
| 131 | S1 | +55.90% / +60.44% | +54.45% / +46.21% | +17.83% / +14.41% | +14.93% / +8.00% |
| 131 | S2 | +55.78% / +48.97% | +60.22% / +46.38% | +0.77% / +0.49% | +0.27% / -8.41% |
| 131 | S3 | +80.56% / +58.48% | +72.78% / +58.86% | +19.96% / +10.51% | +16.81% / +7.42% |
| 131 | S4 | +55.49% / +76.99% | +46.85% / +74.29% | +0.33% / +1.80% | +6.97% / +4.53% |
| 131 | S5 | +51.27% / +51.91% | +51.33% / +47.15% | +0.74% / +0.78% | +0.86% / -0.04% |
| 125 | S1 | +54.84% / +59.20% | +52.90% / +44.52% | +15.84% / +11.74% | +12.04% / +5.11% |
| 125 | S2 | +57.17% / +48.08% | +60.09% / +50.21% | +3.89% / -1.25% | -0.04% / -0.67% |
| 125 | S3 | +79.95% / +57.49% | +72.02% / +57.97% | +17.46% / +8.37% | +14.49% / +5.42% |
| 125 | S4 | +55.30% / +76.96% | +46.58% / +73.95% | -0.09% / +1.67% | +6.50% / +3.25% |
| 125 | S5 | +51.12% / +51.88% | +51.21% / +47.02% | +0.43% / +0.72% | +0.62% / -0.29% |

</details>

## 适配范围

| 检查点 | 解码路径 | 已验证范围 |
|---|---|---|
| Qwen3.6-27B、Qwen3.8-27B 等 `qwen3_5` | GDN 和门控 GQA，SwiGLU，单层共享词表 MTP 可选 | 3.6-27B 动态 W8A8 在 910B4 上跑通 TP4。3.8 按相同架构适配 |
| `qwen3_5_moe` | 相同注意力，[路由专家与共享专家](qwen_engine/moe.py)、门控 | 小模型 CPU 对照 |
| `qwen4`、`qwen4_moe`、兼容的 `qwen4_exp` | GDN、[QSA](qwen_engine/qsa.py)、多路门控残差，按配置启用专家及 PLE | Qwen4 Dense、MoE 小模型 CPU 对照。Qwen4-Exp 及真实大权重待验证 |

S1～S5 是实测配置，输入与输出长度可在上下文、KV 页池和显存预算内调整。通用执行路径支持单机张量并行，TP 度数受模型维度和算子约束。此处的精度与性能结论只覆盖 3.6-27B-W8A8 的 910B4 TP4 环境。

根据 `config.json` 的 `text_config`、层类型和权重名识别模型，目录名不参与选择。需要 safetensors、tokenizer.json，可选 generation_config.json。支持浮点权重及对称逐输出通道 ModelSlim W8A8_DYNAMIC，遇到不支持的静态量化、非零偏移或其他精度格式会报错。当前只做文本贪心生成，支持单机 TP，不处理图像、视频、采样、工具调用或聊天模板。需要对话格式时请传入已套模板的文本或 token ID。

## 运行

### 在已有 vLLM Ascend 环境中隔离启动 0.1.37

以下示例使用 Linux aarch64、CPython 3.12、`torch==2.10.0+cpu`、`torch-npu==2.10.0.post7` 和 4 张空闲的 910B4。测试容器需有匹配的驱动、CANN、tokenizers、safetensors。请准备与[构建记录](results/0.1.37-build.json)一致的离线 wheel、目标权重和带 64,000 行输出头的配套 DSpark 草稿。仓库不含这些二进制交付物。下面的路径是示例。

```bash
WHEEL=/packages/qwen_infer-0.1.37-cp312-cp312-linux_aarch64.whl
MODEL=/models/Qwen3.6-27B-W8A8
DRAFT=/models/dspark-step3660-with-head
QI=$(mktemp -d) || exit 1
echo "01f805962bb409a4802c04ee30089e9860986e5a7b1d9f0d95a82f004fef21de  $WHEEL" | sha256sum -c - || exit 1
python -m pip install --no-index --no-deps --target "$QI" "$WHEEL" || exit 1
cd "$QI" || exit 1
export PYTHONPATH="$QI"
python -m qwen_engine.ascend --profile S5 --model "$MODEL" --dspark "$DRAFT" --check || exit 1
python -m qwen_engine.ascend --profile S5 --model "$MODEL" --dspark "$DRAFT" --port 8031
```

[启动器](qwen_engine/ascend.py) 的 `--check` 仅检查路径和运行环境，不分配 NPU。启动服务后，在另一个终端检查健康状态并发送一次请求。

```bash
curl -fsS http://127.0.0.1:8031/health
curl -fsS http://127.0.0.1:8031/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen36","prompt":"The capital of France is","temperature":0,"max_tokens":24}'
```

`--profile` 选择服务配置，客户端另行发送输入。切换场景时先停掉上一场服务，再用对应配置启动。省略 `--dspark` 可选择包内 MTP 路径。正式性能对照仍以 0.1.31 存档为准。另见[压测步骤](BENCHMARK.md)和[早期 wheel 交付说明](WHEEL.md)。

<details>
<summary>从源码安装、MTP 功能示例与历版调优开关</summary>

下列命令用于开发调试。复现 0.1.37 的 DSpark 评测时请用上面的专用 wheel 和[对应场景配置](profiles/910b4-tp4-dspark.json)。

Python 3.10+。在匹配的 PyTorch、torch_npu、CANN 环境安装。独立运行时不需要 vLLM、vllm-ascend 或 infer-turbo。已验证的 NPU 环境使用 Linux aarch64、Python 3.12。安装项目时用 `--no-deps` 保持环境中的 NPU 版 PyTorch，确保 safetensors、tokenizers 已安装。

```bash
python -m pip install --no-deps --no-build-isolation .
export MODEL=/path/to/Qwen3.6-27B-W8A8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=1 HCCL_DETERMINISTIC=strict
```

TP4 的 BF16 AllReduce 在 `true` 下可能因验证宽度而改变求和顺序。使用多卡 MTP 时，CLI 默认选 `strict`，保留用户明确设置的值并在非严格模式下告警。若直接调用 Python 接口，请在 HCCL 初始化之前设置该环境变量。

快速路径使用独立的 infer-ops 算子包。使用 BF16 递归状态和 MTP 时，原 0.1.0 wheel 在多 token 验证时保留了额外精度，会改变后续 token。请在仓库根目录用 CANN 9.2.1 的 `opc` 编译修正版，保留已有的 CANN 环境变量。脚本会核对 0.2.7 配套 wheel 的源码和二进制摘要，只在新目录中重编两个 910B 内核。生产进程需使用同一份新目录。若缺少匹配编译器，可使用原 wheel 和 `--ssm fp32`，其显存占用和输出均可能不同。

```bash
WORK=$(mktemp -d)
python -m pip install --target "$WORK/pkg" --no-deps /path/to/infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl
python tools/patch_gdn_rounding.py "$WORK/pkg" --build "$WORK/rounded"
export PYTHONPATH="$WORK/rounded${PYTHONPATH:+:$PYTHONPATH}"
OPS="$WORK/rounded/infer_ops"
export LD_LIBRARY_PATH="$OPS/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$OPS/opp/vendors/infer_ops_math${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

torchrun --standalone --nproc-per-node=4 -m qwen_engine generate \
  --model "$MODEL" --prompt 'The capital of France is' --max-tokens 32 \
  --gdn infer_ops --mtp 5 --ssm bf16
```

服务默认仅监听本机，支持 `/health`、`/v1/models`、`/v1/completions` 的文本或 ID 输入和 SSE。以下配置允许 8 个活跃请求，保留 75,808 的单请求长度上限，限制全部活跃请求占用的 KV 页数。最大请求长度包含输入和输出。页池还需留出 MTP 前瞻空间。

```bash
torchrun --standalone --nproc-per-node=4 -m qwen_engine serve \
  --model "$MODEL" --name qwen36 --port 8000 \
  --slots 8 --max-length 75808 --chunk 8192 --kv-tokens 196608 \
  --mtp 5 --ssm bf16 --gdn infer_ops --graph-batches 1 2 3 4 5 6 7 8
```

```bash
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen36","prompt":"The capital of France is","temperature":0,"stream":true,"max_tokens":24}'
```

- `--chunk` 是一次调度的预填充 token 总预算。S1 使用 8,192。S2～S5 还测了 16,384，该值曾使 S1 的 8 路长输入预热耗尽 910B4 显存。切换场景时需同时考虑 KV、激活和算子工作区。
- 性能实验的环境变量和精度数据见[版本记录](ITERATIONS.md)。0.1.3 组合为 `QWEN_MTP_INT8=1 QWEN_MTP_PREFILL_KV=1 QWEN_PACKED_PREFILL=1 QWEN_OVERLAP_MIN_TOKENS=4096`。0.1.4 在此基础上增加 `QWEN_P2P_DECODE=1`，依赖含 ACLSHMEM 和融合归约算子的 infer_ops。以上选项均默认关闭。所有 rank 应设置相同值。
- 0.1.5 在 0.1.4 上试测 `QWEN_DECODE_BURST=2`。0.1.6 保持 0.1.4 的调度并增加 `QWEN_W8A8_PACKED=1`，0.1.7 再加 `QWEN_P2P_QUANT=1`。这些可选组合对不同负载的收益不同，详情见[HTTP 吞吐总览](ITERATIONS.md#http-吞吐总览)。
- 如需在本请求已有的长重复片段上试验混合草稿，可在 0.1.6 的设置上增加 `QWEN_MTP_STEPS=2`，将服务参数改为 `--mtp 15 --kv-tokens 147456`。前两位使用 MTP，后续由本请求的后缀匹配提出，所有位置都需目标模型验证。适用性依赖输入及输出的重复程度。
- `QWEN_LOOKUP_WINDOW=96` 先匹配一次完整的 96 token 后缀。找不到时仍从 16 到 1 依次查找。这个开关只影响本请求的候选。0.1.11 在 `--mtp 16` 时把目标注意力分成 16 位和 1 位查询，修复长输入的首选差异。这种模式每层多一次 FIA 调用。
- `QWEN_MTP_TAIL=1` 依赖 `QWEN_MTP_PREFILL_KV=1`。解码时为整个验证包更新草稿 KV，仅用每路最后一个有效查询启动完整预测层。`QWEN_MTP_P2P=1` 依赖 `QWEN_P2P_DECODE=1`，将草稿的两次 TP 归约也放到共享内存通信路径。
- `QWEN_MTP_VOCAB=N` 仅将草稿词表限制为全局 ID 区间 `[0,N)`。正数需能被 TP 整除且不超过词表大小，默认 0 使用完整词表。目标模型仍检查全部词表，高 ID 占比较大时草稿接受率可能下降。
- `QWEN_PREFILL_QUANT=1` 在重叠预填充时融合残差、RMSNorm 和量化，需要 `QWEN_OVERLAP_MIN_TOKENS` 为正。`mlp` 仅处理前馈输入。解码的 `QWEN_P2P_QUANT=attn` 将通信量化从 MLP 扩至全注意力层，`dual` 还覆盖 GDN，同时保留 A/B 所需的 BF16 输入。后者与 `QWEN_GDN_FULL` 互斥。`QWEN_AB_DIRECT=1` 将 A/B 各分块写入同一输出张量。
- `QWEN_SHORT_RANGE=64-127` 在解码图捕获后逐个捕获 64 至 127 token 的单请求预填充图。只用于首次完整预填充。需要分页 KV 与图回放，且区间不得与并行预填充阈值重叠。启用会增加启动时间和显存。用 `tests.short_parity --all` 检查指定长度的隐藏状态、缓存及解码结果。
- `QWEN_GRAPH_INPUTS=1` 将解码图每路的物理槽位、起点和确认数一起传入，在图内生成位置、RoPE、GDN 状态页及 KV 偏移。每轮仍按实际前缀长度更新 FIA。
- `QWEN_LOOKUP_ANCHOR=12` 用于混合草稿。当临时 MTP 后缀没有匹配时，逐步去掉最末的猜测并尝试匹配 12 个 token。保留至少一个 MTP 候选，找不到则恢复原草稿。任何替换都需目标模型确认。默认为 0，关闭回退查找。
- 无融合算子时去掉 `--graph-batches`，使用 `--gdn torch` 验证功能。CPU 小模型可以直接用 `python -m qwen_engine generate --device cpu --model "$MODEL"`。缺少 MTP 权重时去掉 `--mtp 5`。
- 回放仅适用于显式使用 infer_ops 的 Qwen3.x 稠密模型。未捕获的 batch 走即时执行。Qwen4 请去掉 `--mtp`、`--kv-tokens` 和 `--graph-batches`，根据显存选择并发和上下文。PLE 默认通过 CPU 映射权重查表，`QWEN_PLE_DEVICE=tp` 可将表按行切到各 rank，需提前核算容量。
- 关闭页池时为每个槽位分配完整上限，增加并发和上下文会线性提高显存占用。默认 SSM 状态为 FP32，实测 3.6 命令使用 BF16 对齐存档。TP 需整除查询头、GDN 头、词表和前馈中间维度，KV 头不足时按组复制。

</details>

## 离线复核

[RSI 流程](RSI.md)独立于在线请求。编码智能体根据上一版逐场剖析修改框架或算子调用，先用开发回放筛选，再由评测进程核对构建产物和精度。通过后逐场测量 HTTP 性能，控制器依据吞吐和时延决定保留方案或继续复核。可查看 [60 组开发回放](results/0.1.37-trials.json)和[失败记录](results/0.1.37-development-failures.json)。

在分支根目录使用 Python 3.10+ 读取归档即可复核，不需要 NPU、权重或重跑原生。第二条命令另需 pytest。

```bash
python -m tools.rsi replay --out runs/rsi-demo
python -m pytest -q tests/test_rsi.py tests/test_dspark_compact.py
```

查看 `runs/rsi-demo/report.md` 了解各版判定，`replay.json` 保留逐场数据与时延变化。完整测量还可查阅[各版本时延](LATENCY.md)和[原始 CSV](results/rsi-910b4.csv)。

## 校验

```bash
python -m pip install -e '.[test,reference]'
OMP_NUM_THREADS=1 python -m pytest -q
```

建议用独立 CPU 环境安装 reference 依赖。测试使用固定种子生成微型 checkpoint，对照 Transformers 的四种文本模型，不下载权重。另有 TP、动态量化、跨页回收、MTP 拒绝、SSE 及性能报告校验。NPU 算子测试在可用设备上执行，未安装相应后端时跳过。参照的实现包括 [vLLM Qwen MTP](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_5_mtp/)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend) 及 [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)。

## 历史版本与资料

[框架设计与收益分析](docs/design/README.md) · [源码导读（0.1.31 / 0.1.32）](docs/code/QwenInfer.html) · [历版迭代](ITERATIONS.md) · [DSpark 首候选诊断](DSPARK33.md) · [动态混合原理](DSPARK35.md)

<details>
<summary>0.1.31～0.1.36 的版本记录、精度、时延与复现资料</summary>

以下各节的结论及参数均对应标题所示版本。

### [0.1.36 · DSpark 紧凑投影、分片调度和历史续写](RSI-910B4.md)

S4、S5 把草稿投影限制在每条请求的可见窗口。S4 交错执行分片，S5 分别设置直接续写和追加历史候选的匹配长度。S1、S2、S3 继续使用上一版配置。新 wheel 在四卡上单独通过 7,132 个同前缀位置、GSM8K 1,273 / 1,319 和 LongBench 52.5643 分的检查。

[变更与产物摘要](results/0.1.36-build.json) · [全量精度](results/0.1.36-full-accuracy.json) · [23 组开发回放](results/0.1.36-trials.json) · [运行配置](docs/evaluation/profiles/910b4-tp4-dspark-0.1.36.json)

### [0.1.35 · 纯 DSpark、固定校准和动态混合](DSPARK35.md)

[910B4 上的 RSI 实测](RSI-910B4.md)收录同前缀核验、全量 GSM8K 和 LongBench、各场独立 HTTP 吞吐、平均与 P95 时延、各草稿路径的调用和提交数量。执行和复核方法见 [RSI 流程](RSI.md)。

S1、S3 延续纯 DSpark。S2、S4、S5 按上轮验证通过的长度，在 DSpark、MTP 和请求内历史之间选择下一包草稿。[开发回放](docs/evaluation/QwenInfer-0.1.35-Trials.html)分别记录吞吐、TTFT、TPOT 和首候选拒绝。[70 条聚合记录](results/0.1.35-trials.json)中有两条从未使用 DSpark，单独标记。同步回放仅用于筛选配置。

### [0.1.34 · 五场实测和完整时延](docs/evaluation/QwenInfer-0.1.34-Report.html)

吞吐超过 MTP 的场景为 S1、S3，达到原生两倍的场景为 S1、S3。仅调整 S1、S2、S5。两版 370 个引擎与运行库文件逐字节一致，S3、S4 配置相同，沿用 0.1.33 的全量 GSM8K 96.5125% 和 LongBench 52.2562。0.1.34 重新抽检五场 7,132 个同前缀位置，差异为零，随后分别重新测量 HTTP 吞吐和时延。

[综合报告](docs/evaluation/QwenInfer-0.1.34-Report.html) · [HTTP 实测](results/0.1.34.json) · [精度与复用核对](results/0.1.34-full-accuracy.json) · [诊断数据](results/0.1.34-profiling.json) · [wheel 安装](WHEEL.md)

### [0.1.33 · 四方精度、性能与时延报告](docs/evaluation/QwenInfer-0.1.33-Report.html)

全量精度通过。GSM8K 答对 1,273/1,319，准确率 96.5125%，比原生低 0.3033 个百分点。LongBench v1 评完 4,750 条，宏平均 52.2562，比原生低 0.2481 分。五组同前缀抽检 7,132 个位置，差异为零。吞吐超过 MTP 的场景为 S3，达到原生两倍吞吐的场景为 S1、S3。

[逐版本吞吐和延迟](ITERATIONS.md#0133--dspark-分片投影融合草稿与请求内历史续写) · [完整评测记录](results/0.1.33.json)

### 0.1.32 · 三方精度与性能对照

**[综合报告 HTML](docs/evaluation/QwenInfer-0.1.32-Report.html)**　[Word 版](docs/evaluation/QwenInfer-0.1.32-Report.docx)　[在线表格与复现说明](docs/evaluation/README.md)

Qwen3.6-27B-W8A8 在 910B4 TP4 上的对照涵盖原生 vLLM Ascend 0.30.0 MTP5、QwenInfer 0.1.31 MTP 和 0.1.32 DSpark。两版均通过全量精度门槛。MTP 在 S1～S5 五场均达到原生两倍吞吐，DSpark 仅 S3 达到。DSpark 在 S1、S3 平均首 token 更快，MTP 在五场的平均 TPOT 和 P95 TPOT 都更低。

[技术创新与边界](docs/code/QwenInfer.html#innovation) · [交互演示一轮验证](docs/code/QwenInfer.html#packetLab) · [DSpark 与原有 MTP 的差别](docs/code/QwenInfer.html#spark32) · [0.1.32 DSpark 适配与复现](DSPARK.md)

### 0.1.32 · DSpark 七候选

全量精度通过。DSpark 五场吞吐均高于原生，只有 S3 达到原生两倍，五场均低于 0.1.31 的 MTP 方案。建议在吞吐优先时继续使用 MTP。GSM8K 为 96.5125%，LongBench 为 52.4062。[精度与同前缀检查](results/0.1.32-full-accuracy.json) · [五场性能](results/0.1.32.json)

### 0.1.31 · MTP 与历史续写

[实现与源码导读（从一道书架题跟到答案，16 幅图、32 个离线源码模块）](docs/code/QwenInfer.html) · [为什么适合 Qwen](docs/code/QwenInfer.html#causes) · [S1～S5 收益与实验依据](docs/code/QwenInfer.html#proof) · [工程代码量](docs/code/QwenInfer.html#size) · [与 vLLM Ascend 的区别](docs/code/QwenInfer.html#compare)

[原生与本版分任务数据](results/0.1.31-native-full-comparison.json)

全量精度在 910B4 TP4 上对照原生 vLLM Ascend 0.30.0。GSM8K 本版 **96.51%（1,273/1,319）**，原生 **96.82%（1,277/1,319）**，按题数计算低 0.30 个百分点。LongBench v1 的 21 项、4,750 条统一提取最终答案后，本版 **52.3881**，原生 **52.5043**，低 0.1162 分。按原始文本评分分别为 43.6890 和 43.4814。按 GSM8K 允许下降 0.5 个百分点、LongBench 允许下降 0.5 分的标准回看，两项均达标。性能沿用五场独立测量存档。

[推理框架设计与性能收益分析](docs/design/README.md) · [离线 HTML](docs/design/QwenInfer-设计文档.html) · [Word 版](docs/design/QwenInfer-设计文档.docx)

面向 Ascend 910B4 的独立 Qwen 文本推理框架。在相同权重、量化格式、卡数和冻结输入下，目标为 S1～S5 各自输出吞吐达到原生 vLLM Ascend 的 2 倍。**0.1.31 的 S1～S5 吞吐依次为原生的 2.068×、2.021×、2.562×、2.015158×、2.051×。本轮五项均达到两倍目标。** 192 条请求无重复告警。S3 答对 61/64。S4 得分 63.13，高于原生的 52.95，单轮结果仍需复核。原生使用两轮存档，本版单轮。见[迭代记录与启动配置](ITERATIONS.md)、[本版测量](results/0.1.31.json)、[分任务得分变化](results/0.1.31-s4-scores.json)及[压测说明](BENCHMARK.md)。

[TTFT 和 TPOT 的均值、P95 与原生时延降幅](LATENCY.md) · [下载逐版本 CSV](results/latency.csv)

0.1.31 在 S1 按单查询分组验证 16 列，见[同前缀对照](S1PAR58.md)与[五组配置](profiles/910b4-tp4.json)。S3 沿用[逐条短图](SHORT30.md)，S4 沿用[投影前补齐](PAD29.md)。五组[同前缀逐步对照](results/0.1.31-parity.json)共 4,055 个位置，首选均一致。[S4 固定流复核](results/0.1.31-s4teacher.json)另核对 2,599 个位置。固定流与正式服务补位顺序可能不同。

[S1 全量复核](results/0.1.31-s1teacher.json)完整复现 64 条正式输出，524,288 个位置与同前缀单步首选全部一致。

S3 的[固定分组](results/0.1.31-s3teacher.json)和[连续补位](results/0.1.31-s3refill.json)各自复现 64/64 条正式输出，同一批 22,910 个位置均与单步首选一致。S2、S5 的[长输入复核](results/0.1.31-teacher.json)共核对 12,000 个位置。

</details>
