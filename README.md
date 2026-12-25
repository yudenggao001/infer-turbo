# QwenInfer

[搭建离线 RSI 实验流程](RSI.md)　运行 `python -m tools.rsi replay --out runs/rsi-demo` 可在 CPU 上复核历史候选、精度门槛与五场选优结果。

[在现有 vLLM Ascend 镜像中隔离安装 wheel](WHEEL.md) · [DSpark 五场剖析和首候选拒绝诊断](DSPARK33.md)

### [0.1.37 · DSpark 预填充和多流通信](RSI-910B4.md)

全量 GSM8K 为 96.5125%，LongBench v1 为 52.0667。节点 131 固定三轮的每一轮都在五个场景中超过历史 MTP。S2 的 P95 TPOT 增加 8.41%。节点 125 固定三轮有四场超过 MTP，S2 低 0.071%。125 独立启动合并后仅 S1、S3 领先。保留历史 MTP 作为默认对照，区分纯 DSpark 与动态混合。

[交互报告](RSI-910B4.html) · [全部测量与时延变化](results/rsi-910b4.csv) · [节点 131 每场三轮](results/0.1.37-validation-131.json) · [节点 125 每场三轮](results/0.1.37-validation-125.json)

S2 只对草稿可见行做投影，使用固定长度的分片计划，每隔 8 层记录进度。S4 使用两组通信，分离规约与收集，按层推进分片，每 4 层记录进度。主机只等待上一个进度点，避免未消费的中间张量长时间占用显存。S1、S3、S5 保持 0.1.36 配置。

[构建记录](results/0.1.37-build.json) · [60 组开发回放](results/0.1.37-trials.json) · [失败试验](results/0.1.37-development-failures.json) · [运行配置](docs/evaluation/profiles/910b4-tp4-dspark-0.1.37.json)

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

## 适配范围

| 检查点 | 解码路径 | 已验证范围 |
|---|---|---|
| Qwen3.6-27B、Qwen3.8-27B 等 `qwen3_5` | GDN 和门控 GQA，SwiGLU，单层共享词表 MTP 可选 | 3.6-27B 动态 W8A8 在 910B4 上跑通 TP4。3.8 按相同架构适配 |
| `qwen3_5_moe` | 相同注意力，路由专家、共享专家与门控 | 小模型 CPU 对照 |
| `qwen4`、`qwen4_moe`、兼容的 `qwen4_exp` | GDN、QSA、多路门控残差，按配置启用专家及 PLE | Qwen4 Dense、MoE 小模型 CPU 对照。Qwen4-Exp 及真实大权重待验证 |

根据 `config.json` 的 `text_config`、层类型和权重名识别模型，目录名不参与选择。需要 safetensors、tokenizer.json，可选 generation_config.json。支持浮点权重及对称逐输出通道 ModelSlim W8A8_DYNAMIC，遇到不支持的静态量化、非零偏移或其他精度格式会报错。当前只做文本贪心生成，支持单机 TP，不处理图像、视频、采样、工具调用或聊天模板。需要对话格式时请传入已套模板的文本或 token ID。

## 运行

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

## 一次生成如何执行

1. [权重加载](qwen_engine/weights.py) 在 CPU 侧映射分片，每个 rank 只将本地权重传至设备。按逻辑段分别切分 Q/K/V，合并 QKV、GDN 的 QKV/Z 和 A/B、MLP 的 gate/up 投影。动态量化在线计算逐 token 激活尺度，INT8 权重在加载时转换 NZ 布局，可用 `--nd` 关闭。
2. [调度](qwen_engine/scheduler.py) 由 rank 0 管理队列和请求槽位，工作进程通过 HCCL 接收执行指令。每一轮交替处理一批等宽的预填充分块和已有请求的解码。页池按 128 token 分块，准入时预留最大输出，结束或取消即回收。没有跨请求前缀缓存。`/reset_prefix_cache` 返回实际的关闭状态。
3. [混合注意力](qwen_engine/attention.py) 对文本应用部分 RoPE。GQA 把 KV 写入物理页并调用 TND 分页 FIA。[GDN](qwen_engine/gdn.py) 按请求保存卷积历史和递归状态，支持分块预填充与多候选状态。Qwen4 的 [QSA](qwen_engine/qsa.py) 对完整块打分，限制所取 token 数并保留尾块。分数同为零时优先较早的块，可能与其他 top-k 实现的并列结果不同。
4. [模型执行](qwen_engine/model.py) 每个子层合并本地 TP 结果。[MoE](qwen_engine/moe.py) 使用本地路由、分组矩阵乘和反置换，合并共享专家后再进行 TP 归约。词表头只交换各 rank 的最大分值及 token ID。预填充只取最后一行目标 logits。
5. MTP 逐步提议，目标模型一次验证。只提交从第一位开始连续命中的草稿和一个目标 token。下一轮逐请求选择对应的 GDN 状态，覆盖被拒绝位置的 KV。预填充切块时，MTP 以后一块首 token 衔接当前块。
6. [ACL Graph](qwen_engine/graphs.py) 按真实 batch 大小分别捕获目标验证和整条草稿链。回放时更新输入、块表、状态页和接受长度，通过独立流和外部事件逐层更新 FIA 的有效 KV 长度。捕获在请求准入之前完成。

## 校验

```bash
python -m pip install -e '.[test,reference]'
OMP_NUM_THREADS=1 python -m pytest -q
```

建议用独立 CPU 环境安装 reference 依赖。测试使用固定种子生成微型 checkpoint，对照 Transformers 的四种文本模型，不下载权重。另有 TP、动态量化、跨页回收、MTP 拒绝、SSE 及性能报告校验。NPU 算子测试在可用设备上执行，未安装相应后端时跳过。参照的实现包括 [vLLM Qwen MTP](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_5_mtp/)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend) 及 [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)。
