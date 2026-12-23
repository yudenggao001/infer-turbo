# QwenInfer 0.1.32 · Qwen3.6-27B-W8A8 的 DSpark 适配

本页记录 0.1.32。复现这一版请使用提交 [c4aacf3](https://github.com/yudenggao001/infer-turbo/tree/c4aacf3) 的引擎与配置。当前版本的[测量结果与调优过程](DSPARK33.md)和[测试包说明](WHEEL.md)已单独整理。

这一版增加可选的外部草稿模型。默认命令仍使用原有路径。验证范围为单机 Ascend 910B4、TP4、动态 W8A8 目标模型、BF16 草稿和贪心解码。实测草稿为 dspark-step3660 的 7 位置版本，权重不随仓库发布。暂未实现树形搜索、按置信度提前结束、概率采样和 DSpark 与 MTP 混用。

## 实测结论

**全量精度通过。DSpark 五场吞吐均高于原生，只有 S3 达到原生两倍，五场均低于 0.1.31 的 MTP 方案。建议在吞吐优先时继续使用 MTP。** [三方综合报告](docs/evaluation/QwenInfer-0.1.32-Report.html) · [精度与同前缀检查](results/0.1.32-full-accuracy.json) · [五场性能](results/0.1.32.json)

原生为 vLLM 与 vLLM Ascend 0.30.0、V2、MTP5。MTP 为 QwenInfer 0.1.31 各场景配置，S1 包含两步预测与历史续写。DSpark 为 0.1.32，各场景固定七个候选。两套旧方案沿用存档，均未重测。先验精度，再单独测试每一场。

### 精度

| 项目 | 原生 | MTP | DSpark | DSpark 减原生 | 允许下降 |
|---|---:|---:|---:|---:|---:|
| GSM8K 全量 1,319 题 | 1,277 | 1,273 | 1,273 | −4 题 | 6 题 |
| GSM8K 准确率 | 96.8158% | 96.5125% | 96.5125% | −0.3033 个百分点 | 0.5 个百分点 |
| LongBench v1 全量 4,750 条 | 52.5043 | 52.3881 | 52.4062 | −0.0981 分 | 0.5 分 |
| LongBench 原文得分 | 43.4814 | 43.6890 | 43.6019 | +0.1205 分 | 仅作诊断 |

五组同前缀检查共 7,132 个位置，和目标单列首选的差异为零。全量输出与 MTP 逐条 token 序列完全相同的有 GSM8K 1,319 条、LongBench 3,499 条。三方使用同一输入、上限和评分脚本，零输入截断。DSpark 的 LongBench 有 1,867 条达到输出上限，58 条开头的思考段未闭合，提取后共有 61 条为空，均计入得分。21 项等权平均通过门槛，单项仍有退步，例如 trec 低 2.50 分、triviaqa 低 2.00 分。完整对照见[历史全量结果](results/0.1.31-native-full-comparison.json)。

### 吞吐与输出一致性

每场独立启动、预热、清缓存和计时。单位为输出 token/s。三方输入校验值相同，原生两轮，两套 QwenInfer 各一轮。DSpark 共 192 条正式请求，重复告警为零。

| 场景 | 原生 | MTP 0.1.31 | DSpark 0.1.32 | DSpark / 原生 | DSpark / MTP | 与 MTP 整条输出相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 775.98 | 1,604.53 | 988.42 | 1.274× | 0.616× | 0 / 64 |
| S2 | 88.28 | 178.43 | 147.79 | 1.674× | 0.828× | 32 / 32 |
| S3 | 423.17 | 1,084.29 | 1,026.90 | 2.427× | 0.947× | 64 / 64 |
| S4 | 69.90 | 140.87 | 125.59 | 1.797× | 0.892× | 18 / 24 |
| S5 | 59.16 | 121.32 | 93.77 | 1.585× | 0.773× | 8 / 8 |

### 首 token 时延均值（ms）

| 场景 | 原生 | MTP | DSpark | 比原生降低 | 比 MTP 降低 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 | 1,713.28 | 919.42 | 791.82 | +53.78% | +13.88% |
| S2 | 3,392.59 | 1,511.91 | 1,609.71 | +52.55% | -6.47% |
| S3 | 546.41 | 132.72 | 121.20 | +77.82% | +8.68% |
| S4 | 5,337.48 | 2,383.58 | 2,732.74 | +48.80% | -14.65% |
| S5 | 2,410.17 | 1,183.18 | 1,232.85 | +48.85% | -4.20% |

### 后续每 token 时延均值（ms/token）

| 场景 | 原生 | MTP | DSpark | 比原生降低 | 比 MTP 降低 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 | 9.97 | 4.61 | 7.53 | +24.53% | -63.27% |
| S2 | 33.89 | 17.38 | 21.66 | +36.09% | -24.62% |
| S3 | 14.55 | 6.75 | 7.22 | +50.41% | -6.88% |
| S4 | 158.24 | 37.07 | 52.26 | +66.98% | -40.95% |
| S5 | 8.90 | 4.31 | 6.58 | +26.08% | -52.50% |

降幅按 1 − DSpark 时延 ÷ 对照时延计算，负值代表变慢。[交互报告](docs/evaluation/QwenInfer-0.1.32-Report.html#latency)分别列出均值与 P95。原生和本轮主机、客户端版本不同。两套 QwenInfer 采用相同 HTTP 客户端，服务参数和算子路径有差异。这组单轮数据不足以单独量出草稿算法的净收益。

### 差距发生在哪里

- S1 的 64 条长输出与 MTP 等长，但没有一条逐 token 完全相同。按原顺序固定分成八组，每组八条，DSpark 回放完整复现自身 64 条 HTTP 输出。将每条已生成的前缀交给相同配置的目标模型单列解码，524,288 个位置均与目标首选一致。两套系统各自能通过同前缀复核，不能据此推断它们的输出相同。首次分歧来自哪个算子仍未定位。
- 首 token 后，两套方案都生成 524,224 枚 token。DSpark 在八组中分别用了 2,211、1,351、1,482、2,218、1,357、1,515、1,827、1,531 轮，合计 13,492 轮。MTP 加历史续写用了 7,319 轮。DSpark 每组都需要更多目标模型调用，总次数为 MTP 的 1.843 倍。按满八路折算，每路每轮有效输出从 8.95 枚降至 4.86 枚。DSpark 每轮最多前进 8 枚，MTP 加历史续写最多 16 枚。两者每轮工作量不同，回放轮数比不能直接换算成 HTTP 吞吐倍率。
- S1 正式 HTTP 测量中，DSpark 首 token 早到 127.60 ms，平均 TPOT 却从 4.61 增至 7.53 ms/token。整场用时由 326.75 增至 530.43 秒。 见 [DSpark 回放](results/0.1.32-s1teacher.json)及 [MTP 回放](results/0.1.31-s1teacher.json)。
- S2 与 S5 使用相同的 20K 输入长度、300 输出长度，分别并发 4 和 1。DSpark 平均 TTFT 相比 MTP 分别增加 6.47% 和 4.20%，TPOT 增加 24.63% 和 52.50%。两场逐条输出均与 MTP 一致。即使只有一路也有差距，应优先检查草稿投影、选词通信和每轮确认数。
- S3 的 64 条输出逐条相同，均答对 61 题。DSpark 平均 TTFT 缩短 8.68%，但平均 TPOT 增加 6.88%。生成 22,910 枚 token 耗时 22.31 秒，MTP 为 21.13 秒。首 token 更早到达，整批却更晚结束。
- S4 输出总量均为 2,599 枚，24 条中有 18 条与 MTP 逐 token 一致，20 条得分相同。原生、MTP、DSpark 小样本分数分别为 52.95、63.13、55.15。相对 MTP，一条 passage_count 和一条 lcc 对均分的影响分别为 −4.17 分和 −3.75 分，两条 gov_report 合计 −0.06 分。全量 LongBench 按任务等权，S4 按请求等权且只取子集。

## 一轮请求如何前进

1. [Model._forward](qwen_engine/model.py) 在目标前向中收集从 0 计数的第 1、16、31、46、61 层输出，均取层末残差。普通路径直接取输出。[P2P 解码](qwen_engine/p2p.py)在下一层的首次归约后取回完整残差。[长输入](qwen_engine/rs_prefill.py)先收集分片残差，再按原来的请求和位置顺序合并。
2. [DSpark.write_context](qwen_engine/dspark.py) 拼接 5 份 5,120 维特征，经 25,600 → 5,120 投影和归一化，生成草稿五层各自的历史 K/V。每 2,048 行计算一段，限制临时张量大小。目标缓存与草稿缓存共享页号，存储相互独立。
3. 目标模型刚选出的 token 是锚点。草稿输入由一个锚点和六个 mask 组成。五层草稿 Transformer 并行处理七个位置，块内双向可见。目标模型仍使用因果注意力。解码图在 [capture](qwen_engine/graphs.py) 中按实际批大小建立，回放时更新位置、页表和注意力可见长度。
4. [_sample](qwen_engine/dspark.py) 一次汇集 TP 分片的 64,000 列基础 logits。Markov 头从锚点起步，逐列把上一个已选目标 ID 的 256 维向量投影为偏置。取最大值后按 `target_id = draft_id + d2t[draft_id]` 恢复目标词表 ID，交给下一列。七个位置共享一次草稿网络前向，仍有七次较小的顺序选词。
5. [Runner.decode](qwen_engine/model.py) 让完整 W8A8 主模型验证锚点加七个候选。第一个分歧处选目标 ID，后续列丢弃。若命中两列，位置前进三格，GDN 读取第三个检查点，纠正值成为下一轮锚点。草稿层提前写入的无效位置被后续块覆盖，超出有效长度的缓存不可见。

代价包括五层草稿权重、额外页缓存、收集目标隐状态和词表通信。固定七列遇到重复长文本时不具备 S1 原方案最多补到 15 个候选的能力。现有 MTP 专用的末层裁剪、草稿窗口、动态查找与分片残差开关不能照搬。各场景使用[独立配置](profiles/910b4-tp4-dspark.json)，因此对照反映两组完整服务的差异。

## 权重与启动

按 [README](README.md) 配置 torch_npu、GDN 舍入修正和 TP4 所需的算子路径。使用与主模型匹配的 Qwen3DSparkModel 草稿目录，包含 config.json、model.safetensors、d2t 和两张 Markov 权重表。当前实现只支持从锚点开始的非因果 GQA 草稿。若原始 64K 草稿未携带输出头，用下列命令从该主模型的 BF16 词表按 d2t 选行。已有正确缩减头时直接指定其目录。不要将其他版本的旋转量化权重或全词表头与本草稿混用。

```bash
python tools/prepare_dspark.py --target "$MODEL" --draft "$RAW_DRAFT" --output "$DSPARK"
```

在仓库根目录、干净的进程环境下启动。以下示例从 S3 配置读取环境变量和服务参数，切换场景需要重启服务。模型路径、草稿路径和 CASE 需先导出。默认草稿宽度为 5，本次五场配置均显式指定 7。

```bash
export CASE=S3
python - <<'PY'
import json, os
from pathlib import Path
cfg = json.loads(Path("profiles/910b4-tp4-dspark.json").read_bytes())
s = cfg["scenarios"][os.environ["CASE"]]
os.environ.update(s["env"])
os.execvp("torchrun", ["torchrun","--standalone","--nproc-per-node=4",
    "-m","qwen_engine","serve","--model",os.environ["MODEL"],
    "--dspark",os.environ["DSPARK"],"--name","qwen36","--port","8031",*s["serve_args"]])
PY
```

## 精度放行和性能复现

先在相同场景环境变量下独立启动同前缀对照。该对照不和服务同时占用同一组卡。它使用目标模型单列解码，逐位置检查候选路径已经提交的输出。采样数量与每条检查长度由 [tests/dspark_parity.py](tests/dspark_parity.py) 定义。固定长度抽查会越过 EOS，不能代替全量任务评分。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.dspark_parity \
    --model "$MODEL" --dspark "$DSPARK" --inputs "$INPUTS" --case "$CASE"
```

使用[全量精度协议](docs/evaluation/README.md#复现方法)和相同的预测、评分脚本。GSM8K 使用 S3 配置，LongBench 使用 S4 配置。分别在新目录中运行，避免混用其他模型的断点。以 0.1.31 存档中的原生 vLLM Ascend 0.30.0 MTP5 全量成绩为准。GSM8K 允许下降 0.5 个百分点，须至少答对 1,271 题。LongBench 按 leading-think-v1 提取后允许下降 0.5 分，21 项宏平均须达到 52.0043。任一项不满足即停止。原始文本分另行记录。

```bash
python tools/evaluation/dspark_gate.py "$GSM/gsm.summary.json" "$LB/lb.summary.json" || exit 1
python -m qwen_engine.bench run --inputs "$INPUTS" --url http://127.0.0.1:8031 \
    --hardware 910B4 --checkpoint Qwen3.6-27B-W8A8 --tp 4 --model qwen36 \
    --tokenizer "$MODEL/tokenizer.json" --cases "$CASE" --rounds 1 --output "dspark-${CASE}.json"
```

S1 至 S5 每次只测一个场景。原生两轮、QwenInfer 0.1.31 一轮均取[性能存档](results/0.1.31.json)，不重新运行基线。

### S1 长序列复核

这是正式测速后追加的正确性诊断，时间不计入上述性能数据。保留本次 S1 客户端生成的单场 JSON，导出 S1 环境变量后执行下列命令。每组先核对八条完整输出的 SHA-256，再逐位置用相同前缀检查单列目标首选。需同时核对日志中每组的 `full_sequence_matches` 与 `mismatches`。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.dspark_parity \
    --model "$MODEL" --dspark "$DSPARK" --inputs "$INPUTS" --case S1 \
    --candidate dspark-S1.json --groups 8
```
