# QwenInfer 0.1.32 · Qwen3.6-27B-W8A8 的 DSpark 适配

这一版增加可选的外部草稿模型。默认命令仍使用原有路径。验证范围为单机 Ascend 910B4、TP4、动态 W8A8 目标模型、BF16 草稿和贪心解码。实测草稿为 dspark-step3660 的 7 位置版本，权重不随仓库发布。暂未实现树形搜索、按置信度提前结束、概率采样和 DSpark 与 MTP 混用。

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
