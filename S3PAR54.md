# S3 同前缀对照

在 0.1.29 原版 S3 环境中独立运行。沿用 `tests.s3check29` 的冻结输入、模型、HTTP 候选文件和评分函数。显卡上仅加载一份模型，保留原 112 个短图、草稿图和主模型单步图。开关只影响 8 列主模型验证图。每条请求独立预填充，按原输入顺序每八条一组，解码时已停止的行不再补位。此检查不计服务吞吐或时延。

## 快速复查第六组

```bash
torchrun --standalone --nproc-per-node=4 -m tests.s3par54 \
  --model "$MODEL" --inputs "$INPUTS" --candidate "$S3_HTTP_JSON" \
  --start 5 --groups 1 --modes control fia1 --natural
```

从零起算的 `--start 5` 对应第六组。完整检查用 `--start 0 --groups 8`。使用相同的 `QWEN_SHORT_RANGE=48-159`、`QWEN_FIA_STEP=2`、`QWEN_FIA_ROWS=20` 与严格归约。0.1.29 的 S3 环境中没有设置 `QWEN_GRAPH_PREFILL_SUFFIX` 和 `QWEN_DRAFT_OVERLAP`。若对照其他版本启用预填充后缀图，所有变体会共享该版本的后缀图。开启与主图指针绑定的草稿重叠后不能单独替换主图。

| 变体 | 每组查询数 | 验证图内的归约方式 |
|---|---:|---|
| control | 2 | 原设置 |
| fia1 | 1 | 原设置，关闭组内掩码 |
| fia4 | 4 | 原设置 |
| unpacked | 2 | 保留残差分片，关闭分片量化融合 |
| p2p | 2 | 全量 BF16 P2P，关闭残差分片 |
| p2p1 | 1 | 全量 BF16 P2P，关闭残差分片 |
| hccl | 2 | 普通 HCCL AllReduce 与独立 RMSNorm，仅用于诊断 |

## 解释输出

- `original` 记录原配置自然生成时每个验证包的槽位、绝对位置、上轮已接受数量、本轮原始候选，以及真正交付的序列。在相同候选前缀上用普通单步主图检查每个位置，首个 token 由重新预填充给出。
- `paired` 重新预填充，原样回放上述验证包和已接受游标。即使变体会给出其他预测，下一包仍取原输入和已接受游标，使所有配置面对同一前缀。只比对原先实际交付的位置，`changed_from_original` 单列相对原配置预测发生变化的位置数。若 `control` 也有变化，优先排查重复性。
- `--natural` 额外运行一次各变体的真实投机生成，按本次预测自然接受和停止。若输出序列与原配置不同，重新按该序列逐步复核。若完全相同，复用已有单步参考。观察 `mismatches`、`score_equal`、`http_matches`、`same_as_control`。只用一组数据无法证明其他输入和服务的连续补位也一致。
- `first_differences` 依生成位置、组内请求下标排序，最多显示前八处。四卡对应位置的分歧标记按最大值合并。除组号和验证包号 `packet` 从一开始，`row`、`packet_row`、`column` 都从零开始。`generated_before` 是该位置前已生成的 token 数，`prefix_tokens` 计入提示词，`packet_start` 是该验证包首次输入的位置。逻辑行数含 FIA 补空行。`accepted` 含已接受草稿及目标修正，随后才执行 EOS 或长度截断。
- 诊断程序遇到数值差异会继续运行其他变体以便配对，退出码成功不代表数值一致。核查每个阶段的 `mismatches` 和 `positions`，并结合 `matching_requests` 统计。日志不写提示词、候选文本、token ID 或序列摘要。
