# S1 同一候选包与贪心首选复核

沿用 0.1.30 的 S1 环境和正式客户端原始 JSON。固定 Qwen3.6-27B-W8A8、910B4 TP4、BF16 递归状态，保留 MTP 两步和最多 13 个后缀候选。该实验没有 HTTP 调度和补位，所有耗时均排除在正式成绩之外。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.s1par58 \
  --model "$MODEL" --inputs "$INPUTS" --candidate "$S1_HTTP_JSON" \
  --offset 32 --tokens 1152 --modes control fia1 unpacked p2p
```

- `--offset 32` 指定第五组，每组 8 路，输入顺序与 `tests.long_parity` 相同。沿用先排重复告警、其余保持原顺序的规则。0.1.30 正式结果无重复告警。
- `--tokens 1152` 复核每条前 1,152 个首选，含预填充产生的首个 token。每行按 8,192 个输入、8,192 个输出及 30 个备用位置预留 129 页。每条请求单独预填充。较快的行达到 1,152 个输出后仍与其他行一起解码，达到真实上限 8,192 才退出活跃集合。全部行满足诊断长度后才停止。用 `--tokens 8192` 可核对整组并比较原配置与其 HTTP 输出摘要。
- `original` 用原配置投机生成，记录每个包的真实行、位置、上轮接受数和 16 个验证输入。在同一前缀强制喂入已产生的 token，用 `tests.long_parity.single` 的普通单步图逐个位置复核。即使出现差异，后续位置仍取原前缀。
- `paired` 在原记录上改用另一张目标图，候选序列、槽位、接受游标及单步参考保持不变。先核对 `control` 的 `changed_from_original` 等于零，再看各变体的 `mismatches`。差异位置以 `row`、`column`、`generated_before` 分别表示组内行、包内列和输出索引，都从零开始。包号从一开始，`prefix_tokens` 含提示词，`target_logical_rows` 含 FIA 的空行。
- `fia1` 将每组查询数从 2 改为 1，`unpacked` 保留残差分片并关闭分片量化融合，`p2p` 关闭残差分片。单步 8 路始终使用原图。配对回放沿用原接受数，尚不能代表变体自身真实输出。
- 如需独立检查变体，自命令末尾追加 `--natural fia1`。程序改用变体自然接受和生成，序列发生变化时重新按新前缀核对单步。所有模式均报告后才退出，因此进程成功只表示试验运行完成。以 `mismatches`、`matching_requests`、`positions` 检查数值。

CPU 验证包含原始页表步长、短截取时的活跃行收缩，以及使用真实小模型、后缀查找和单步图输入的投机回放。CPU 测试没有调用 NPU 算子。
