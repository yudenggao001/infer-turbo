# 动态验证宽度 8、16、32 的 TP4 对照

基于 0.1.22 的 `2154ce5`。原来的窄包包含锚点和 7 个 MTP 草稿，强重复时扩展到 32 列。0.1.21 的 S5 对照中，把较短的 MTP 末尾命中也扩成 32 列，轮数虽从 374 减到 349，解码却从 10.52 秒升到 11.11 秒。本版将这类命中改用单个 16 列的 GDN 窗口。

## 910B4 上的选择依据

在[同步回放](results/0.1.23-mid.json)中，先后用同一个模型和同一批图测量关闭、4/0、4/2、关闭。4/2 代表临时候选末尾至少 4 个 token 重复，且上一轮至少接受两个草稿。下表用末轮作热态对照。两组的每种策略都与各自首轮输出完全相同。

| 负载 | 验证策略 | 8 / 16 / 32 列调用次数 | 主卡读回候选次数 | 解码用时 |
|---|---|---:|---:|---:|
| S5 全部 8 条 | 关闭 | 313 / 0 / 61 | 0 | 10.706 s |
| S5 全部 8 条 | 4/2 | 226 / 95 / 43 | 199 | 10.505 s |
| S2 前 16 条 | 关闭 | 243 / 0 / 26 | 0 | 9.258 s |
| S2 前 16 条 | 4/2 | 140 / 91 / 23 | 189 | 9.829 s |

在 S5 中，95 次中档验证共提议 760 个追加位置，其中 201 个获目标模型接受。S2 中，宽度对同一批次所有活跃请求生效。即使只有一部分请求有可用的历史续写，其他行也要执行更多位置的目标计算。四路并发下总调用数从 269 降到 254，实际解码却增加了 571.56 ms。因此只为 S5 选择 4/2。此处的时间包含同步开销和策略开销，不能代替 HTTP 压测。

## 与短批投影一起测试

两个功能都默认关闭。中档验证宽度由 `QWEN_LOOKUP_MID` 控制，[短批解码投影](kernels/mm22/README.md)由 `QWEN_MM22` 控制。开启前者会改变验证包的宽度和提议轨迹，开启后者只改变目标解码的乘法实现。预填充一直沿用原路径，包括 1～32 行的短请求。批量 2、宽度 16 的目标解码有 32 行，可命中 MM22。批量 4、宽度 16 有 64 行，仍用原投影。

固定 `QWEN_MM22=0` 或 `stream`，分别运行下方 `tests.mid_ab` 比较宽度策略与有效输出。再固定相同的 `QWEN_LOOKUP_MID` 和 `QWEN_LOOKUP_MID_AFTER`，用 `tests.mm22_ab` 分别录制和比对短批投影。改变宽度策略后应新录一份对照。中档开启时，投影检查额外核实 16 列的目标图覆盖，避免与 8 列图的相同行数混淆。两者同时开启的验证仍须执行 `tests.ascend_parity` 的宽度切换测试。

## 判定与约束

- `QWEN_LOOKUP_MID=0` 默认关闭。设为 1 到 16 的整数控制临时后缀最短命中长度，推荐先测 4。仅支持 `QWEN_LOOKUP_EXPAND=1 QWEN_MTP_STEPS=7 QWEN_LOOKUP_POST_LEAD=0` 且 `--mtp 31`。沿用原最大容量、批量上限和投票比例。
- `QWEN_LOOKUP_MID_AFTER=0` 默认不加限制。设为 1 到 7 可要求上一轮至少确认相应数量的草稿才尝试临时匹配。该值从确认长度扣去一个目标 token 得到，独立于 GDN 的物理游标。新请求初值为 0。
- 只要已确认历史命中达到原投票门槛，就选 32 列。匹配长度优先取非零的 `QWEN_LOOKUP_ROW`，其次取 `QWEN_LOOKUP_DIRECT`，均为 0 则用 8。已有 direct 包记为强命中。对 S5，这将仅靠已确认历史投 32 列的门槛从 8 调到了 12。
- 其余情况只对符合条件的请求用其已确认历史和本行的 7 个 MTP 候选查询续写。加上强命中达到原票数则选 16 列，否则用 8 列。16 列中仅续写额外的 8 个位置。没有真实续写的行最多确认 7 个草稿并输出一个额外的目标 token。原 direct 路径、强行替换和 MTP KV 刷新条件保持不变。
- 主卡按实际活跃行选择宽度，沿用已有调度命令广播。只有 16 列命令需要从卡读回全局 MTP 提议。主卡的查询结果只保留到本次命令消费或下一次预填充。不会从其他请求、已释放槽或图中填充列生成提议。所有真实候选仍经完整目标词表逐位置验证，提交、EOS 和最大长度处理保持不变。
- 增加每个可扩展批量的 16 列 target、draft 和 refresh 图。与基线相比，需要额外图显存和一次可能阻塞的主卡读回。收益需要扣除这两项代价。同步分析器已在每轮结束处等待设备，可能低估真实服务中的同步损失。

## 快速筛选

按正式 0.1.22 对应场景加载环境和扩展。在隔离的 0.1.22 副本中解开覆盖包。每次命令共用一份 TP4 模型和一组图。顺序为原配置、候选列表、原配置。首尾均强制关闭中档策略，候选参数分别表示最短后缀和上一轮最少确认的草稿数。每项先热身，再按请求顺序回放完整输入和正常生成长度。

```bash
# S5，全部 8 条
torchrun --standalone --nproc-per-node=4 -m tests.mid_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S5 --policies 4/0 4/2

# 切换到 S2 的完整 0.1.22 环境。先测前 8 条，再去掉 --limit 测完整 32 条
torchrun --standalone --nproc-per-node=4 -m tests.mid_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S2 --limit 8 --policies 4/0

# 强制 32→16→32→8，包含普通单步、图、eager、direct 和 MTP KV 一致性检查
QWEN_LOOKUP_MID=4 QWEN_LOOKUP_MID_AFTER=0 \
torchrun --standalone --nproc-per-node=4 -m tests.ascend_parity \
  --model "$MODEL" --inputs "$INPUTS" --mtp 31 --ssm bf16 --steps 12
```

每组只输出汇总。按请求逐位置比对首组输出，有分叉时记录第一处位置并退出。重点对比 `decode_ms`、`synchronized_wall_ms`、`calls` 和 `mid_leader_copies`。各宽度中 `by_width` 统计验证阶段真实提议及接受量，包括长度上限前最后一包可能被截断的部分。`parity.positions` 与 `decode_emitted_per_call` 仅计调度器实际下发的输出，后者扣除预填充首个 token。中档没有触发时无法评估其精度和耗时。该命令不能替代正式 HTTP 验证。

## CPU 检查

```bash
python -m pytest -q tests/test_mid.py tests/test_expand.py tests/test_direct.py \
  tests/test_post_lead.py tests/test_row_lookup.py tests/test_lookup.py tests/test_graph_inputs.py
```
