# 长预填充首个 MTP 提议图

解码图负责验证后的 MTP 链。预填充末尾也要生成第一组草稿，此时还没有可复用的目标验证包。原先框架逐个下发移位历史的输入投影、KV 写入和七次草稿预测。现在可以为固定长度的单条新请求捕获整段首包图。目标塔、调度、全词表验证和后续解码迭代保持原路径。

## 适用范围

- `QWEN_MTP_PREFILL_GRAPH=0` 关闭。正整数指定精确的单条预填充长度。例如 `20480`。需要常规 NPU 图、分页 KV、`QWEN_MTP_PREFILL_KV=1`、`QWEN_MTP_TRIM=1` 和已有的 `QWEN_MTP_WINDOW`。长度须大于已有草稿窗口加一页，且在最大上下文内。
- 仅当首段就是最后一段、起点为零、行数为一、长度匹配才重放。分块续写、变长拼接、其他长度、预填充只写 KV、解码及验证后刷新均沿用原路径。无提示内容判断。
- 只复用原先 MTP 层已启用的历史段，未改窗口大小或页可见性。20,480 输入、窗口 4,096 时，目标塔仍处理 20,480 个位置。MTP 的两次首轮 FC 保持 128 与 4,096 行，归一化、BF16 边界、KV 位置和读表列保持一致。后续六步沿用 `Model.predict_step`。
- 捕获时在接收请求前用连续临时页热身，调度器页表保持原样。重放前按实际槽复制当前页表。写入偏移从完整页表上的绝对位置生成，FIA 读取时才选取固定的逻辑列。首次查询和后续各步有各自的静态长度，无需在重放时更新主机长度。输出由原 Runner 在同一推理流消费。
- 新增图会占用设备内存。例中重放暂存 4,224 行 BF16 隐藏值，约 41.25 MiB，另有静态中间张量。是否净节省取决于主机开销、同步点及重放复制代价。0.1.22 归档的 S5 首条诊断记录来自 0.1.21，草稿阶段为 60.21 ms，不能当作热态收益。

## TP4 初筛

加载 [0.1.22 S5 或 S2 的配置](ITERATIONS.md#0122-启动设置)，使用严格归约。脚本自动为当前场景启用图，在同一实例中切换图和即时执行，不运行原生基线。[S5 单项结果](results/0.1.23-prime.json)显示，MTP 首组草稿的中位耗时从 42.62 ms 降到 7.94 ms，完整预填充从 1,197.47 ms 降到 1,161.80 ms。主卡额外分配约 43.49 MiB。输入长度不同的请求可使用[后六步图](MTP_SUFFIX.md)。

两种图默认关闭。都开启时优先使用完整首包图，命中后返回全部草稿。其他终块保留首步并按批量尝试后六步图。只写历史的中间块、解码和刷新均不回放这两张图。测本页命令需关闭后六步图，保证对照组为即时执行。单测后六步图时则应设 `QWEN_MTP_PREFILL_GRAPH=0`。

```bash
QWEN_GRAPH_PREFILL_SUFFIX=0 torchrun --standalone --nproc-per-node=4 -m tests.prime_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S5 --repeat 5 --iters 6
```

切换 S2 环境后改用 `--case S2`。首轮快速筛查可用 `--repeat 2 --iters 2`。检查两条真实请求、两个槽和交错物理页，比较完整 MTP K/V 缓存与所有候选。完整预填充测试还会核对首个验证包的全部目标隐藏值、目标首选和下一包。K/V 比较前两边写入相同的保护值，未触及的位置也必须相同。只输出汇总。按四卡同步耗时取最慢卡，再取各轮中位数。

- `isolated_mtp` 用相同目标隐藏值和移位输入测多个首包的平均耗时。
- `complete_prefill` 包括目标塔、全词表首选和首包 MTP，首个验证在计时外。比较两组各自的中位数和成对样本。正式性能仍需 HTTP 测试。
- 发生任一位差异即停止。下列逐步测试将 20,480 输入分成每段 4,096 个位置，覆盖回退和解码图，无法验证 20,480 完整首包图。请以 `tests.prime_ab` 和整条单次预填充的真实服务检查该路径。

```bash
export QWEN_MTP_PREFILL_GRAPH=20480
torchrun --standalone --nproc-per-node=4 -m tests.ascend_parity \
  --model "$MODEL" --inputs "$INPUTS" --ssm bf16 --mtp 31 --steps 12
```

## 集成及 CPU 检查

`qwen_engine/prime_prefill.py` 新增图与元数据，`graphs.capture` 在常规捕获后调用它。`Model.propose` 优先识别精确首包，其他路径回退。`Model.predict_step` 可接收预先准备的 KV 前缀与末列两个 Batch。组合测试检查两类图的调用次数、FC 形状、完整缓存和候选。

```bash
python -m pytest -q tests/test_prime_prefill.py tests/test_draft_window.py tests/test_graph_inputs.py
python -m pytest -q tests/test_prefill_graphs.py tests/test_prefill_suffix.py
```
