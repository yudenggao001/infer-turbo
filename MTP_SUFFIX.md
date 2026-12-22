# 预填充结束时的 MTP 单查询图

默认关闭。设置 `QWEN_GRAPH_PREFILL_SUFFIX=1`，需要启用 `QWEN_GRAPH_INPUTS=1 QWEN_GRAPH_CHAIN=1 QWEN_MTP_PREFILL_KV=1`，配置至少两个 MTP 步，捕获对应批量的图。

原先每个末块均即时执行整个 MTP 链。现在保留完整的预填充，包括真实首 token、每行移位历史、首个 MTP 查询和 FC 原有行数。在七步配置下，余下六个查询共用一个宽度为 1 的独立草稿图。图中通过首步隐藏值和首个草稿 ID，按各行真实绝对位置重绑页表、草稿窗口和 FIA 长度。只生成六个草稿，原始第一步预测和这六个草稿拼成完整七步提议。所有输出经过原有完整目标验证。中间预填充块、未捕获的批量、普通解码、动态宽包和首次查询形状均沿用已有路径。

显存和启动代价来自每个已捕获批量一个额外的草稿图。若整段首包图已在 propose 入口接管，会优先使用整段图。以下比较须关掉其他首包图，让真正的命中率可检查。

## 与短批投影和动态验证宽度一起使用

测试本页方案时请设 `QWEN_MTP_PREFILL_GRAPH=0`，避免[固定长度的整段首包图](MTP_PREFILL.md)接管。后六步图、[MM22](kernels/mm22/README.md) 和 [16 列验证](MTP23.md) 各自默认关闭。S4 使用原 7 步、8 列设置，保持 `QWEN_LOOKUP_EXPAND=0 QWEN_LOOKUP_MID=0 QWEN_LOOKUP_MID_AFTER=0`。先固定 `QWEN_MM22=0`。如需验证组合效果，按 MM22 说明编译扩展和设置 PYTHONPATH，固定 `QWEN_MM22=stream` 重跑同一组。S4 的 8 路 8 列目标解码超过 32 行，只有降至 4 路或更少时才会用 MM22。首包的预填充、MTP 首步和后六步均使用原投影。

S2、S5 另起干净环境，按各自的 7/31 配置运行。后六步图独立于 8、16、32 列的目标图和草稿图，宽度 1。扩展模式下图内暂存区有 32 列，只取真实的六个草稿，拼回首个草稿后再按原规则填充。以下以 S5 为例，要求已编译并加载 MM22。

```bash
export QWEN_MM22=stream QWEN_LOOKUP_MID=4 QWEN_LOOKUP_MID_AFTER=0
export QWEN_LOOKUP_POST_LEAD=0 QWEN_LOOKUP_EXPAND=1 QWEN_MTP_STEPS=7
QWEN_GRAPH_PREFILL_SUFFIX=1 torchrun --standalone --nproc-per-node=4 -m tests.ascend_parity \
  --model "$MODEL" --inputs "$INPUTS" --mtp 31 --ssm bf16 --steps 12
torchrun --standalone --nproc-per-node=4 -m tests.prefill_suffix_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S5 --mtp 31 --kv-tokens 98304 --modes 0 1 0
```

第一条还会强制检验 32→16→32→8 宽度切换。第二条只切换后六步图。若要比较 S2 或 S5 的目标隐藏值，请在相同后六步图设置下单独运行 `tests.mm22_ab`，保持 MID 设置和其余环境变量不变。CPU 测试模拟了图重放及投影路由，未调用设备内核。

## 设备筛选

使用现有 0.1.22 S4 服务环境和干净的模型/图配置。

```bash
QWEN_GRAPH_PREFILL_SUFFIX=1 torchrun --standalone --nproc-per-node=4 -m tests.ascend_parity \
  --model "$MODEL" --inputs "$INPUTS" --mtp 7 --ssm bf16 --wide --packed --steps 8

torchrun --standalone --nproc-per-node=4 -m tests.prefill_suffix_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S4 --modes 0 1 0
```

脚本自动捕获后续草稿图，加载一次模型，0 组仅移除新的草稿图，1 组启用新图。可以先加 `--limit 8`。也可在对应完整配置下运行 S3，或另加 `--mtp 31 --kv-tokens 147456` 运行 S2。S5 使用 `--mtp 31 --kv-tokens 98304`。不同组不应混用服务环境。首轮可能受冷启动影响，优先比较重复暖态 `--modes 0 1 0 1 0`。

输出 `summary.prefill_suffix` 中的 `proposal_ms` 为 rank 0 事件累计时间，包含首步 FC、历史预热和草稿链，嵌套于预填充时间中。`replays_by_batch` 是实际回放次数。检查同一系列内任务得分和逐请求完整输出，以及每次预填充的请求槽位、起点、计数与全部草稿。缺失回放或任何差异时，脚本会在全组执行结束时报错，不将差异视为等价。此处是每次调度后同步的独立诊断，正式速度和任务得分仍需 HTTP 复核。

## 收益边界

0.1.22 S4 正式 2,601 个输出，20.409 秒，需缩短 1.804 秒至每秒 139.806 个有效输出 token。相邻独立试验的末轮暖态同步对照为 19.973 秒，其中预填充 13.910 秒，199 轮解码 6.024 秒，分派外仅 39 毫秒。两者输出数和补位时序不同。0.1.18 历史 S4 首批六次预填充的全部 MTP 约 262 毫秒，101 次解码中的验证同步约 44.8 毫秒。按该历史样本外推，15 次预填充的全部 MTP 也仅约 0.66 秒，本优化只消除其中一部分开销。独立收益不应外推至总耗时的 8%～10%。

## 本地验证

```bash
python -m pytest -q tests/test_prefill_suffix.py tests/test_graph_inputs.py tests/test_mtp_tail.py tests/test_trim_history.py tests/test_packed_prefill.py tests/test_draft_window.py
ruff check qwen_engine/graphs.py qwen_engine/model.py tests/test_prefill_suffix.py tests/prefill_suffix_ab.py
```
