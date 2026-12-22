# HTTP 首批合并诊断

适用于已合入 [coalesce24](COALESCE24.md) 的服务副本。只在主卡的 HTTP 服务上启用，不需要改客户端。正式计时应关闭跟踪。诊断会读取主机时钟、读取队列深度和维护内存记录，未新增 NPU 同步、设备张量读取或跨卡操作。

## 启动与边界

沿用已有 S4 模型、TP4、服务参数和后六步图配置，另在诊断服务的启动环境中设置下列变量。路径必须是尚不存在的文件，父目录应已存在。进程使用独占创建，支持 POSIX 权限时以 0600 创建。

```bash
export QWEN_HTTP_TRACE="$PWD/s4-fifo-trace.jsonl"
export QWEN_HTTP_TRACE_REQUESTS=24
export QWEN_COALESCE_MS=15 QWEN_COALESCE_ORDER=fifo
```

使用原来的服务启动命令和 S4 HTTP 客户端。原客户端每轮先预热，再请求 `/reset_prefix_cache`，最后按原并发运行完整请求。跟踪器只观察 reset 后成功入队的指定数量请求。预热、健康检查、队列已满时拒绝的请求和下一轮 reset 前多余的请求均不进入本轮。重置只划分统计窗口，不改请求、分页或设备状态。

需要独占服务并正确配置每轮请求数。不存在 reset 时文件保持为空。跨轮重叠、途中重置、额外流量或异常中断都可能造成缺轮或不完整记录。只分析记录完整且总轮数符合预期的试验。结束检查后关闭两个跟踪变量，恢复相同配置的无跟踪服务，另测正式性能。

```bash
python - "$QWEN_HTTP_TRACE" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as source:
    for line in source:
        summary = json.loads(line)["summary"]
        print(json.dumps(summary, ensure_ascii=False))
PY
unset QWEN_HTTP_TRACE QWEN_HTTP_TRACE_REQUESTS
```

可分别以 `0 + fifo`、`15 + fifo`、`15 + shortest` 重启服务，每次指定不同的新文件。保持其他条件一致。

## 数据口径

每轮在内存中收集，轮末写一行 JSON。仅输出批量、长度、计数、相对主机时间和形状摘要。没有文本、token ID、请求标识、物理槽号或绝对时间。长度和事件间隔仍可能透露负载特征，应限制文件访问。

- `summary.first_eight` 按成功入队顺序列出前八条的相对毫秒数和当时已有槽位数。第一条为零。这里的 live 包含已预留但仍在等候合批的行。`arrival_span_ms` 为前八条的到达跨度。合并截止时间由请求创建时刻计算，可能略早于入队。
- `first_dispatch_ms` 为从首条入队到首次预填充调用的间隔，含准入和页表更新。`initial_admitted` 为首次调用时已纳入首批的行数。可与到达跨度、合并等待设置共同判断。
- `events` 按调用顺序记录 prefill 和 decode。`start_ms` 相对首条入队，`host_ms` 为调用返回前的主机耗时。两者不代表纯设备执行时间。`idle_start` 表示本次调度开始时没有活跃请求或延期队首，无法据此判断设备内核是否冷启动。`live_before_step` 为当时活跃数。
- `queued` 包含队列中和延期等待准入的请求数。`waiting_prefill`、`waiting_decode` 是已占槽且未参加本次调用的对应行数。提前解码与预填充在同一调度步内可各有一次调用。
- 每次预填充的 `sizes` 和 `positions` 排除下一块的预读位置，`final_rows` 表示本次完结预填充的行数。`first_eight_ranks` 仅标出本轮最早八条在该批中的局部入队名次，后续请求为 null。解码记录实际验证宽度 `width` 和总验证位置数 `positions`。
- `summary.prefill_shapes_sha256` 与 `tests.coalesce_ab` 采用同一编码，按顺序摘要每次分块标志和各行长度。它可以检查合批形状是否稳定，无法证明输出精度或速度。`complete` 仅检查到达数、预填充末块行数和释放数是否达到本轮预期，请结合客户端结果判断实际任务质量。

## 本地检查

```bash
python -m pytest -q tests/test_http_trace.py tests/test_http_stalls.py tests/test_coalesce.py tests/test_engine.py
ruff check qwen_engine/server.py qwen_engine/http_trace.py tests/test_http_trace.py
```
