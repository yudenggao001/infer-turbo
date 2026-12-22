# S4 目标验证宽 8，分步读取 MTP 草稿历史

基于 58dc617。保留 7 个草稿、8 列目标验证和原有全部目标页。默认关闭。设置 `QWEN_MTP_WINDOW=8192 QWEN_MTP_LATE_WINDOW=2/2048` 后，解码时每次确认后的两个早期草稿查询使用原来的 8192 窗口，其余五个改为 2048。每一档各保留首个完整页、最近完整页和末尾部分页。旋转位置与缓存写地址始终按原始绝对位置推进。图内跨档时重建对应的页表，图重放按同一档位重绑每步真实可见长度。即时执行遵守相同的读取规则。

单独改变第二档时，首包所有查询仍保留第一档窗口，预填充草稿 KV 的物化范围、首包 FC 和首包图不变。改变第一档会相应改变草稿预填充历史。所有设置都不改目标预填充预算、分配规则、目标图和 MTP 步数。连续补位时，草稿命中变化仍可能间接改变后续请求合批，因此需要同时核对分组和输出。

## 对照

在干净的 0.1.23 S4 环境使用现有编译内核及 MTP7，启用 `QWEN_GRAPH_PREFILL_SUFFIX=1`，确认 `QWEN_MTP_PREFILL_GRAPH=0`。先用相同前缀的单步、即时和图模式检查候选。

```bash
QWEN_MTP_WINDOW=8192 QWEN_MTP_LATE_WINDOW=2/2048 \
torchrun --standalone --nproc-per-node=4 -m tests.ascend_parity \
  --model "$MODEL" --inputs "$INPUTS" --mtp 7 --ssm bf16 --steps 8 --wide --packed

torchrun --standalone --nproc-per-node=4 -m tests.late_window_ab \
  --model "$MODEL" --inputs "$INPUTS" --windows 2048 4096 8192 8192/2/2048 8192/4/2048 2048
```

单个数字为全链固定窗口。三段分别是首档窗口、首档步数、后续窗口。脚本使用同一实例及相同目标图，仅重捕获草稿图。可先加 `--limit 8` 检查入口。首尾 2048 组用于辨别首轮扰动。结果中的 `summary.draft_audit` 给出实际目标调用次数、每次耗时、最长请求轮数、每步仍被接受的草稿数、EOS 截断前各确认包长度及截断后有效输出。首 token 不计入解码。另看 `summary.prefill.ms`、`summary.decode_ms`、`summary.sync_tok_s`、任务得分、重复告警。若实际得分或有效吞吐下降，不应仅依据确认长度放行。

`vs_first` 按是否改变预填充分组分别比较首 token 和完整输出。分组记录每次调度的成员、行顺序、槽位、起点、块长度和后续标志。相同组中输出漂移将使脚本最终失败。若连续补位的分组不同，使用下列固定波次控制。每波仍按原调度执行，等待本波所有请求自然停止再补下一波。程序要求所有请求在各次试验中分组不变且输出完全一致。排队时间因此不代表原始负载。所有同步诊断均不能替代正式 HTTP 测量。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.late_window_ab \
  --model "$MODEL" --inputs "$INPUTS" --waves --windows 2048 8192 8192/2/2048 2048
```

## 评估边界

以 2653 个实际输出 token 和历史目标 139.806 token/s 估算，整轮预算 18.976 秒。19.640 秒同步对照还需节约约 0.664 秒，若单轮不变，接近 22 次目标验证。扩大窗口可能提高草稿前几步的接受率，也增加 FIA 的读量，需联合观察解码总时间与预填充额外开销。[首轮设备回放](results/0.1.24-late.json)在同一实例、固定初始顺序下测量，每次都自然停止。2/2048 的组合另核对 608 个同前缀位置。下表所有组都复现首组 24 条完整输出，均得 59.15 分、发出 2,653 个 token，无重复告警。首轮含冷启动扰动。

| 草稿窗口 | 目标调用 | 最长请求调用数 | 预填充 ms | 解码 ms | 吞吐 token/s | 平均 TTFT ms | 平均 TPOT ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048，首轮 | 199 | 172 | 14,068 | 6,052 | 131.52 | 2,526 | 51.35 |
| 4,096 | 190 | 164 | 13,505 | 5,873 | 136.58 | 2,360 | 50.91 |
| 8,192 | 173 | 152 | 13,531 | 5,437 | 139.51 | 2,443 | 40.65 |
| 前 2 步 8,192，后 5 步 2,048 | 179 | 157 | 13,514 | 5,569 | 138.70 | 2,438 | 40.54 |
| 前 4 步 8,192，后 3 步 2,048 | 172 | 152 | 13,535 | 5,379 | 139.95 | 2,445 | 40.54 |
| 2,048，末轮 | 199 | 172 | 13,483 | 5,973 | 136.00 | 2,352 | 50.33 |

前四步使用大窗口时，相对末轮对照减少 27 次目标调用，解码累计节省约 594 ms，预填充多用约 52 ms。13 条请求的预填充分组不变，11 条随连续补位改变。虽然这次完整输出一致，正式 HTTP 的到达顺序会变化。139.95 token/s 是回放数据，不能用来判定服务达到两倍。

```bash
python -m pytest -q tests/test_late_window.py tests/test_draft_window.py tests/test_prefill_graphs.py tests/test_fia_window.py
ruff check qwen_engine/draft_window.py qwen_engine/graphs.py qwen_engine/model.py tests/late_window_ab.py tests/test_late_window.py
```
