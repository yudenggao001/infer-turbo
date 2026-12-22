# MM22 短批目标解码

适用于 910B4、Qwen3.6-27B 动态 W8A8 的 TP4 分片，M 为批大小乘目标验证宽度。默认 `QWEN_MM22=0`。显式开启 `QWEN_MM22=stream` 仅替换下列四组目标解码的打包乘法，M 为 1～32。量化、Gate18 融合门控、BF16 GDN 输出和 MTP 草稿塔不变。预填充即使不足 32 行也用原路径。模型初始化会检查 TP4、稠密 BF16、48 层 GDN、16 层全注意力与 144 个目标投影的形状和打包状态。其余模型请关闭本开关。不同模式需要分别启动进程捕图。

| 投影 | K | N | AIC 数 | 目标模型每轮次数 |
|---|---:|---:|---:|---:|
| down | 4352 | 5120 | 20 | 64 |
| qkvz | 5120 | 4096 | 16 | 48 |
| qkv | 5120 | 3584 | 14 | 16 |
| o | 1536 | 5120 | 20 | 16 |

每核只处理两个完整的 128 列分块，避免 QKV、QKVZ 末轮分工不均。每块的 256 维 K 分片按核错峰读取。B 使用 8 个 L1 槽，绕过 L2。AIV 一次预读两块通道尺度和行尺度，无跨核归约。保持 `[N/128,K/32,128,32]` INT8 排布，INT32 累加转 FP32 后先乘 BF16 通道尺度再乘 FP32 行尺度，最后一次 RN 转 BF16。即使所有输入均为 -128，累加的绝对值上界也只有 83,886,080。

- `seq` 在首次加载权重后一次性将全 A 转为 NZ，累计完第一块再计算第二块。
- `pair` 同样一次加载全 A，按 K 交错两块输出并复用 L0A。
- `stream` 按 K 分片将 A 与第一块的权重交错加载，复用 L0A，降低整 A 首次搬运的等待。

## 构建与测试

在独立目录解压，加载 CANN 9.2.1，使用有 bisheng、PyTorch、torch_npu、infer_ops 的 Linux 环境。只生成本地动态库，不安装 wheel。单卡实验无需启动推理服务或创建通信组。

```bash
bash build.sh
timeout 90s python3 -u bench.py --device 0 --rows 1 8 32 --rotate 1 --rounds 1 --iters 2
timeout 180s python3 -u bench.py --device 0 --rows 8 32 1 4 16 24 31 --rotate 8 --rounds 5 --iters 10
PYTHONPATH="$QWEN:${PYTHONPATH:-}" timeout 240s python3 -u bench.py --device 0 --model "$MODEL" --rank 0 --rows 8 32 --rotate 8
```

`QWEN` 是 QwenInfer 项目路径，`MODEL` 是已有模型。最后一条按逻辑 TP4 分片读取真实权重，激活仍为合成。可加 `--shapes down qkvz` 和 `--modes seq pair` 缩小范围。首次健康检查只验证运行和位一致性。比较速度时轮换不同权重，默认同一张图轮换 8 份，单次只保留一种形状。默认最大的常驻权重合计约 170 MiB，另需图、临时张量和框架内存。未测得真实 HBM 带宽。

输入含随机和 INT8 极值，基于 CPU FP64 点积对首层 20 列抽检。每个候选在普通调用、图捕获后原地址改写输入并重放、计时后重放三个阶段逐个 BF16 比较所有层输出位，任一不一致立即停止。输出为逐行 JSON，最后应见 `phase=done`。计时按轮换顺序交替测各实现，各轮用 NPU Event 包围多次图回放，`median_us` 为单次投影耗时中位数，`weight_GBs` 只按逻辑权重字节数除以时间。图调度、缓存和设备争用都会影响结果。`estimated_target_us_saved` 按表内次数外推，未含草稿、通信、图间隔及服务开销。通过单卡检查后仍需在 TP4 复核逐 token 输出和实际时延。

纯 CPU 可运行 `python -B -m pytest -q -p no:cacheprovider test_micro.py`。覆盖所有行数、列块地址、K 轮换、两行半区、分片点积和缩放模拟、负零位差以及真实权重的投影调用顺序。CPU 模拟无法验证 Ascend C 的编译、事件同步和实际性能。

## TP4 整段回放

从 QwenInfer 根目录操作。在干净环境加载 ITERATIONS.md 所述 0.1.22 的修正算子、已编译的其他扩展及对应场景全部环境变量，包括 `HCCL_DETERMINISTIC=strict`、`QWEN_W8A8_PACKED=1`、`QWEN_GRAPH_CHAIN=1`、`QWEN_MTP_STEPS=7` 和动态宽度设置。保留原 Gate16、QKV17、Gate18、P2P19/20、Tail20 的路径和顺序。当前目录有完整的 qwen_engine 及 tests 包时将其放在其他安装路径之前。MODEL 和 INPUTS 分别指向同一份模型和冻结输入目录。以下命令不启动 HTTP 服务。

```bash
bash kernels/mm22/build.sh
export PYTHONPATH="$PWD/kernels/mm22:$PWD:${PYTHONPATH:-}"
CASE=S5
REF="$PWD/mm22-$CASE-reference.json"
ARGS=(--model "$MODEL" --inputs "$INPUTS" --case "$CASE" --repeat 2)
QWEN_MM22=0 torchrun --standalone --nproc-per-node=4 -m tests.mm22_ab "${ARGS[@]}" --record "$REF"
QWEN_MM22=stream torchrun --standalone --nproc-per-node=4 -m tests.mm22_ab "${ARGS[@]}" --compare "$REF"
QWEN_MM22=0 torchrun --standalone --nproc-per-node=4 -m tests.mm22_ab "${ARGS[@]}" --compare "$REF"
```

测 S2 时换用 S2 环境变量、`CASE=S2` 并重新生成 REF 和 ARGS。录制使用新文件，拒绝覆盖。快速健康检查可对 S5 加 `--limit 1`，或对 S2 加 `--limit 4`，三组均使用相同参数。默认运行全部 S5 的 8 条或 S2 的 32 条，二者分别为并发 1 与 4。无关的 QWEN 环境变量也会纳入设置摘要。只改变 QWEN_MM22。

先按真实时序逐请求补位，独立记录所有解码包的四卡最终 BF16 隐藏值、图内草稿与目标首选、接受标记与输出的 SHA256。比较原始存储字节，包括未接受的验证位和 BF16 符号零。隐藏值检查范围为目标模型最后一层归一化之后，未逐层读取中间结果。候选须在图捕获期间命中 8 行和 32 行四组形状，输入配置及全部摘要一致才会计时。输出不含原 token、文本和单请求内容。随后换用普通 Runner 同步回放，每轮的最终输出均须与审计一致。报告全程、预填充和解码耗时、有效输出吞吐、平均 TTFT/TPOT 与对照比。计时含补位、目标和草稿计算、派发后同步，排除审计、捕图、网络与 HTTP 线程排队。全量回放仍需另行 HTTP 验证。手动切换时保留末轮原路径，可用于识别机器负载波动。

中档宽度和短批乘法的联合验证见 [动态验证宽度对照](../../MTP23.md)。比较两条投影路径时请保持查找策略一致。

在根目录用 `python -B -m pytest -q -p no:cacheprovider tests/test_mm22.py` 检查开关、激活范围、异常复位、摘要比对和计时口径。

指令和数据排布参考 infer-ops 的 xllm_w8a8_quant_matmul，包含适配自 DeepGEMM Ascend arch22 的部分。授权见 LICENSE.infer-ops、NOTICE.infer-ops、LICENSE.DeepGEMM。
