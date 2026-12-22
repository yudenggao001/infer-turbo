# P2P19 · 910B4 TP4 归约微测

对照组是当前 QwenInfer 的 `p2p_ar_rmsnorm`。三组使用同一 DecodeRings 实例、同一 ACLSHMEM 映射和八槽环，测试及图回放之间保留计数。无需模型、HTTP 服务或 vLLM。

| 组 | 计算和传输 |
|---|---|
| base | 原始 infer-ops BF16 P2P 归约及 RMSNorm |
| direct | 相同内核，进程内预解析 TP4 对端映射，保留完整残差 |
| shard | 每 rank 对 T/4 行依序执行四路 FP32 求和、残差加法与 RMSNorm。只保留本 rank 的 BF16 残差分片，向三张卡发送归一化 BF16 |

shard 用两次环发布分别执行 ReduceScatter 与 AllGather。每 rank 数据量由 3×T×5120×2 字节降至 1.5×T×5120×2 字节，增加一次跨卡同步，短包收益以实测为准。不改变归一化结果和残差的两次独立 BF16 舍入。所有组的下游 `torch_npu.npu_dynamic_quant` 都使用归一化后的 BF16。已有双输出内核在 FP32 上直接量化，无法用作逐位对照。

## 构建与试验

需要单机四张 910B4、CANN 与 bisheng、匹配的 torch_npu、含 ACLSHMEM 输出的 infer_ops、QwenInfer 及本地 infer-ops 源码。INFER_OPS 为源码根目录，QWEN 为 QwenInfer 根目录。先加载配套的 CANN 和算子环境。

```bash
export PYTHONPATH="$PWD:$QWEN:${PYTHONPATH:-}"
export HCCL_DETERMINISTIC=strict
bash build.sh "$INFER_OPS"
torchrun --standalone --nproc-per-node=4 bench.py --graph --rows 32 64 96 128
```

- 默认每组先 eager 验证，随后在同一非默认流上分别捕获图、更新输入、比较全链、计时、再次更新输入并复核。去掉 `--graph` 可单独检查 eager。
- 首轮可用 `--graph --rows 32 128 --chain 8 --rounds 2 --iters 5`。完整 128 次依赖链可用 `--graph --rows 128 --chain 128 --rounds 3 --iters 3 --inputs 3`。缩小范围用 `--modes shard` 或 `--modes direct`，base 始终保留。T 要求 4～160 且能被 4 整除。
- 数据独立按 rank 随机生成，残差和 gamma 各 rank 相同。比较隐藏值、各残差分片、INT8 码、FP32 scale、各 rank 隐藏值的二进制表示，检查计数递增、跨 rank 一致及粘滞错误。失败即停止，禁止将失败结果用于推理。
- 每轮交替顺序。设备事件记录归约本身，取最慢 rank，每轮除以迭代数和链长。median_us 是各轮每次归约的中位微秒，saved_128_ms 仅是差值乘以 128。检查、动态量化、其余模型计算不在计时范围。不应将微测推算当成端到端结果。
- 内核直接使用 QwenInfer 已初始化的 libshmem.so 的 `aclshmem_ptr` 获取映射。只允许同一节点同一 TP4 组、同一条流顺序使用该环。编译或映射失败即退出，禁止在各 rank 间部分切换。退出测试进程即可回退。

## 可接入范围

QwenInfer 0.1.19 可选接入。编译后将此目录放入 `PYTHONPATH`，在 TP4 服务的各 rank 上使用相同设置。启用 `QWEN_P2P_DECODE=1 QWEN_P2P_QUANT=0 QWEN_RESIDUAL_ROWS=32,48,64,80,96,112,128`，仅在批量乘以验证宽度等于指定行数时生效。每个值需为 4～128 间的 4 的倍数。默认值 0 关闭分片。模型启动时使用实际归一化权重，对每个指定行数交替执行两次原始和分片归约，检查结果再开始捕图。

shard 只适用于固定 T、残差在同一目标前向链内传递、最终只返回完整归一化输出的路径。首层切出该 rank 的连续残差区间，后续全链保持分片，所有投影仍获取完整归一化 BF16。需要完整残差的预测器、不同位置 gather、非整除批次及已启用其他融合量化的路径保持原样。

## 来源与许可

基于 [infer-ops](https://github.com/NAIE-lab/infer-ops) 的 xLLM Authors Apache-2.0 代码。保留 LICENSE.infer-ops、NOTICE.infer-ops 和生成文件头部声明。generate_kernel.py 在本地按 SHA256 验证三份 common/include/kernel/catccos_comm 头文件，读取缺失的稀疏检出文件时仅访问本地 Git 对象。源版本 a590dfd4fa2026d784ec7f660fb7e039b9468ab7。分发包只包含增量生成器、启动器和测试。单独检查用 `python3 generate_kernel.py "$INFER_OPS" --check`，CPU 检查用 `INFER_OPS="$INFER_OPS" python3 -m pytest -q -p no:cacheprovider test_p2p19.py`。
