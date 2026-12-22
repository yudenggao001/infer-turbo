# P2P20 · TP4 分片残差和 BF16 后量化

针对单机 910B4、Qwen3.6-27B TP4、H=5120，T 为 8～128 行且能被 4 整除。仅用于正常需要 W8A8 输入的 MLP 门控投影和全注意力 QKV。GDN、末层归一化、MTP 预测器、预填充及其他不符合条件的路径沿用原实现。包内不改推理调度。

每个 rank 先按与 P2P19 相同的行分片、rank 顺序和 FP32 算术完成四路归约、残差加法与 RMSNorm。残差本地写入 BF16。归一化结果独立舍入 BF16，再转回 FP32 生成每行 INT8 和 FP32 尺度。第二次发布只发 5120 字节的码和含 1 个 FP32 尺度的 32 字节对齐块。每个 owner 行每一对 rank 两次传输的有效负载从 20480 字节降至 15392，约减少 24.84%。归约及量化主体的实际时间差须由设备实测。

## 构建与单卡选择

加载 CANN 环境。INFER_OPS 为 infer-ops 源码根目录，QWEN 为 QwenInfer 根目录。P19 与 GATE18 为已编译扩展所在目录。如已在 PYTHONPATH 中则沿用。单卡模式只依赖 torch_npu、bisheng 和 CANN，无需模型、TP 组或 P2P19。

```bash
python3 quant_probe.py --device 0
bash build.sh "$INFER_OPS"
python3 select_mode.py --device 0 --output selection.json
```

第一步可选，用 CPU 公式解释本机的量化结果。第二步从原始头文件增量生成内核，并编译扩展。第三步启动真实 AIV 量化函数，与本机 `torch_npu.npu_dynamic_quant` 逐位比较。输入覆盖全部 128 个 BF16 正规有效数、正负舍入边界、不同数量级、全零行及极小值。输出 JSON 的 matched 为空时程序非零退出，请保留日志并禁止接入。

量化模式固定为四段。第一段为 scale 的 div、mul 或 rinv，分别计算最大绝对值除以 127、乘以 127 的倒数、先求 127 除以峰值再取倒数。第二段为 div、inv、mul127、divmax、pre127、invmax，分别表示除以 scale、乘以 scale 的倒数、乘以 127/峰值、先除以峰值再乘以 127、先乘以 127 再除以峰值、先乘以峰值的倒数再乘以 127。第三段 fp32 保留 FP32 最近整数舍入，half 先转 FP16。末段 safe 对量化分母设下限，one 还将全零行 scale 置一，raw 按原始零值执行向量算术。共 108 种组合，运行时选择，无需反复编译。可用 `--modes` 验证某几种，`--trace` 输出每轮被剔除的模式。

## TP4 微测

```bash
export PYTHONPATH="$PWD:$P19:$GATE18:$QWEN:${PYTHONPATH:-}"
export HCCL_DETERMINISTIC=strict
torchrun --standalone --nproc-per-node=4 bench.py --selection selection.json --graph --rows 8 16 24 32 64 96 128
torchrun --standalone --nproc-per-node=4 bench.py --selection selection.json --graph --gate18 --rows 8 16 24 32 --layout mixed
torchrun --standalone --nproc-per-node=4 bench.py --selection selection.json --graph --layout mixed --chain 128 --rows 32 128 --rounds 3 --iters 3
```

- 默认用 selection.json 的第一个精确匹配。可附加 `--mode` 指定另一通过模式。未指定 `--graph` 则只走 eager。纯量化组为 `--layout pure`，交错组为 `--layout mixed`，默认两组均测。
- base 是 P2P19 加原生动态量化。candidate 只替换原来需要量化的归约。mixed 每 8 步中 5 次量化，另 3 次保持原 P2P19，128 次对应 64 层的 64 个 MLP、16 个全注意力、47 个后续 GDN 和末层。微测模拟残差依赖链，不运行完整模型。
- 每条链复用同一 SHMEM 环及计数，先测 eager，再捕获图、改变输入、交替重放，比较 BF16 隐藏值与本地残差、完整 INT8 码和 FP32 尺度、跨 rank 结果、每核计数和粘滞错误。带 BF16 审计输出的路径单独执行且不计时。只要有差异即停止。Gate18 选项额外在计时外核验第一层合成 packed 权重的 SwiGLU 输出。
- 设备事件按最慢 rank 计时，median_us 为每次归约的微秒中位数，包含普通路径所需的动态量化。estimated_80_ms 来自每个量化调用节约时间乘 80，对应全 64 层理论估算，实际增益仍需端到端验证。

## 接入接口

设备校验通过后，以 `bound20 = p2p20.Bound(model.residual_ring, mode)` 包装已有的 P2P19 对象。用 `q, step, residual = bound20.call(delta.flatten(0, 1), residual, norm.weight, norm.eps)`。q 为 [T,5120] INT8，step 为 [T] FP32，residual 为 [T/4,5120] BF16。已有 `from_quant` 和 Gate18 可直接消费 q 及 step。Gate18 限 T≤32，其他行数走原 GateUp 的 from_quant 和 SwiGLU。对照与回退均保持 P2P19 的完整 BF16 输出及原生动态量化。

## 来源和校验

源自 [infer-ops](https://github.com/NAIE-lab/infer-ops) 的 xLLM Authors Apache-2.0 代码，源版本 a590dfd4fa2026d784ec7f660fb7e039b9468ab7。请保留 LICENSE.infer-ops、NOTICE.infer-ops 及生成文件版权声明。generate_kernel.py 仅在本地按 SHA256 验证三份 common/include/kernel/catccos_comm 头文件并增量生成。分发包不包含三方完整头文件、模型、权重或二进制。检查命令为 `python3 generate_kernel.py "$INFER_OPS" --check` 和 `INFER_OPS="$INFER_OPS" python3 -m pytest -q -p no:cacheprovider test_p2p20.py`。
