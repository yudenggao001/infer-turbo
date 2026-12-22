# Gate34 预填充门控与动态量化

Gate34 在 Gate16 的 AIV 输出阶段穿插下一次 Down 投影需要的动态 INT8 量化。对照和候选均使用原打包 W8A8 权重、Gate16 除法模式、BF16 SwiGLU 舍入和原 Down 投影。适用于 910B4 上稠密 Qwen3.x TP4 的 RS 预填充。联合扩展同时注册 `qwen_gate16` 和 `qwen_gate34`，请在未加载独立 Gate16 扩展的新进程里使用。

## 准备源码

设置 `QWEN` 为推理仓根目录，`INFER_OPS` 为本机 [infer-ops](https://github.com/NAIE-lab/infer-ops) 源码根目录，或直接设为其中的 `ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h`。保留同级的 `../gate16`、`../mlp22` 源码目录。两者无需提前编译。

```bash
cd "$QWEN/kernels/gate34"
export INFER_OPS
python3 generate.py "$INFER_OPS" --check
python3 -m pytest -q test_gate34_kernel.py
```

`--check` 只用 Python 标准库，在内存中分别以 LF、CRLF 输入校验全部八个编译源文件。CPU 测试另需 PyTorch 和 pytest。未设置 `INFER_OPS` 时会跳过依赖原始头文件的四项测试。Windows 也可用 `python generate.py "$env:INFER_OPS" --check` 检查。

`generate.py` 调用 `../gate16/generate_kernel.py`，用 `../gate16/gate16.delta` 在内存中恢复对照，再修改 AIV 尾段生成候选。构建时将两个头文件与 `../gate16/{gate16.asc,gate16_op.cpp}`、`../mlp22/quant22.h`、本目录的 `gate34.asc`、`gate34_op.cpp` 和 `setup.py` 一并放入忽略提交的 `build/source`。不读取其他目录里已经生成的头文件，也不写入这些目录。

| 文件 | 换行 | SHA256 |
|---|---|---|
| 上游 w8a8_kernel.h | LF | `e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179` |
| 上游 w8a8_kernel.h | CRLF | `d5cbcff67a3614b85defe660618063f6c4bc08687d2a79ad1d0846a46d34d22c` |
| 生成 gate16_kernel.h | CRLF | `685ecd2b140147090a519a0d67b59c790f5386ceabe331a355a49a52f62c13a4` |
| 生成 gate34_kernel.h | LF | `afe49e471088e53847c9d97a57e05f8884827170b9ca5a7f5f2a76ddff86074c` |

余下六份源码均恢复为 LF，摘要见 `generate.py` 的 `EXPECTED`。混合换行、孤立 CR、缺少文件末尾换行、摘要不符或暂存区有不同内容时会中止，请先核对源码版本和文件换行，再从干净构建目录重试。

## 编译与单卡对照

在 Linux A2 环境加载 CANN 9.2.1，确认 `ASCEND_HOME_PATH`、bisheng、Python、PyTorch、torch_npu 和提供打包 W8A8 的 infer_ops 均可用。`build.sh` 面向 dav-2201 编译，保持产物 `libgate34.so` 和 `_gate34_op*.so` 同在本目录。首个参数也可直接传入原始头文件路径。

```bash
cd "$QWEN/kernels/gate34"
bash build.sh "$INFER_OPS"
export PYTHONPATH="$PWD:$QWEN:${PYTHONPATH:-}"
python3 bench.py --device 0 --rows 4935 5120 6033 \
  --rotate 1 --iters 2 --rounds 3 --output smoke.json
python3 bench.py --device 0 --model "$MODEL" --rank 0 --layer 0 --rotate 2 \
  --rows 4935 5120 5376 5760 6033 6272 --rounds 6 --iters 4 --output gate34.json
```

`MODEL` 指向 W8A8 模型目录，省略 `--model` 时使用合成权重。两种测试均使用合成 INT8 输入。`--rows` 为真实行数，先按 TP4 补齐，再按 Gate16 的 128 行补齐。门控输入宽度为 5120，权重形状为 `[68,160,128,32]`，SwiGLU 输出宽度为 4352。多余的 Gate 行在 Down 之前裁掉。

- `base` 使用原 Gate16、`torch_npu.npu_dynamic_quant` 和原 Down。
- `separate` 使用原 Gate16、一次独立的 Quant22 量化及原 Down。
- `overlap` 在 Gate16 输出阶段穿插 Quant22，跨核尾行另发同流内核，最后调用原 Down。

微测交错计时，报告设备事件和同步墙钟时间，单位为微秒。分别测门控加量化以及包含 Down 和补行复写的整个片段。`--end-only` 只测后者。计时前后和更换输入后，逐字节核对 BF16 门控输出、Down 实际使用的 INT8 与 FP32 行尺度、复写尾行前的 BF16 Down 输出。任何差异均中止。单卡微测不含 RS 输入收集和后续通信，实际部署仍需 TP4 端到端性能与输出校验。

## 运行边界

集成版默认关闭。在原 TP4 预填充配置上使用以下变量，并保留原有其他依赖和运行参数。

```bash
export PYTHONPATH="$QWEN/kernels/gate34:$QWEN:${PYTHONPATH:-}"
export QWEN_GATE34=1 QWEN_GATE16=div QWEN_GATE16_BACKEND=queue
export QWEN_W8A8_PACKED=1 QWEN_PREFILL_QUANT=1 QWEN_RS_PREFILL=1 QWEN_RS_MLP=0
```

Gate34 仅接管补齐后 2560～10240 且为 128 倍数的门控行，解码与草稿路径不变。关闭时设置 `QWEN_GATE34=0`，恢复原 Gate16 扩展搜索路径并重新启动进程。

20 个 AIC 各有两个 AIV，每 2560 行完整条带给每个 AIC 分配 128 行。一个 AIV 私有的 64 行共有 34 对 gate/up 输出。下一条带开始后每完成一对至多量化前一条带两行。复用奇数块缓冲区前等待 MTE3 到 MTE2 事件。未完成的私有行在该 AIV 退出前补齐。跨核拆列的共享尾行等待整个门控内核完成，再启动 40 个 AIV 处理。保留原 BF16 写回与重读，存在额外带宽和内核启动开销。

CPU 索引测试覆盖 61 档行数、列完整性、私有行归属、尾部覆盖、每行唯一量化、UB 容量及 CUBE 和门控算术源码不变。DMA 可见性和实际数值需要设备检查。

## 来源与许可

W8A8 内核源自 infer-ops，包含 DeepGEMM-Ascend-insight 的适配代码。请保留 `LICENSE.infer-ops`、`NOTICE.infer-ops`、`LICENSE.DeepGEMM` 及生成头文件中的原始版权和许可声明。本目录不分发完整第三方头文件、模型权重、CANN 或二进制构建产物。
