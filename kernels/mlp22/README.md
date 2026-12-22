# MLP22 分片预填充下投影

适用于 910B4、TP4 分片的 Qwen3.6-27B 长预填充。输入为模型中 SwiGLU 已舍入的 BF16 [M,4352]，输出为 [M,5120] BF16 部分和。仅处理 1280～10240 行，沿用 infer-ops 的 [40,136,128,32] INT8 权重和 BF16 通道尺度。扩展只做本卡计算，原有 ReduceScatter、残差和跨卡通信保持不变。

## 启用条件

`QWEN_RS_MLP` 默认 0。先在所有进程中配置原有的 TP4 分片预填充、融合量化和打包 W8A8 权重。启用后 [rs_prefill.py](../../qwen_engine/rs_prefill.py) 只在 RS 预填充的下投影位置使用双缓冲模式。普通预填充、目标解码和草稿网络保持原路径。无需启用 QK22。

激活、打包权重和 5120 个 BF16 通道尺度都必须在同一卡上、连续、首地址 32 字节对齐，存储格式为 ND 或 NCHW。行数、格式或精度不满足条件时调用原下投影。若适用原有 Gate16 补齐，仍在下投影前裁去额外行。启用 Down 补齐时只保留 TP 对齐所需的 1～3 行，并在归约之前复制最后一个真实行。不会向 KV 或输出增加位置。

## 构建和单卡测量

加载 CANN 9.2.1、bisheng、torch_npu 和 infer_ops 的环境，从本目录执行以下命令。INFER_OPS 指向 infer-ops 源码根目录，也可以给构建脚本直接传入原始 w8a8_kernel.h 绝对路径。使用真实权重时，QWEN 指向 QwenInfer 项目根目录，MODEL 指向模型目录。

```bash
bash build.sh "$INFER_OPS"
python3 bench.py --device 0 --quant-only --rows 8192 10240 8100 --rounds 3 --iters 4
python3 bench.py --device 0 --rows 8192 10240 --rotate 2 --rounds 3 --iters 4 --edge-rows
PYTHONPATH="$QWEN:${PYTHONPATH:-}" python3 bench.py --device 0 --model "$MODEL" \
  --rank 0 --layer 0 --rotate 4 --rows 6912 6656 8192 10240 4096 2048 8100 7936
```

需要图回放时可在投影测量中增加 `--graph`，会在捕获后换一份输入。只需单卡，`--rank` 选择要读的逻辑 TP 分片。合成权重模式使用合成门控输出，真实权重模式通过真实 GateUp 和 SwiGLU 生成输入，两者的上游激活均为合成。所有计时均排除上游生成成本。

程序先逐位校验所有长度的 INT8 码和 FP32 尺度，包括 128 种 BF16 尾数、正负舍入边界、零值、极小数和尾区峰值。仅通过后再测融合下投影。用五块工作区的审计模式检查每个中间值和所有 BF16 输出，再用双缓冲检查保留的中间值与所有 BF16 输出。任何差异都会停止执行，不能采用该候选。检查通过也仍需目标模型的同配置 TP4 隐藏值、接续和首选对照。

- `base` 是原生 npu_dynamic_quant 加 infer-ops w8a8_quant_matmul。
- `split` 只替换量化，调用独立两行向量内核与原 Down。
- `ring` 用混合核。每个 AIC 及其两个 AIV 只处理本卡私有区域的 128 行。每个 AIV 负责 64 行，一个输出块之后提前量化下一片的两行。首片与尾片保留剩余补算。量化完成后发出同组事件 11，两个 AIV 都必须到达。三块 INT32 暂存区的通知继续用 0～2，回收用 8～10。
- `stock_quant`、`new_quant`、`stock_down` 为拆分计时。以 `base` 对 `ring` 或 `split` 的完整设备事件计时为准，不将分项相加。64 次调用的估算不包含其他流竞争及通信。每层调用两半时需要分别按其实际行数估算。

双缓冲的码暂存区总长为 20×2×128×4352 = 22,282,240 字节，外加 5120 个 FP32 尺度。原始 8192 行为 35,651,584 字节。复用旧片前，当前片至少已算完一个输出块，上一片全部完成读取。尾部一片可能分到多核，各核独立量化所分到的输入行，禁止共享写地址。脚本会报告含这部分重复的实际量化行数。存储占用减少并不保证 HBM 实际流量减少。

AIC 的 K 循环、INT32 累加、通道尺度乘法、逐行尺度乘法、BF16 舍入和输出索引均保留计划 83。较小行数的原始计划可能使用不同的分块调度。以上方案保留原始 BF16 输入边界，动态量化的计算顺序来自此前 5120 维实测的 mul.mul127.fp32.raw，在本脚本按 4352 维重新对齐。

## 四卡对照

从项目根目录执行，保留已验证的模型、算子、分片、MTP、页表和精度环境。把 `_mlp22_op*.so` 和 `libmlp22.so` 保持在同一目录。加载器通过 PYTHONPATH 查找前者，注册 Torch 算子。RS 路径显式开启 MLP22 时，缺失扩展会启动失败。

```bash
export PYTHONPATH="$PWD/kernels/mlp22:${PYTHONPATH:-}"
export QWEN_RS_PREFILL=1 QWEN_PREFILL_QUANT=1 QWEN_OVERLAP_MIN_TOKENS=4096
export QWEN_W8A8_PACKED=1 QWEN_RS_MLP=1
# 使用已配置动态宽度的 S2 环境
torchrun --standalone --nproc-per-node=4 -m tests.rs_mlp_ab \
  --model "$MODEL" --inputs "$INPUTS" --cases b1 --slots 4 --mtp 31 \
  --kv-tokens 147456 --repeat 3
# 在独立 S4 环境中设置同样的扩展路径，沿用该场景的其他开关
torchrun --standalone --nproc-per-node=4 -m tests.rs_mlp_ab \
  --model "$MODEL" --inputs "$INPUTS" --cases single packed --slots 8 --mtp 7 \
  --kv-tokens 196608 --repeat 3
```

[四卡脚本](../../tests/rs_mlp_ab.py) 在同一个模型中只切换下投影。独立检查轮对照归约前每个本地结果及 TP 尾行，输出各形状的实际调用和回退次数。所有轮次均比较完整预填充与后续一步的 BF16 隐藏值和首选 token。计时包含 Batch 创建和目标预填充，取每轮最慢 rank 的同步时间，再求中位数。不会重复测量原生服务。通过局部对照后，仍需独立进行同前缀多步检查和正式 HTTP 验证。

## 离线检查

```bash
INFER_OPS="$INFER_OPS" python3 -m pytest -q test_mlp22.py
python3 generate_kernel.py "$INFER_OPS" --check
```

生成器以 LF 规范化后的 SHA256 校验原始 infer-ops 头文件，按有限的替换点生成 mlp22_kernel.h。发布包只放生成器和新增的向量量化，不放生成头。保留 LICENSE.DeepGEMM、LICENSE.infer-ops 和 NOTICE.infer-ops。
