# gate16 · 910B4 TP4 门控投影与 SwiGLU

采用 W8A8 plan 20，把 gate 和 up 的列块配对，分别按原顺序反量化至 BF16，在片上计算 SwiGLU，写出连续的 BF16 [M,4352]。适用于 2560～32768 行且行数能被 128 整除的预填充。M 指单次投影行数。使用两段预填充时，M 按各段分别计算。

本目录可单独复制和编译。需要 Linux、配套 CANN 和 bisheng、PyTorch、torch_npu、已安装的 infer_ops，以及用户自行提供的 infer-ops 头文件。模型测试还需要含该算子接入代码的 QwenInfer 和 Qwen3.6-27B W8A8 权重。各目录独立构建，默认使用 torch dispatcher 队列，注册 `torch.ops.qwen_gate16.run`。

## 还原头文件与 CPU 自测

设置 INFER_OPS 为本地 infer-ops 源码根目录，在本目录执行。还原脚本仅使用 Python 标准库，布局自测另需 PyTorch 和 pytest。

```bash
HEADER="$INFER_OPS/ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h"
python3 generate_kernel.py "$HEADER" --check
python3 -m pytest -q -p no:cacheprovider test_gate16.py
python3 generate_kernel.py "$HEADER"
```

`--check` 在内存中分别还原 LF 与 CRLF 两种输入，核验结果一致，不写文件。省略该参数才会在脚本目录生成 `gate16_kernel.h`，保留原文件，拒绝覆盖内容不同的已有输出。脚本拒绝混合换行、孤立 CR、缺少结尾换行以及摘要不匹配的输入。若校验失败，请检查源码版本和换行。

| 文件 | 换行 | SHA256 |
|---|---|---|
| w8a8_kernel.h | LF | `e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179` |
| w8a8_kernel.h | CRLF | `d5cbcff67a3614b85defe660618063f6c4bc08687d2a79ad1d0846a46d34d22c` |
| gate16_kernel.h | CRLF | `685ecd2b140147090a519a0d67b59c790f5386ceabe331a355a49a52f62c13a4` |

`gate16.delta` 仅保存新增行和行号。`@@ L N @@` 表示从原文件第 L 行起替换 N 行，行号从 1 开始。N 为 0 时在第 L 行前插入。两个算子使用相同的 `generate_kernel.py`，每个目录只保留自己的 delta。

## 编译和单卡微测

加载 CANN 环境，检查 ASCEND_HOME_PATH、Python 和 torch_npu 指向同一套运行环境。设置 QWEN 为 QwenInfer 源码根目录，MODEL 为模型目录，使用空闲的逻辑设备。

```bash
export PYTHONPATH="$PWD:$QWEN:${PYTHONPATH:-}"
bash build.sh
python3 bench.py --device 0 --rows 2560 2688 4096 8192 10240 16384 --inputs 2 --rounds 5 --iters 10
python3 bench.py --device 0 --model "$MODEL" --layer 0 --rank 0 --rows 8192 --batch 2
python3 bench.py --device 0 --rows 4096 8192 --graph
```

`build.sh` 先用 bisheng 面向 dav-2201 编译 `libgate16.so`，再构建队列扩展 `_gate16_op*.so`。保持两者位于同一目录。微测使用设备事件交替采样，报告每次调用的微秒中位数。检查 dequant、bf16_bad、downstream_int8_bad 和 downstream_step_bad 均为 0。下方以 div 为例，使用前确认每个测试的 exact_all_rows 都包含 div。合成输入、真实权重和图回放分别核对。若需分享日志，先清理命令参数中的模型路径。

## 可选的 TP4 对照

仅在单卡精度通过后运行。INPUTS 指向包含 synthetic_20k300.jsonl 的输入目录。下面的设置只启用本目录的候选，使用已接入该算子的 QwenInfer。

```bash
export HCCL_DETERMINISTIC=strict QWEN_W8A8_PACKED=1
export QWEN_OVERLAP_MIN_TOKENS=4096 QWEN_PREFILL_QUANT=1 QWEN_RS_PREFILL=0
export QWEN_GATE16=div QWEN_QKV17=0
torchrun --standalone --nproc-per-node=4 prefill_gate16_ab.py \
    --model "$MODEL" --inputs "$INPUTS" --tokens 8192 16384 --repeat 3
```

脚本在同一模型上交替运行原始路径和候选路径，检查预热命中、隐藏值和首选 token，并按最慢 rank 计时。正式服务另需验证 MTP、质量及端到端吞吐。设置 `QWEN_GATE16=0` 并重启即可回退。

## 来源与许可

原始 W8A8 内核来自 [infer-ops](https://github.com/NAIE-lab/infer-ops)，包含 DeepGEMM-Ascend-insight 的适配代码。请随包保留 LICENSE.infer-ops、NOTICE.infer-ops、LICENSE.DeepGEMM 和生成头文件内的原始声明。本目录不分发完整第三方头文件、模型权重、CANN 或二进制构建产物。
