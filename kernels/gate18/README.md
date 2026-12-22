# Gate18 小 M 解码微测

在单张 910B4 上比较 TP4 的一个 GateUp 分片，原路径为 `w8a8_quant_matmul` 接 `npu_swiglu`。候选沿用解码 plan 14 的 INT8 输入、INT32 累加和 BF16 反量化。每个核负责完整的 gate 和 up 列块对，片上将两者分别从 BF16 转回 FP32，以 `gate / (1 + exp(-gate)) * up` 计算，最后再写 BF16。支持 M 为 1～32，K 为 5120，N 为 8704，输出为 [M,4352]。10 核按 4 或 3 对分工，17 核均分 34 对。M 为奇数时只处理有效行，保留空子块的同步。

本包独立构建，默认关闭。将本目录加入 `PYTHONPATH` 并设置 `QWEN_GATE18=17`，可在 Qwen3.x 稠密 TP4 模型上使用 17 核路径。只处理送到普通前馈层的 1～32 行，包括草稿层。较大批量与已融合量化的特定路径保持原有实现。单卡微测的耗时不能直接折算成端到端吞吐。需要 Linux、已加载环境的 CANN 和 bisheng、配套的 PyTorch 与 torch_npu，以及已安装并支持 packed W8A8 的 infer_ops。使用真实权重另需 QwenInfer 和 Qwen3.6-27B W8A8 模型目录。

## 还原与编译

解包到独立目录，进入该目录。设置 INFER_OPS 指向用户已有的 infer-ops 源码根目录，QWEN 指向 QwenInfer 源码根目录，MODEL 指向权重目录。若仅测合成数据，可以省略后两项。

```bash
export GATE18_HEADER="$INFER_OPS/ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h"
export PYTHONPATH="$PWD:${QWEN:-}:${PYTHONPATH:-}"
python3 generate_kernel.py "$GATE18_HEADER" --check
python3 generate_kernel.py "$GATE18_HEADER"
bash build.sh
```

`--check` 在内存验证两种换行。实际生成时脚本只写本目录的 gate18_kernel.h，并拒绝覆盖内容不同的已有输出。构建面向 dav-2201，默认走 torch dispatcher 和任务队列。将 libgate18.so 与 _gate18_op*.so 保持在同一目录。可选 CPU 自测命令为 `python3 -m pytest -q -p no:cacheprovider test_gate18.py`，覆盖全部行数的分配、舍入模拟、参数检查和微测拒绝错值。

## 精度与性能

选择一个空闲的逻辑设备。先测合成输入，再按需用单个 TP4 rank 的真实权重复测。每组输出单独保存。

```bash
python3 bench.py --device 0 --rows 1 3 8 15 16 24 31 32 --rotate 4 --output eager.json
python3 bench.py --graph --device 0 --rows 1 3 8 15 16 24 31 32 --rotate 4 --output synthetic.json
python3 bench.py --graph --device 0 --model "$MODEL" --rank 0 --rotate 8 --rows 1 2 4 8 16 24 32 --output target.json
python3 bench.py --graph --device 0 --model "$MODEL" --rank 0 --mtp --rotate 1 --rows 1 2 3 4 --output mtp.json
```

- `--rows` 是实际投影行数。默认 M≤4 时 B=M，M 可被 8 整除时 B=M/8，其余 B=1。可用 `--batch 1 --rows 8 16 32` 显式测单序列，或 `--batch 4 --rows 4 16 24 32` 测四序列。
- 使用 `--layer` 指定目标模型起始层。默认合成权重轮换 4 份，真实权重沿连续层轮换，减少缓存复用偏差。MTP 只有一层，固定 `--layer 0 --rotate 1`。即使读取真实权重，激活与逐行 scale 仍为合成输入。
- 默认三组输入，覆盖随机、全零行与正负边界，图捕获后更新数据。先核对原始图与 eager，再逐位比较反量化结果、SwiGLU BF16、下游动态量化 INT8 及逐行 scale。每组 `dequant_bad`、`bf16_bad`、`downstream_int8_bad`、`downstream_step_bad` 必须全为零。任一项非零就跳过该行数下对应候选的计时。最终 `exact_all_rows` 给出通过全部请求行数的核数，为空时程序以非零状态退出。
- `--cores 10 17` 默认同时比较两种分工。设备事件逐轮交替计时，预热 3 次，每轮 20 次，共 5 轮。输出 `samples_us` 各轮每层微秒、`us` 中位数及 `saved_us` 相对原路径节约的微秒，负数代表变慢。权重加载、逐位核对和下游量化均在计时区间之外。

## 来源与许可

延续 QwenInfer gate16 的工程方式。原始 W8A8 内核来自 [infer-ops](https://github.com/NAIE-lab/infer-ops)，包含 DeepGEMM-Ascend-insight 的 MIT 许可适配代码。请保留 LICENSE.infer-ops、NOTICE.infer-ops、LICENSE.DeepGEMM 和头文件声明。包内仅含增量与微测代码，不含第三方完整头文件、权重、CANN 或编译产物。gate18.delta 使用 `@@ L N @@` 表示从原文件第 L 行开始替换 N 行，N 为 0 表示在 L 行前插入。

| 文件 | 换行 | SHA256 |
|---|---|---|
| w8a8_kernel.h | LF | `e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179` |
| w8a8_kernel.h | CRLF | `d5cbcff67a3614b85defe660618063f6c4bc08687d2a79ad1d0846a46d34d22c` |
| gate18_kernel.h | LF | `5a92b5b555639d4be4ad81b2b58b5437fb8493c6844c2b4d3095b1f599675787` |
