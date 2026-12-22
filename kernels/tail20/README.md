# TP4 预填充 2048 行对照

这是独立的 Ascend 910B4 单卡算子实验。每个 TP rank 都保留整段 K=5120。
只比较 2048 行，不复制行、不跨请求拼接、不改原始 infer-ops 或已安装的 Gate16 和 QKV17。
两种候选共享同一编译单元，保留 INT8 累积、反量化、BF16 边界和下游动态量化。
默认关闭。图重放、真权重精度、延迟和端到端吞吐需分别验收。

|投影|对照组|半条带融合|整条带融合|20 个 AIC 上每核输出块数|
|---|---|---|---|---|
|GateUp|原始计划 19 加 npu_swiglu|19，stripe=34|20，stripe=68|4 核各 56 块，16 核各 54 块|
|QKVZ|原始计划 40 加两次 contiguous|40，stripe=16|41，stripe=32|12 核各 26 块，8 核各 25 块|

2048 行正好是 16 个 128 行块。整条带计划的完整条带数为 0，余块分配覆盖所有行列，
Gate 的两个投影仍按同一核上的偶数和奇数块相邻处理。半条带给每个核先分一条再均分余块。
两种条带方案给各核分配的块数一致，访问顺序不同，需比较 L2 命中和并发条件下实际耗时。
与对照后处理相比，Gate 每次减少 34 MiB 中间写入和读取各一次，QKVZ 每次省掉
16 MiB 的读取和回写各一次。这是逻辑流量。缓存和归约重叠会影响实测。
计划编号表示条带选择。这里的 Gate 19 也使用按 gate 和 up 配对的分块，不能当作未融合的原算子。

## 编译与逐位对照

进入本目录，使用已有 CANN、torch_npu、infer_ops 运行环境和空闲逻辑卡 0。
QWEN 指向可导入 qwen_engine 的目录。若当前目录已有本地还原的两个头文件，可直接 bash build.sh。
源码包从指定的 infer-ops 原始头文件生成。脚本不会覆盖有差异的旧文件。

~~~bash
export PYTHONPATH="$QWEN:${PYTHONPATH:-}"
H="$INFER_OPS/ops/quant/xllm_w8a8_quant_matmul/op_kernel/w8a8_kernel.h"
python3 generate_kernel.py "$H" --check
bash build.sh "$H"
python3 bench.py --inputs 2 --rotate 1 --iters 5 --rounds 4
python3 bench.py --model "$MODEL" --layer 0 --rank 0 --rotate 4 --inputs 2 --iters 5 --rounds 8
python3 bench.py --model "$MODEL" --layer 1 --rank 3 --rotate 4 --batch 2 --graph
~~~

每个计时组轮换不同的权重存储地址，输出每次调用的设备事件耗时，按轮次交替顺序。
original 统计完整投影和必要的后处理，matmul_only 仅分离原始矩阵乘，fused19、fused20、
fused40、fused41 为直接输出的对应候选。saved_us 以 original 为参照。
仅依赖微测时不能推断服务吞吐。检查每组 matched，含符号零的逐字节比较、输出有限性、
Gate 原始投影和激活、下游 INT8 码和 FP32 scale、QKV 和 Z 的连续性。
图检查会在捕获后覆盖输入，重放所有候选和每个轮换槽。调试反量化通过独立 eager 调用完成。
任一候选不一致即返回非零。fastest_exact_plan 为本次试验中精度通过且耗时较低的选项，
0 表示本次没有通过的加速候选。

## 可选 TP4 验证

保持原本可用的 gate16 和 qkv17 目录在 PYTHONPATH 上。在新 shell 选择全部实机检查通过的
方案。GATE_PLAN 允许 19、20、0，QKV_PLAN 允许 40、41、0。各自的 0 表示沿用现有分派。
overlay 只改这两个模块在 2048 行时的推理入口，原版各自的动态库和其他行数均保持不变。
在原始目录运行时，当前目录可能优先于 PYTHONPATH，请在本实验目录执行。

~~~bash
export PYTHONPATH="$PWD/overlay:$PWD:$QWEN:$PYTHONPATH"
export QWEN_GATE16=div QWEN_QKV17=1 QWEN_RS_PREFILL=1 QWEN_RS_WINDOW=0
export QWEN_GATE16_2048="${GATE_PLAN:?choose verified plan}" QWEN_QKV17_2048="${QKV_PLAN:?choose verified plan}"
export QWEN_OVERLAP_MIN_TOKENS=4096 QWEN_PREFILL_QUANT=1 QWEN_W8A8_PACKED=1
python3 -c 'import gate16,qkv17; print(gate16._plan,qkv17._plan)'
torchrun --standalone --nproc-per-node=4 -m tests.fused_ab --model "$MODEL" --inputs "$INPUTS" \
  --tokens 4096 --chunk 4096 --batches 1 4 --repeat 3
~~~

每 4096 行的预填充分成两半，各 2048 行。对照检查 prefill hidden、下一步 hidden、末位 top1，
计时按最慢 rank。此项仅用于精度和预填充定位。服务测试前应恢复原服务的 chunk 和窗口配置，
单独验证选中路径对整批吞吐的影响。回退时重新启动并移除 overlay 与两个新增环境变量。

## CPU 与来源

~~~bash
python3 -m pytest -p no:cacheprovider -q test_tail20.py
~~~

CPU 测试要求可从 PYTHONPATH 导入原 gate16.py 和 qkv17.py。只验映射、UB/工作区索引、
输出布局、算术顺序、位比较、分派开关及原路径回退，不能验证 Ascend 设备指令。

源自 QwenInfer 的 Gate16 和 QKV17 实验，保留各自的操作和增量格式，放宽静态条带断言，
仅实例化四个固定行数的候选。源头为 infer-ops 的 W8A8 算子头文件，LF SHA256 是
e485eb81414ce468e28bef20f3e5f2a36b632d4f1b8f732d9c8f6490509b6179。
许可和声明随目录提供，见 LICENSE.DeepGEMM、LICENSE.infer-ops、NOTICE.infer-ops。
