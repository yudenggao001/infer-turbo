# QK22 长预填充的 QKV 拆分和部分旋转

适用于 910B4 上 Qwen3.x 27B 的 TP4 分片，6 个查询头、1 个 KV 头、256 维、前 64 维半旋转。只优化目标模型全注意力层的长预填充。保留原 RMSNorm、KV 写入、FIA、sigmoid 和门控乘法。单卡探针使用相同的合成 BF16 注意力输出，投影及 FIA 不计入其计时。

## 启用条件

`QWEN_PREFILL_QK` 默认 0，启用后执行下表的 `both` 路径。允许 `QWEN_QK_ROPE=0` 或 `decode`，不影响解码和 MTP。可独立于 RS 和 MLP22 使用。每次判断当前分段的真实行数，处理范围为 2048～32768。QKV 须为连续 BF16，每行 3584 个元素。要求扩展输入同卡、32 字节对齐、ND 或 NCHW 格式。行数或布局不支持时，框架会在写入 KV 前回退到普通投影处理。已有按请求、按层的缓存和因果可见范围保持不变。

## 收益估计

历史 0.1.18 S2 的 16,384 行预填充由两路 8192 行执行，共 32 次目标 FIA。按相邻算子的持续时间统计，8192 行的均值如下。

| 路径 | 每层 μs |
| --- | ---: |
| Q 和 K 连续化 | 111.9 |
| 原有 RMSNorm | 89.3 |
| 两次 RoPE | 257.1 |
| V 连续化及 KV 写入 | 101.6 |
| gate 连续化、sigmoid、乘法 | 264.1 |

按行数线性缩放，6912 行约 0.695 ms/层，16 层共约 11.1 ms。此数为算子时长之和，包含无法移除的部分，不能当作净收益。历史 0.1.20 的 S2 诊断将 QK 融合扩展到预填充后，预填充由 15.63 秒降至 15.13 秒，但 12 条输出都发生变化。此前 FA20 测过的分页 FIA 改法也没有显示稳定且可观的收益。

## 路径

| 模式 | 做法 |
| --- | --- |
| `base` | 模拟当前未启用预填充 QK 融合的路径 |
| `pack` | 单次 AIV 读入 QKV，用 DMA 拆出连续 Q、K、V、gate，不做类型转换 |
| `rope` | Q 和 K 仍由原生 RMSNorm 归一化。计算两个乘积后分别舍入为 BF16，再按原顺序相加并舍入。其余 192 列逐字复制 |
| `both` | 同时开启 pack 和 rope |
| `native` | 可选 `npu_rotary_mul` 对照，默认关闭 |

RoPE 表按本次调用的实际 token 排列，模拟已按位置选择和重复两份的 `Batch.cos/sin`。扩展后的两张表只需各自前 32 列。每个 token 的系数按 6 个 Q 头和 1 个 K 头展开一次，可在 16 层间复用，6912 行需额外约 5.91 MiB。实际集成要求按每个片段独立保存，不能在改变位置后继续复用旧表。

## 构建和单卡探针

CPU 环境可运行 `python -m pytest -q -p no:cacheprovider test_local.py`。单卡编译需要 CANN 9.2.1、`ASCEND_HOME_PATH`、`bisheng`、PyTorch 及 torch_npu。在本目录执行。

```bash
bash build.sh
python probe.py --rows 6912 --rounds 3 --iters 5 --output quick.json
python probe.py --rows 2048 5120 6912 6913 8192 --output synthetic.json
```

可选加入 `--model "$MODEL" --layer 3`，需要 QwenInfer 位于 PYTHONPATH。这会使用 TP4 的 rank 0 投影和归一化权重，投影输入仍为合成数据。仅测试原生算子时，可跳过编译并执行 `python probe.py --modes native --rows 6912`。

每个候选对照 Q、K、V、gate、两次归一化、两次旋转、门控乘积、整页 K 与 V，按 11 个字段的原始 BF16 位校验。KV 缓存检查包括未触及位置。只对所有字段均一致的候选计时。轮换测量顺序并在计时后复查。输出 `saving_16_ms` 为每层中位数差乘 16，再减去一次额外表准备时间。正值表示该独立路径估计节省时间。CPU 参考或合成测试通过仍需真实模型逐位置校验和服务端性能复测。

## 四卡对照

从项目根目录执行，加载与 S4 相同的 TP4 W8A8、GDN、Gate16、QKV17 环境。保持 `_qk22_op*.so` 和 `libqk22.so` 在同一目录。显式开启后，缺少扩展会导致初始化失败。

```bash
export PYTHONPATH="$PWD/kernels/qk22:${PYTHONPATH:-}"
export QWEN_PREFILL_QK=1 QWEN_QK_ROPE=decode
torchrun --standalone --nproc-per-node=4 -m tests.prefill_qk_ab \
  --model "$MODEL" --inputs "$INPUTS" --mtp 7 --repeat 3
```

[四卡脚本](../../tests/prefill_qk_ab.py) 对同一模型依次使用完整 20480 输入、变长单条与混合两条输入。对照和候选仅切换 QK22。逐位比较完整预填充和下一步的隐藏值、首选 token。独立检查各 rank 实际使用扩展的次数，全部回退不会通过检查。计时只包含目标前向传播，取最慢 rank 的同步耗时再求中位数。这个脚本使用固定的诊断页表和模型容量，不能代替 HTTP 吞吐测量。

本目录的扩展源码采用 [Apache License 2.0](LICENSE)。构建依赖的 CANN 与 PyTorch 由运行环境提供。
