# 裁剪长输入末层未消费的输出

基于 `3004e2d`。默认关闭。只面向 910B4 上稠密 Qwen3.x 27B、TP4、BF16 状态和打包 W8A8，先核对完整状态再测速度。

## 使用边界

`weights.py` 优先读取检查点的 `layer_types`，没有显式配置时按 `full_attention_interval` 生成。默认间隔 4 时，第 64 层是全注意力。实际加载时必须验证 48 层 GDN、16 层全注意力、末层确为常规 6Q/1KV/D256 全注意力。末层为 GDN、额外隐藏消费者、分片或窗口不同的模型不在本次范围。

`QWEN_RS_LAST=1` 仅标记 `Runner.prefill` 的新请求单行完整 20,480 输入，不接管公开的 `Model.forward`、分块、只写历史、变长拼接、解码或短图。目标首选只读最后一行。原先的 MTP 历史裁剪与整段首包图都从 `DraftWindow.history_segments` 获得相同范围。在 128 行分页、4,096 草稿窗口且从零开始时，两段分别是 `[0,128)` 和 `[16384,20480)`。只有这两段传回真实末层隐藏值。未消费区域清零。若新增返回完整隐藏值的业务，请保持关闭。

## 数据流

1. 前 63 层不变。末层三段 6,912、6,912、6,656 行都执行原 QKV、QK 归一化与 RoPE，完整写入所有目标 KV。中段没有待保留输出，写完 KV 就结束。首尾两段 FIA 仍使用原查询长度与完整上下文，不缩短目标历史。
2. 仅保留前 128 行和后 4,096 行的门控注意力特征，拼成 4,224 行后运行原输出投影与 FFN。每次归约前恢复成原末段 6,656 行的物理布局。每卡原先负责 1,664 行，末段后 4,096 行从段内 2,560 起，完全避开 rank 0。把首段 rank 0 的前 128 行残差安放到末段 rank 0 同一位置，后缀保留原归属和下标。多余位置使用有效填充值且不会读回。
3. 末层只运行一次注意力归约与量化收集、一次 FFN 归约与最终归一化收集。末层两段输出投影和 FFN 共少算 16,256 行，两次 RS 和两次 AG 各少传 13,824 行。未改变原有 GDN 更新、目标页表或 MTP 状态写入。缩小 GEMM 和集体通信规模仍可能改变硬件内核选择，必须进行设备逐位核对。

## 设备对照

分别加载完整 S2 或 S5 服务配置，含原有编译扩展、严格归约、`QWEN_RS_PREFILL=1 QWEN_RS_SLICE=6912 QWEN_MTP_WINDOW=4096 QWEN_MTP_TRIM=1 QWEN_MTP_PREFILL_GRAPH=20480`。使用同一份权重和图，脚本自行切换开关。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.last_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S2 --steps 2 --repeat 4
```

切换到完整 S5 环境后换成 `--case S5`。脚本先在两个不同槽位使用两条输入和交错页表。每卡比较 4,224 行 BF16 隐藏值、全部目标层的活跃 KV、末层与 MTP 全物理 KV、全部 GDN 活跃卷积及 SSM 状态、首 token 与整包候选。后续验证包逐步比较目标隐藏值、候选、目标首选、确认输出和游标。按字节比较，任一 rank 有差异即报错。核对时会额外使用每卡约 0.6～0.8 GiB 主机内存。计时不含检查和隐藏值回传。

计时交错比较完整单条预填充，包括目标首选和 MTP 首包，每组按四卡最慢者计时，输出各次毫秒数和成对节省时间的中位数。通过后再用 `QWEN_RS_LAST=1` 运行原 HTTP 流程与全量长文本逐位置验证。不要将单请求阶段结果直接换算成服务提速。

## 910B4 对照

[首轮原型数据](results/0.1.25-screen.json)为单条预填充实测，不含排队和解码。先在两个不同槽位使用交错页表核对，包含保留位置的全部隐藏值、目标 KV、GDN 递归和卷积状态、MTP KV、候选及后续两包的隐藏值和确认结果。两个配置下四张卡均逐位相同。S5 使用两个物理槽轮流做单请求核对，与正式 HTTP 的一路并发有区别。两组的前两条提示相同，不能视为四个独立样本。

| 配置 | 计时对数 | 对照中位 ms | 末层裁剪中位 ms | 配对节省中位 ms |
|---|---:|---:|---:|---:|
| S2 | 4 | 1,162.76 | 1,152.17 | 10.66 |
| S5 | 5 | 1,162.37 | 1,151.44 | 10.94 |

S5 第二组为 1,159.74 → 1,382.40 ms，变慢 222.66 ms。表中采用配对中位数，原始样本全部保留。

## 静态元数据复用

`QWEN_RS_REPLAY=plan:20480` 只复用相同形状、同一模型的预填充位置、旋转向量和分段描述。每次调用仍重新复制本次输入、槽位、页表和初始状态索引，根据新的物理页计算全部 KV 地址。模型由一个推理线程串行驱动，分段使用当前批次的地址切片。没有复用任何上一请求的注意力或隐藏状态。续写、拼接、长度不符和图录制时都使用原流程。

原型阶段四组交错测量 64 层目标预填充，耗时中位 1,142.56 → 1,138.33 ms。开启解码图后尝试录制整段 64 层预填充，显存不足，未采纳整图方案。当前实现只保留元数据。设置此开关后运行 `tests.last_ab` 会在对照中关闭元数据复用和末层裁剪，在候选中同时开启。各项节省时间不能直接相加。

## 解码投影

`QWEN_AB_NZ=1` 要求 `QWEN_AB_DIRECT=1`，只作用于目标模型验证包中的 GDN 窄投影。把每个分片的 24 个 BF16 输出通道补至 32 个，在加载权重时转成 FRACTAL_NZ 布局。仍按至多 48 行分块乘法，取前 24 列作为 A、B，卷积、状态更新、预填充和普通单步解码不变。其他形状及默认关闭时均走原路径。

[单卡微测](results/0.1.25-ab.json)依次载入四个 TP4 分片的全部 48 层真实权重，用四类合成输入核对即时执行和图回放。包含 1 行的安全对照，实际只启用 8、16、24、32、40、48、56、64、96、128 行。各分片按三轮图回放计时取中位，32 行最少节省 3.86 微秒，128 行最少节省 10.74 微秒。单卡轮流加载分片无法反映四卡并发时的整体收益。

```bash
python -m tests.gdn25_ab --model "$MODEL" --device 0 --ranks 0 1 2 3 \
  --rotate 48 --rounds 3 --repeat 3 --timing graph --kinds ab \
  --ab-modes nd pad_nz --rows 1 8 16 24 32 40 48 56 64 96 128
```

## 联合核对

在 0.1.24 各自的 S2、S4 配置中运行，控制组与候选均重新录图，模型权重和四卡分片不变。先逐轮核对各卡目标隐藏值、预测与候选、接受长度、游标及最终完整输出的摘要，再用普通 Runner 独立计时。若任何一项不同会终止，不能采纳该组计时。

```bash
# S2
export QWEN_RS_LAST=1 QWEN_RS_REPLAY=plan:20480 QWEN_AB_NZ=1
torchrun --standalone --nproc-per-node=4 -m tests.combo25_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S2 --limit 8 --modes base all base

# S4 在独立环境中仅开启投影
unset QWEN_RS_LAST QWEN_RS_REPLAY
export QWEN_AB_NZ=1
torchrun --standalone --nproc-per-node=4 -m tests.combo25_ab \
  --model "$MODEL" --inputs "$INPUTS" --case S4 --modes base ab base
```

## CPU 检查

```bash
python -m pytest -q tests/test_rs_last.py tests/test_rs_prefill.py tests/test_prime_prefill.py tests/test_rs_plan.py tests/test_verify_width.py
ruff check qwen_engine tests/last_ab.py tests/test_rs_last.py
```

CPU 使用缩小尺寸的四路线程通信组、真实分页和微型混合层，核对 wave、stagger 下的可见隐藏值、物理缓存和下一步输出。它不能替代 910B4 上对计算与归约顺序的检查。
