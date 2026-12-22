# pack30 单卡 GDN 解码搬运探针

适用于 QwenInfer 的 Qwen3.x TP4 稠密模型、910B4、宽度 8 的目标验证包。仅替换 GDN 的四次投影切片连续化，保留投影、BF16 输入、MTP、激活、顺序、SSM、卷积和缓存逻辑。默认不影响任何推理。AscendC 和 torch_npu 队列桥参考本仓 Apache-2.0 的 kernels/qk22。独立探针不加载模型、infer_ops 或分布式通信。

## 构建及单卡验证

在装有 CANN 9.2.1、bisheng、PyTorch 和配套 torch_npu 的 A2 环境先加载 CANN 环境变量。从仓库根目录进入 kernels/pack30 后执行以下命令。

```bash
bash build.sh
python3 probe.py --device 0 --rows 32 --strides 24 32 --output smoke.json
python3 probe.py --device 0 --output pack30.json
```

快速探针仅测 32 行，完整探针测 8、16、24、32、40、48、56、64 行及两种 AB 行跨度，共 16 组。S2 关注 32 行跨度 24，S4 关注 8 至 64 行跨度 32。同时保留 libpack30.so 和 _pack30_op*.so。脚本使用 torch.ops.load_library，不执行 pip 安装。

- 输入来自固定种子的随机 BF16 位型，含正负零、无穷和 NaN 载荷。投影内容不参与算术或分支。每次 eager、换输入后图回放、计时后再换输入，均逐个比较 QKV、Z、A、B 输出与 CPU 切片的 int16 位型，并检查输入含填充未变。任一差异或输出非连续立即中止。
- 基准按 qwen_engine/gdn.py 的 _mega 先后执行 Z、QKV、A、B 的 reshape 和 contiguous。候选调用一次 qwen_pack30.pack。每图默认 16 组不同输入及输出地址，交替计时 6 轮，每轮回放 30 次。参数为 --rotate、--rounds 和 --iters。仅计图内拷贝，每次每层的设备事件中位数为 median_us，saved_us 为两中位数之差。estimated_48_layers_ms 为线性外推，不能当作整包或服务实测。相同参数下 6 微秒每层只对应每包约 0.288 毫秒。
- 这是合成输入的微测，未计上游投影、下游 GDN 和实际层间缓存竞争。单卡通过后才建议跑 TP4 相同请求、模型和配置的 A/B，检查首包、MTP 轨迹、目标输出及总时延。若任一实际形状精度不符，保持关闭。

## 内核与接入

QKVZ 输入为连续 BF16 [B,8,4096]，AB 为 BF16 [B,8,24]，B 为 1 至 8。AB 行跨度以元素计，可为 24 或 32。QWEN_AB_NZ=1 改变的是权重布局，AB 仍为普通 ND 输出前 24 列的视图。输入基址要求 32 字节对齐。C++ 再次校验设备、维度、格式、对齐和跨度，异常直接报错。

单次 AIV 调度使用 9 至 40 个 block。前一组每核整读 1 或 2 行 QKVZ，用两次 DataCopy 分别写出 2560 和 1536 列。另一组每核处理 8 行 AB，用 DataCopyPad 分别读取每行的前后 24 字节，只保留有效载荷。每行 GM 间距为 24 或 40 字节，UB 内每半行占一块 32 字节，回写每半行 24 字节。结果是四个独立连续 BF16 张量，顺序为 QKV、Z、A、B。未引入浮点转换。

开关由 qwen_engine/attention.py 的 Delta 读取。仍在 kernels/pack30 目录下时，设置下列环境变量。所有 TP 进程必须加载同一套扩展。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QWEN_PACK30=1
cd ../..
```

保持原有 --gdn infer_ops 与场景配置。在构图前加载扩展，Delta.__call__ 得到 QKVZ 和 AB 后调用。原 _mega 取得连续的投影切片，原算子形参仍按 QKV、Z、B、A 调用。开关缺省关闭，开启需要完成编译。限制 TP4、BF16、Qwen3.x、SiLU、普通 MegaGDN 目标验证、宽 8、1 到 8 个请求。预填充、单步、分窗验证、独立 QKV/Z 元组、其他形状或不匹配的步幅保留旧路径。GDN_FULL 优先返回，不走候选。控制组用 QWEN_PACK30=0 并重启进程重新捕图，避免复用旧图。

## CPU 检查

```bash
python3 -m pytest -q test_pack30.py
ruff check pack30.py setup.py probe.py test_pack30.py
```

CPU 测试模拟 DMA 索引、分工、填充和输出覆盖，验证每个目标行仅写一次，覆盖步幅、无效布局、包类型、符号零和 CLI。不能代替 CANN 编译或验证真实 DataCopyPad 对非整块读写的支持。

## TP4 整包检查

使用 S2 的完整配置，保留 --mtp 31、自适应 8/32 两档验证和严格归约。在首轮关闭算子时记录目标隐藏值、验证包、各行接受长度、保留的预填充结果、完整物理缓存和输出。再次捕图时要求所有 48 层都有实际打包调用，比较各卡前后记录。检查通过后用普通 Runner 计时。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.pack30_ab \
  --model "$MODEL" --inputs "$INPUTS" --limit 8 --modes 0 pack 0
```

## 910B4 结果

[设备与四卡实测](../../results/0.1.26-pack30.json)覆盖 8～64 行与 AB 步幅 24、32 的 16 组输入。每条路径共核对 113,909,760 个 BF16 输出位置，差异为零。32 行、步幅 24 时，单层四次拷贝的设备中位数为 9.8824 微秒，一次合并搬运为 4.3195 微秒。仅按 48 层相乘，每次验证理论上可少用 0.267 ms。

四卡在 S2 前 8 条上开启 [MTP 提前投影](../../DRAFT26.md)，每种模式重新捕图，先核对再计时。控制和候选均为 112 次解码、2,400 个有效输出，4,128 个目标验证位置、各卡保留的状态及缓存全部逐位一致。下表单位为 ms。

| 模式 | 预填充 | 解码 | 整轮 |
|---|---:|---:|---:|
| 关闭 | 10,300.97 | 3,836.84 | 14,168.60 |
| 仅合并搬运 | 10,202.02 | 3,818.14 | 14,051.65 |
| 合并搬运并缩小状态视图 | 10,844.46 | 3,805.79 | 14,680.17 |
| 关闭 | 10,721.84 | 3,851.38 | 14,604.97 |

仅合并搬运的解码比前后对照分别少用 18.70、33.24 ms。另加状态视图只能再减约 12 ms，暂不采用。算子只在解码中运行。四轮预填充最大差异超过 640 ms，不能用整轮差异估计该算子的收益。上面的复核脚本保留关闭、仅合并、关闭三轮，发布性能另用 HTTP 测量。
