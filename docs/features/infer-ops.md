# infer-ops 接入指南

适用于 infer-turbo 0.2.6 和本仓库 main 源码、vLLM 和 vLLM Ascend 0.30.0、Ascend 910B（A2）。对照 infer-ops 算子目录（提交 `a590dfd4fa2026d784ec7f660fb7e039b9468ab7`）接入 24 个编译算子。七个领域独立控制，默认全部关闭。开启一个领域只允许匹配的调用走新路径，单个模型通常只命中其中一部分。

## 安装和启用

在每个 Worker 的环境中加载 CANN，安装与 Python、PyTorch、torch_npu、CANN 和硬件匹配的 infer-ops wheel。多卡 P2P 需要带 ACLSHMEM 支持的构建。在 infer-turbo 仓库根目录执行以下命令。示例使用 Python 3.12 和 Linux aarch64。

```bash
python -m pip install --no-deps /path/to/infer_ops-0.1.0-cp312-cp312-linux_aarch64.whl
python -m pip install --no-deps --no-build-isolation ./native/infer_ops
python -m pip install --no-deps .
```

主插件仍为纯 Python wheel。第二步构建独立扩展 `infer-turbo-aclnn`，需要 C++ 编译器、torch_npu 头文件和 `ASCEND_HOME_PATH`。表中标 **桥接** 的 12 个算子通过它调用算子包内的 ACLNN 接口。没有该扩展时，这些入口不安装，其余入口仍可使用。若使用带 SHMEM 的包，建议在启动前把包内动态库目录加入搜索路径，便于加载通信依赖。

```bash
export LD_LIBRARY_PATH="$(python -c 'import infer_ops; print(infer_ops.get_shmem_lib_dir())'):${LD_LIBRARY_PATH:-}"
# 例子只启用 GDN 和注意力
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
export INFER_TURBO_ENABLE_INFER_OPS_ATTENTION=1
```

维持原来的服务启动命令。若设置了 `VLLM_PLUGINS` 白名单，需保留 `ascend` 和 `infer_turbo`。将下表中需要的变量设为字面值 `1`，取消变量或设为 `0` 即关闭。每次修改都要重启服务和所有 Worker，多卡各 rank 使用相同配置和软件包。

| 领域开关 | 数量 | 典型接入位置 |
| --- | ---: | --- |
| `INFER_TURBO_ENABLE_INFER_OPS_GDN` | 5 | Qwen 线性注意力、分页状态和 chunk helper |
| `INFER_TURBO_ENABLE_INFER_OPS_COMM_NORM` | 5 | Decoder 残差归一化、动态量化、词表通信 |
| `INFER_TURBO_ENABLE_INFER_OPS_ATTENTION` | 4 | Qwen 全注意力、分页解码、MLA 合并 |
| `INFER_TURBO_ENABLE_INFER_OPS_MOE` | 4 | 路由、专家和 AllGather 后合并 |
| `INFER_TURBO_ENABLE_INFER_OPS_SPLIT` | 2 | GDN 投影张量拆分 |
| `INFER_TURBO_ENABLE_INFER_OPS_DSPARK` | 3 | DSpark 草稿模型和贪心提议 |
| `INFER_TURBO_ENABLE_INFER_OPS_QUANT` | 1 | Qwen3.6-27B 动态 W8A8 线性层 |

## 调度与回退

[Worker 注册入口](../../src/qwen_ops.py) 在 Ascend 完成适配之后按领域安装包装函数，保留原实现。全部关闭时不加载 infer-ops。开启后检查硬件、算子库、ACLNN 符号及对应框架入口。按调用检查层配置、设备、数据类型、形状和布局，未匹配时调用保留的实现。公共接口使用 `infer_ops`，其余使用[可选扩展](../../native/infer_ops/bridge.cpp)在当前 NPU 流上执行。不会替换系统 CANN 库，也不需要指定新的 Worker 类。

- 原 `INFER_TURBO_ENABLE_MEGA_GDN=1` 优先于新 GDN 开关，继续使用 xllm_ops。验证新 GDN 时请关闭旧开关。原 ADN 投影和 RoPE 同时启用时，新路径未命中会交还先前安装的实现。
- 仅对已适配的图路径启用融合。GDN 通过 vLLM 自定义算子接收当前批次元数据，Qwen 常用 RoPE 和 W8A8 有形状推导。其余部分包装函数在 TorchDynamo 跟踪或设备图捕获期间保留原实现。开关开启不代表每次图回放都会命中。
- 约束判断发生在下发前。算子已下发、KV 已写入或集合通信已开始后，执行错误向上抛出，避免重复更新状态或多卡调用不一致。原框架仍负责页号、位置、路由索引等内容的有效性。
- 下表列出本插件实际选择的子集。T 为本次 token 行数，H 为隐藏维度，头数均按本地 TP 分片计算。常规激活使用同设备连续 BF16 张量，额外精度和布局要求见各行。

### [GDN](../../src/infer_ops/gdn.py) 和 [独立 GDN 路径](../../src/infer_ops/standalone.py)

预热时按设备、流和本地投影形状预留一组 BF16 分页预填充缓冲区，行数取 `max_num_batched_tokens`。不同层在同一流上依次复用，避免算子记录流时延长整批投影底层存储的生命周期。纯解码不经过这组拷贝。显存规划需要计入这些常驻张量。混合批次只在 CPU 侧掩码确认推测请求连续排在开头时直接切片，其他顺序仍按原索引分组和回填。

分页路径要求 Q/K 和 V 头维均为 128，K 头数为 1、2、4、8 或 16，每组 1–4 个 V 头，卷积宽度 4、无偏置、SiLU、先 RMSNorm 后门控、ε=1e-6。PCP=DCP=1，无 KV 传输、LoRA 或动态权重传输。卷积缓存 BF16，SSM 为 BF16、FP16 或 FP32，槽位内部连续，外步幅可填充且按 32 字节对齐。预热调用公开的 `gdn.prepare_device`。持久状态按 [K,V] 保存，单步退回 Ascend 时转换相关槽位并在返回后恢复布局。

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `MegaGdnPrefillOp` | 按 Ascend 预填充分区、累计长度和离散页表处理完整序列，复用分页调度逻辑，可和解码同批运行。 |
| `MegaGdnFullDecode` | 纯解码或纯推测验证，最多 64 个请求、1024 行，每请求 1–17 列。QKV/Z 为 INT8 NZ 动态量化权重，BA 为 BF16，输入宽度为 64 的倍数且不超过 65472。支持非交错的合并或分离投影。 |
| `MegaGdnDecode` **桥接** | 未选中完整融合时，普通单步解码，1–32 个活动请求，无填充、无捕图，至多 1024 个连续槽位，卷积状态 3 行。 |
| `MegaGdnMtpDecode` | 其余合法分页解码与推测验证，每次最多 64 个请求、每请求最多 17 列，支持填充、接受长度及离散页表。 |
| `MegaChunkGdn` **桥接** | Ascend 独立 chunk helper 被调用时，单序列 1–8192 行、头维 128、V 头数不超过 64 且为 K 头数的整数倍、BF16 初始状态。转换状态布局并仅对输出乘 1/√128。 |

### [通信与归一化](../../src/infer_ops/comm.py)

P2P 仅在 H=5120、单机 TP2/4、PP=DP=PCP=DCP=1、无 LoRA、无 KV 传输、未启用量化 AllReduce 且 SHMEM 可用时初始化。若原投影已使用其他自定义通信或序列并行，则保留该通信路径。

- 每个 rank 基础 SHMEM 堆为 32 MiB。含 AllGather 时每个对端额外预留 33,562,624 字节，合计按 2 MiB 页向上对齐，TP2 为 66 MiB，TP4 为 130 MiB。设备内核每个对端需要两个 16 MiB 槽位和 8 KiB 标志区。单次输入上限仍按主机侧约束检查，不能用该上限计算设备侧步幅。
- 插件在加载融合扩展前优先绑定包内的 `libshmem.so`，避免使用 MemFabric 的同名设备查询符号。无需额外的 `sitecustomize.py`。更换算子包后应重新核对设备侧槽位布局并运行下方的 TP 用例。

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `XllmP2pAllreduceAddRmsNorm` | Qwen 稠密全注意力，T≤160，可推迟输出投影的 TP 归约，后继 MLP 使用 BF16 结果。 |
| `XllmP2pAllreduceAddRmsNormQuant` | 同上，后继为动态 INT8 gate/up 投影，直接传递 INT8、逐行尺度和残差。 |
| `XllmGammaAddRmsNormQuant` | H=5120，稠密层的注意力归约已完成且后继投影接受动态 INT8。无需 SHMEM。 |
| `XllmGammaAddRmsNorm` **桥接** | H=2048，Gemma RMSNorm 带同形残差，使用 1+γ。 |
| `XllmP2pAllgatherDim1` | 框架选择词表 AllGather，二维 BF16 logits，列数按 16 对齐，每 rank 最多 4194304 个元素。 |

### [注意力](../../src/infer_ops/attention.py) 和 [ACLNN 适配](../../src/infer_ops/extra.py)

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `XllmQwen38SplitQkvRmsnormRope` | 带交错 Q/gate，头维 256、NeoX 旋转维 64，Q 头 1–16、KV 头 1–4，INT64 一维位置或三轴交错 [11,11,10]。按 Ascend 原路径先在 BF16 中计算 Q/K 的有效缩放值，再减 1 传给内部用 FP32 加 1 的算子。保留框架注意力、门控和输出投影。 |
| `XllmSplitQkvRmsnormMrope` **桥接** | 同样的头维和门控，其他三轴分段均为正、和为 32 时重排 Q/gate 和 cos/sin，按分段构造偏移。 |
| `CascadeFlashDecode` **桥接** | 因果纯解码，1–128 行，Q 头 8、KV 头 1、头维 256、页长 128，INT32 页表和长度，无滑窗、ALiBi、PCP 或 BNSD 缓存。 |
| `XllmLseMergeBshTnd` **桥接** | MLA 的两路预填充合并，输出宽 256、展平行数按 8 对齐，LSE 为 FP32，无锚点且不要求返回 LSE。 |

### [MoE](../../src/infer_ops/moe.py) 和 [拆分](../../src/infer_ops/extra.py)

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `XllmMoeGatingTopk8` **桥接** | 256 专家、Top-8、softmax 重归一化，无分组、自定义路由、修正偏置或额外缩放。 |
| `XllmMoeCombineSharedGate` **桥接** | AllGather 分发后按 INT32 展开索引合并 8 路专家，H=2048、无偏置。此入口只融合路由结果，保留原共享专家计算。 |
| `XllmMoeSwigluGating` **桥接** | Qwen BF16 TP2 本地专家路径，H=2048、256 专家、共享专家本地中间维 256，合并共享 SwiGLU 和 Top-8 路由。 |
| `XllmFusedMoeDecode` **桥接** | 同上，T≤128、NZ 权重 [256,2048,512] 和 [256,256,2048]，无 EP、EPLB、序列并行、LoRA 或量化。保留共享专家下投影、门控和 TP 归约。 |
| `XllmSplitQkvzba` **桥接** | 非交错 GDN 投影，头维 128，K/V 头为 8/16，将 6144 和 32 列拼接后拆成 4096、2048、16、16 列。 |
| `XllmSplitBa` **桥接** | 本地 BA 为 32 列、V 头 16，拆为各 16 列。两种拆分均避开需要按 TP 切片的复制 BA 投影。 |

### [DSpark](../../src/infer_ops/dspark.py) 和 [量化](../../src/infer_ops/quant.py)

| 算子 | 选择条件和执行方式 |
| --- | --- |
| `XllmDsparkContextKvNormRope` | DSpark 1–16 层、KV 头 1–16、NeoX 全维 128，一次处理各层 K 归一化和旋转，沿用原 KV 写入。 |
| `XllmDsparkSplitQkvRmsnormRope` | 仅标记为 DSpark 的草稿注意力，Q 头 1–32、KV 头 1–16、头维与旋转维均为 128，两条 RoPE 路径均接受一维 INT32/INT64 位置。 |
| `XllmDsparkMarkovDecode` | 固定并行贪心草稿，批量≤32、步数≤16、秩为 64/128/192/256，要求完整词表 BF16 权重和 logits。保留原词表收集，使用单 rank 计算路径，支持 d2t。概率采样与动态长度沿用框架。 |
| `XllmW8a8QuantMatmul` | 无偏置动态 INT8，BF16 通道尺度和 FP32 token 尺度。以 [N,K] 计，K=5120 时 N∈{34816,17408,8704,16384,8192,4096,14336,7168,3584}，N=5120 时 K∈{17408,8704,4352,6144,3072,1536}。 |

W8A8 加载时只记录符合条件的投影形状。各层保留框架权重，原生矩阵乘和 GDN 融合解码可继续使用 NZ 布局。选中新矩阵乘时，按需把当前层的 [K,N] 权重转换成 [N/128,K/32,128,32]，不常驻第二套打包权重。NZ 转换和打包仍需临时空间。权重格式不支持或打包阶段显存不足时使用原生矩阵乘。新矩阵乘发射后发生错误会直接上报。

在 910B4 上，T 小于 1024 时使用原有矩阵乘，较窄的 [N,K]=[5120,1536] 投影在 T 达到 4096 后才选择新算子。这些阈值用于性能调度。编译路径通过 `infer_turbo::dynamic_w8a8` 在实际执行或设备图捕获时按行数选择实现，防止共用的编译图固定走大批量分支。设备图回放沿用对应尺寸的捕获结果。

#### Qwen MTP 首批 Prefill

`INFER_TURBO_ENABLE_INFER_OPS_QUANT=1` 同时启用 [MTP 有效行裁剪](../../src/infer_ops/mtp.py)。适用于 910B 上已命中动态 W8A8 投影的稠密 Qwen3.5/3.6 MTP 单层模型，隐藏维 5120，TP4、MTP 5 步，PP、DP、PCP、DCP 均为 1。未启用 LoRA、KV 传输、序列并行及独立 LM Head TP 时，才考虑裁剪。

第一步保留完整输入。在后四步中，若输入至少 1024 行，当前步骤各层的元数据一致表明有 1–8 条有效请求且每条只查询一个 token，则仅把有效前缀传给草稿模型。位置张量保留原来的步幅。草稿步数、KV 槽位、采样索引和图捕获参数不变。图捕获与回放、启动显存探测、未知参数或元数据不匹配都走原路径。关闭 QUANT 会同时关闭此优化和新 W8A8 投影。

[精度与性能验证报告](infer-ops-validation.md) 记录无插件、原接入和修复后的时延、显存及输出差异。

## 验证与边界

2026-12-14 在 Ascend 910B4 上使用 Python 3.12 和 PyTorch 2.10，CANN 9.2.1 构建，CANN 9.3.0 运行算子。以下命令需在空闲设备运行，最后两条分别需要两张、四张本机卡及带 SHMEM 的算子包。

```bash
python -m unittest discover -s tests/ut/infer_turbo -v
INFER_TURBO_ENABLE_INFER_OPS_GDN=1 python tests/ut/ascend/test_mega_gdn_paged.py
python tests/ut/ascend/check_infer_ops.py
python tests/ut/ascend/check_infer_ops_tp.py
python tests/ut/ascend/check_infer_ops_tp.py --tp 4
```

- 单卡脚本检查 18 个算子，包含 PyTorch 参考、算子间交叉比对和特定输入检查。独立解码对分页解码的输出、卷积状态最大绝对差均为 0，SSM 最大绝对差 0.000488。独立 chunk 对 FP32 递推的输出最大绝对差 0.000279。
- 分页脚本覆盖预填充到不等长推测解码的 2 个算子，含三种 SSM 精度、离散页、空槽和外步幅填充保护。完整融合解码另用 infer-ops 测试文件 `tests/test_mega_gdn_full_decode.py` 中的 `tp4_b4_q6_merged_qkvz` 用例，单卡模拟 TP4 分片，输出最大绝对差 0.00781，越界保护通过。
- TP2/TP4 脚本检查归约、残差、反量化，并使用固定种子和真实词表宽度交替测试 7 种行数。各 rank 将拼接后的全部元素与 CPU 原始张量逐个比较，覆盖两个环形槽位。
