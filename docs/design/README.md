<a name="section1"></a>

# QwenInfer 推理框架设计

**面向 Qwen3.6、Qwen3.8 与 Qwen4 的单机推理方案**

原生为 vLLM Ascend 0.30.0 V2，已启用 5 步多 token 预测（MTP）、解码图、分块预填充和前缀缓存。原生取两轮存档，QwenInfer 各场景独立测一轮。两边使用相同的输入、贪心解码与并发设置，主机和客户端不同。

0.1.31 在四张 910B4 上实测 Qwen3.6-27B-W8A8。五组均超两倍，S4 余量 139.84 ms。S3 答对 61/64，S4 得分 63.13，原生 S4 为 52.95。表中为首个 token 时延（TTFT）与后续单 token 时延（TPOT）的平均降幅。

| 场景 | 主要负载 | 吞吐倍率 | TTFT 降低 | TPOT 降低 |
|---|---|---|---|---|
| S1 | 8 路长输出 | 2.068× | 46.3% | 53.8% |
| S2 | 4 路长输入 | 2.021× | 55.4% | 48.7% |
| S3 | 8 路数学问答 | 2.562× | 75.7% | 53.6% |
| S4 | 8 路变长问答 | 2.015158× | 55.3% | 76.6% |
| S5 | 单路长输入 | 2.051× | 50.9% | 51.5% |

版本 0.1.31　　设计草案，尚未评审　　2026 年 12 月 23 日　　作者待确认

推理代码 [54d1ce1](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/model.py)　/　正式数据 [26b464a](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31.json)　/　个人仓 infer-turbo 的 QwenInfer 分支

**每种负载省在哪里**

S1 长输出中的重复片段多。先预测两步，再从本请求已确认的历史中补齐候选，一次目标模型调用就能核对最多 15 个候选。S3 输入短，预先录制常见长度的预填充图，减少逐层下发，首个 token 更早到达。

S2 和 S5 在通信时继续计算下一段。S2 限制主机提前提交的层数，减少显存分配重试。S4 合并长短请求的预填充，限制等待次数。全注意力先补齐窄输入，省去宽投影后的整段拼接。

**如何核对这些收益**

第 2.1 节用五组开关对照检验各项改动。第 4.3～4.6 节给出最新实测，并把请求用时拆成首个 token 前后两段。原生缺少同条件逐算子跟踪，无法精确分摊各项改动对总提速的贡献。

**阅读索引**

[1　需求与场景](#section2) · [2　性能收益与架构](#section6) · [3　模块与特性原理](#section17) · [4.3　最新五场景实测](#section38) · [4.4　性能收益来源](#section42) · [4.5　S3 调度与精度](#section45) · [4.6　S4 场景内排队](#section49) · [5　依赖与评审](#section53)

[离线 HTML](QwenInfer-设计文档.html) · [Word 文档](QwenInfer-设计文档.docx)

<a name="section2"></a>

## 1、特性需求概述

<a name="section3"></a>

### 1.1 背景（动机）

S1～S5 分开测试。每次只运行一个场景，独立预热、计时并统计吞吐、TTFT 和 TPOT。S1 重点看长输出解码，S3 关注短输入。S4 内部长短请求并发，短回答可能等候长输入预填充。S5 复用 S2 前八条输入，并发从 4 降至 1，计算与通信形状随之改变。

本项目独立实现权重加载、前向计算、推测解码、连续批处理与 HTTP 服务。借鉴 vLLM 及其 Ascend 后端的分页、批处理和图执行方式。运行时直接使用 PyTorch、torch_npu、HCCL 与配套算子，不导入 vLLM 服务。

<a name="section4"></a>

### 1.2 约束规格

本文面向模型、算子和服务开发人员。正式比较只覆盖单机四张 32 GB 910B4，张量并行度为 4（TP4），激活和递归状态均为 BF16。输入为冻结的 token ID，采用贪心解码。每个场景分别启动服务并预热。通过条件按各自未舍入的输出吞吐检查，五项均须达到原生的 2 倍。得分、重复、长度及逐位置一致性另行核查。

| 场景 | 输入与输出上限（token） | 并发 | 请求/轮 |
|---|---|---|---|
| S1 | 8,192 入，固定 8,192 出 | 8 | 64 |
| S2 | 20,480 入，固定 300 出 | 4 | 32 |
| S3 | GSM8K 冻结子集，自然停止，上限 2,048 | 8 | 64 |
| S4 | LongBench 六类，自然停止，各题上限 32～512 | 8 | 24 |
| S5 | S2 的前八条，固定 300 出 | 1 | 8 |

<a name="section5"></a>

### 1.3 关联需求

R、I、T、K 为本文的需求、接口、测试及风险编号。优先级为设计建议，需求来自本项目的模型范围、验证目标与[测量约定](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/BENCHMARK.md)。

| 编号 | 要求 | 优先级 | 设计与验证 |
|---|---|---|---|
| R1 | 独立运行，区分各架构的支持范围 | P0 | 2.5、3.2.1、T1 |
| R2 | 同前缀下保持目标模型的贪心选择 | P0 | 3.2.3、T2、T3 |
| R3 | 分别改善吞吐、首 token 与输出间隔 | P0 | 2.1、3.2、T4、T5 |
| R4 | 隔离请求状态，保留版本对照和回退方式 | P1 | 2.4、3.5、T6、T7 |

<a name="section6"></a>

## 2、整体实现设计

<a name="section7"></a>

### 2.1 方案分析

<a name="section8"></a>

#### 为什么比 vLLM Ascend 快

原生已使用多 token 预测（MTP）、解码图和分块预填充。QwenInfer 在预填充时按行分配归约后的计算，减少数据搬运。解码时把一次验证的成本分摊到更多有效输出上。变长请求还要减少排队和尾部空槽。

[两轮原生存档](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/vllm-ascend-0.30.0-mtp5.json)中的 off1、off2 表示关闭额外加速插件，均保留 MTP5。两轮均用 V2，批量上限 8、预算 32,768，图模式 FULL_DECODE_ONLY。QwenInfer 按场景设置预算，为部分短输入录制预填充图，解码时可按行混合候选并动态选宽。代价是额外的启动时间和显存。比较仅覆盖这些实测配置。

<a name="section9"></a>

#### 用 S5 核对端到端收益（0.1.31）

![图 1　每轮 8 条串行请求的客户端用时。原生按两轮平均，条形不含收尾开销。](images/01-latency.png)

图 1　每轮 8 条串行请求的客户端用时。原生按两轮平均，条形不含收尾开销。

每条请求输出 300 个 token，并发为 1。将 8 条请求的平均 TTFT 乘以 8，再把平均 TPOT 乘以 8 × 299。原生每轮共 40.571 秒，QwenInfer 用 19.783 秒。收尾和请求间隙分别约 9.5 和 3.1 毫秒。

| 客户端区间 | 原生 s | 本版 s | 节省 s | 占节省时间 |
|---|---|---|---|---|
| 发起至首个 token | 19.281 | 9.465 | 9.816 | 47.2% |
| 首个至末个 token | 21.280 | 10.314 | 10.966 | 52.7% |
| 整轮墙钟 | 40.571 | 19.783 | 20.788 | 100.0% |

前半段包含服务排队、传输和计算，后半段包含多轮验证和发送。这里能量化节省发生在哪一段。要把它进一步归到具体算子，需对照下一页的单项实验。其他场景存在请求重叠，直接相加会重复计时。

依据为[正式 HTTP 指标](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31.json)和[历史推测解码计数](https://github.com/yudenggao001/infer-turbo/blob/b0351c1a3977807ac9e2d45d8102d7b065197edf/results/0.1.21-native-counters.json)。所有降幅用未舍入数值计算。

<a name="section10"></a>

#### 怎样证明每项优化减少了工作

历史原生配置固定提议 5 个 token。两轮计数合并后，每次提议平均接受数加 1，S1～S5 依次为 5.79、4.17、4.86、3.65、4.00。前缀缓存已开，五场景实际命中均为 0。即便 S1 每次 5 个候选全部命中，每轮最多确认 6 个，比 5.79 仅多约 3.6%。因此 S1 扩宽验证包，同时用本地查找减少串行预测。

下表为 QwenInfer 内部对照。表内链接指向各自的原始汇总，版本之间有其他变化。每项实验回答某段工作能否减少，不能把各项百分比相加或乘到原生吞吐上。

| 实验和范围 | 条件与对照方法 | 观测结果与边界 |
|---|---|---|
| [S1 草稿](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.9-proposals.json) 0.1.9 | 首批 8 路、15 个候选、384 轮。纯后缀改为先预测两步再查找 | 单轮 52.98 → 57.41 ms，每路确认 10.55 → 12.70 个。每路每个有效 token 的开销从 5.02 降至 4.52 ms |
| [S2 双流](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.16-prefill.json) 0.1.16 | 单条 20K，同一分片归约与量化路径。串行改为与另一段计算重叠 | 64 层预填充 1,919.77 降至 1,509.22 ms，省 21.4%。隐藏值一致。四条合测省 31.6% |
| [S3 短图](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.11-short.json) 0.1.11 | 单条首次预填充改用图，长度 64～127。66 个样本含 35 个真实样本和 31 个构造样本 | 中位 183.19 降至 46.29 ms。捕图花 30.25 s，额外占用 221.71 MiB |
| [S4 调度](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.5-stream.json) 0.1.5 | 24 条同步回放，预填充后优先解码从 0 调到 2 轮 | 预填充等待从 216.50 降至 32.72 ms/token，TTFT 从 3,181 升至 4,369 ms。输出量也发生变化 |
| [S5 窗口](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.20-draft.json) 0.1.20 | 8 条请求，草稿窗口从 2,048 改为 4,096，目标上下文不变 | 424 轮降至 408 轮，解码从两次对照的 12.24、12.00 s 降至 11.72 s。2,400 位一致 |

<a name="section11"></a>

#### 如何判断扩大验证包是否值得

S5 每轮首位后实际输出 2,392 个 token。原生记录 602 次提议，平均每次对应 3.97 个有效输出。本版沿用的[三档策略回放](https://github.com/yudenggao001/infer-turbo/blob/e8fb6f54b3722f12d25608648376b99b2c94a660/results/0.1.23-mid.json)中，8、16、32 列分别执行 226、95、43 次，每次解码发出 6.57 个。原生提议和同步回放的计数位置不同，不能直接相除推算吞吐。

[另一组查找对照](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.21-lookup.json)将解码从 374 次降至 349 次，其中 32 列验证从 61 次增至 168 次。按每轮 8 或 32 列合计，目标验证从 4,456 增至 6,824 列，仍发出 2,392 个 token。解码从末轮对照的 10.52 增至 11.11 秒。查找条件和验证工作量都发生了变化。因此按总用时选配置，并复核输出。

<a name="section12"></a>

### 2.2 整体方案

![图 2　单机 TP4 的请求、计算与状态边界。rank 0 同时参与模型计算。](images/02-architecture.png)

图 2　单机 TP4 的请求、计算与状态边界。rank 0 同时参与模型计算。

HTTP 线程只负责解析、入队和发送。第 0 个进程（rank 0）负责调度，每轮决定哪些请求能进来、哪些行要读入提示词、哪些行可继续输出。其余 rank 接收相同的操作和行号，各自使用本地只读权重分片计算，更新自己的 KV、GDN 和候选状态。控制命令可以通过本机 Unix 套接字同步，张量仍由设备通信路径传输。

一个请求占用一个槽位。分页键值缓存（KV）记录可按位置查找的历史，门控 Delta 网络（GDN）的递归矩阵和短卷积历史按槽位存放。多 token 验证还要暂存每个候选位置的状态。只回退 KV 长度会留下错误的递归历史。

<a name="section13"></a>

#### 准入、调度与释放

页池按 128 个 token 一页，预留页数为向上取整的（输入长度＋最大输出＋两倍草稿上限）÷ 128。以 S5 为例，20,480＋300＋62 共需 163 页。该预留减少运行中途分配失败的风险，也可能使排在后面的小请求等待队首的大请求。

调度器先回收已取消的请求，再按先入先出顺序填充空槽并同步页表。预填充完成才能补充优先解码轮数。达到停止符（EOS） 或长度上限后，将最后一批输出交给请求队列，归还槽位与页。下一轮才能把释放的槽位分配给新请求。

代码可从[调度与派发](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/scheduler.py)和[进程控制](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/control.py)进入。

<a name="section14"></a>

### 2.3 外部接口描述

| 编号与入口 | 输入和返回 | 约束 |
|---|---|---|
| I1　generate | 本地模型目录与 prompt，直接生成文本 | 用于离线功能验证，和服务共用模型逻辑 |
| I2　GET /health、/v1/models | 存活状态或模型别名 | 健康检查只证明 HTTP 可响应 |
| I3　POST /v1/completions | 文本或整数 ID 列表。返回 JSON 或 SSE 流及 token_ids | 单路贪心。文本不自动补特殊 token，不应用对话模板 |
| I4　POST /reset_prefix_cache | 成功响应 | 当前没有跨请求前缀缓存，操作不改变状态 |

I3 要求模型别名一致，输入非空，请求体有合法 Content-Length 且不超过 16 MiB。temperature 为 0，n 为 1，repetition_penalty 为 1，max_tokens 默认 16。输入与输出上限之和不得超过上下文限制。一次流事件可能含多个 token，正常收尾包含 usage 和 [DONE]。以下是接口示例。

```json
{"model":"qwen36","prompt":[101,102,103],"max_tokens":16,
 "temperature":0,"stream":true}
```

<a name="section15"></a>

### 2.4 运行参数（0.1.31）

[命令行](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/cli.py)默认监听 127.0.0.1 的 8000 端口，模型别名为 qwen36。slots、max-length、chunk 默认分别是 1、4,096、2,048，均应为正值。mtp 默认 0，关闭草稿。ssm 默认 fp32。正式测试显式选 bf16，max-length 设为 75,808，按 1 到槽位上限逐批捕获解码图。

| 场景 | 槽位 | 预填充预算 | KV 总预算 | 草稿上限 | 策略差异 |
|---|---|---|---|---|---|
| S1 | 8 | 8,192 | 147,456 | 15 | 两步 MTP 后查找 |
| S2 | 4 | 20,480 | 147,456 | 31 | 末层裁剪，提前投影 |
| S3 | 8 | 20,480 | 196,608 | 7 | 逐条短图，窗口 2,048 |
| S4 | 8 | 20,480 | 196,608 | 7 | 分组排序，草稿窗口 16,384 |
| S5 | 2 | 20,480 | 98,304 | 31 | 8、16、32 列验证，并发为 1 |

预算单位为 token。QWEN_MTP_STEPS 控制递推步数。S2、S4 开启合并搬运与 QWEN_JOIN_DECODE。S2、S4、S5 绑定派发线程，仅 S4 在导入 PyTorch 前限制工作进程的 CPU 范围。在 0.1.30 配置上追加[本版参数](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/ITERATIONS.md#0131-启动设置)。本版 S1 与 S3 均启用 QWEN_FIA_STEP=1。完整参数见[五组设置](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/profiles/910b4-tp4.json)。

<a name="section16"></a>

### 2.5 兼容性分析

| 配置识别 | 计算路径 | 验证边界 |
|---|---|---|
| qwen3_5 | Qwen3.6、3.8 同构文本塔，GDN 与门控 GQA 混合，MTP 可选 | 3.6-27B 动态 W8A8 已测 TP4。3.8 适配按配置判断，未验证真实权重 |
| qwen3_5_moe | 路由专家、共享专家及共享门控 | 仅小模型 CPU 对照 |
| qwen4、qwen4_moe、兼容的 qwen4_exp | GDN、QSA、多路门控残差，按配置启用 PLE 与专家 | Dense 和 MoE 有小模型 CPU 对照。Exp 与真实权重待验。无本版 MTP、分页及解码图路径 |

仅支持文本贪心，不提供多模态、随机采样、工具调用和多机并行。更换模型需重新核对词表、模板、量化与输入。3.6 的实测倍率不能外推到其他型号。

<a name="section17"></a>

## 3 模块详细设计

<a name="section18"></a>

### 3.1 模块概述

从[权重读取](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/weights.py)到[模型执行](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/model.py)，模型对象持有参数和运行布局，Runner 持有单个服务内不断变化的位置和候选。调度器负责决定谁执行，模型层只处理本轮张量。校验首选时可以绕过 HTTP，直接构造相同行与前缀。

<a name="section19"></a>

### 3.2 混合模型与推理执行设计

<a name="section20"></a>

#### 3.2.1 权重加载与层分片

从 config.json 的 text_config 或顶层读取结构，由 layer_types 和权重名确定各层实现。正式模型隐藏维度为 5,120，64 层中 48 层 GDN、16 层门控分组查询注意力（GQA）。浮点权重及对称、逐输出通道的 ModelSlim W8A8_DYNAMIC 可用。静态量化或非零偏移会被拒绝。

GDN 先用短卷积纳入邻近 token，再以衰减和更新门修正递归状态。每卡 QKVZ 投影输出 4,096 列，按 2,560 与 1,536 列分开，分别供卷积和输出门使用。A/B 小投影保留 BF16 输入，避免门值受主路径量化影响。

GQA 每卡拥有 6 个查询头和 1 个 KV 头，头维为 256。Q、K 归一化后，前 64 维应用旋转位置编码。融合注意力（FIA）读取有效 KV 页，输出再乘 sigmoid 门。两种层共用残差、归一化和 SwiGLU 前馈结构。

<a name="section21"></a>

#### 3.2.2 长输入如何减少通信等待

![图 3　单条完整 20,480 token 输入的分段与归约，仅展开第一段。](images/03-prefill.png)

图 3　单条完整 20,480 token 输入的分段与归约，仅展开第一段。

预填充一次处理很多行。若每卡都先拿到整块归约结果，再分别做相同归一化，就会重复读写整块 BF16 数据。ReduceScatter 先对各卡局部投影求和，再把结果按行分给四张卡。每卡只做自己负责行的残差相加、归一化及动态量化。AllGather 收集的是下一次矩阵乘所需的 INT8 值与逐行尺度。GDN 另用本地 BF16 值计算 A/B，再收集很窄的结果。

辅助流将一部分数据的集合通信和另一部分可独立执行的计算重叠。消费端必须等对应事件完成。递归层仍按时间先后传递状态。S2、S5 使用独立通信组执行收集。

[调度器](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/scheduler.py#L438-L496)先分配整批 20,480 个 token 的预算。0.1.21 的 S2 可让四行各处理 5,120 个位置。自 0.1.22 起，S2 保留四路并发，每次只预填充一整行。只有单条非打包输入整段进入[模型分片逻辑](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/rs_prefill.py#L492-L610)时，才适用图 3 的 6,912、6,912、6,656 切法。S5 每次只有一条请求。S4 的三段切分只适用于总长 12,288～29,952 的单条或变长打包输入，切点优先靠近请求边界，否则相对请求开头按 128 对齐。

<a name="section22"></a>

#### 减少大张量的中间读写

门控和上投影融合后直接计算 SwiGLU，保留 BF16 舍入边界。QKVZ 投影直接写两个连续区，省去拆分和重排。在[0.1.17 四卡交替测试](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.17-fusion.json)中，4 条 20K 输入的 64 层目标预填充从 5,001.04 降至 4,663.85 ms，仅开门控融合为 4,762.42 ms，仅开双输出为 4,900.81 ms。两者合用减少 6.74%，不含草稿、词表和 HTTP。

S4 的[全注意力投影](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/rs_prefill.py#L181-L208)在门控乘积写入 1,536 列缓冲时预留 1～3 行，复制末行后才投影到 5,120 列。这样可以直接送入分片归约，避免拼接整段宽张量。填充行不进入注意力或 KV 缓存。

S4 遇到只差 1～3 行的尾块，在较大的输出区直接写 BF16 结果，再复制末行补齐。一次变长合批去掉 96 次整段拼接，[中位耗时](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.21-gdn-pad.json)从 1,152.69 降至 1,129.46 ms。没有缺行时保持原路径。

<a name="section23"></a>

#### 3.2.3 多 token 预测与正确性

目标模型处理完提示词后发出首个 token。单层 MTP 将位置 t 的隐藏值与位置 t＋1 的 token 嵌入分别归一化、拼接和投影，预测 t＋2。继续递推时使用预测层自己的隐藏值。打包时只在同一请求内构造相邻对，不能把下一条请求的开头当作上一条的后继。

![图 4　A 已发出，B、C、D 为草稿。目标模型并行计算整包，只接受首次失配前的草稿。](images/04-verify.png)

图 4　A 已发出，B、C、D 为草稿。目标模型并行计算整包，只接受首次失配前的草稿。

目标模型按完整词表求每列首选，只接受从头连续匹配的草稿，再加一个目标模型给出的 token。图中 counts 为 3。如果 D 也命中，最后一列预测就可以发出。实际提交数不得超过真实草稿长度加一，避免把补零当作命中。调度器再逐位处理停止符和输出长度。

<a name="section24"></a>

#### 一次拒绝要同步恢复三处状态

目标 KV 的有效部分截止 C，下次输入 X 时覆盖 D 的位置。预测层用验证得到的隐藏值与右移 token 更新自己的 KV，沿最后一个有效查询继续预测。GDN 则以提交数减一定位本轮检查点，恢复递归矩阵和短卷积历史。32 列验证分成两个 16 列区，第二段继承第一段末状态，下一轮按所在半区重新映射。

<a name="section25"></a>

#### BF16 舍入为什么影响后续预测

旧多步核在验证包内部一直传递 FP32 累加值，普通单步每次从 BF16 状态重新读取。即使候选相同，改变包宽也可能改变后续首选。[修正核](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/tools/patch_gdn_rounding.py)先用本步 FP32 更新结果算输出，再从 BF16 检查点恢复下一步输入。跨卡还要固定归约顺序、A/B 投影分块、FIA 查询分组及词表头对齐。第 4 节区分同前缀校验和完整生成对照。

<a name="section26"></a>

#### 3.2.4 如何选择预测长度

S1 输出长，重复片段多。先执行两步 MTP，用已提交历史和预测开头查找同一请求中曾出现的后缀，再补最多 13 位。这样验证包可容纳 16 列，却不需要串行跑 15 步预测层。查找失败时只按真实候选长度提交，额外空列仍有计算成本。

S2、S5 的 31 位草稿是上限。通常用 7 步 MTP 加锚点做 8 列验证。S2 场景内四路并发按[连续命中](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/ROW24.md)投票，达到两票才扩到 32 列。刚匹配的行计半票，连续完整确认 7 个草稿才计整票，接近输出上限还会折减。S5 按已确认的历史匹配、草稿尾匹配和上轮接受数在 8、16、32 列间选择。整批直接复制时可跳过下一轮预测，仍要刷新草稿 KV 并完整验证。

0.1.21 的 S5 回放中，374 次解码有 313 次使用 8 列、61 次使用 32 列，跳过 43 次预测链。直接查找的 36 个验证包共提议 1,116 位，接受 925 位。跳过下一轮预测和实际执行验证的时点不同，两数之差不代表拒绝次数。0.1.23 加入 16 列，见 4.5。

S2～S5 只将草稿词表限制到前 98,304 个 ID，并限制预测层读取的历史窗口。目标层保留完整词表和上下文。若高 ID 频繁出现或窗口外的历史重要，命中率会下降。S3、S4 使用固定 7 步，减少低命中率下的浪费。

<a name="section27"></a>

#### 3.2.5 图回放和跨卡归约

[图管理器](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/graphs.py)按计算类型、活跃批量和宽度分别捕获。重放前更新位置、槽位、页索引和 FIA 的实际长度。主机负责根据连续命中数推进状态。仅把位置等输入构造移进图，S5 首批每轮派发从[原组合的 27.90 ms](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.10-profile.json)降至[25.82 ms](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.12-graph.json)。S3 还为长度 48～159 的首次单条输入准备短图，代价是额外显存和捕图时间。

这一区别在 S3 尤其明显。原生模式只捕获解码图，本版还覆盖部分首轮预填充。录制后可复用已经组织好的任务，减少主机逐层下发。批量不合适或长度超出区间时仍需常规预填充，因此不能把短图微测的倍率套到所有请求。

小批量解码每层都要跨卡合并结果。符合条件的 MLP 门控和全注意力 QKV 输入，第一次仍发送 BF16 分片，第二次只传 INT8 码和 FP32 尺度。残差保留在本卡。每对 rank 每个归属行两次传输的[有效负载](https://github.com/yudenggao001/infer-turbo/tree/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/kernels/p2p20)从 20,480 降至 15,392 字节，减少 24.84%。GDN 的 A/B 仍走 BF16 路径。[0.1.20 通信微测](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.20-packed.json)中，32 行的慢卡归约中位数从 18.98 降至 14.83 微秒，128 行从 49.53 降至 39.39 微秒。微测没有覆盖整个请求，也不能假定每层都命中这一路径。

<a name="section28"></a>

#### 3.2.6 S4 如何减少输出停顿

在一次独立的 [24 条请求诊断](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.21-stalls.json) 中，15 条在首个 token 发出后等待过其他请求的预填充。服务端平均 TPOT 为 71.84 ms，其中 54.98 ms 在等其他预填充，占 76.5%。这是旧参数的诊断轮次，说明应优先缩短排队和连续阻塞时间。

S4 优先合批短输入。新就绪行可[加入已有解码](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/JOIN27.md)。满槽且仅一条完整输入等待时，若活跃行中既有即将触及输出上限的短请求，又有尚需继续解码的长请求，可[先推进解码](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/REFILL28.md)，最多十次。新搭档到达即处理队首，已开始的分块不延后。

<a name="section29"></a>

### 3.3 类设计

| 对象 | 持有的状态 | 必须保持的条件 |
|---|---|---|
| Request、Scheduler | 输入偏移、已发数量、取消标志、就绪队列 | 每次只由调度线程修改活跃槽位 |
| PagePool、Dispatch | 页表、空闲列表、控制通道 | 分配后先同步页表，各卡按相同顺序执行 |
| Model、Layer | 权重分片、层类型、图及缓存布局 | 目标层使用完整词表和有效历史 |
| Runner、Lookup | 各行位置、待验证包、已确认数和请求内历史 | 只在同一请求内查找，拒绝列不能推进位置 |

<a name="section30"></a>

### 3.4 代码设计

以下为简化伪代码，描述[目标确认](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/model.py#L1002-L1111)的逻辑语义。真实实现批量执行，并在 32 列模式重映射物理状态。停止条件由[调度器](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/scheduler.py#L340-L370)处理。

```python
top = target_top1(anchor, proposals)
n = matching_prefix(proposals[:real_length], top)
committed = top[: n + 1]
position += len(committed)
next_anchor = committed[-1]
checkpoint = len(committed) - 1
```

查找核对点可从 [GDN 递归状态](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/gdn.py#L199-L276)、[分页注意力](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/attention.py)和[预测层](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/model.py#L517-L610)分别进入。应先比较第一个出现差异的位置，再检查该位置读到的前缀、状态精度与归约次序。

<a name="section31"></a>

### 3.5 接口设计

| 编号与内部调用 | 调用前提 | 结果及失败处理 |
|---|---|---|
| I5　PagePool.reserve(row, request) | 空槽位、有效的输入与输出长度 | 成功时登记页所有权。余页不足返回 False，队首暂缓 |
| I6　Runner.prefill(rows, ids, starts, next_ids=None, *, lengths=None) | 行号和起始位置与页表相符，变长打包提供实际长度 | 更新已处理前缀和状态。未完成的分段不能发出最终首位 |
| I7　Runner.decode(rows, *, width=None) | 行已预填充，验证包首位是已发末项 | 返回每行确认列表，推进逻辑位置。未确认的预测不对外发送 |
| I8　Scheduler.step(*, block=False) | 由主调度线程串行调用 | 回收、准入和派发。异常通知在途请求并使服务退出 |

[HTTP 实现](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/server.py)对参数错误返回 400，未知路径返回 404，入口队列满返回 429。非流式执行异常返回 500。已经开始的 SSE 流通过错误事件结束，客户端不能仅凭最初的成功状态码判定完成。seed、stream_options 和 return_token_ids 可传入，不影响生成。

<a name="section32"></a>

## 4 测试设计

<a name="section33"></a>

### 4.1 测试场景（0.1.31）

| 编号 | 目标与操作 | 判断依据与当前范围 |
|---|---|---|
| T1 | R1，检查权重识别、层路由和量化格式 | 小模型 CPU 与 TP4 实测分列，见 2.5 |
| T2 | R2，普通单步、推测、图回放用相同前缀 | 五组共 4,055 个位置，首选均相同 |
| T3 | R2，强制切换验证宽度、直接查找再回到 MTP | S2 另测 100 个位置，S5 另测 116 个位置，核对派发、预测包和有效 KV |
| T4 | R3，分别预热并执行 S1～S5 HTTP | 固定输入和并发，复核吞吐、时延与得分 |
| T5 | R3，独立交替开关单项优化 | 记录隐藏值、接受量与慢卡时间，性能轮次关闭跟踪 |
| T6 | R4，队列满、断连、页不足、进程失败 | 检查回压及页归还。多卡故障注入覆盖待确认 |
| T7 | R4，载入历史两轮及各版结果 | 检查指纹、总量和时延公式，不重启原生服务 |

CPU 主套件 1,364 项通过、6 项跳过。见[逐位置报告](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-parity.json)和[短图检查](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-short-parity.json)。

<a name="section34"></a>

### 4.2 测试方法

<a name="section35"></a>

#### 正式 HTTP 对照与时延口径

原生指 vLLM 与 vLLM Ascend 0.30.0 的两轮 off1、off2 存档，关闭额外插件，保留 V2、5 步 MTP、FULL_DECODE_ONLY、分块预填充和前缀缓存。两轮共 384 条，QwenInfer 单轮 192 条。模型、卡型、并行度、精度、冻结输入和并发对齐。主机、客户端、轮数和分场景配置不同。数据适合判断本次系统表现，无法排除环境差异。

吞吐为总输出数除以整轮墙钟，原生汇总两轮。TTFT 从发起请求计至首个非空 token 事件。各请求 TPOT 为首末事件时间差除以输出数减一，排除单 token 请求。事件可携带多个 token，按请求等权，P95 取最近秩，不能代表流式输出中最长的一次停顿。

<a name="section36"></a>

#### 从客户端计时还原五个场景

对每条请求，从发出到收到最后一个 token 计为在途时间。把各请求的在途时间相加，除以整轮墙钟，得到平均在途请求数。这个数会受并发上限、补位速度和尾部空槽影响，其中包含排队，不能直接等同于设备批量。

**输出吞吐 = 平均在途请求数 × 平均输出长度 ÷ 平均在途秒数**

表中“时延倍数”为原生平均在途时间除以新版平均在途时间。“在途比”和“长度比”分别为新版平均在途请求数和平均输出长度除以原生对应值。三项相乘，恰好得到服务吞吐倍率。下表按未舍入值计算。

| 场景 | 原生在途 s | 新版在途 s | 时延倍数 | 在途比 | 长度比 | 吞吐倍率 |
|---|---|---|---|---|---|---|
| S1 | 83.414 | 38.685 | 2.156 | 0.959 | 1.000 | 2.068 |
| S2 | 13.527 | 6.709 | 2.016 | 1.002 | 1.000 | 2.021 |
| S3 | 6.247 | 2.519 | 2.479 | 1.157 | 0.893 | 2.562 |
| S4 | 11.228 | 5.423 | 2.070 | 0.973 | 1.001 | 2.015 |
| S5 | 5.070 | 2.472 | 2.051 | 1.000 | 1.000 | 2.051 |

<a name="section37"></a>

#### 什么证据能解释性能差异

归档的[原生推测计数](https://github.com/yudenggao001/infer-turbo/blob/b0351c1a3977807ac9e2d45d8102d7b065197edf/results/0.1.21-native-counters.json)可用来判断扩宽候选的潜力。上表和[请求耗时](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-inflight.json)可定位时间节省在哪个阶段。第 2.1 节的开关实验只改变 QwenInfer 内部路径，验证机制是否有效。主机和客户端不同，不能把跨框架的总收益分配给某个算子。

S5 只有 8 条请求，P95 是本轮最大值。S3、S4 允许自然停止，需同时核对得分、输出长度和并发利用率。各版数据保留在[逐版记录](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/ITERATIONS.md)、[时延表](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/LATENCY.md)与[时延 CSV](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/latency.csv)。

<a name="section38"></a>

### 4.3 0.1.31 的端到端验证

原生沿用两轮历史数据。每个场景单独启动 QwenInfer，关闭跟踪，计时一轮。192 条请求均完成，无异常重复告警。差距按本轮有效输出总量和未舍入的原生吞吐计算。

| 场景 | 原生 token/s | 0.1.31 token/s | 吞吐倍率 | 任务得分 | 距 2 倍差距 |
|---|---|---|---|---|---|
| S1 | 775.98 | 1,604.53 | 2.068× | — | 已达到 |
| S2 | 88.28 | 178.43 | 2.021× | — | 已达到 |
| S3 | 423.17 | 1,084.29 | 2.562× | 95.31 | 已达到 |
| S4 | 69.90 | 140.87 | 2.015158× | 63.13 | 已达到 |
| S5 | 59.16 | 121.32 | 2.051× | — | 已达到 |

<a name="section39"></a>

#### 0.1.31 与原生的平均时延

| 场景 | 原生 TTFT | 新 TTFT | 降低 | 原生 TPOT | 新 TPOT | 降低 |
|---|---|---|---|---|---|---|
| S1 | 1,713.28 | 919.42 | 46.3% | 9.97 | 4.61 | 53.8% |
| S2 | 3,392.59 | 1,511.91 | 55.4% | 33.89 | 17.38 | 48.7% |
| S3 | 546.41 | 132.72 | 75.7% | 14.55 | 6.75 | 53.6% |
| S4 | 5,337.48 | 2,383.58 | 55.3% | 158.24 | 37.07 | 76.6% |
| S5 | 2,410.17 | 1,183.18 | 50.9% | 8.90 | 4.31 | 51.5% |

<a name="section40"></a>

#### 0.1.31 与原生的 P95 时延

| 场景 | 原生 TTFT | 新 TTFT | 降低 | 原生 TPOT | 新 TPOT | 降低 |
|---|---|---|---|---|---|---|
| S1 | 5,690.81 | 3,047.11 | 46.5% | 10.97 | 6.42 | 41.5% |
| S2 | 8,846.12 | 3,528.96 | 60.1% | 55.43 | 27.41 | 50.5% |
| S3 | 1,028.44 | 336.55 | 67.3% | 17.37 | 7.72 | 55.6% |
| S4 | 11,839.22 | 6,764.07 | 42.9% | 391.80 | 105.50 | 73.1% |
| S5 | 2,420.52 | 1,188.34 | 50.9% | 11.16 | 5.89 | 47.2% |

TTFT 为 ms，TPOT 为 ms/token。降幅以原生为分母。见[正式测量](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31.json)、[各版时延](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/LATENCY.md)和[逐条配对](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-paired.json)。

<a name="section41"></a>

#### 本轮输出与推测精度

S3 答对 61/64，S4 得分 63.13，原生 S4 为 52.95。对比 0.1.30，S2 有 32/32 条完整输出相同。S4 有 23/24 条输出相同，24/24 题判分不变。S3 有 64/64 条输出相同，64/64 题判分不变。S1、S2 和 S5 定长生成，不评任务分。启动时五组核验共 4,055 个位置，全部匹配。

[S2 与 S5 固定分组](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-teacher.json)复现正式输出，按相同前缀与主模型单步贪心核对，9,600 及 2,400 个位置全部匹配，8 条输入重合。[S4 独立回放](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s4teacher.json)的 2,599 个位置全部匹配。补位顺序单独控制。[S1 核验](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s1teacher.json)复现 64/64 条正式输出，524,288 个回放位置均一致。S3 见第 4.5 节。

<a name="section42"></a>

### 4.4 0.1.31 相比 vLLM Ascend 的收益从哪里来

按[客户端时间分解](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-inflight.json)，下表按原生均值减本版均值，单位为秒。首个 token 前含排队与预填充，之后含生成和被其他请求阻塞的时间。并发时请求互相重叠，不能把各条之和当作墙钟差。

| 场景 | 首 token 前 | 首 token 后 | 合计节省 | 生成段占比 |
|---|---|---|---|---|
| S1 | 0.794 | 43.935 | 44.729 | 98.2% |
| S2 | 1.881 | 4.937 | 6.818 | 72.4% |
| S3 | 0.414 | 3.314 | 3.727 | 88.9% |
| S4 | 2.954 | 2.851 | 5.805 | 49.1% |
| S5 | 1.227 | 1.371 | 2.598 | 52.8% |

<a name="section43"></a>

#### S1　一次验证更贵，为什么每个输出反而更便宜

S1 每条少用 44.73 秒，首个 token 后省 43.94 秒，占 98.2%。原生一次最多提议 5 个候选，历史计数中平均接受 4.79 个。QwenInfer 用两步 MTP 定位后续片段，再从本请求历史中补到最多 15 个候选。用[同一框架内的对照](https://github.com/yudenggao001/infer-turbo/blob/ccbc6f596dc5d1b2509e4a6cc1cfdddb7a7a7067/results/0.1.9-proposals.json)检验，纯查找改为先预测再查找，每轮派发由 52.98 增至 57.41 ms，每路确认由 10.55 增至 12.70 个。两者相除，每路摊到一个有效 token 的开销由 5.02 降至 4.52 ms。

[0.1.30 长输出回放](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.30-s1teacher.json)第五组有六个位置与单步首选不同。锁定同一批候选和前缀，复核 305 个包的 9,216 个位置。关闭分片量化融合或取消残差分片，差异仍在。仅将融合注意力每组两个查询改为单查询，恰好修正这六处。每个查询有自己的可见长度，16 列仍一起验证。见[配对检查](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s1-step.json)。

新分组增加了长上下文中的逻辑行数。与 0.1.30 相比，S1 的 TPOT 从 4.19 增至 4.61 ms/token，吞吐下降 8.8%。两轮各生成 524,288 个 token，完整输出仅上述一条发生变化。成本计入正式测量，仍达到原生的 2.068 倍。

<a name="section44"></a>

#### S2、S5　读完长输入与连续生成分别省多少

分片归约后各卡只处理本地行，量化后再收集。通信期间另一段继续计算。S5 单路输出 2,400 个 token，首个 token 前合计省 9.82 秒，之后省 10.97 秒。S5 串行用时从 40.57 降至 19.78 秒。历史查找命中时扩大验证包，更多输出可共用一次主模型调用。

S2 四路并发，每条首位前后分别省 1.88 和 4.94 秒。仅 S2 在末层跳过未消费的输出。[主机每四层记录事件](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/PACE28.md)，到第八层时只等第四层。六次预填充对照中的四次显存分配重试降至零，中位耗时从 1,209 降至 1,145 ms。[合并因果查询](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/GROUP28.md)减少同一前缀对应的查询组数。32 列和 8 列单独改组时整轮解码各省 160 和 113 ms。正式 S2 沿用上版配置，两次相差 0.14 秒。各对照的差值不可直接相加。

<a name="section45"></a>

### 4.5 S3 的调度与推测精度

<a name="section46"></a>

#### 为什么短请求要分别读入

[单条与双条预填充](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.30-s3-prefill.json)对照中，单条即时执行与图回放在检查的 1,024 个位置一致。把相邻两条输入合并后，18 条在相同前缀下共 21 个后续位置改变首选。各自自然生成到结束，单条方式有 22,910 个输出，双条为 25,412 个。单独改变通信也会改变部分首选。控制预填充形状能减少这类波动。

[调度器](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/SHORT30.md)将预算内可完整回放的短输入按序逐条发送，64 条中 63 条命中。单条 104 个 token 的[短图检查](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-short-parity.json)用时从 146.58 降到 37.25 ms。两次检查各录制 112 张图，用时 33.21 和 33.75 秒。正式计时在录图后开始。

[短输入的后六步草稿](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/S3SUFFIX30.md)合为一次图回放，首步仍建立完整草稿历史。交错开关四次，64 条预填充合计平均从 5.204 降至 3.475 秒。四卡首包和草稿缓存一致。[0.1.30 的三轮 HTTP 诊断](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.30-s3-profile.json)里，中位吞吐从逐条预填充的 1,009.87 升至 1,092.08 token/s。该对照沿用原来的注意力分组。

<a name="section47"></a>

#### 如何区分生成波动与验证偏差

0.1.29 的[固定分组](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.29-s3teacher.json)在 22,910 个位置中有 2 处不同。第六组的[配对复核](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.30-s3-step.json)固定 121 个候选包，只改注意力验证图。把每组两个查询改为单查询后，无需组内因果掩码，仍同时验证 8 列。恰好这两处首选改变，2,993 个位置全部与单步一致。重新生成也通过同样检查。

本版[固定分组](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s3teacher.json)核对 22,910 个位置，完整复现正式服务 64/64 条。[连续补位](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s3refill.json)按冻结顺序填补空槽，核对 22,910 个位置。两种回放均无单步差异。补位回放中，复现正式 HTTP 且整条通过单步检查的有 64/64 条，覆盖 22,910/22,910 个正式输出。两次覆盖不可相加。

本轮 S1、S2、S3 和 S5 共 168 条正式输出在独立回放中得到完整复现，559,198 个位置均与同前缀单步首选一致。S4 单独检查固定请求流的 24 条和 2,599 个位置，不能将其计入正式输出的逐条复现数。

<a name="section48"></a>

#### 回到正式服务的吞吐

相比原生，每条首位前省 0.414 秒，首位后省 3.31 秒。平均请求耗时加速 2.479 倍，乘以平均在途数比 1.157 和平均输出长度比 0.893，用未舍入值还原为 2.562 倍。0.1.29 有两条回答超过 1,500 个 token，平均在途数仅 6.13。本版最长回答 735 个 token，平均在途数 7.63。长答独占尾段时，整轮吞吐可能降低，即使其他请求的 TPOT 没有显著变化。

<a name="section49"></a>

### 4.6 S4 的平均 TPOT 和整轮吞吐为何变化不同

<a name="section50"></a>

#### 合批减少等待，提前补齐减少复制

S4 有长短不一的输入和回答。满槽且有请求临近结束时，先推进少量解码，腾出槽位后可把两条输入合并预填充。0.1.28 的[两轮跟踪](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/REFILL28.md)中，末两次预填充分开时合计为 930、917 ms，合并后为 777、774 ms。平均 TTFT 增加 45 ms，平均 TPOT 降低 1.32 ms/token。

0.1.29 优化了占整轮约 72% 的预填充。TP4 末尾即使只差一行，原来仍需拼接整段 5,120 列输出。改为在较窄的门控张量上补齐，投影后可直接归约。[六对交错对照](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/PAD29.md)中，单条与双条合批分别节省 6.66、9.38 ms，取配对中位数。单通信组五次固定流回放，每次 5,296 个验证位置，四卡候选、末层隐藏值和接受记录全部一致。

[逐条配对](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-s4-limits.json)按请求给定上限分组。下表为正式轮 0.1.31 减 0.1.30，单位 ms。负数表示变快。输出变化和到达顺序也会影响时延。

| 上限 | 请求 | 首位变化 | 首位后变化 | 到末位变化 | 更早完成 |
|---|---|---|---|---|---|
| 512 | 4 | -4.70 | -66.11 | -70.81 | 4/4 |
| 低于 512 | 20 | -7.28 | -7.84 | -15.11 | 19/20 |
| 全部 | 24 | -6.85 | -17.55 | -24.40 | 23/24 |

<a name="section51"></a>

#### 为什么平均 TPOT 的降幅不能直接换算成吞吐

计算平均 TPOT 时，只有两个 token 的回答与 512 个 token 的回答同权。短答只要少等一次其他请求的预填充，单条 TPOT 就会显著降低。长答可以把同一次等待分摊到 511 个后续 token 上。

四条长答占 2,048/2,599 个输出。按后续 token 加权，原生与本版 TPOT 为 54.94 和 28.33 ms。按[客户端记录](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/results/0.1.31-inflight.json)，平均发起至末位用时从 11.228 变为 5.423 秒。平均在途数从 7.253 降至 7.054。

平均到末位时间比 2.070 × 平均在途数比 0.973 × 平均长度比 1.001，用原值还原到 2.015158 倍。具体公式和计时边界见第 4.2 节。

<a name="section52"></a>

#### 正式轮次的时间余量

本轮有 2,599 个输出。以 139.806 token/s 为门槛，须在 18.590054 秒内完成。正式服务用时 18.450218 秒，相对门槛节省 139.84 ms。0.1.29 的两轮带派发跟踪的诊断为 140.62、140.99 token/s。单轮结果受补位顺序和设备波动影响。

原生已开启前缀缓存，五组历史计数的实际命中均为零。两套运行的主机和客户端不同，缺少相同条件的原生逐算子跟踪。上述开关验证的是 QwenInfer 内部改动，不能将这些百分比相加推算跨框架总收益。

<a name="section53"></a>

## 5 设计依赖

<a name="section54"></a>

### 5.1 风险识别

| 编号 | 风险与影响 | 缓解与验证 |
|---|---|---|
| K1 | 递归状态精度或归约顺序变化，首次分歧会影响后续全部输出 | 启用修正核和严格归约，先做 T2、T3，再复核完整任务 |
| K2 | 命中率偏低或图形状过多，宽验证增加无效计算及显存压力 | 记录逐宽度成本和有效提交，必要时收窄窗口和候选，重测 T4、T5 |
| K3 | 长输入挤占解码，或优先解码推高新请求 TTFT | 联合观察首位、末位与 TPOT，按 T4 配对，分开评估短答案 |
| K4 | 服务过载、慢客户端或某一 rank 失败，可能阻塞或中断整批 | 按 T6 验证限流、超时与回收，故障时整体重启 |
| K5 | 两套环境和单轮波动影响归因，尤其是接近门槛的 S4、S2 和 S5 | 保留冻结历史与 T7 校验，候选多轮复验后再下稳定性结论 |

风险责任人和发生概率待评审确认。K1、K4 涉及结果正确性或可用性，应优先处理。当前没有生产服务等级承诺。

<a name="section55"></a>

### 5.2 外部依赖及风险

已测环境为 Linux aarch64、Python 3.12、匹配的 PyTorch 与 torch_npu、CANN 9.2.1、HCCL、safetensors 和 tokenizers。动态 W8A8 需要对应权重、配置及 tokenizer.json。不同驱动、编译器及量化格式需要重新验证。HCCL_DETERMINISTIC 应在进程组创建前设为 strict。

[安装与编译说明](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/README.md)要求在单独目录构建修正的 infer_ops 内核。预填充融合、双输出与残差分片另需匹配的[算子扩展](https://github.com/yudenggao001/infer-turbo/tree/bd53f4781ab301b789ca593be6bfbb652e9c160d/kernels)。如果缺少修正核，可用 FP32 递归状态重新建立功能对照，显存、数值与性能均需重新确认，不能直接套用本版成绩。

<a name="section56"></a>

#### 后续验证顺序

同一版本五项吞吐均达到两倍。先检查多轮稳定性，尤其是 S4 的补位顺序和 S2 的预填充波动。原生沿用同一份存档。

<a name="section57"></a>

## DFX设计

可测试性依靠单步、推测、图回放三条执行路径交叉校验。变更预测层时保留目标全词表，变更预填充时核对隐藏值、接续首选与完整输出。性能诊断只改变一项，首尾运行同一对照。算子时间存在重叠，不能把跟踪中各项相加作为墙钟。

可观测性以[压测客户端](https://github.com/yudenggao001/infer-turbo/blob/54d1ce1e48b38e6ca14bba2f8fc2089e3697a7e8/qwen_engine/bench.py)和[版本记录](https://github.com/yudenggao001/infer-turbo/blob/26b464a4e5f636c51ab5e0ce01fb1a4b47b0f507/ITERATIONS.md)为准。先保存模型与输入摘要、场景参数、轮次、输出量与用时，再报告吞吐、均值、P95、任务得分和异常。生成时延表只需离线读取结果，正式轮次关闭 profiler。

<a name="section58"></a>

## 安全设计

I3 经 I8 调用 I5～I7。服务默认仅监听本机，没有内置鉴权或 TLS。请求可能含敏感文本，单请求查找只允许读取本槽位已确认的历史。归还页改变逻辑所有权，不能据此保证物理内存擦除。对外部署前建议在网关增加鉴权、传输加密、请求大小和速率限制，按租户隔离进程。对外报告只保留汇总值与必要的配置摘要。

<a name="section59"></a>

## 可靠性设计

入口队列容量为 32 与槽位数乘 8 的较大值。慢客户端对应的事件队列没有硬上限，写失败才会标记取消。建议补充发送超时和队列上限。任一 rank 异常时，不应继续使用可能不一致的缓存。由外部监控重建整组进程并执行预热与探测，当前服务不自动恢复已发出的流。没有请求去重保证，重试可能重复输出。

<a name="section60"></a>

## 评审记录-遗留问题跟踪

尚未评审，暂无已确认评审问题。评审时需确认跨并发精度准则、质量容差、候选重复轮数及 3.8、4 系列真实权重验证排期。

| 问题编号 | 来源与章节 | 问题及级别 | 责任人及期限 | 措施与状态 | 关闭依据 |
|---|---|---|---|---|---|

<a name="section61"></a>

## 第一次评审纪要

| 状态 | 日期、版本及参加人 | 范围与结论 | 后续行动 |
|---|---|---|---|
| 尚未评审 | 待确认 | 待确认 | 待确认 |

<a name="section62"></a>

## 第二次评审纪要

| 状态 | 日期、版本及参加人 | 复核内容与结论 | 后续行动 |
|---|---|---|---|
| 尚未评审 | 待确认 | 待确认 | 待确认 |
