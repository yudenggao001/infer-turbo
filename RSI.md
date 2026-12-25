# 在 QwenInfer 上搭建离线 RSI

递归自我改进（RSI）的关键是让一次实验的证据决定下一次改动。编码智能体负责定位瓶颈和产生补丁。受信任的评测进程决定是否值得保留补丁。线上推理请求无需经过控制器。

每个推理服务占用一组 TP4 卡，逐场串行执行。可选用第二个独立 TP4 服务分担 LongBench 的样本生成。编码智能体在开发分支修改框架和算子调用，设备执行器独立复核同前缀、全量精度及正式 HTTP 指标。控制器按父版剖析选择调优项，保留每次试验及失败日志。运行过程不会自动推送分支或更新线上服务。见 [910B4 实测记录](RSI-910B4.md)。

## 先在 CPU 上跑通一次

在 QwenInfer 分支根目录执行。历史回放只用 Python 3.10+ 标准库，测试另需 pytest。

```bash
python -m tools.rsi replay --out runs/rsi-demo
python -m pytest -q tests/test_rsi.py
```

打开 `runs/rsi-demo/report.md` 看每轮判断，`replay.json` 中有逐场指标和时延相对变化。`device_measurements` 和随附的 CSV 分开保留首轮、独立启动复核和单场连续三轮。只读取归档，不启动原生服务。

| 历史候选 | 全量精度 | 吞吐高于 0.1.31 MTP 的场景 | 本轮反馈 |
|---|---|---|---|
| 0.1.32 DSpark | 通过 | 无 | S1 长回答先检查每轮实际提交长度 |
| 0.1.33 DSpark | 通过 | S3 | 检查 S5 单路解码的额外耗时 |
| 0.1.34 DSpark | 沿用 0.1.33 结果，依据见[核对记录](results/0.1.34-full-accuracy.json) | S1、S3 | S2、S4、S5 仍落后，保持 MTP |
| 0.1.35 纯 DSpark 与动态混合 | 7,132 个位置一致，GSM8K 答对 1,273 题，LongBench 52.3981 | S1、S2、S3 | S4 预填充占 73.4%，S5 距 MTP 还有 0.394% |
| 0.1.36 紧凑投影 | 7,132 个位置一致，GSM8K 答对 1,273 题，LongBench 52.5643 | 131 首轮 S1、S2、S3、S5 | 125 复测 S2 低 0.24%，S4 低 1.12%，S5 高 0.05%。保留 MTP 对照 |
| 0.1.37 双通信组与提交节奏 | 7,132 个位置一致，GSM8K 答对 1,273 题，LongBench 52.0667 | 125 首轮 S1、S3，131 每场三轮均领先 | 131 进入时延复核，S2 的 P95 TPOT 回退 8.41%。两节点分开判定 |

这次回放重算历史判据。0.1.31 至 0.1.34 的正式 HTTP 各为单轮，原生存档为两轮。回放没有模拟一次新的设备复测，也不更新任何实测会话。历史指标不能用来估计 RSI 自动化本身贡献了多少性能。

## 模块与权限

| 角色 | 做什么 | 交付物 |
|---|---|---|
| 编码智能体 | 读取当前最佳版本、逐场报告与剖析，只改一个可解释的机制 | 父提交、代码差异、假设、候选提交 |
| 框架开发 | 调整 [调度](qwen_engine/scheduler.py)、[图回放](qwen_engine/graphs.py)、[草稿选择](qwen_engine/draft_window.py)、[预填充通信](qwen_engine/rs_prefill.py) 或 [场景参数](profiles) | 可关闭的新路径、原路径对照 |
| 算子开发 | 从真实输入形状复现热点，改 [kernels](kernels)，核验数值、调用次数和单卡耗时 | 已编译扩展、核函数命中记录、局部开关实验 |
| 独立构建与检查 | 将候选打包，运行同前缀验证和命中探针 | 私有 wheel、checks.json、hit.json |
| [设备执行器](tools/rsi/device.py) | 按场景单独加载服务，调用既有预测、评分和压测客户端 | 服务日志、逐请求记录和评分摘要 |
| [评测器](tools/rsi/policy.py) | 检查同前缀与全量精度，按输入指纹和请求 ID 核验五场，重算吞吐及时延 | 每场相对原生与最佳版本的变化 |
| [实验控制器](tools/rsi/__main__.py) | 保存计划、次数预算和最佳版本，安排独立复测，将失败条件写回下一轮 | plan.json、state.json、每轮 decision.json 和 report.md |

实际部署时分别放置候选开发目录、只读评测代码和受控的实验结果目录。设备执行器与被测 wheel 在同一主机上工作，目录隔离能避免导入错误版本，不能替代操作系统权限隔离。仅运行可信构建。控制器会核验文件摘要和计数，无法单凭一份 JSON 证明探针真的执行。由独立作业生成检查结果，保留原始日志供抽查。

## 如何选一轮实验

1. 从 `status` 或回放报告中选出限制目标的场景。记录要优化的指标及不能变差的指标。
2. 将 HTTP 请求日志与设备时间线对齐。排队或回填延迟先查框架。设备耗时集中在某种张量形状时，先做算子对照。若草稿首位拒绝多，分开统计每轮有效产出、目标核验次数和草稿耗时。
3. 从当前最佳代码或明确标注的探索分支出发。改一个机制，保留关闭开关，完成数值验证并确认调用。记录真实父提交，避免把比较对象误当成源码父提交。
4. 由独立作业生成 wheel 和证据。控制器验收后，读取 `decision.json` 的 `guards`、`latency_regressions`、`next` 和逐场指标。只有独立复测也通过才更新最佳记录。失败时不改最佳记录，下一轮据此修改假设。

可以给编码智能体以下任务，首轮示例采用 S5。

> 在相同的 S5 输入上，调查 DSpark 单路吞吐低于 MTP 的原因。先比较每轮有效产出、首候选拒绝和草稿耗时。只改一个草稿路由条件，保留关闭开关。交付补丁、候选提交、命中记录和预期变化，说明什么结果会否定该假设。不要修改评分脚本、冻结输入、原生基线或实验结果。

例如，[0.1.34 的正式 HTTP 结果](results/0.1.34.json)显示 S5 吞吐相对 MTP 低 8.74%。[0.1.35 的独立剖析](results/0.1.35-profiling.json)中，S5 有 370 次解码，DSpark 35 次、MTP 280 次、历史续写 55 次。[正式 HTTP 测量](results/0.1.35.json)显示差距缩小到 0.394%。S5 仅有 8 条请求，差距较小时要复核候选版的波动。

## 在 910B4 上运行第二、三阶段

**第二阶段复核基准版本。** [reconcile.py](tools/rsi/reconcile.py) 核实 0.1.35 的 wheel、两份 LongBench 分片、模型与评测脚本。先核对原始摘要，再用统一评分器重算，并重建两套评测输入的 token 指纹。已完成的预测可以复核，无须重跑模型。[qualified.py](tools/rsi/qualified.py) 对通过精度的 wheel 按场景分别运行同步回放和流式 HTTP。两种测量记录在同一轮目录，分别写出 `routecandidateS*.1.0.json` 和 `S*.json`。

**第三阶段按结果产生下一个候选。** [screen.py](tools/rsi/screen.py) 先校验父版的门槛和五场结果，再使用开发构建检查受影响场景的同前缀。回放只允许调整白名单中的环境变量。S4 对比投影、通信分组、分片和后段注意力窗口。S5 对比预填充排布、后段窗口和动态路由。开发回放没有新版本的全量精度结论，不计入正式排名。把入选变更写回配置并重建独立 wheel 后，[candidate.py](tools/rsi/candidate.py) 在同一设备逐一验证五个配置、执行新预测并复算分数。任一精度门槛失败即停止，保留精度报告。通过后才执行五场独立剖析和 HTTP 评测。

以下命令在有权使用四卡的 Linux ARM64 容器中运行。模型、草稿、冻结输入和原始精度数据各自挂载，评测目录中需要有 LongBench 的官方评分依赖。候选源码和随包配置必须一致。基础 wheel 只提供经校验的二进制及其依赖。修改原生内核时应从新编译的算子目录构建。

```bash
python tools/build_ascend_wheel.py --base-wheel "$BASE_WHEEL" --base-sha256 "$BASE_SHA" --out dist
python -u -m tools.rsi.candidate --model /model --dspark /draft --inputs /inputs --data /data \
  --wheel "$WHEEL" --source "$REVISION" --out "$RUN"
cp "$RUN/$VERSION-full-accuracy.json" "$RUN/$VERSION-checks.json" results/
python -m tools.rsi.publish "$RUN/measure" "$VERSION"
python -m tools.rsi.report
python -m tools.rsi.measurements
python -m tools.rsi.html_report
python tools/latency_report.py
```

发布器按请求重算 HTTP 汇总，检查场景、数据摘要、调用分布和实际提交数。若 DSpark 未调用或没有提交过有效候选，不能把该场标成 DSpark。五场吞吐是否超过 MTP 与时延回退分列。控制器原有的发布审查还会提示原生倍率与小样本分数，审核结果单列。

### 从 0.1.35 的测量生成下一轮

1. [screen.py](tools/rsi/screen.py) 读取父版本精度文件、五场决策和各场回放记录。S4 在预填充占比超过 65% 时检查通信组和分片，S5 在超过半数解码走 MTP 时检查单路调度和窗口。该规则用于本次调优，不改变模型推理时的选择。
2. 在同一套已捕获的图上用 [profile_routes.py](tools/evaluation/profile_routes.py) 的 `--arm installed --case S4 --packed-sweep` 和 `--arm installed --case S5 --history-sweep` 确认细节。每套测试在首尾各运行一次相同配置，保留重复测量，不使用参考答案。由 [RouteAudit](tests/dspark_lead.py) 记录真实提交的 token 和紧凑投影前后的行数。
3. [select_profile.py](tools/rsi/select_profile.py) 对齐同一场景的总输出量，按同配置回放时间的中位数选择参数。自然停止长度变化的试验保留在明细中，不直接据此修改发布配置。S1、S2、S3 沿用父版配置。所有选择都是待验证的假设。
4. 发布候选有独立源码包摘要和 wheel 摘要。候选通过全量精度并完成五场 HTTP 后，对 S2、S4、S5 各额外启动两次独立服务。保留首轮同口径数字，三次合并吞吐为总 token 除以总时间，四个时延指标从全部请求重新统计。

```bash
python -m tools.rsi.select_profile "$PILOT" "$PACKED" --history "$HISTORY" --out "$CHOICE"
# 评测新 wheel 后运行
python -m tools.rsi.confirm --model /model --dspark /draft --inputs /inputs --wheel "$WHEEL" --out "$RUN"
cp "$RUN/$VERSION-confirmation.json" results/
python -m tools.rsi.report
```

**紧凑投影的边界。** [DraftWindow.packed_segments](qwen_engine/draft_window.py) 按每条请求的真实起点保留首个缓存页和可见尾部。[分片代码](qwen_engine/rs_prefill.py) 把区间与各卡所持有的行取交集，每卡只投影这些行，参与同一组通信的卡按最大有效行数补齐。汇合后去掉补齐行，[DSpark.write_context](qwen_engine/dspark.py) 以相同的行序选择绝对位置和物理缓存槽，再执行 KV 投影及写入。目标模型依然保留全部输入。这里调整的是算子的输入规模和调用方式，沿用原有原生扩展。

框架和算子也可以在同一套流程中比较。[S4 调度实验](JOIN27.md)通过减少等待将本轮平均 TPOT 降低约 9.1%。[Gate34](GATE34.md) 的单卡局部耗时下降，四卡整场两组均值只差约 2.20 毫秒，开关继续关闭。局部测试用来判断下一步，整场服务测试决定是否保留。

### 由 0.1.36 的反馈确定下一版

S4 服务的回放耗时 18.38 秒，预填充占 13.25 秒。S2 有 32 次完整的 20,480 token 长输入，预填充累计 36.90 秒。S5 已在两台机器上做过三轮，优势很小。下一版重点在 S2、S4 比较草稿复用、调度和算子输入形状。要复查每一轮，按如下顺序读记录。

1. [回放入口](tools/evaluation/profile_routes.py)读取和 wheel 一致的配置。S2 通过 `--long-sweep` 和 `--fence-sweep` 对照历史匹配长度、扩展批量门槛和主机提交间隔。S4 通过 `--s4-sweep` 选取 `ops`、`copy`、`budget`、`overlap`、`align`、`streams`。每组输出到新目录。草稿和目标模型权重在组内保持不变。
2. [试验驱动](tests/dspark_lead.py)在首尾保留同配置回放。每个试验记录真实预填充时间、解码次数、接受与提交量、显存分配重试。开发分支可在隔离的运行目录加载待测算子代码。禁止修改已验收的 wheel 和评测输入。
3. [分片逻辑](qwen_engine/rs_prefill.py)允许把靠近请求边界的切点移到请求边界。保留从请求起点算起的 128 行对齐约束，三段中任一段超出 2,560 至 10,240 行时恢复原切点。另一个开关限定异步提交层数，控制尚未消费的临时张量占用，两项都可独立关闭。
4. [选参器](tools/rsi/refine.py)核对父版、试验数、变量范围、输入及草稿实际提交。只比较未发生显存分配重试、总输出 token 数与父版一致的结果，在同节点上用父版耗时中位数归一化，再选耗时比中位数最低的设置。保留不入选的试验。等长只是避免较短输出被误认成加速，仍须进行两套全量精度评测。
5. [构建复核](tools/rsi/provenance.py)比较父版和候选 wheel，逐个检查运行库、源码与配置。每个正式版本重新构建，检查全量精度，按场生成剖析、吞吐与时延数据。

### 全量精度分片和独立复核

主节点的 `tools.rsi.candidate` 使用 `--partition` 时，在同前缀检查全部通过后写出 `$RUN/prefix.json`。把它复制到第二台机器的同名目录，两台使用相同源码摘要、输入集和同一份 wheel。第二台机器只生成 LongBench 前 2,350 条预测。

```bash
python -u -m tools.rsi.partition --model /model --dspark /draft --inputs /inputs --data /data \
  --wheel "$WHEEL" --source "$REVISION" --out "$RUN"
```

先传回 `part0/lb.pred.jsonl`，再传 `part0/ready.json`。主节点生成另外 2,400 条，核验分片来源、摘要、样本数、ID 唯一性和全部输入指纹，合并后只算一次 21 任务宏平均。单节点执行可省略 `--partition`。

主测五场完成后，对预先选定的 S2、S4、S5 各独立重启两次，保存所有轮次。首轮与两次复核的总输出除以总耗时得到合并吞吐。时延合并原始请求后计算均值和 P95，不对三个 P95 求平均。

```bash
python -u -m tools.rsi.confirm --model /model --dspark /draft --inputs /inputs \
  --wheel "$WHEEL" --out "$RUN"
cp "$RUN/$VERSION-confirmation.json" results/
python -m tools.rsi.report
```

另一种复核方法对每个场景使用一个新服务，连续跑三轮，命令如下。该组与上面的独立复核互相独立，不相加。第二台机器需要使用同一份已安装的 wheel 与相同精度文件。

```bash
python -m tools.rsi.qualified --step http --rounds 3 --model /model --dspark /draft \
  --inputs /inputs --wheel "$WHEEL" --runtime "$RUN/runtime" \
  --evidence "$RUN/$VERSION-full-accuracy.json" --out "$FRESH" --cases S4 S5 S2 S3 S1
```

使用 `tools.rsi.replicate` 核对第二台机器的五场首轮记录和独立启动记录，再用 `python -m tools.rsi.validation "$FRESH" "$RUN/measure" "$VERSION" --node "$NODE"` 核对同一节点的固定三轮。每份记录都须匹配客户端、样本顺序、服务实例、精度文件和 wheel 摘要。生成的[交互报告](RSI-910B4.html)可切换版本、口径和指标。[完整明细](results/rsi-910b4.csv)中 `first` 代表首轮，`with_restarts` 包含首轮，`fixed_three` 为新服务连续三轮。所有时延降幅为正表示更快。

## 在 910B4 上接通一次真实试验

### 1. 固定实验和运行环境

使用已分配的四张空闲 910B4，适配的 Linux ARM64、Python 3.12、CANN、torch 和 torch-npu 镜像。先核对四卡可见性、CPU 绑核范围和内存。外部调度系统负责独占设备，同一会话用文件锁防止并发。输入和设备预检信息见[复现方法](docs/evaluation/README.md)及[部署说明](WHEEL.md)。

- `MODEL` 为目标 Qwen3.6-27B-W8A8 权重目录。`DRAFT` 为缩减词表后的草稿网络目录。控制器核对目标配置、量化索引、分词器和草稿文件摘要。目标权重分片、驱动和设备身份仍需通过外部部署清单固定。
- `INPUTS` 包含 [BENCHMARK.md](BENCHMARK.md) 规定的四个冻结 JSONL 文件。S5 使用 S2 的前八条输入，单独测量。
- `DATA` 内平放 test.jsonl、data.zip、dataset2prompt.json、dataset2maxlen.json、eval.py 和 metrics.py。六个文件逐个核对摘要。请按复现文档准备 Python 的评分依赖。

以下命令从受信任的 QwenInfer 分支根目录执行。示例预算为八次设备尝试，包含复测和失败的已启动任务。默认每场两轮。预留最后一次给复测。实际用卡时另由资源管理系统控制。

```bash
SESSION=runs/rsi-dspark
python -m tools.rsi init "$SESSION" --model "$MODEL" --inputs "$INPUTS" \
    --data "$DATA" --dspark "$DRAFT" --attempts 8 --rounds 2
```

省略 `--dspark` 可创建独立的 MTP 会话。不要复用同一会话来切换运行环境。项目总目标用原生历史成绩计算。首个比较对象是历史 0.1.31 MTP。新版本只有经过独立复测才成为后续的比较对象。

### 2. 生成受测 wheel 和检查证据

在候选代码目录编译受影响的算子，再按 [WHEEL.md](WHEEL.md) 生成带私有运行库的 wheel。重新打包前确认修改的算子在打包清单里，新增扩展或默认关闭的试验内核需先接入构建清单。

```bash
python tools/build_ascend_wheel.py --kernels "$BUILT_KERNELS" \
    --infer-ops "$BUILT_INFER_OPS/infer_ops" --licenses "$INFER_OPS_SOURCE" --out dist
```

验证程序使用 [DSpark 同前缀检查](tests/dspark_parity.py) 或 [MTP 同前缀检查](tests/ascend_parity.py)。按实际服务参数分别执行五场检查并核对 wheel 与代码版本。将每场核对位置数和不一致数整理为 [0.1.35 检查清单](results/0.1.35-checks.json) 的结构。`checks.json` 至少包含 `engine_commit`、`wheel_sha256`、`same_prefix`，后者须有 S1 至 S5 各自的正整数 `positions` 和整数 `mismatches`。任一不一致立即阻断。旧版记录仅可用于对应 wheel。

`hit.json` 必须由与补丁相符的跟踪记录生成，给出 `wheel_sha256`、`profile`（mtp 或 dspark）、`case`、`probe`（计数器名）和正整数 `hits`。可追加原始日志位置、版本及其他计数。检查的是所改分支是否实际执行，不能拿所有请求数填充。动态混合还须核对各路径的真实调用次数，示例见 [路由核对](DSPARK35.md)。控制器不自动生成探针，也不把配置启用等同于实际命中。

### 3. 交给评测器并读取判决

切回受信任的评测目录，`WHEEL`、`CHECKS`、`TRACE` 指向以上三份材料。

```bash
python -m tools.rsi trial "$SESSION" --wheel "$WHEEL" \
    --checks "$CHECKS" --trace "$TRACE" \
    --hypothesis "S5 单路首候选拒绝多时切换路径，预期减少无效验证轮次"
python -m tools.rsi status "$SESSION"
```

执行器在独立目录安装候选 wheel。S3 跑全量 GSM8K，S4 跑全量 LongBench v1。两项评分均满足容差后，才单独启动 S1 至 S5 五个服务，每个场景独立预热、清缓存、计时与停止。原生基线不重新启动。正式统计从原始请求重算，开发回放与跟踪结果不能替代。

| 条件 | 处理 |
|---|---|
| 输入、wheel、脚本或证据不一致 | 停止，检查运行身份和缺失证据 |
| GSM8K 少于 1,271/1,319，或 LongBench 低于 52.0043 | reject_accuracy，不启动正式压测 |
| 任何场景低于原生 2 倍、出现重复告警、S3 或 S4 子集得分低于原生 | keep_best，保留当前最佳 |
| DSpark 未在每个场景严格超过当前最佳，或 MTP 有吞吐退化或无任何提升 | keep_best，按最弱场景给出下一步 |
| 吞吐通过但 TTFT 或 TPOT 的均值、P95 任一高于当前最佳 | review_latency，保留数据，人工判断是否需要扩大样本 |
| 上述检查全部通过 | eligible，尚未晋级。启动独立复测 |
| 同一 wheel 从头独立复测再次通过 | confirmed，更新本会话最佳记录，不自动上线 |

质量阈值沿用已约定的 0.5 个百分点、0.5 分容差。时延零退化是首版保守选优策略。S5 每轮仅八个样本，P95 对单个慢请求敏感。不要把微小差别解释成稳定收益。调整策略时在新的受控会话重新固定口径。

```bash
# 仅在 eligible 时使用，自动读取归档 wheel，无需重新指定候选
python -m tools.rsi confirm "$SESSION"
python -m tools.rsi status "$SESSION"
```

`trial` 和 `confirm` 在具备复测资格或复测通过时返回 0，正常未入选返回 2。执行异常记录失败原因并保留当前最佳。若主机被强制重启，先核查设备与子进程，确认没有在运行的试验后，可用 `python -m tools.rsi abandon "$SESSION" --reason "中断原因"` 放弃未结算尝试或待复测候选，保留已耗预算。

### 4. 将结果送回下一轮

每次尝试都会生成独立的编号目录。`proposal.json` 记录假设、候选身份与比较对象，`decision.json` 给出精度、吞吐、时延、判决和下一轮建议。`report.md` 可用于内部评审。复测目录用 `source_trial` 指回原始 wheel 的归档目录。会话失败时先看 `failure.json` 与分阶段日志。

把提案、汇总指标和失败原因提供给下一轮编码智能体。保留原始预测和输入在评测机本地。不要把整个 runs 目录提交到 Git。当前实现没有跨任务训练、自动派卡和无人值守改码能力。
