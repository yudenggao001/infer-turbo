# vLLM Ascend v0.30.0 推理性能记录

## infer-turbo 0.2.6 组合验证

[查看完整报告](reports/infer-turbo-0.2.6.md)。在 Ascend 910B4 上以 Qwen3.6-27B-W8A8、TP4、MTP5 和图模式运行，开启 INT8 AllReduce、LM Head 在线量化和 7 个 infer-ops 领域。两组交换卡组完成两轮对照，共 768 条正式请求。

与未加载 infer-turbo 的基线相比，S1～S5 输出吞吐提升 11.11%～20.91%，平均 TTFT 下降 1.74%～28.14%。S4 平均 TPOT 增加 25.11%，P95 TPOT 增加 102.38%。每卡可用 KV 预算减少 0.83 GiB。GSM8K 从 122/128 变为 121/128，LongBench 子集均分从 52.94 升至 61.62。

## infer-ops 验证

[0.2.6 的特性列表](../README.md#infer-ops-算子)列出了 7 个领域的独立开关。[接入指南](../docs/features/infer-ops.md#验证与边界)记录 24 个算子的单卡、分页和多卡测试范围。

[Qwen3.6-27B-W8A8 验证报告](../docs/features/infer-ops-validation.md)对比了无插件基线、原接入和优化后的吞吐、时延、显存与输出质量。优化后复测了 S1、S2、S4。[首批算子跟踪](../docs/features/infer-ops-validation.md#首批-prefill-与算子跟踪)显示，三个场景均命中了相同的 6 个 infer-ops 算子。S3、S5 仅有优化前的对照数据。

## 五项特性验证汇总

2026-12-12 在 125 环境（Ascend 910B4、Python 3.12、vLLM 和 vLLM Ascend 0.30.0）分别验证了 [PR #7](https://github.com/NAIE-lab/infer-turbo/pull/7) 和[回移 PR #8](https://github.com/NAIE-lab/infer-turbo/pull/8) 的源码构建包。每个包均通过 35 项插件单测、1 项独立进程配置测试和 1 项 MegaGDN 设备测试。这两次验证均使用对应 PR 的源码构建包，复测时请按提交选择源码，避免误用此前发布的同版本 wheel。

| 特性 | 完整插件验证范围 | 性能和精度依据 |
| --- | --- | --- |
| [INT8 AllReduce](../docs/features/quantized-allreduce.md) | 配置注册、默认值、量化条件和回退 | [0.2.0 四卡专项测试](../docs/features/quantized-allreduce.md#性能验证)记录 TTFT、TPOT 和各场景的 INT8 调用次数 |
| [LM Head 在线量化](../docs/features/lm-head-quantization.md) | 独立进程配置校验，模拟设备接口验证分块量化、预量化权重选择、INT8 和 MXFP8 转换及重复加载 | 下方 0.2.2 测试同时启用多项优化，无法据此分离 LM Head 的收益 |
| [ADN W8A8 矩阵乘](../docs/features/qwen-adn.md#adn-w8a8-量化矩阵乘) | 模拟普通和预量化输入，核对量化参数、bias 与输出类型 | 仍需使用原生扩展验证精度和吞吐 |
| [ADN QKV Norm 与 MRoPE 融合](../docs/features/qwen-adn.md#adn-qkv-norm-与-mrope-融合) | 模拟 1、72、73 行输入，覆盖非连续张量、编译路径和回退 | 仍需使用原生扩展验证精度和吞吐 |
| [分页 MegaGDN](../docs/features/mega-gdn.md) | 设备端对照 PyTorch，验证 BF16/FP32 状态、离散页、槽位填充和变长推测解码 | [公开预热接口 S2 复测](reports/megagdn-s2-warmup.md) · [独立包 S1～S5、工作区优化与输出差异](reports/qwen-adn-megagdn.md#megagdn-实机性能) |

两个 ADN 算子和 MegaGDN 默认关闭。注册测试交叉覆盖 8 种开关组合和 4 种 ADN 接口可用情况。见[本分支的完整插件测试及复现命令](reports/qwen-adn-megagdn.md#完整插件验证)。

### 如何比较历史数据

各次测试使用的包和负载不同。例如 AllReduce 专项的 S1 为 8K 输入、8K 输出，下面组合测试的 S1 为 8K 输入、2K 输出。请按各报告的负载和基线解读，不要按场景编号直接比较或相加收益。**专项报告的正值表示时延下降，下表的负值表示时延下降。**

## 2026/12/7 · infer-turbo 0.2.2

| 验证日期 | infer-turbo 版本 | 对比基线 | 本次验证的优化特性 | 对应的 vLLM / vLLM Ascend 版本 | 服务脚本配置 |
| --- | --- | --- | --- | --- | --- |
| 2026/12/7 | 0.2.2 | vLLM Ascend v0.30.0 / Dspark K8 | static kernel、[all reduce 通信量化](../docs/features/quantized-allreduce.md)、lm head 量化 | vLLM 0.30.0 / vLLM Ascend 0.30.0 | 原启动脚本为空，未留存具体参数 |

TTFT 为首个 token 的延迟，TPOT 为每个输出 token 的耗时，单位均为秒。对比列按 `（优化后耗时 − 基线耗时）/ 基线耗时 × 100%` 计算。对比列中，绿色负值表示延迟下降（性能提升），红色正值表示延迟上升（性能劣化）。

| 序号 | 场景 | 基线 TTFT（s） | 基线 TPOT（s） | 优化后 TTFT（s） | TTFT 对比 | 优化后 TPOT（s） | TPOT 对比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 8K+2K/8并发/64请求 | 2.799 | 0.0243 | 2.658 | $`\color{green}{-5.04\%}`$ | 0.0236 | $`\color{green}{-2.88\%}`$ |
| S2 | 20K+300/4并发/32请求 | 7.391 | 0.0313 | 7.216 | $`\color{green}{-2.37\%}`$ | 0.0285 | $`\color{green}{-8.95\%}`$ |
| S3 | GSM8K/8并发/64请求 | 0.57 | 0.0191 | 0.638 | $`\color{red}{11.93\%}`$ | 0.017 | $`\color{green}{-10.99\%}`$ |
| S4 | LongBench/4并发/24请求 | 2.951 | 0.0358 | 2.301 | $`\color{green}{-22.03\%}`$ | 0.0347 | $`\color{green}{-3.07\%}`$ |
| S5 | 20K+300/1并发/8请求 | 2.861 | 0.0166 | 2.891 | $`\color{red}{1.05\%}`$ | 0.0163 | $`\color{green}{-1.81\%}`$ |
| S6 | 2K+2k/32并发/200请求 | 37.5195 | 0.0437 | 31.78 | $`\color{green}{-15.30\%}`$ | 0.0381 | $`\color{green}{-12.81\%}`$ |
| S7 | 2K+2k/32并发/800请求 | 36.8142 | 0.0411 | 34.54 | $`\color{green}{-6.18\%}`$ | 0.0417 | $`\color{red}{1.46\%}`$ |
| S8 | 8K+8k/8并发/200请求 | 1.5335 | 0.0158 | 1.693 | $`\color{red}{10.40\%}`$ | 0.0149 | $`\color{green}{-5.70\%}`$ |
| S9 | 8K+8k/8并发/800请求 | 1.271 | 0.0154 | 1.258 | $`\color{green}{-1.02\%}`$ | 0.015 | $`\color{green}{-2.60\%}`$ |
