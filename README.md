<h1 align="center">infer-turbo</h1>

<p align="center"><b>面向昇腾 NPU 的 vLLM Ascend 增量性能优化插件</b></p>

<p align="center">
  <a href="#优化特性"><img alt="验证版 0.2.6" src="https://img.shields.io/badge/wheel-0.2.6-13855B"></a>
  <a href="pyproject.toml"><img alt="vLLM 0.30.0" src="https://img.shields.io/badge/vLLM-0.30.0-2878B5"></a>
  <a href="https://github.com/vllm-project/vllm-ascend/tree/releases/v0.30.0"><img alt="vLLM Ascend 0.30.0" src="https://img.shields.io/badge/vLLM_Ascend-0.30.0-D44837"></a>
  <a href="LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/license-Apache_2.0-586575"></a>
</p>

<p align="center">
  <a href="#从源码安装"><b>构建 0.2.6</b></a> ·
  <a href="#使用指南"><b>快速开始</b></a> ·
  <a href="#优化特性"><b>优化特性</b></a> ·
  <a href="#性能验证"><b>性能验证</b></a> ·
  <a href="#开发指南"><b>开发指南</b></a>
</p>

---

infer-turbo 通过 vLLM 插件接口接入推理服务，无需修改 vLLM Ascend 源码。你可以在已有环境中安装一个 wheel，按模型和硬件选择通信量化、输出层量化或融合算子。**所有优化默认关闭，启用后需要重启服务和 worker。**

## 最新消息 🔥

- **2026-12-16** · **0.2.6 验证版**基于团队 `main` 的 [73c46c0](https://github.com/NAIE-lab/infer-turbo/commit/73c46c0a40b0830cd71bbd1eaa710a92483fb9a1) 构建，新增 7 个 infer-ops 领域，包含 [Qwen MTP 有效行裁剪](docs/features/infer-ops.md#qwen-mtp-首批-prefill)和 MegaGDN 的 `batch_shared_cache` 兼容修复。
- **2026-12-16** · `main` 接入 [infer-ops 的 24 个算子](#infer-ops-算子)，可按 7 个领域独立启用。查看 [Qwen3.6-27B-W8A8 精度与性能报告](docs/features/infer-ops-validation.md)。
- **2026-12-14** · [infer-turbo 0.2.5](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5) 修复了部分 Ascend worker 直接创建原生通信器、导致量化开关无法生效的问题。
- **2026-12-12** · [五项优化的插件验证](tests/reports/qwen-adn-megagdn.md#完整插件验证)通过 35 项单元测试，并在 Ascend 910B4 上通过独立进程配置测试和 MegaGDN 设备测试。
- **2026-12-10** · 发布 [infer-turbo 0.2.3](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.3)，在 INT8 AllReduce 基础上新增目标模型 LM Head 在线量化。

## 下载列表

适用于 **Python ≥ 3.10、vLLM 0.30.0 和 vLLM Ascend 0.30.0**。下载团队发布的文件需要使用有仓库读取权限的 GitHub 账号。

| 你需要的优化 | 推荐安装方式 |
| --- | --- |
| **0.2.6 验证版**，含下方 12 个开关 | [从 0.2.6 分支构建](#从源码安装)，使用 [infer-ops](#infer-ops-算子) 时另装匹配的算子包和所需扩展 |
| 0.2.5 正式版，含原有 5 项优化 | **[下载正式版 0.2.5](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.5/infer_turbo-0.2.5-py3-none-any.whl)** · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.5) |
| 自动化部署，始终取最新正式版 | [wheel 分支的 latest 目录](https://github.com/NAIE-lab/infer-turbo/tree/wheel/latest) · [自动校验与安装](#自动化安装) |

### 自动化安装

此入口跟随团队已发布的正式版。复现本次验证请固定使用 `0.2.6` 分支构建的 wheel。

固定路径为 [`wheel:latest/infer_turbo.whl`](https://github.com/NAIE-lab/infer-turbo/blob/wheel/latest/infer_turbo.whl)。该文件是下载别名，pip 需要带版本和兼容性标签的原始文件名。请在已配置团队仓 Git 读取权限、已安装匹配基线的环境中，从本仓库根目录执行：

```bash
python scripts/latest_wheel.py install
```

脚本只拉取 `wheel` 分支的最新快照，按同一提交中的 [manifest.json](https://github.com/NAIE-lab/infer-turbo/blob/wheel/latest/manifest.json) 校验 SHA-256，在临时目录恢复原文件名，然后重新安装插件，保留现有依赖。服务和所有 worker 安装完成后，按需启用特性并重启。

[同步工作流](.github/workflows/latest_wheel.yml)在发布分支的原工作流成功后，按发布时间同步最新正式 Release 的原始 wheel 和校验清单。普通主干构建、PR、预发布和旧任务重跑不会覆盖新包。同步失败时可在 Actions 中选择 **Sync latest wheel**，在 `main` 上手动重试。需要复现历史环境时，请固定使用相应的版本化 Release。

<details>
<summary>历史版本与回滚下载</summary>

以下版本均适配同一套 0.30.0 基线，可直接安装目标版本。

| 版本 | 说明 | 下载与校验 |
| --- | --- | --- |
| 0.2.4 | 加入 ADN 和 MegaGDN，部分通信路径会绕过量化 | [wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.4/infer_turbo-0.2.4-py3-none-any.whl) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.4) |
| 0.2.3 | 新增 LM Head 在线量化 | [wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.3/infer_turbo-0.2.3-py3-none-any.whl) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.3) |
| 0.2.2 | 独立插件仓库构建，包含 INT8 AllReduce | [wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.2/infer_turbo-0.2.2-py3-none-any.whl) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.2) |
| 0.2.1 | 修复独立启动的 EngineCore 读取特性配置的问题 | [wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.1/infer_turbo-0.2.1-py3-none-any.whl) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.1) |
| 0.2.0 | 首次提供 INT8 AllReduce | [wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.0/infer_turbo-0.2.0-py3-none-any.whl) · [发布说明](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.0) |

</details>

## 使用指南

### 1. 安装插件

在推理服务和各 worker 的 Python 环境中运行 `pip show vllm vllm-ascend`，确认两者均为 `0.30.0`。[从源码构建](#从源码安装)后，在每个节点安装同一份 wheel 并核对 SHA-256。

```bash
sha256sum infer_turbo-0.2.6-py3-none-any.whl
pip install --no-deps --force-reinstall ./infer_turbo-0.2.6-py3-none-any.whl
pip show infer-turbo
pip check
```

### 2. 启用 INT8 AllReduce

以 Atlas A2 四卡推理为例。将 `/path/to/model` 换成模型路径，保留原有模型参数。如果已有 `--additional-config`，请把 `quantized_all_reduce_config` 合入原 JSON。若设置了 `VLLM_PLUGINS`，在服务和所有 worker 的已有名单中追加 `infer_turbo`。

```bash
vllm serve /path/to/model --tensor-parallel-size 4 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true}}'
```

### 3. 确认请求是否命中量化

启动后发送代表性请求，在 worker 日志中依次查找两条记录。

| 日志 | 含义 |
| --- | --- |
| `Quantized AllReduce enabled` | 通信器已启用量化，尚需确认请求是否命中。 |
| `infer_turbo PR19000 INT8 AllReduce executed` | 该通信器首次实际执行了 INT8 AllReduce。 |

启动预热也可能触发首次调用日志。要验证指定请求是否命中，请对比请求前后的 `quantized_ar.quantized_calls`。如果只看到第一条，先检查单次 AllReduce 的 BF16 张量是否达到默认门限 **32 MiB**，再检查通信是否走了融合路径。详见[触发条件与回滚](docs/features/quantized-allreduce.md)。

## 优化特性

`0.2.6` 提供 **12 个独立开关**，包括正式版 0.2.5 已有的 5 项优化和 [infer-ops 的 7 个领域](#infer-ops-算子)。所有开关默认关闭。

### 0.2.6 保留的 5 项优化

将前两项的设置合入 `--additional-config` 的 JSON。其余三项通过环境变量启用，ADN 依赖 `adn_custom_ops`，MegaGDN 依赖 `xllm_ops`。

| 特性 | 适用场景 | 启用设置 |
| --- | --- | --- |
| [INT8 AllReduce](docs/features/quantized-allreduce.md) | Atlas A2，2～8 个 rank 的 BF16 大张量通信 | `"quantized_all_reduce_config":{"enable":true}` |
| [LM Head 在线量化](docs/features/lm-head-quantization.md) | Model Runner V2，A2/A3 使用动态 INT8，A5 使用 MXFP8 | `"lm_head_quantization":"w8a8_dynamic"` |
| [ADN W8A8 矩阵乘](docs/features/qwen-adn.md#adn-w8a8-量化矩阵乘) | 动态量化线性层，依赖 `adn_custom_ops` | `INFER_TURBO_ENABLE_ADN_QBMM=1` |
| [ADN QKV Norm 与 MRoPE 融合](docs/features/qwen-adn.md#adn-qkv-norm-与-mrope-融合) | Qwen 多模态 RoPE，非编译路径，1～72 行连续 BF16 输入 | `INFER_TURBO_ENABLE_ADN_MROPE=1` |
| [MegaGDN](docs/features/mega-gdn.md) | A2/A3 上的 Qwen 预填充、解码和推测验证 | `INFER_TURBO_ENABLE_MEGA_GDN=1` |

### infer-ops 算子

**0.2.6 新增 7 个领域，共 24 个编译算子。** 在 Ascend 910B（A2）上安装插件后，另装匹配的 `infer_ops` 算子包。[接入指南](docs/features/infer-ops.md#安装和启用)中标为“桥接”的 12 个算子还需要 `infer-turbo-aclnn` 扩展。

| 领域 | 算子数 | 适用场景 | 启用设置 |
| --- | ---: | --- | --- |
| [GDN](docs/features/infer-ops.md#gdn-和-独立-gdn-路径) | 5 | Qwen 线性注意力的分页预填充、解码和推测验证 | `INFER_TURBO_ENABLE_INFER_OPS_GDN=1` |
| [通信与归一化](docs/features/infer-ops.md#通信与归一化) | 5 | 残差与 RMSNorm 融合、动态量化、词表 AllGather | `INFER_TURBO_ENABLE_INFER_OPS_COMM_NORM=1` |
| [注意力](docs/features/infer-ops.md#注意力-和-aclnn-适配) | 4 | Qwen QKV 归一化与旋转位置编码、分页解码、MLA 合并 | `INFER_TURBO_ENABLE_INFER_OPS_ATTENTION=1` |
| [MoE](docs/features/infer-ops.md#moe-和-拆分) | 4 | Top-8 路由、专家解码和结果合并 | `INFER_TURBO_ENABLE_INFER_OPS_MOE=1` |
| [张量拆分](docs/features/infer-ops.md#moe-和-拆分) | 2 | GDN 的 QKVZBA 和 BA 投影拆分 | `INFER_TURBO_ENABLE_INFER_OPS_SPLIT=1` |
| [DSpark](docs/features/infer-ops.md#dspark-和-量化) | 3 | 草稿模型的 KV 与 QKV 处理、贪心提议 | `INFER_TURBO_ENABLE_INFER_OPS_DSPARK=1` |
| [W8A8 量化](docs/features/infer-ops.md#dspark-和-量化) | 1 | 动态 INT8 矩阵乘，同一开关还控制 [Qwen MTP 首批预填充的有效行裁剪](docs/features/infer-ops.md#qwen-mtp-首批-prefill) | `INFER_TURBO_ENABLE_INFER_OPS_QUANT=1` |

各 rank 使用相同的环境变量，修改后重启服务和所有 worker。调用不满足[算子约束](docs/features/infer-ops.md#调度与回退)时沿用原实现。两个 GDN 开关同时开启时，`xllm_ops` 优先。验证 infer-ops 的 GDN 时，请先设置 `INFER_TURBO_ENABLE_MEGA_GDN=0`。

各开关按模型与硬件条件生效。启用 INT8 AllReduce 后，通信与归一化领域的 P2P 路径不会启用。LM Head 在线量化需要 Model Runner V2。DSpark 仅适用于相应的草稿模型，稠密模型不会触发 MoE。详见[调度与回退](docs/features/infer-ops.md#调度与回退)。

### 从源码安装

在 `0.2.6` 分支根目录执行以下命令。依照特性文档，在各节点另装匹配的 [adn_custom_ops](docs/features/qwen-adn.md)、[xllm_ops](docs/features/mega-gdn.md) 或 [infer-ops](docs/features/infer-ops.md)。启动前将选用的环境变量传给服务和所有 worker。

```bash
git rev-parse HEAD
wheel_dir=$(mktemp -d)
pip wheel --no-deps -w "$wheel_dir" .
echo "$wheel_dir"
sha256sum "$wheel_dir"/infer_turbo-*.whl
pip install --no-deps --force-reinstall "$wheel_dir"/infer_turbo-*.whl
```

源码包会替换当前环境中的 infer-turbo。请记录提交号和 SHA-256，并在各节点安装同一份 wheel。

<details>
<summary>关闭单项优化、回退版本或卸载</summary>

- **关闭单项优化**。将通信量化的 `enable` 改为 `false`，或移除 LM Head 量化配置。ADN、MegaGDN 和 infer-ops 可将对应环境变量设为 `0` 或取消设置。
- **回退版本**。在所有节点安装[历史版本](#下载列表)，移除该版本不支持的配置。若版本号相同，安装时加上 `--force-reinstall --no-deps`。
- **卸载插件**。在所有节点执行 `pip uninstall infer-turbo`，清理特性配置和环境变量，并从显式插件名单中移除 `infer_turbo`。

以上操作完成后，重启服务和所有 worker。

</details>

## 性能验证

**0.2.6 组合验证**使用 Qwen3.6-27B-W8A8、TP4、MTP5 和图模式，同时开启 9 个开关。与未加载 infer-turbo 的基线相比，S1～S5 的输出吞吐提升 **11.11%～20.91%**，平均 TTFT 均有下降。S4 平均 TPOT 增加 25.11%，GSM8K 两轮合计少答对 1 次。各项测试的开关和依赖见对应报告。

在 4 × Ascend 910B4 上，使用 Qwen3.6-27B W8A8、TP4、MTP5 和 **0.2.0 测试包**进行通信量化专项测试。命中 INT8 的四个场景中，平均首 token 时延（TTFT）下降 **6.57%～10.00%**。S4 的平均每个输出 token 时延（TPOT）增加 3.20%。S3 未命中量化，TTFT 增加 3.66%，每组仅两轮，无法确定原因。

| 验证报告 | 可以查到的内容 |
| --- | --- |
| [0.2.6 组合验证](tests/reports/infer-turbo-0.2.6.md) | 两轮交换卡组的 S1～S5 对照、S4 短回答时延、精度、显存、算子命中和复现参数 |
| [infer-ops 精度与性能](docs/features/infer-ops-validation.md) | Qwen3.6-27B-W8A8 的吞吐、首批与全量时延、显存、LongBench 评分和未复测场景 |
| [通信量化 S1～S5](docs/features/quantized-allreduce.md#性能验证) · [HTML 报告（下载后打开）](docs/features/quantized-allreduce/quantized-allreduce-125.html) | 各场景的 TTFT、TPOT、INT8 调用次数及对照配置 |
| [特性验证汇总与历史组合测试](tests/performance.md) | infer-ops 验证范围、原有五项优化的测试依据和 0.2.2 的 S1～S9 组合压测结果 |
| [完整插件验证](tests/reports/qwen-adn-megagdn.md#完整插件验证) · [MegaGDN 实机性能](tests/reports/qwen-adn-megagdn.md#megagdn-实机性能) | 单测与设备测试复现命令、独立算子包的吞吐和输出差异 |

复测时固定模型、硬件、并行配置和请求集，每次只切换一项优化，同时检查输出质量、吞吐和时延。不同报告的场景编号和负载可能不同，组合测试也无法分离单项收益。

## 开发指南

| 分支 | 用途 | 交付方式 |
| --- | --- | --- |
| `main` | 集成新特性和回归测试 | 从个人 fork 向团队 `main` 提 PR，按提交下载 CI 测试包 |
| `releases/v0.30.0` | 维护 vLLM Ascend 0.30.0 适配 | 从 `main` 挑选提交，回移 PR 合入并通过 CI 后发布新版本 |

以 [INT8 AllReduce 的接入与测试](docs/features/quantized-allreduce.md#开发与测试)为例，从[插件入口](src/plugin.py)可以追踪配置注册、通信器选择和量化算子调用。新增优化时在 `src/` 下沿用上游模块的相对路径，在 [docs/features/](docs/features/) 添加配置、验证报告和回滚说明。

<details>
<summary>从个人 fork 开发特性、构建 wheel 并提交 PR</summary>

### 1. 从 main 开发增量特性

先创建或复用个人私有 fork。`origin` 指向个人 fork，`team` 指向团队仓库。把 `YOUR_GITHUB_LOGIN` 和示例分支名换成自己的值。[创建 fork](https://github.com/NAIE-lab/infer-turbo/fork)

```bash
git clone https://github.com/YOUR_GITHUB_LOGIN/infer-turbo.git
cd infer-turbo
git remote add team https://github.com/NAIE-lab/infer-turbo.git
git fetch team
git switch --no-track -c feat/my-optimization team/main
```

当前基线是上游 `releases/v0.30.0` 的 `8ffce5a`。先定位基线中的调用点，再把新增逻辑或适配器放在 `src/` 下。对应上游模块时沿用相对路径，例如 `vllm_ascend/platform.py` 对应 `src/platform.py`。setuptools 将 `src/` 映射为 wheel 内的 `infer_turbo` 包。[上游基线提交](https://github.com/vllm-project/vllm-ascend/commit/8ffce5a1715102102d91ceb56129e93d3307dcf2) · [打包配置](pyproject.toml)

### 2. 实现并验证特性

将配置、触发条件和执行逻辑放在所属模块，复用现有的插件入口。多个优化共用同一调用点时，在实现和测试中明确选择顺序与回退行为。完成特性文档后，在首页的特性列表中添加入口。

从仓库根目录用独立的 Python 3.12 环境构建 wheel。下面的 Bash 命令从源码目录外测试安装产物，自动发现当前单元测试目录中的 `test_*.py`。`--no-deps` 用于本次 CPU 验证。

```bash
REPO=$(pwd)
TEST_DIR=$(mktemp -d)
python -m pip install build pydantic
python -m build --wheel --outdir "$TEST_DIR/dist" .
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --force-reinstall "$TEST_DIR"/dist/*.whl
(cd "$TEST_DIR" && python -m unittest discover -s "$REPO/tests/ut/infer_turbo" -p 'test_*.py')
```

在目标设备的推理环境安装同一 wheel，覆盖启用、关闭和不满足触发条件的场景。用可复现的工作负载验证正确性和性能，并让 CI 执行新增的 CPU 回归测试。通信量化的独立进程测试和多卡基准可作为一个实例。[通信量化开发与测试](docs/features/quantized-allreduce.md#开发与测试)

### 3. 向团队 main 提交 PR

将特性提交并推到个人 fork。PR 的目标选 `NAIE-lab/infer-turbo:main`，说明适用基线、启用方式、回退条件，并附上测试结果。性能改动同时记录硬件、负载和开关前后的对照数据。私有 fork 的 PR 若未触发 Actions，可在 PR 中附上本地 wheel 测试结果供评审。[团队 main 分支](https://github.com/NAIE-lab/infer-turbo/tree/main)

```bash
git add src tests docs/features README.md
git diff --cached --stat
git commit -s -m "Add incremental inference optimization"
git push -u origin feat/my-optimization
```

</details>

<details>
<summary>回移特性、获取 CI 测试包与发布正式版</summary>

特性合入 `main` 后，如需交付到 0.30.0，从团队的 `releases/v0.30.0` 新建回移分支。以下示例适用于已 squash 为单个提交的特性，将 `MAIN_COMMIT_SHA` 换成其在 `main` 上的提交号。

```bash
git fetch team
git switch --no-track -c backport/my-optimization-v0.30.0 team/releases/v0.30.0
git cherry-pick -x MAIN_COMMIT_SHA
git push -u origin backport/my-optimization-v0.30.0
```

向 `releases/v0.30.0` 提交回移 PR，关联原 PR，在目标基线上验证后合入。适配新的上游基线时，发布分支与上游同名，并同步更新依赖版本、基线提交和下载列表。

### 获取测试包与发布正式版本

- 验证某次提交时，在 Actions 中按分支和提交号选择成功运行，从摘要下载 ZIP 并解压。例如 `infer-turbo-0.2.2-py3-none-any.zip` 内含可用 pip 安装的 `infer_turbo-0.2.2-py3-none-any.whl`。[wheel 构建记录](https://github.com/NAIE-lab/infer-turbo/actions/workflows/infer_turbo_wheel.yml)
- 发布新版本时，在发布改动中更新 `pyproject.toml` 的插件版本和本页下载列表。发布分支收到推送后，CI 核对分支名与 wheel 声明的 vLLM Ascend 基线，测试通过后以 `v<基线版本>-infer-turbo-v<插件版本>` 创建 Release。已有同名 Release 时，该次构建的 wheel 可从 Actions 获取。[发布工作流](.github/workflows/infer_turbo_wheel.yml) · [所有正式版本](https://github.com/NAIE-lab/infer-turbo/releases)

</details>

## 许可证

infer-turbo 采用 [Apache License 2.0](LICENSE)。
