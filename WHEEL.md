# 在已有 vLLM Ascend 环境中测试 QwenInfer

QwenInfer 可以用 wheel 部署，在独立进程里加载相同的目标模型。原有的 `vllm serve` 和插件配置保持不变。测试客户端切换到 QwenInfer 的端口，服务端只支持单路贪心 `/v1/completions`，支持流式输出和返回 token ID。聊天接口、任意采样和 vLLM Python API 不在这次验证范围内。

## 最新验证包

使用 `qwen_infer-0.1.34-cp312-cp312-linux_aarch64.whl` 进行[五场实测](docs/evaluation/QwenInfer-0.1.34-Report.html)。SHA-256 为 `c670e752707920419244521407d7136821847b96d7a1ac0efa5ddf0f49934c5c`。仅调整 S1、S2、S5。两版 370 个引擎与运行库文件逐字节一致，S3、S4 配置相同，沿用 0.1.33 的全量 GSM8K 96.5125% 和 LongBench 52.2562。0.1.34 重新抽检五场 7,132 个同前缀位置，差异为零，随后分别重新测量 HTTP 吞吐和时延。可用 `python tools/evaluation/compare_wheels.py 旧包.whl 新包.whl` 核对两个包内的文件和评测配置。外部权重、数据集和评分脚本需要单独核对。

发布包对应提交 `1a97db3`，上一版为 `251886b`。在下文所列 vLLM Ascend 镜像中隔离安装 0.1.34 后，分别从包内用 S5 配置启动 MTP 和 DSpark，两个进程都通过了健康检查、模型列表和 32 token 生成测试。MTP 的性能对照取自 0.1.31，启动测试不计入性能数据。

## 离线交付包

测试人员可以使用 `QwenInfer-0.1.34-910B4-TP4.zip`，SHA-256 为 `cb5b55a0c473f99d27e6feaa287cd81d2758ba2e6ddd76e87adecf9818bec815`。二进制交付物保存在构建机的 dist 目录。将包解压到测试容器，在解压目录按 README.md 操作。脚本执行安装校验和隔离启动，压测在同容器的另一个终端执行。测试环境需要提供下文所列的依赖和模型。

```bash
sha256sum -c SHA256SUMS
bash qi.sh serve --profile S5 --model /model --dspark /draft --check
bash qi.sh serve --profile S5 --model /model --dspark /draft --port 8031
```

[独立交付验证](results/0.1.34-kit-S5.json)使用包内封存的原始压测客户端，S5 八条输入、输出共 2,400 个生成 token，输出摘要逐条一致。吞吐 110.75 token/s，平均 TTFT 1,198.23 ms，TPOT 5.051 ms/token。该轮仅验证可复现性，未并入正式成绩。直接用 wheel 里的 bench.py 会得到另一个客户端文件摘要，因为 wheel 使用 LF 换行，存档为 CRLF。两者统一换行后内容完全一致。离线包的 `bash qi.sh bench run` 直接调用存档文件。分支上随后合入的缓存重置请求体读取修复未包含在实测包内。

## 0.1.33 归档

使用 `qwen_infer-0.1.33-cp312-cp312-linux_aarch64.whl` 完成[精度与性能验证](docs/evaluation/QwenInfer-0.1.33-Report.html)。SHA-256 为 `db99968429403cba235158db5601862ad726e5275512682a9b31d1fd35cbe5b5`。

## 已验证的环境

- 单机 Ascend 910B4，4 张空闲卡，TP4。机器使用 Linux aarch64、CPython 3.12、torch 2.10.0+cpu、torch-npu 2.10.0.post7，镜像为 `quay.io/ascend/vllm-ascend:v0.30.0`。同名 vLLM 版本不能保证驱动、CANN、PyTorch ABI 和算子兼容。
- 安装包包含引擎、场景配置、编译好的自定义算子和对应的 infer_ops 运行库。驱动、CANN、torch、torch-npu、tokenizers、safetensors、目标权重、草稿权重和数据集由测试环境提供。DSpark 使用带 64,000 行缩小输出头的匹配草稿。MTP 直接使用目标模型中的 MTP 权重。
- 首个验证包 `qwen_infer-0.1.32-cp312-cp312-linux_aarch64.whl` 基于 0.1.32 引擎，额外包含独立启动器。SHA-256 为 `f4d220bdda0c9a0b4fd4e6d58cf746559b21ff0079945b34cd1bd5b7f264767b`。在上述镜像的临时目录隔离安装，S5 DSpark 通过健康检查、模型列表、32 token 生成测试。这里验证的是安装和推理链路，0.1.32 的历史精度与性能由源码版本测得。

## 安装并启动

以下命令在已配置好的测试容器中执行。容器只映射分配给本次测试的 4 张空闲卡，设备在容器内编号为 0～3。原服务占用同一组卡时，请另选空闲卡或错峰运行。端口隔离不能解决显存争用。

```bash
WHEEL=/packages/qwen_infer-0.1.34-cp312-cp312-linux_aarch64.whl
MODEL=/models/Qwen3.6-27B-W8A8
DRAFT=/models/dspark-step3660-with-head
QI=$(mktemp -d)
sha256sum "$WHEEL"
python -m pip install --no-index --no-deps --target "$QI" "$WHEEL"
cd "$QI"
PYTHONPATH="$QI" python -m qwen_engine.ascend --profile S5 --model "$MODEL" --dspark "$DRAFT" --check
PYTHONPATH="$QI" python -m qwen_engine.ascend --profile S5 --model "$MODEL" --dspark "$DRAFT" --port 8031
```

`--check` 只检查包、版本和路径。启动器在子进程中设置算子路径，并用当前解释器调用 torch.distributed.run。省略 `--dspark "$DRAFT"` 选择 MTP。仅在主机 CPU 拓扑符合配置时使用 MTP 场景中的绑核参数。每次选一个场景，停止前一个服务后再加载下一个配置。场景只指定服务参数，仍需从客户端发送对应输入。正式评测前按[评测说明](BENCHMARK.md)确认输入摘要、并发、输出上限和预热流程。

在容器内另一个终端验证服务。

```bash
curl -fsS http://127.0.0.1:8031/health
curl -fsS http://127.0.0.1:8031/v1/models
curl -fsS http://127.0.0.1:8031/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen36","prompt":"The capital of France is","max_tokens":32,"temperature":0,"ignore_eos":true,"return_token_ids":true}'
```

停止 QwenInfer 后可以直接回到原有 vLLM 服务。安装时使用了独立目录，无需卸载或重装 vLLM。请避免在引擎源码目录或其他版本的安装目录里启动，以免同名包遮蔽。

## 重新构建

在相同 ABI 的构建镜像中预编译 [kernels](kernels) 中的算子并准备对应的 infer_ops 运行库。以下命令将已编译产物打包，构建时不联网。指定的构建目录包含 qk22、pack30、mm22、tail20（包括 overlay）、p2p20、p2p19、gate18、qkv17、gate16 和 mlp22 子目录。单独构建的 mm22 可用 `--mm22` 传入。

```bash
python tools/build_ascend_wheel.py --kernels "$BUILT_KERNELS" \
    --infer-ops "$BUILT_INFER_OPS/infer_ops" --licenses "$INFER_OPS_SOURCE" --out dist
```

普通源码 wheel 不含这些二进制文件。专用构建会逐文件校验归档，运行库保存在包内的 `qwen_engine/_ascend` 目录。二进制包用于匹配环境内的测试，不入 Git。
