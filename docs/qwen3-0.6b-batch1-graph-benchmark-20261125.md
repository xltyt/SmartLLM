# Qwen3-0.6B：SmartLLM 与 vLLM-Ascend batch=1、graph 性能对比

测试日期：2026-11-25。

## 结论

在本次单 NPU、BF16、batch=1、最大序列长度 2048、decode graph 开启的 HTTP 服务测试中，两边使用相同 CANN 9.2.0 后：

- SmartLLM 的 decode 速度中位数为 **122.09～122.16 tokens/s**，vLLM-Ascend 为 **98.66～100.24 tokens/s**，SmartLLM 快约 **21.8%～23.8%**。
- SmartLLM 的首 token 延迟中位数为 **18.22～20.12 ms**，vLLM-Ascend 为 **64.57～67.88 ms**。
- SmartLLM 原 CANN 9.0.0 环境的 decode 速度为 **120.27～120.40 tokens/s**；切换到 CANN 9.2.0 后略有提升，未改变本次比较的方向。

这些结果代表本次固定长度、单请求服务场景，不能直接推广到更大的模型、batch 或并发，也不能据此认定差距全部来自 C++ 与 Python。

## 测试环境与配置

| 项目 | SmartLLM | vLLM-Ascend |
|---|---|---|
| 硬件 | 同一张 Ascend 910B2，NPU 0，64 GiB | 同左 |
| 模型 | Qwen3-0.6B，同一路径、同一份权重 | 同左 |
| 权重与 KV 精度 | BF16 | BF16，KV cache dtype=auto |
| TP / 客户端并发 / batch | 1 / 1 / 1 | 1 / 1 / 1 |
| 最大序列长度 | max_seq_len=2048 | max_model_len=2048 |
| Graph | 固定 batch=1 的 decode graph | FULL_DECODE_ONLY，capture sizes=[1] |
| Prefill | 不使用 decode graph | 不使用 decode graph |
| 前缀缓存 / chunked prefill | 未实现复用前缀或分块 prefill | 均关闭 |
| CPU OpenMP 线程 | OMP_NUM_THREADS=1 | OMP_NUM_THREADS=1 |
| 主对比运行库 | CANN 9.2.0 | CANN 9.2.0 |
| PyTorch / LibTorch | 2.10.0 | 2.10.0 |
| torch_npu | 项目自带 C++ 库 | conda 中的 2.10.0.post7 |
| 服务接口 | /v1/completions，SSE 流式 | 同左 |
| 服务端口 | 28800 | 28810 |

模型路径：`/sharedata/liuyong/models/Qwen3-0.6B`。

测试主机：`ssh -p 31304 root@36.151.162.44`。系统为 Linux 5.15.0-25-generic、aarch64、glibc 2.35。

SmartLLM 测试时 Git HEAD 为 `2be9789ebc3fd598b71ff66d9d6586906f92a3af`，另包含尚未提交的 engine 和服务化改动，因此该提交号本身不能完整还原测试版本。两轮 SmartLLM 测试使用同一个已有二进制，仅切换运行库环境。

vLLM 与实际加载的 vLLM-Ascend 模块版本均为 **0.30.0**，使用 conda 环境 `llm_0_30`。该环境残留了旧版 vLLM-Ascend 的 dist-info，首次通过包元数据查询得到的开发版本号不代表实际加载模块。

同 CANN 9.2 测试中，已通过进程映射确认两边加载以下运行库：

~~~text
/opt/cann920/cann-9.2.0/aarch64-linux/lib64/libascendcl.so
/opt/cann920/cann-9.2.0/aarch64-linux/lib64/libruntime.so
~~~

两边仍使用各自的 torch_npu 库、算子实现和计算图，不能视为完全相同的软件执行栈。

### KV cache 容量

SmartLLM 的 2048-token KV cache 为 234881024 bytes，即 224 MiB。

vLLM 使用 block_size=128，且会永久保留一个 null block。首次直接分配 224 MiB 时，容量检查报告实际只能容纳 1920 tokens。最终为 vLLM 分配 **249561088 bytes，即 238 MiB**：

- 17 个物理块，共 2176 tokens；
- 其中一个 128-token 块保留；
- 实际可用容量为 2048 tokens，与 SmartLLM 对齐。

最大序列长度始终保持 2048，没有通过降低长度绕过检查。

## 测试方法

两边轮流独占同一张 NPU，客户端运行在服务器本机，通过 loopback HTTP 串行发送请求。每次完整接收上一条响应后才发起下一条请求，不包含 SSH 网络延迟。

输入长度为 128、512、1024 tokens，输出长度为 128、512 tokens，共六组。输入是要求模型用英语解释计算机信息处理的合成提示词，追加重复的 ` data` 填充至目标长度；这不是多样化真实业务语料。

配置与校验如下：

- 输入 token 数包含 Qwen3 单轮模板，关闭 thinking。
- SmartLLM 接收原始文本并自动加模板；vLLM 接收相同的已格式化文本，设置 add_special_tokens=false。
- 用 Hugging Face tokenizer 验证模板及 token 数，并校验每条响应的 usage。
- temperature=0、ignore_eos=true，固定输出 token 数；vLLM 的重复、频率、存在惩罚分别为 1、0、0，skip_special_tokens=false。
- 每组预热 3 次、正式测量 10 次。六组正式请求按固定随机种子 20261125 打乱顺序。
- SmartLLM CANN 9.0、SmartLLM CANN 9.2、vLLM CANN 9.2 各完成 60 次正式请求，共 180 次。
- 服务启动、依赖加载、模型加载、graph 编译与捕获时间均不计入结果。

所有表格均报告请求级指标的**中位数**。每组只有 10 个正式样本，不应将小幅差异解释为稳定的普遍规律。

### 指标定义

- **TTFT**：请求开始至第一个非空文本 SSE 事件的时间，包含输入处理、prefill 和服务开销。
- **E2E**：请求开始至完整响应结束的时间。
- **TPOT**：`(E2E - TTFT) / (输出 token 数 - 1)`。
- **Decode tokens/s**：`1000 / TPOT_ms`。
- **E2E 输出 tokens/s**：`输出 token 数 / E2E_seconds`。

这里的 decode 速度包含服务侧调度、采样、文本解码、流式输出等开销，**不是仅测 NPU kernel 的执行速度**。

## 结果：相同 CANN 9.2.0

### 首 token 延迟与 decode 速度

| 输入 / 输出 tokens | SmartLLM TTFT（ms） | vLLM TTFT（ms） | SmartLLM decode（tokens/s） | vLLM decode（tokens/s） | SmartLLM 速度比 |
|---|---:|---:|---:|---:|---:|
| 128 / 128 | 19.34 | 65.27 | 122.16 | 100.10 | 1.220× |
| 128 / 512 | 18.22 | 64.57 | 122.13 | 98.66 | 1.238× |
| 512 / 128 | 18.72 | 65.82 | 122.15 | 100.07 | 1.221× |
| 512 / 512 | 18.79 | 66.52 | 122.13 | 98.92 | 1.235× |
| 1024 / 128 | 20.09 | 67.54 | 122.12 | 100.24 | 1.218× |
| 1024 / 512 | 20.12 | 67.88 | 122.09 | 99.42 | 1.228× |

### 每 token 耗时与请求总耗时

| 输入 / 输出 tokens | SmartLLM TPOT（ms） | vLLM TPOT（ms） | SmartLLM E2E（s） | vLLM E2E（s） |
|---|---:|---:|---:|---:|
| 128 / 128 | 8.186 | 9.990 | 1.058 | 1.335 |
| 128 / 512 | 8.188 | 10.136 | 4.202 | 5.243 |
| 512 / 128 | 8.186 | 9.993 | 1.059 | 1.336 |
| 512 / 512 | 8.188 | 10.109 | 4.203 | 5.231 |
| 1024 / 128 | 8.189 | 9.976 | 1.060 | 1.336 |
| 1024 / 512 | 8.191 | 10.059 | 4.205 | 5.208 |

例如，512 输入、512 输出时，两边平均每个后续 token 的耗时中位数相差约 **1.92 ms**，对应约 **23.5%** 的 decode 速度差距。该差值尚未分解为 CPU 与 NPU 两部分。

## 对照：SmartLLM 原 CANN 9.0.0 环境

| 输入 / 输出 tokens | TTFT（ms） | Decode（tokens/s） |
|---|---:|---:|
| 128 / 128 | 22.05 | 120.40 |
| 128 / 512 | 21.54 | 120.35 |
| 512 / 128 | 20.79 | 120.39 |
| 512 / 512 | 21.56 | 120.34 |
| 1024 / 128 | 22.88 | 120.27 |
| 1024 / 512 | 21.50 | 120.38 |

在这些固定提示词下，SmartLLM 两个 CANN 版本的生成文本一致。运行库切换带来的 decode 变化约为 1.4%～1.5%，小于本次两种服务实现之间的差距。

## 校验结果与限制

已完成的校验：

- vLLM 日志确认 FULL decode graph 捕获完成，且出现 `ACL graph replay is active`。
- vLLM 设置 max_num_seqs=1；测量日志未发现多请求运行、排队或前缀缓存命中。
- 两个 CANN 9.2 服务均完成 1536-token 输入加 512-token 输出的边界请求，总计 2048 tokens。
- 所有正式请求的输入、输出 token 数均符合预设，且 finish_reason=length。
- 简单问答“中国的首都是哪里？请简短回答。”两边均回答“北京”，usage 均为 22 个输入、2 个输出 tokens。

**两种实现的长文本生成结果并非逐字一致。** 本次没有完成 logits、逐 token 或模型准确率的一致性验证，不能将固定长度性能比较等同于数值等价验证。输出片段及原始文本已保存。

本次也没有进行 NPU/CPU 时间线 profiling，不能证明全部速度差来自 Python、跨进程通信或某个具体算子。环境启动期间存在明显的 NFS 依赖读取等待，该启动耗时已排除；测试没有控制全宿主机其他工作负载，结论范围限于此次测量。

## 为什么 SmartLLM 可能更快

以下是结合实现结构的分析，尚未通过 profiling 完成归因：

1. **单请求执行流程较短。** SmartLLM 当前由单个推理线程直接执行 graph replay、argmax 和文本输出；vLLM 包含通用调度、分页 KV 管理、API 与 Engine Core 进程通信等路径。[vLLM 架构说明](https://docs.vllm.ai/en/latest/design/arch_overview/)
2. **小模型、batch=1 更容易受到固定开销影响。** 这些开销难以通过批处理分摊，几毫秒的差异就会显著改变 tokens/s。
3. **同为 graph，实际计算图仍不同。** 两边的 attention、缓存布局、融合与采样实现不一致。vLLM 本次使用 compilation mode=3、Npugraph_ex 优化和 ACLGraph replay；graph 能减少主机端逐算子提交开销，但不消除服务框架的全部开销。[Ascend Graph 说明](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/graph_mode.html)

要判断语言与框架开销的贡献，应进一步对齐 profiling，分别比较 NPU 执行时间、CPU 调度与采样时间、连续 graph replay 之间的空隙。当前结果不支持“仅因为 C++ 比 Python 快”这一结论。

## 复现命令

以下命令在测试主机执行。两种服务应分别启动、测试，不要同时占用 NPU。

### vLLM-Ascend

~~~bash
source /sharedata/liuyong/local/conda_env.sh
conda activate llm_0_30
source "$CONDA_PREFIX/Ascend/ascend-toolkit/set_env.sh"
source "$CONDA_PREFIX/Ascend/nnal/atb/set_env.sh"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1
export LC_ALL=C.UTF-8

vllm serve /sharedata/liuyong/models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --host 127.0.0.1 --port 28810 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 2048 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching \
  --no-enable-chunked-prefill \
  --kv-cache-memory-bytes 249561088 \
  --block-size 128 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
  --generation-config vllm
~~~

### SmartLLM：相同 CANN 9.2 环境

在独立终端执行上述 conda 和 CANN 环境初始化，再设置项目库路径并启动：

~~~bash
cd /sharedata/liuyong1/SmartLLM
export LD_LIBRARY_PATH="$PWD/arm/local/torch_npu/lib:$PWD/arm/local/torch/cpu/lib:$PWD/arm/local/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1

./arm/bin/llm_service_arm_npu_9.0.0 \
  --model_path=/sharedata/liuyong/models/Qwen3-0.6B \
  --device=npu:0 \
  --max_seq_len=2048 \
  --decode_graph=true \
  --http_port=28800 \
  --daemonize=false
~~~

二进制名称中的 npu_9.0.0 不代表本轮实际加载的 CANN 版本。本次通过进程映射确认加载的是 CANN 9.2.0，未重新编译二进制。

### 客户端

保存的 prompts.json 包含实际测试文本和 token IDs，bench.py 会读取与它同目录的该文件。服务分别就绪后，在另一个终端执行对应命令：

~~~bash
cd /sharedata/liuyong1/SmartLLM/logs/benchmark-b1-20261125

python3 bench.py --engine smartllm --port 28800 \
  --runs 10 --warmup 3 --out rerun-smartllm

python3 bench.py --engine vllm --port 28810 \
  --runs 10 --warmup 3 --out rerun-vllm
~~~

不要在只启动一种服务时连续运行上面两条命令。原 CANN 9.0 的 SmartLLM 启动环境和参数保存在同目录的 smartllm_start.sh；切回该环境时应使用干净终端，避免残留 CANN 9.2 的库路径。

## 原始数据与测试结束状态

远端持久化结果目录：

~~~text
/sharedata/liuyong1/SmartLLM/logs/benchmark-b1-20261125/
~~~

主要文件：

| 文件 | 内容 |
|---|---|
| configuration.json | 配置、版本、运行库和验证记录 |
| comparison.csv / comparison.json | 三组环境的指标汇总 |
| smartllm/requests.jsonl、summary.json | SmartLLM CANN 9.0 原始结果与汇总 |
| smartllm-cann92/requests.jsonl、summary.json | SmartLLM CANN 9.2 原始结果与汇总 |
| vllm/requests.jsonl、summary.json | vLLM CANN 9.2 原始结果与汇总 |
| output-comparison.json | 输出文本差异记录 |
| prompts.json、prepare_prompts.py | 实际提示词、token IDs 与生成脚本 |
| bench.py、summarize.py | 测量与汇总脚本 |
| vllm_start.sh、vllm_env.sh | vLLM 启动命令与环境 |
| smartllm_start.sh、smartllm_cann92_exec.sh | SmartLLM 两种运行环境的启动脚本 |
| vllm.log | 最终启动配置、graph 捕获与 replay 日志 |
| restored-service-check.json | 测试结束后的服务健康检查 |

本次数据与脚本压缩包：`/tmp/smartllm-vllm-b1-20261125.tar.gz`，测试主机与本地均已保存。tmp 路径可能被清理，长期查阅以远端持久化目录为准。

测试结束时，vLLM 测试服务已停止，SmartLLM 已恢复为 CANN 9.0.0、graph 开启、最大长度 2048、端口 28800，并通过问答健康检查。测试未修改模型推理代码。

