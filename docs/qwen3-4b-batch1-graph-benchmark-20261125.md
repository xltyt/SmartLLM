# Qwen3-4B：SmartLLM 与 vLLM-Ascend batch=1、graph 性能对比

测试日期：2026-11-25。本文延续 [Qwen3-0.6B 测试](qwen3-0.6b-batch1-graph-benchmark-20261125.md) 的方法，替换为 Qwen3-4B，主对比两边均使用 CANN 9.2.0。

## 结论

本次 4B 测试中，**vLLM-Ascend 的 decode 更快，SmartLLM 的首 token 延迟更低**。六组请求下，vLLM decode 速度为 SmartLLM 的 1.528～1.548 倍，即快约 52.8%～54.8%。

这与 0.6B 测试中 SmartLLM decode 更快的结果不同，说明优势依赖模型规模和具体实现，不能仅归因于 C++ 与 Python。尚未进行 CPU/NPU 时间线 profiling，不能确定具体瓶颈或把差值全部算作语言开销。

## 配置

| 项目 | 配置 |
|---|---|
| 硬件 | 同一张 Ascend 910B2，NPU 0，64 GiB |
| 模型 | /sharedata/liuyong/models/Qwen3-4B |
| 模型参数 | 36 层，hidden_size=2560，32 个 attention heads，8 个 KV heads，head_dim=128 |
| 精度 / TP / 并发 / batch | BF16 / 1 / 1 / 1 |
| 最大序列长度 | 两边均为 2048 |
| Graph | SmartLLM decode_graph=true；vLLM FULL_DECODE_ONLY，capture sizes=[1] |
| vLLM 配置 | max_num_seqs=1，max_num_batched_tokens=2048，关闭 prefix caching 和 chunked prefill |
| vLLM 编译 | compilation mode=3，enable_npugraph_ex=true，graph replay 已由日志确认 |
| CPU 线程 | OMP_NUM_THREADS=1 |
| 运行库 | 两边 CANN 9.2.0，PyTorch/LibTorch 2.10.0 |
| vLLM 环境 | conda llm_0_30；vLLM、vLLM-Ascend 实际模块均为 0.30.0；torch_npu=2.10.0.post7 |
| SmartLLM 环境 | 使用项目已有二进制和项目自带 torch_npu C++ 库，未修改推理代码 |
| SmartLLM KV cache | 301989888 bytes，即 288 MiB，2048 tokens |
| vLLM KV cache | 320864256 bytes，即 306 MiB；包含一个 18 MiB 保留空块，可用容量仍为 2048 tokens |

测试主机：ssh -p 31304 root@36.151.162.44。

同 CANN 不代表两边使用相同的 torch_npu 二进制、算子实现或计算图。SmartLLM 使用原有名称包含 npu_9.0.0 的二进制，但已通过进程映射确认本轮实际加载 CANN 9.2.0。

## 方法与校验

- 单服务独占 NPU，本机 loopback HTTP，使用 /v1/completions 的 SSE 流式响应，串行请求。
- 输入长度为 128、512、1024 tokens，输出长度为 128、512 tokens，共六组。
- 每组预热 3 次、测量 10 次；正式请求以固定种子 20261125 打乱顺序。两边共完成 120 次正式请求。
- 使用与 0.6B 相同的合成英语提示词，通过重复的 data token 填充长度，不是多样化真实业务语料。
- 已确认两模型的 tokenizer.json 和 tokenizer_config.json 内容一致；输入 token 数包含 Qwen3 单轮模板，关闭 thinking。
- SmartLLM 自动加模板；vLLM 接收相同的已格式化文本，add_special_tokens=false。
- temperature=0、ignore_eos=true，固定输出 token 数；vLLM skip_special_tokens=false、repetition_penalty=1、presence_penalty=0、frequency_penalty=0。
- 每条正式响应均校验 usage 和 finish_reason=length。
- 两边均通过 1536-token 输入加 512-token 输出的边界请求，总计 2048 tokens。
- 两边对“中国的首都是哪里？请简短回答。”均回答“北京。”，usage 均为 22 个输入、3 个输出 tokens。
- vLLM 启动日志确认加载全部 3 个模型权重分片，graph 捕获及 ACL graph replay 均正常。

启动、依赖加载、权重加载与编译捕获时间不计入结果。表格报告请求级指标的中位数，每组仅 10 个样本。

TTFT 为请求开始到首个非空文本 SSE 事件的时间；E2E 为完整请求耗时；TPOT=(E2E-TTFT)/(输出 tokens-1)；decode tokens/s=1000/TPOT_ms。这些指标包含服务调度、采样、文本解码和 HTTP 输出，不是纯 NPU kernel 耗时。

## 结果

| 输入 / 输出 tokens | SmartLLM TTFT（ms） | vLLM TTFT（ms） | SmartLLM decode（tokens/s） | vLLM decode（tokens/s） | vLLM 速度比 |
|---|---:|---:|---:|---:|---:|
| 128 / 128 | 24.92 | 78.03 | 60.17 | 93.07 | 1.547× |
| 128 / 512 | 24.85 | 77.15 | 60.16 | 93.02 | 1.546× |
| 512 / 128 | 37.34 | 79.59 | 60.16 | 92.40 | 1.536× |
| 512 / 512 | 37.36 | 79.38 | 60.17 | 91.95 | 1.528× |
| 1024 / 128 | 56.13 | 81.31 | 60.20 | 93.21 | 1.548× |
| 1024 / 512 | 55.98 | 81.87 | 60.20 | 92.07 | 1.529× |

| 输入 / 输出 tokens | SmartLLM TPOT（ms） | vLLM TPOT（ms） | SmartLLM E2E（s） | vLLM E2E（s） |
|---|---:|---:|---:|---:|
| 128 / 128 | 16.620 | 10.745 | 2.135 | 1.442 |
| 128 / 512 | 16.622 | 10.750 | 8.518 | 5.570 |
| 512 / 128 | 16.622 | 10.823 | 2.148 | 1.455 |
| 512 / 512 | 16.620 | 10.876 | 8.530 | 5.637 |
| 1024 / 128 | 16.611 | 10.728 | 2.166 | 1.444 |
| 1024 / 512 | 16.612 | 10.862 | 8.545 | 5.633 |

## 与 0.6B 的对照

以下均为同 CANN 9.2、512 输入、512 输出、batch=1、最大长度 2048、decode graph 开启的结果：

| 模型 | SmartLLM decode（tokens/s） | vLLM decode（tokens/s） | 结果 |
|---|---:|---:|---|
| Qwen3-0.6B | 122.13 | 98.92 | SmartLLM 更快 |
| Qwen3-4B | 60.17 | 91.95 | vLLM 更快 |

不同模型尺寸下的矩阵形状、算子、融合、访存及主机端固定开销占比，都可能影响结果。当前没有 profiling 证据，不能进一步确定上述因素分别贡献多少。

本次六组提示词的输出文本中，有 1 组在两边逐字一致。输出对照保存在 output-comparison.json；未进行 logits 或完整准确率验证。固定输入输出长度的性能测试不能替代数值一致性验证，也不能直接推广到更大 batch 或多并发场景。

## 复现与数据

持久化数据位于测试主机：

~~~text
/sharedata/liuyong1/SmartLLM/logs/benchmark-qwen3-4b-b1-20261125/
~~~

该目录包含 configuration.json、model-config.json、comparison.csv、comparison.json、prompts.json、output-comparison.json，以及两边各自的 requests.jsonl、summary.json 和启动日志。

vllm_env.sh 保留用户指定的 conda/CANN 初始化方式；vllm-command.json 是实际执行参数，vllm_start.sh 保存等价启动命令。相较 0.6B，主要替换模型路径、served-model-name=qwen3-4b，以及 KV 预算 320864256 bytes。

SmartLLM 在同一 conda/CANN 9.2 环境中运行 smartllm_cann92_exec.sh。二进制未重新编译，仅替换模型路径为 Qwen3-4B，max_seq_len=2048、decode_graph=true 保持不变。

服务分别启动就绪后，在该目录执行对应命令；不要同时运行两种服务：

~~~bash
python3 bench.py --engine smartllm --port 28800 \
  --runs 10 --warmup 3 --out rerun-smartllm

python3 bench.py --engine vllm --port 28810 \
  --runs 10 --warmup 3 --out rerun-vllm
~~~

完整数据压缩包为 /tmp/smartllm-vllm-qwen3-4b-b1-20261125.tar.gz。tmp 可能被清理，长期查阅以远端持久化目录为准。

测试结束后的服务恢复状态记录在 restored-service-check.json。
