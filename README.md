# SmartLLM

# Compile
git submodule update --init --recursive  
make -C src 

# AMD HIP (Qwen3-4B, eager)

HIP uses `USE_HIP` and ROCm LibTorch's `cuda:N` device names. BF16 weights
and KV cache, eager inference, continuous batching and RCCL tensor parallelism
are supported. HIP graph and custom fused kernels are not implemented.

The validated amd0 setup uses C++20 and the installed ROCm Torch
`2.16.0a0+rocm10.3.0a20261111`. It links the repository ICU 78.3 static
libraries, with `token/core_bpe.cpp` unchanged. After preparing the C++
dependencies and repository ICU, build the service with:

```bash
make -C src/common -j4
make -C src/search MODE=hip CXX_STANDARD=c++20 \
  TORCH_ROOT=/opt/venv/lib/python3.12/site-packages/torch \
  ROCM_HOME=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel -j4
```

Adjust these paths for another installation and match `TORCH_CXX11_ABI` to
LibTorch (amd0 uses 1). Missing repository ICU libraries cause the HIP build
to fail explicitly. To build ICU, run `PLATFORM=amd64 bash src/3rd_party/icu/build.sh` from the repository root.

`src/3rd_party/torch/build.sh` retains an optional HIP source build, installs
separately under `amd64/local/torch/hip`, and enables distributed/RCCL support.
That path requires matching Torch and ROCm source versions; this validation
uses installed Torch and does not rebuild it. CPU/CUDA paths are unchanged.

Single-device eager inference:

```bash
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 amd64/bin/llm_service_hip \
  --model_path=/path/to/Qwen3-4B --device=cuda:0 \
  --max_seq_len=2048 --max_batch_size=1 --decode_graph=false \
  --http_port=28800 --logtostderr=true
```

Two-device eager inference with up to eight active requests:

```bash
HIP_VISIBLE_DEVICES=0,1 ROCR_VISIBLE_DEVICES=0,1 amd64/bin/llm_service_hip \
  --model_path=/path/to/Qwen3-4B --tp_devices=0,1 --load_threads=2 \
  --max_seq_len=2048 --max_batch_size=8 --decode_graph=false \
  --http_port=28919 --logtostderr=true
```

`tp_devices` contains logical device IDs after visibility filtering. The TP
size must divide Q heads, KV heads and MLP intermediate size. Embedding and
LM head remain replicated; attention and MLP projections are sharded. Only
rank 0 returns token IDs; every rank participates in the layer reductions.
Each rank keeps its own KV slots for request admission, completion and reuse.
TP=2 and batch=1/4/8 are validated against Transformers with the same sharding
and batch size; logits match exactly in the recorded eight-step tests.

# Perf(HTTP, SmartLLM / vLLM, AMD MI355X, TP=2 eager)

| Date | 实现 | Batch/并发 | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|
| 2026-12-13 | SmartLLM HIP | 1 | 3/10 | 22.56 | 19.32 | 22697.5 | 51.75 | 51.65 |
| 2026-12-13 | vLLM ROCm | 1 | 3/10 | 20.62 | 10.90 | 24833.9 | 91.77 | 91.43 |
| 2026-12-13 | SmartLLM HIP | 4 | 3/10 | 78.53 | 21.01 | 6519.9 | 47.61 | 189.62 |
| 2026-12-13 | vLLM ROCm | 4 | 3/10 | 56.62 | 11.79 | 9043.1 | 84.79 | 337.40 |
| 2026-12-13 | SmartLLM HIP | 8 | 3/10 | 106.96 | 22.00 | 4787.0 | 45.46 | 352.55 |
| 2026-12-13 | vLLM ROCm | 8 | 3/10 | 80.08 | 14.61 | 6393.7 | 68.45 | 542.07 |

Qwen3-4B，amd0 的 GPU 0/1（MI355X，288 GiB/卡），TP=2，BF16 权重与 KV，最大序列长度 2048。复用 2026-12-11 910B TP=2 的原始客户端及完整 512-token 输入 IDs；输出 512 tokens、贪心、忽略 EOS、关闭思考。每组预热 3 轮、测量 10 轮，每轮同时发起 batch 个请求。338 次请求均完成 512/512 校验，其中 260 次计入统计。本轮两边 prefill/decode 均为 eager；历史 910B 数据使用 decode graph，跨硬件结果不作同模式加速比解释。

TTFT/TPOT 为请求中位数，TTFT 计至首个非空 SSE 文本；TPOT=(请求总耗时−TTFT)/511，Prefill=512000/TTFT(ms)，Output=1000/TPOT(ms)，总吞吐=生成 token 总数/各轮墙钟耗时之和。vLLM 关闭 prefix caching、chunked prefill，使用 `--enforce-eager`。两边每卡有效 KV 容量为 batch×2048 tokens；SmartLLM 分配 144/576/1152 MiB，vLLM 分配 153/585/1161 MiB，后者含一个 128-token 保留块。vLLM 显式设置 KV bytes，`--gpu-memory-utilization=0.04` 用于共享显存环境的启动检查。

本轮使用 C++20、系统 Torch `2.16.0a0+rocm10.3.0a20261111`、vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`。SmartLLM 为普通 Torch 算子与 RCCL，vLLM 保留默认 ROCM_ATTN 及自定义 all-reduce。顺序测量 SmartLLM batch=1/4/8，再测量 vLLM batch=1/4/8；原有 28800 服务保持驻留。

**共享环境参考数据：** 测量期间其他 SGLang 任务有重启，背景负载未保持恒定。SmartLLM batch=8 有 6/80 个正式请求的 TTFT 约 3345 ms，P95 为 3344.95 ms；未剔除这些样本，也未单独定位其原因。GPU 快照、进程变化和全部请求均已归档；本表不能作为隔离环境的严格性能结论。

单卡与 TP=2 共 12 项测试通过；batch=1/4/8 各 8 步与相同切分/批次的 Transformers 参考 logits 最大误差为 0。HTTP 层 50 次并发/混合请求，以及 SSE、非法请求恢复、取消后续推理均通过。

远端复现脚本：`/root/liuyong/SmartLLM_Study/hip-tp-batch-20261213/benchmark/run.py`；原始数据：同目录的 `run-20261212-173017/`（服务器按 UTC 命名，包含 `comparison.csv`、`audit.json`、启动参数、请求和 GPU 快照）。TP=2 启动脚本：`/root/liuyong/SmartLLM_Study/hip-tp-batch-20261213/start_hip_tp2.sh`，默认端口 28919。

# Perf(HTTP, SmartLLM / vLLM, AMD MI355X, Qwen3-4B)

| Date | 实现 | 模式 | Batch/并发 | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|
| 2026-12-12 | SmartLLM HIP | eager / TP=1 | 1 | 3/10 | 20.21 | 15.50 | 25338.3 | 64.52 | 66.62 |
| 2026-12-12 | vLLM ROCm | eager / TP=1 | 1 | 3/10 | 26.47 | 7.29 | 19342.1 | 137.25 | 136.25 |

测试条件：amd0 的同一张 MI355X（GPU 0，288 GiB），Qwen3-4B 原始 BF16 权重、BF16 KV cache；输入/输出各 512 tokens，含模板的完整输入 IDs 相同，贪心生成、忽略 EOS、关闭思考。最大上下文 2048，batch/并发均为 1；两边关闭 graph，vLLM 使用 `--enforce-eager`，关闭 prefix caching 和 chunked prefill。两边 KV cache 有效容量均为 2048 tokens；SmartLLM 分配 288 MiB，vLLM 分配 290.25 MiB，含一个 16-token 保留块。SmartLLM 使用普通 Torch 算子，vLLM 保留默认优化算子；eager 不代表算子实现相同。

正式采样前 GPU 0 空闲。两个对比实例同时驻留，服务就绪后各预热 3 次，然后按 SmartLLM → vLLM → vLLM → SmartLLM 顺序交替发送请求，重复 5 组，每个实现测量 10 次；任一时刻只执行一个测量请求。前期背景服务退出、负载发生变化的试测数据未计入本表。

TTFT/TPOT 取请求中位数。TTFT 从发送 HTTP 请求计至首个非空 SSE 文本，TPOT=(流式请求总耗时−TTFT)/511；Prefill=512000/TTFT(ms)，Output=1000/TPOT(ms)，总输出吞吐=总生成 tokens/测量请求总耗时；均不包含预热、模型加载及实例切换。

TPOT 的 P25–P75：SmartLLM 14.25–15.54 ms；vLLM 7.28–7.31 ms。

版本：PyTorch `2.16.0a0+rocm10.3.0a20261111`，vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`。vLLM 对比进程设置 `TRITON_LIBHIP_PATH` 指向与 Torch 一致的 HIP 运行库。原始请求、启动命令、GPU 快照及汇总保存在 amd0 的 `/root/liuyong/SmartLLM_Study/hip-benchmark-20261212/run-20261212-105730`；复测脚本为 `/root/liuyong/SmartLLM_Study/hip-benchmark-20261212/benchmark.py`。

# Perf(Qwen3-0.6B, 4070/910B2)

| Date | Content  | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) |
|------|------|------|------|------|------|
| 2026-09-29 | 基础eager, kv cache, cpu, 无优化 | 102 | 49.16 | 196 | 20.34 |
| 2026-09-30 | 切换GPU | 357 | 5.86 | 56 | 170.6 |
| 2026-10-01 | GPU下加载改为fp16 | 506 | 5.88 | 64.5 | 170 |
| 2026-10-14 | arm机器 | 355 | 77.9 | 56.3 | 12.8 |
| 2026-10-14 | 支持910B | 312 | 25.22 | 64.1 | 39.6 |
| 2026-10-21 | 增加warmup，decode拿掉了logits回cpu做eval，修复之前ttft没有sync导致的计算不准的问题 | 31 | 28.78 | 645 | 34.7 |
| 2026-11-10 | 融合: qkv / 残差 + RMSNorm / gate&up + SwiGLU | 18 | 16.4 | 1111 | 60.9 |
| 2026-11-11 | 融合(以下性能多次求平均): 当前层mlp和下层input_layernorm | 17.5 | 15.9 | 1149.4 | 62.7 |
| 2026-11-11 | 融合: qkv融合的拷贝 | 18.4(性能波动) | 16.2 | 1087 | 61.9 |
| 2026-11-20 | kv形状固定 | 17.6 | 13.5 | 1136.4 | 74.1 |
| 2026-11-24 | decode支持graph | 18.6 | 8.4 | 1075.3 | 119.2 |
| 2026-11-26 | graph + KV 按行更新，替换为 `npu_scatter_nd_update_` | 18.6 | 4.02 | 1075.3 | 249.06 |
| **2026-12-04** | graph + continuous batching | 19.71 | 4.23 | - | 236.48 |

# Perf(HTTP, SmartLLM / vLLM-Ascend, 910B2, Qwen3-0.6B)

| Date | Model | 实现 | 优化阶段 | Batch/并发 | CANN | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|------|------|
| 2026-11-26 | Qwen3-0.6B | SmartLLM | Graph 基线，KV 使用 `scatter_` | 1 | 9.0.0 | 2/5 | 23.19 | 8.62 | 22080.4 | 116.02 | — |
| 2026-11-26 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 | 1 | 9.0.0 | 2/5 | 19.99 | 4.18 | 25615.2 | 239.42 | — |
| 2026-11-26 | Qwen3-0.6B | vLLM-Ascend | Graph 参考基线 | 1 | 9.2.0 | 2/5 | 68.31 | 10.22 | 7495.1 | 97.83 | — |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching | 1 | 9.0.0 | 3/10 | 19.71 | 4.23 | 25976.5 | 236.48 | 235.0 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 1 | 9.2.0 | 3/10 | 66.52 | 10.42 | 7697.3 | 95.97 | 95.1 |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching | 4 | 9.0.0 | 2×(3/10) | 44.10 | 5.89 | 11609.3 | 169.66 | 672.1 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 4 | 9.2.0 | 3/10 | 124.09 | 10.50 | 4126.2 | 95.21 | 372.4 |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching | 8 | 9.0.0 | 2×(3/10) | 56.87 | 7.16 | 9002.3 | 139.65 | 1103.0 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 8 | 9.2.0 | 3/10 | 131.42 | 10.76 | 3895.9 | 92.97 | 727.9 |

# Perf(HTTP, SmartLLM / vLLM-Ascend, 910B2, Qwen3-4B)

| Date | Model | 实现 | 优化阶段 | Batch/并发 | CANN | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|------|------|
| 2026-11-26 | Qwen3-4B | SmartLLM | Graph 基线，KV 使用 `scatter_` | 1 | 9.0.0 | 2/3 | 38.19 | 17.01 | 13407.0 | 58.77 | — |
| 2026-11-26 | Qwen3-4B | SmartLLM | Graph + scatter 按行更新 | 1 | 9.0.0 | 2/3 | 38.47 | 11.00 | 13308.4 | 90.91 | — |
| 2026-11-25 | Qwen3-4B | vLLM-Ascend | Graph 参考基线 | 1 | 9.2.0 | 3/10 | 79.38 | 10.88 | 6450.0 | 91.95 | — |
| 2026-12-04 | Qwen3-4B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 1 | 9.0.0 | 3/10 | 38.71 | 10.97 | 13226.7 | 91.16 | 90.7 |
| 2026-12-04 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching | 1 | 9.2.0 | 3/10 | 85.20 | 11.22 | 6009.3 | 89.12 | 88.1 |
| 2026-12-04 | Qwen3-4B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 4 | 9.0.0 | 3/10 | 113.35 | 13.08 | 4516.9 | 76.45 | 301.3 |
| 2026-12-04 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching | 4 | 9.2.0 | 3/10 | 154.56 | 11.72 | 3312.6 | 85.36 | 332.5 |
| 2026-12-04 | Qwen3-4B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 8 | 9.0.0 | 3/10 | 174.59 | 14.57 | 2932.5 | 68.65 | 537.7 |
| 2026-12-04 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching | 8 | 9.2.0 | 3/10 | 218.53 | 12.01 | 2342.9 | 83.26 | 644.6 |
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph + continuous batching + TP=2 | 1 | 9.0.0 | 3/10 | 40.41 | 9.20 | 12670.9 | 108.71 | 108.0 |
| 2026-12-11 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching + TP=2 | 1 | 9.2.0 | 3/10 | 82.05 | 11.45 | 6240.3 | 87.34 | 85.3 |
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph + continuous batching + TP=2 | 4 | 9.0.0 | 3/10 | 124.63 | 11.29 | 4108.1 | 88.61 | 347.9 |
| 2026-12-11 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching + TP=2 | 4 | 9.2.0 | 3/10 | 171.82 | 11.18 | 2979.8 | 89.41 | 347.9 |
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph + continuous batching + TP=2 | 8 | 9.0.0 | 3/10 | 198.88 | 12.39 | 2574.5 | 80.73 | 627.1 |
| 2026-12-11 | Qwen3-4B | vLLM-Ascend | Graph + continuous batching + TP=2 | 8 | 9.2.0 | 3/10 | 257.75 | 12.65 | 1986.4 | 79.08 | 608.4 |
| 2026-12-11 | Qwen3-4B | SmartLLM | argmax放到Graph + rank0 token id输出 + TP=2 | 1 | 9.0.0 | 3/10 | 38.81 | 9.08 | 13192.6 | 110.15 | 109.4 |
| 2026-12-11 | Qwen3-4B | SmartLLM | argmax放到Graph + rank0 token id输出 + TP=2 | 4 | 9.0.0 | 3/10 | 108.87 | 11.25 | 4703.0 | 88.92 | 349.3 |
| 2026-12-11 | Qwen3-4B | SmartLLM | argmax放到Graph + rank0 token id输出 + TP=2 | 8 | 9.0.0 | 3/10 | 198.18 | 12.20 | 2583.5 | 81.98 | 637.4 |

2026-12-11：同机同双卡 910B2，TP=2，BF16，最大序列长度 2048，输入/输出各 512 tokens，贪心生成、忽略 EOS、关闭 profiling；decode graph，vLLM 关闭 prefix caching 和 chunked prefill。TTFT/TPOT 取请求中位数；总输出吞吐包含 prefill 和 HTTP 开销
