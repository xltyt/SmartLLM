# SmartLLM

# Compile
git submodule update --init --recursive  
make -C src 

# AMD HIP (Qwen3-4B, eager)

HIP uses `USE_HIP` and ROCm LibTorch's `cuda:N` device names. BF16 weights
and KV cache, eager inference, continuous batching and RCCL tensor parallelism
are supported. Decode graph captures fixed token/position inputs and greedy
argmax; prefill remains eager. HIP also supports QKV/gate-up packing, fused
RMSNorm, residual-add/RMSNorm, SwiGLU and RoPE kernels, including the cross-layer
residual/norm pipeline used by the NPU implementation.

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

Use `--decode_graph=true` with the same single-device or TP command to enable
HIP decode graphs. Startup captures batch sizes 1 through `max_batch_size`;
requests replay the appropriate graph and keep their independent KV positions.
Rank 0 returns token IDs, and other ranks retain the captured RCCL reductions.

HIP fusion is enabled by default. Set `SMARTLLM_HIP_FUSION=0` before service
startup to reproduce the original Torch path, including in graph mode. The
setting is fixed for a process lifetime. Packed projection parameters share the
packed storage, preserving checkpoint names, shapes and values.

HIP attention uses ROCm LibTorch SDPA for full causal prefill and native
split-KV kernels for single-token decode. Decode reads each row's current
position on device, supports GQA without expanding K/V, and skips future KV
slots during graph replay. BF16 and FP32 heads of size 64/128/256 are supported;
other decode head sizes and cached-prefix prefill retain the Torch path.
Set `SMARTLLM_HIP_ATTENTION=0` to compare against the previous attention while
keeping the other fusion kernels enabled. `SMARTLLM_HIP_FUSION=0` disables both.

Native kernels are built with `$(ROCM_HOME)/bin/hipcc`; `HIPCC` can override the
compiler and `HIP_ARCH` selects the target (`gfx950` by default for MI355X).
The kernels support BF16/FP32 inference and use the current Torch HIP stream,
including during graph capture. They do not depend on vLLM or Python extensions.

Fusion validation keeps the original FP32 and unfused BF16 reference checks.
Packed BF16 GEMMs can change rounding order, so fused BF16 checks use the
existing end-to-end maximum-error bound, logits cosine similarity >= 0.999,
and greedy-token comparisons. The independent Transformers packed reference
uses ordinary Torch operators rather than these HIP kernels. Kernel-level
checks also cover rounding, GQA/broadcast layouts and packed-storage values.

# Perf(HTTP, AMD MI355X, Qwen3-4B, HIP attention)

2026-12-13：amd2，TP=2，prefill eager、decode graph。其他融合保持开启，对比旧 attention、新 attention 和 vLLM。

| 实现 | Attention | Batch/并发 | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|
| SmartLLM HIP | 旧路径 | 1 | 16.52 | 5.02 | 30998.1 | 199.28 | 198.35 |
| SmartLLM HIP | 融合 | 1 | 15.21 | 4.16 | 33651.1 | 240.58 | 239.31 |
| vLLM ROCm | 参考 | 1 | 21.25 | 5.44 | 24091.5 | 183.89 | 182.85 |
| SmartLLM HIP | 旧路径 | 4 | 51.44 | 6.41 | 9952.9 | 156.10 | 615.93 |
| SmartLLM HIP | 融合 | 4 | 46.12 | 4.94 | 11101.9 | 202.41 | 796.22 |
| vLLM ROCm | 参考 | 4 | 48.35 | 6.11 | 10589.0 | 163.59 | 645.63 |
| SmartLLM HIP | 旧路径 | 8 | 77.85 | 8.24 | 6576.7 | 121.31 | 938.14 |
| SmartLLM HIP | 融合 | 8 | 68.69 | 6.03 | 7453.5 | 165.77 | 1299.70 |
| vLLM ROCm | 参考 | 8 | 71.44 | 6.44 | 7166.4 | 155.18 | 1217.24 |

**仅更换 attention：** batch=1/4/8 总吞吐相对同轮旧路径提升 **20.7% / 29.3% / 38.5%**，相对同轮 vLLM 高 **30.9% / 23.3% / 6.8%**。TPOT 相对旧路径降低 17.2% / 22.9% / 26.8%。通信仍为原有 RCCL，LM head、engine 调度和 KV 容量未改。

Prefill 使用 ROCm LibTorch 的 Flash SDPA；decode 使用独立 HIP split-KV/GQA kernel，设备端读取各行位置，仅计算有效 KV 前缀，避免展开 GQA K/V 和对完整 2048 长度做无效 attention。`SMARTLLM_HIP_FUSION=1` 固定开启其他融合，使用同一二进制的 `SMARTLLM_HIP_ATTENTION=0/1` 对照。

口径沿用 910B 客户端及完整输入 IDs：Qwen3-4B BF16，最大序列长度 2048，输入/输出各 512 tokens，贪心、忽略 EOS、关闭思考；每组预热 3 轮，正式测量 10 轮。507 次请求全部通过 512/512 校验，390 次计入正式统计，不剔除样本。TTFT/TPOT 为请求中位数，TPOT=(请求耗时−TTFT)/511；Prefill=512000/TTFT(ms)，Output=1000/TPOT(ms)，总吞吐=正式输出 tokens 总数/正式各轮墙钟时间之和。TTFT 含请求排队与批次准入，不等于纯 GPU prefill 时间。

两边每卡有效 KV 容量均为 batch×2048 tokens；vLLM 使用 128-token block，另含一个保留块。两边 prefill 为 eager、decode 为 graph；vLLM `mode=0`、`FULL_DECODE_ONLY`，关闭 TorchCompile、prefix caching、chunked prefill；仍保留其默认 ROCM_ATTN 和自定义 all-reduce。所有正式性能采样关闭 profiling。C++20、系统 Torch `2.16.0a0+rocm10.3.0a20261111`、vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`、仓库 ICU 78.3。

测试前确认 amd2 的 GPU 0/1 空闲。测试按每个 batch 的旧 attention、新 attention、vLLM 顺序独立启动。后台推理进程核对未发现外部推理进程变化；原始元数据中的短暂进程差异为本轮 vLLM worker，随后已退出。保留了 63 次 GPU 采样；其他卡有两次短时利用率活动，因此不将本轮称为整机独占结果。此前 amd0 满载共享环境中的部分结果另存，不与本表合并。

31 项正确性/生命周期测试通过，amd2 另复核 7 项 kernel 测试；50 次 HTTP 并发、取消及非法请求恢复验证通过。FP32 32 步整模型 logits 最大误差 6.67572e-5；BF16 单卡及 TP=2 的 32 步贪心 token 一致，batch=1/4/8 的 8 步参考检查全部通过，最低 logits 余弦相似度为 0.999401。BF16 不保证逐位相同，保留原精度界限与关闭融合后的严格参考检查。

同一短请求、相同 864 个 RCCL kernel 和 8 次 graph launch 的 profile 对照中，GPU kernel 数从 11418 降至 7962（−30.3%）；新 trace 含融合 prefill 和原生 decode attention。该计数来自短请求，不能直接作为 batch=8 端到端耗时占比。

性能原始数据位于 **amd2** 的 `/root/liuyong/SmartLLM_Study/hip-attention-20261213/benchmark/run-20261213-130105/`，含 `comparison.csv`、`benefit.json`、`audit.json`、完整请求、命令、环境和 GPU 快照；正确性/profile 记录位于 **amd0** 同名实验目录。GitHub `SmartLLM_Study/hip` 归档分别保存为 `logs/hip-attention-20261213/benchmark-amd2/` 和 `validation-amd0/`。启动脚本为 `start_hip_attention.sh`。

# Perf(HTTP, AMD MI355X, Qwen3-4B, HIP fusion)

2026-12-13：TP=2，prefill eager、decode graph，对比同一二进制的未融合/融合路径及 vLLM。

| 实现 | 路径 | Batch/并发 | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|
| SmartLLM HIP | 未融合 | 1 | 36.37 | 17.70 | 14076.4 | 56.51 | 55.40 |
| SmartLLM HIP | 融合 | 1 | 16.91 | 4.98 | 30276.4 | 200.70 | 199.52 |
| vLLM ROCm | 参考 | 1 | 21.22 | 5.49 | 24133.2 | 182.18 | 180.52 |
| SmartLLM HIP | 未融合 | 4 | 70.48 | 9.89 | 7264.0 | 101.07 | 400.58 |
| SmartLLM HIP | 融合 | 4 | 44.35 | 6.42 | 11545.7 | 155.76 | 615.91 |
| vLLM ROCm | 参考 | 4 | 50.41 | 6.16 | 10157.0 | 162.23 | 637.99 |
| SmartLLM HIP | 未融合 | 8 | 100.22 | 11.92 | 5108.7 | 83.90 | 628.84 |
| SmartLLM HIP | 融合 | 8 | 76.78 | 8.20 | 6668.3 | 121.99 | 960.36 |
| vLLM ROCm | 参考 | 8 | 73.61 | 6.55 | 6955.6 | 152.64 | 1201.45 |

本轮补齐 QKV 合并、gate/up 合并 + SwiGLU、RMSNorm、残差 + RMSNorm、RoPE，以及跨层残差/归一化流水。HIP kernel 独立实现，不链接 vLLM 算子。合并权重通过原参数视图共享存储，保留检查点名称、形状和值。

主矩阵中，融合后的 batch=1/4/8 总吞吐为 **199.52 / 615.91 / 960.36 tok/s**；vLLM 为 180.52 / 637.99 / 1201.45 tok/s。batch=4/8 相对本轮未融合路径分别约 1.54× / 1.53×。首组 batch=1 未融合耗时异常偏高，不将其 3.60× 比值作为可靠融合收益。

**共享环境参考数据：** 其他任务占用大量显存，负载随时间变化。测试开始前等待显存恢复至约 74 GiB/卡空闲，再使用 GPU 0/1。追加 batch=1 核对中，旧 8cb2cfc 二进制、当前关闭融合、当前开启融合的 TPOT 中位数分别为 7.90 / 19.84 / 12.48 ms；旧二进制 TPOT P95 达 35.38 ms，候选版本也与主矩阵明显不同。追加数据独立保存，不与主矩阵合并，不剔除异常样本；不能据此将共享环境下的全部差异归因于融合。主矩阵 batch=8 未融合组另有 6/80 个正式请求的首 token 超过 1 秒，均保留在统计中。

Qwen3-4B BF16，最大序列长度 2048，输入/输出各 512 tokens，贪心、忽略 EOS、关闭思考；batch/并发为 1/4/8，每组预热 3 轮、正式测量 10 轮。复用 910B 原始客户端和完整输入 IDs。主矩阵 507 次请求全部通过 512/512 校验，390 次计入统计。TTFT/TPOT 取请求中位数；TPOT=(请求耗时−TTFT)/511，Prefill=512000/TTFT(ms)，Output=1000/TPOT(ms)，总吞吐=输出 tokens 总数/各轮墙钟耗时之和。

SmartLLM 使用同一新二进制，通过 `SMARTLLM_HIP_FUSION=0/1` 切换；每个 batch 按未融合、融合、vLLM 顺序独立启动并测量。vLLM 使用 `mode=0`、`FULL_DECODE_ONLY`、逐 batch 捕获，关闭 TorchCompile、prefix caching 和 chunked prefill。两边每卡有效 KV 容量均为 batch×2048 tokens，vLLM 另含一个 128-token 保留块。性能测量全程关闭 profiling。C++20、系统 Torch `2.16.0a0+rocm10.3.0a20261111`、vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`、仓库 ICU 78.3；attention 和 TP 通信实现未改变。

33 项测试、50 次 HTTP 并发/取消/非法请求恢复验证及两次 profile 采集通过。FP32 32 步整模型 logits 最大误差为 6.00815e-5；BF16 单卡及 TP=2 的 32 步贪心 token 一致。融合后 BF16 批量 logits 不保证逐位相同，独立 Torch 合并参考的最小余弦相似度为 0.999393，batch=1/4/8 各 8 步贪心 token 全部一致；未融合路径保留严格参考检查。

相同短请求、相同前向次数的 profile 中，GPU kernel 数由 29,646 降至 11,418（−61.5%），两边均为 864 个 RCCL kernel、8 次 graph launch。新 trace 含 1,740 次融合 RMSNorm、432 次 RoPE、432 次 SwiGLU，原拆分 pow/rsqrt kernel 不再出现。kernel 数量变化可确认融合生效，不能直接等同于端到端耗时的同比例变化。

资料目录：`/root/liuyong/SmartLLM_Study/hip-fusion-20261213/`。主性能数据位于 `benchmark/run-20261213-060409/`，含 `comparison.csv`、`benefit.json`、`audit.json`、全部请求、GPU 快照及环境参数；追加核对位于 `benchmark/baseline-check/run-20261213-062147/`。参考生成器为 `reference_packed.py`，验证脚本为 `verify.sh`，profile 文件位于 `profile/session-*/trace.json`；启动脚本为 `start_hip_fused.sh`。

# Perf(HTTP, AMD MI355X, Qwen3-4B, HIP graph)

2026-12-13：TP=2，在服务器重建后的同一环境中复测 eager 与 graph。

| 实现 | Decode | Batch/并发 | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|
| SmartLLM HIP | eager | 1 | 25.36 | 22.66 | 20190.5 | 44.13 | 44.07 |
| SmartLLM HIP | graph | 1 | 27.44 | 7.94 | 18660.1 | 125.97 | 125.37 |
| vLLM ROCm | eager | 1 | 21.51 | 11.09 | 23800.3 | 90.18 | 89.71 |
| vLLM ROCm | graph | 1 | 21.23 | 5.47 | 24120.4 | 182.94 | 181.90 |
| SmartLLM HIP | eager | 4 | 83.16 | 24.01 | 6156.9 | 41.64 | 168.45 |
| SmartLLM HIP | graph | 4 | 72.46 | 9.81 | 7065.6 | 101.89 | 402.51 |
| vLLM ROCm | eager | 4 | 56.39 | 11.76 | 9078.9 | 85.00 | 335.20 |
| vLLM ROCm | graph | 4 | 49.84 | 6.10 | 10273.7 | 163.93 | 645.99 |
| SmartLLM HIP | eager | 8 | 113.00 | 25.07 | 4530.8 | 39.89 | 309.06 |
| SmartLLM HIP | graph | 8 | 99.55 | 11.90 | 5143.0 | 84.06 | 619.95 |
| vLLM ROCm | eager | 8 | 79.12 | 14.42 | 6471.4 | 69.37 | 548.48 |
| vLLM ROCm | graph | 8 | 73.08 | 6.46 | 7005.8 | 154.89 | 1214.66 |

SmartLLM 启用 graph 后，总吞吐相对本轮 eager 在 batch=1/4/8 下分别提升 **2.84× / 2.39× / 2.01×**；vLLM 分别提升 2.03× / 1.93× / 2.21×。本轮 vLLM graph 的总吞吐仍高于 SmartLLM graph。

配置沿用 910B TP=2 的客户端、完整 512-token 输入 IDs 和指标口径：MI355X GPU 0/1、Qwen3-4B BF16、最大上下文 2048、输入/输出各 512 tokens、贪心、忽略 EOS、关闭思考；每组预热 3 轮、测量 10 轮。共 676 次请求通过 512/512 校验，520 次计入正式统计。TTFT/TPOT 取请求中位数，TPOT=(请求总耗时−TTFT)/511；Prefill=512000/TTFT(ms)，Output=1000/TPOT(ms)，总吞吐=生成 token 总数/各轮墙钟耗时之和。

两边 prefill 保持 eager，性能采集中关闭 profiling。vLLM eager 使用 `--enforce-eager`；graph 使用 `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",...}'`，关闭 TorchCompile，捕获 batch=1 至当前最大 batch。关闭 prefix caching 和 chunked prefill。两边每卡有效 KV 容量为 batch×2048 tokens；vLLM 使用 128-token block，显式分配的 KV bytes 另含一个保留块。SmartLLM 保持普通 Torch 算子与 RCCL；vLLM 保留默认优化算子及自定义 all-reduce。

同一批次按 vLLM graph/eager、SmartLLM graph/eager 顺序测量，再进入下一批次；每个实例独立加载，测完退出。启动就绪后才计时。全程推理进程集合的前后核对未发现外部进程变化。服务器已更换为新的 worker-0 容器，因此本轮提升率使用本轮 eager 对照，未使用历史容器的数据作分母。Torch `2.16.0a0+rocm10.3.0a20261111`、vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`，C++20，仓库 ICU 78.3。

batch=8 的 SmartLLM eager/graph 各有 6/80 个正式请求出现首 token 长尾，TTFT P95 分别为 3416.66 / 4375.33 ms。所有样本均保留，长尾原因尚未定位。

23 项单卡/TP=2 正确性与生命周期测试、50 次并发 HTTP 验证及两次 profiling 采集通过。每份 profile 均包含 GPU 0/1、3 个 CPU 线程、RCCL kernel 和 graph launch；采集文件为独立 session 下的 `trace.json`。

远端资料目录：`/root/liuyong/SmartLLM_Study/hip-profile-graph-20261213/`。性能脚本为 `benchmark/run.py`，原始数据位于 `benchmark/run-20261213-014714/`，包含 `comparison.csv`、`benefit.json`、`audit.json`、启动命令、全部请求和 GPU 快照；功能/profile 验证见 `http-profile-validation.json`。启动脚本为 `start_hip_graph.sh`，默认端口 28800。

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

本表测试版本：PyTorch `2.16.0a0+rocm10.3.0a20261111`，vLLM `0.34.1rc1.dev0+g1a71c5098.rocm103`。vLLM 对比进程设置 `TRITON_LIBHIP_PATH` 指向与 Torch 一致的 HIP 运行库。原始请求、启动命令、GPU 快照及汇总保存在 amd0 的 `/root/liuyong/SmartLLM_Study/hip-benchmark-20261212/run-20261212-105730`；复测脚本为 `/root/liuyong/SmartLLM_Study/hip-benchmark-20261212/benchmark.py`。

# Perf(Qwen3-0.6B, 4070/910B2)

单元测试性能记录。当前使用 `Qwen3RunnerCache.Perf`：读取 `test_runner.pt`，输入 20 tokens、生成 66 tokens，预热一次 prefill/decode 后测量 5 次，取平均值。TTFT 为同步后的 prefill 时间；decode 计时包含 66 次贪心取 token 和 65 次 decode，TPOT = decode 时间 / 66，Output = 66 / decode 时间，沿用单测口径，不包含 HTTP 服务开销。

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
| **2026-11-26** | 910B2 / CANN 9.0.0，graph + KV 按行更新，替换为 `npu_scatter_nd_update_` | 18.6 | 4.02 | 1075.3 | 249.06 |

单测在 NPU 服务器已加载 CANN 和项目运行库环境后执行：

~~~bash
cd arm/test/Qwen3-0.6B
MODEL_NAME=Qwen3-0.6B OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=1 \
  ../test_model_qwen3_npu_9.0.0 \
  --gtest_filter=Qwen3RunnerCache.Perf --decode_graph=true --logtostderr=true
~~~

本次 graph 捕获 1 次、重放 326 次（预热 1 次 + 5 × 65），单测通过。原始日志与启动参数位于 NPU 服务器 `logs/scatter-row-unit-perf-20261126/`。

# Perf(HTTP, SmartLLM / vLLM-Ascend, 910B2)

统一配置：910B2（默认单卡，标注 TP=2 的记录使用双卡）、BF16、最大序列长度 2048、输入/输出各 512 tokens、贪心生成、忽略 EOS、关闭 profiling；prefill 使用 eager，decode 使用 graph。客户端在服务器本机通过 HTTP SSE 测量，batch 与并发相同。vLLM-Ascend 为 0.30.0，关闭 prefix caching 和 chunked prefill。

| Date | Model | 实现 | 优化阶段 | Batch/并发 | CANN | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|------|------|
| 2026-11-26 | Qwen3-0.6B | SmartLLM | Graph 基线，KV 使用 `scatter_` | 1 | 9.0.0 | 2/5 | 23.19 | 8.62 | 22080.4 | 116.02 | — |
| 2026-11-26 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 | 1 | 9.0.0 | 2/5 | 19.99 | 4.18 | 25615.2 | 239.42 | — |
| 2026-11-26 | Qwen3-0.6B | vLLM-Ascend | Graph 参考基线 | 1 | 9.2.0 | 2/5 | 68.31 | 10.22 | 7495.1 | 97.83 | — |
| 2026-11-26 | Qwen3-4B | SmartLLM | Graph 基线，KV 使用 `scatter_` | 1 | 9.0.0 | 2/3 | 38.19 | 17.01 | 13407.0 | 58.77 | — |
| 2026-11-26 | Qwen3-4B | SmartLLM | Graph + scatter 按行更新 | 1 | 9.0.0 | 2/3 | 38.47 | 11.00 | 13308.4 | 90.91 | — |
| 2026-11-25 | Qwen3-4B | vLLM-Ascend | Graph 参考基线 | 1 | 9.2.0 | 3/10 | 79.38 | 10.88 | 6450.0 | 91.95 | — |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 1 | 9.0.0 | 3/10 | 19.71 | 4.23 | 25976.5 | 236.48 | 235.0 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 1 | 9.2.0 | 3/10 | 66.52 | 10.42 | 7697.3 | 95.97 | 95.1 |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 4 | 9.0.0 | 2×(3/10) | 44.10 | 5.89 | 11609.3 | 169.66 | 672.1 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 4 | 9.2.0 | 3/10 | 124.09 | 10.50 | 4126.2 | 95.21 | 372.4 |
| 2026-12-04 | Qwen3-0.6B | SmartLLM | Graph + scatter 按行更新 + continuous batching（双队列） | 8 | 9.0.0 | 2×(3/10) | 56.87 | 7.16 | 9002.3 | 139.65 | 1103.0 |
| 2026-12-03 | Qwen3-0.6B | vLLM-Ascend | Graph + continuous batching | 8 | 9.2.0 | 3/10 | 131.42 | 10.76 | 3895.9 | 92.97 | 727.9 |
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
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph 内 argmax + token ID 输出 + TP=2 | 1 | 9.0.0 | 3/10 | 38.81 | 9.08 | 13192.6 | 110.15 | 109.4 |
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph 内 argmax + token ID 输出 + TP=2 | 4 | 9.0.0 | 3/10 | 108.87 | 11.25 | 4703.0 | 88.92 | 349.3 |
| 2026-12-11 | Qwen3-4B | SmartLLM | Graph 内 argmax + token ID 输出 + TP=2 | 8 | 9.0.0 | 3/10 | 198.18 | 12.20 | 2583.5 | 81.98 | 637.4 |

TTFT、TPOT 取请求中位数；TTFT 计至首个非空文本事件，TPOT = (请求耗时 − TTFT) / 511。Prefill = 512000 / TTFT(ms)，Output = 1000 / TPOT(ms)，均为单请求口径；总输出吞吐 = 总输出 tokens / 各轮墙钟耗时之和，包含 prefill 和 HTTP 开销。折算使用未舍入值，历史未统计项记为“—”。每轮包含 batch 个请求；`2×(3/10)` 表示两次独立测试各预热 3 轮、测量 10 轮，合并统计。

12 月 11 日新增 Qwen3-4B、TP=2 对比：同机同双卡 910B2、同驱动 26.1.1；两者 CANN 版本不同，不作完全同软件环境的加速比比较。均为等长请求同时提交的固定并发测试。

同日新增 Graph 内 argmax + token ID 输出：与上一轮 TP=2 配置相同，并用上一轮旧二进制按 batch 1/4/8 顺序进行 before/after 复测，每组均预热 3 轮、测量 10 轮。相对上一轮总吞吐分别 +1.3%/+0.4%/+1.6%，本轮 A/B 为 +1.9%/+0.6%/+1.3%，属于小幅改善。原始数据及复现脚本见 `graph-sampling-4b-20261211/`（`comparison.csv`）。

原始数据位于服务器 `/sharedata/liuyong1/SmartLLM_Study/logs/`：12 月 11 日 TP=2 数据及复现脚本见 `qwen3-4b-tp2-graph-20261211/`（`comparison.csv`）；12 月 4 日 SmartLLM 见 `two-queues-fixed-batch-ab-20261204/comparison-final.csv`，vLLM 见 `fixed-batch-1-4-8-20261203/comparison.csv`；历史数据见 `scatter-row-qwen3-0.6b-recheck-20261126/`、`scatter-row-validation-20261126/` 和 `benchmark-qwen3-4b-b1-20261125/`。

# Profile (NPU)

启动服务时配置采集目录，例如：

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

./arm/bin/llm_service_arm_npu_9.0.0 \
  --model_path=/sharedata/liuyong/models/Qwen3-0.6B \
  --device=npu:0 --max_seq_len=2048 --decode_graph=true \
  --profile_dir=logs/profile
~~~

默认不启用 profiling，仅支持 NPU。开始采集、发送推理请求，然后停止：

~~~bash
curl -X POST http://127.0.0.1:28800/start_profile
curl -N http://127.0.0.1:28800/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"介绍一下人工智能","max_tokens":128,"stream":true,"ignore_eos":true}'
curl -X POST http://127.0.0.1:28800/stop_profile
~~~

开始、停止操作按 engine 队列顺序执行。停止会等待排在前面的推理、NPU 同步和采集收尾，完成后返回 HTTP 200。服务只生成原始采集数据，不调用 msprof。成功响应的 `data` 为本轮 session 的绝对路径，例如：

~~~json
{"status":0,"data":"/path/to/logs/profile/session-ABC123"}
~~~

停止后在服务器上手动导出：

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
msprof --export=on --output=/path/to/logs/profile/session-ABC123
~~~

`--output` 使用停止接口返回的目录，也可直接指定其中的 `PROF_*` 目录。结果生成在 `PROF_*/mindstudio_profiler_output/`，包含算子 CSV 和时间线 JSON。如需指定 Python，可在手动命令中增加 `--python-path=/path/to/python`。

每轮使用独立的 `session-*/PROF_*` 目录，可重复开始、停止。两个接口只接受 POST，否则返回 405；未配置采集目录、重复开始或未开始就停止返回 400。

`profile_dir` 的相对路径以服务工作目录为准。Profiling 会影响性能，基准测速时应关闭采集。
# Profile (HIP)

HIP reuses `--profile_dir` and the `/start_profile` / `/stop_profile` endpoints.
Start the HIP service with a directory, for example:

~~~bash
HIP_VISIBLE_DEVICES=0,1 ROCR_VISIBLE_DEVICES=0,1 amd64/bin/llm_service_hip \
  --model_path=/data/Qwen3-4B --tp_devices=0,1 --max_seq_len=2048 \
  --max_batch_size=8 --decode_graph=true --profile_dir=logs/hip-profile \
  --http_port=28800 --logtostderr=true

curl -X POST http://127.0.0.1:28800/start_profile
curl -N http://127.0.0.1:28800/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"介绍一下人工智能","max_tokens":32,"stream":true}'
curl -X POST http://127.0.0.1:28800/stop_profile
~~~

Stop returns the absolute `session-*/` directory. Open its `trace.json` in
Perfetto or a Chrome trace viewer; it includes CPU operators on the inference/TP
threads, HIP kernels on both devices, RCCL work and graph launches. Every
collection gets a new directory. Start/stop commands drain earlier inference
work through the Engine queue. Missing `profile_dir`, duplicate start or stop
while inactive return HTTP 400; the endpoints require POST.

Two TP=2 graph profiling sessions were checked for both GPU devices, CPU thread
coverage, RCCL kernels and graph launches. Profiling is disabled during all
performance measurements.
