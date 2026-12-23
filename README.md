# SmartLLM

# Compile
git submodule update --init --recursive  
## PPU
export PPU_SDK=/usr/local/PPU_SDK
export PATH="$PPU_SDK/bin:$PATH"
make -C src MODE=ppu
make -C src/search MODE=sail check-sail

## AMD HIP
HIP 独立使用 `src/3rd_party/torch/hip/pkg` 中的 PyTorch 2.16.0a0（`df21fc2d1ee`），与 MI355X 测试环境的动态版使用同一源码提交。其他后端保留各自的 Torch 版本。LibTorch 和 FlashAttention 2（CK，head_dim=256）从源码静态链接，运行时仍需 ROCm 和系统数学库。构建需要 ROCm 开发工具、CMake 3.27+、Ninja、Python 3.11+ 和 OpenBLAS 开发包。

```bash
git submodule update --init --recursive src/3rd_party/torch/hip/pkg
export ROCM_HOME=/opt/rocm
export PYTORCH_ROCM_ARCH=gfx950
make -C src MODE=hip
make -C src/search MODE=hip check-hip
```

HIP 构建并发固定为 64。要复现下方的 AITER GDN 性能，构建时的 Python 环境需要能导入 AITER 和 Triton。显式指定外部动态 `TORCH_ROOT` 时沿用原来的动态链接方式。

## Current
make -C src 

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

# Perf(HTTP, SmartLLM / vLLM-SAIL, M890P(PPU), Qwen3.8-27B, 512/512)

| Date | Model | 实现 | 优化阶段 | Batch/并发 | SAIL SDK | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|------|------|
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 2124.85 | 49.76 | 241.0 | 20.10 | 18.6 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 193.29 | 41.40 | 2648.8 | 24.16 | 24.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 188.11 | 37.15 | 2721.9 | 26.92 | 26.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 186.84 | 36.84 | 2740.3 | 27.14 | 26.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 175.46 | 34.28 | 2918.1 | 29.17 | 29.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 167.39 | 33.99 | 3058.8 | 29.42 | 29.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 149.71 | 33.14 | 3420.1 | 30.18 | 30.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 105.60 | 30.46 | 4848.3 | 32.83 | 32.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 103.32 | 29.18 | 4955.4 | 34.27 | 34.1 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 100.01 | 27.69 | 5119.4 | 36.12 | 35.9 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 99.15 | 27.45 | 5163.7 | 36.43 | 36.3 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 99.78 | 27.34 | 5131.4 | 36.58 | 36.4 |
| 2026-12-24 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + 5120 维 Add + RMSNorm 指针优化（`__restrict__`） + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 98.95 | 26.69 | 5174.5 | 37.47 | 37.3 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.35.0 + vLLM-SAIL 0.35.0rc2 | FlashAttention 3 + PLA + DeepGEMM + Graph + continuous batching + TP=1 | 1 | 2.2.0 | 3/10 | 99.12 | 26.89 | 5165.6 | 37.19 | 37.0 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 5965.78 | 66.99 | 85.8 | 14.93 | 50.9 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 652.48 | 53.57 | 784.7 | 18.67 | 73.1 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 610.73 | 40.25 | 838.3 | 24.84 | 96.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 606.08 | 40.05 | 844.8 | 24.97 | 97.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 579.01 | 37.40 | 884.3 | 26.74 | 104.1 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 525.88 | 36.81 | 973.6 | 27.17 | 105.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 470.30 | 34.88 | 1088.7 | 28.67 | 112.1 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 418.60 | 32.11 | 1223.1 | 31.14 | 121.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 411.34 | 31.03 | 1244.7 | 32.23 | 125.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 398.84 | 29.24 | 1283.7 | 34.20 | 133.5 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 397.45 | 28.83 | 1288.2 | 34.69 | 135.4 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 397.66 | 28.30 | 1287.5 | 35.33 | 137.8 |
| 2026-12-24 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + 5120 维 Add + RMSNorm 指针优化（`__restrict__`） + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 393.38 | 27.60 | 1301.5 | 36.24 | 141.3 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.35.0 + vLLM-SAIL 0.35.0rc2 | FlashAttention 3 + PLA + DeepGEMM + Graph + continuous batching + TP=1 | 4 | 2.2.0 | 3/10 | 392.56 | 27.88 | 1304.3 | 35.87 | 139.9 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 10724.17 | 88.40 | 47.7 | 11.31 | 73.7 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 1144.33 | 67.06 | 447.4 | 14.91 | 115.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 1114.17 | 41.23 | 459.5 | 24.26 | 184.7 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 1093.10 | 41.06 | 468.4 | 24.36 | 185.5 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 1028.97 | 38.25 | 497.6 | 26.14 | 199.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 966.37 | 37.70 | 529.8 | 26.53 | 202.6 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 816.31 | 35.54 | 627.2 | 28.14 | 216.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 753.85 | 33.14 | 679.2 | 30.17 | 231.6 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 740.66 | 31.92 | 691.3 | 31.33 | 240.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 719.86 | 30.35 | 711.2 | 32.95 | 252.4 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 717.85 | 29.90 | 713.2 | 33.45 | 256.1 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 718.00 | 29.32 | 713.1 | 34.11 | 260.9 |
| 2026-12-24 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + PLA GDN + FlashAttention 3 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + DeepGEMM BF16 预编译 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + GDN QKVZAB Decode 融合 + 5120 维 Add + RMSNorm 指针优化（`__restrict__`） + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 709.97 | 28.51 | 721.2 | 35.07 | 268.0 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.35.0 + vLLM-SAIL 0.35.0rc2 | FlashAttention 3 + PLA + DeepGEMM + Graph + continuous batching + TP=1 | 8 | 2.2.0 | 3/10 | 704.02 | 28.71 | 727.3 | 34.84 | 266.2 |

2026-12-23 的 GDN A/B 投影融合与上一阶段 QK 融合版本对比，PPU 的 512 token HTTP 完整文本按哈希和出现次数匹配 4/130。第 0 层真实权重的单步投影对照一致，整模长文本差异原因尚未确定。
2026-12-23 的 GDN QKVZAB Decode 融合仅用于 PPU 的 BF16 小批量单步解码。第 0 层真实权重测试中，QKVZ 逐元素一致，A/B 最大绝对差为 6.10352e-5。与上一版 GDN A/B 融合相比，512 token HTTP 完整文本按哈希和出现次数匹配 63/130。
2026-12-24 的 Add + RMSNorm 指针优化仅为 5120 维专用内核的三个只读输入补充 `__restrict__`。M890P 上 162 组算子对照逐元素一致。与上一版 QKVZAB 融合相比，按并发档统计，HTTP 完整文本哈希及出现次数匹配 102/130，130/130 条输出在上版同档出现过。vLLM-SAIL 使用另一台同型号节点的历史数据。

# Perf(HTTP, SmartLLM / vLLM-ROCm, MI355X(AMD), Qwen3.8-27B, 512/512)

| Date | Model | 实现 | 优化阶段 | Batch/并发 | ROCm | 预热/测量（轮） | TTFT(ms) | TPOT(ms) | Prefill(tok/s) | Output(tok/s) | 总输出吞吐(tok/s) |
|------|------|------|------|------|------|------|------|------|------|------|------|
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 2041.60 | 21.35 | 250.8 | 46.85 | 38.9 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 67.14 | 16.31 | 7626.1 | 61.33 | 61.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 65.03 | 15.73 | 7873.0 | 63.57 | 63.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + GDN QKVZ + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 63.55 | 15.76 | 8056.0 | 63.46 | 63.1 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.10 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 65.46 | 16.88 | 7821.9 | 59.24 | 59.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 63.62 | 15.60 | 8047.8 | 64.12 | 63.6 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 60.41 | 14.50 | 8475.3 | 68.95 | 68.5 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 59.26 | 14.20 | 8639.8 | 70.44 | 70.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 57.43 | 13.41 | 8915.3 | 74.56 | 74.1 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 55.03 | 11.87 | 9304.2 | 84.23 | 83.6 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 53.69 | 10.89 | 9535.9 | 91.81 | 91.0 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 52.55 | 10.76 | 9742.4 | 92.97 | 92.2 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + hipBLASLt BF16 调优 + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 53.15 | 10.76 | 9632.3 | 92.98 | 92.3 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.34.1rc1.dev0 (1a71c5098) | ROCm Attention + Triton/FLA + Graph + continuous batching + TP=1 | 1 | 10.3.0a20261111 | 3/10 | 58.97 | 13.01 | 8682.8 | 76.87 | 76.4 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 5232.72 | 25.36 | 97.8 | 39.43 | 113.7 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 211.03 | 19.59 | 2426.2 | 51.03 | 200.3 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 204.81 | 18.69 | 2499.9 | 53.51 | 209.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + GDN QKVZ + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 207.57 | 19.05 | 2466.7 | 52.51 | 206.5 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.10 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 206.73 | 20.45 | 2476.6 | 48.91 | 192.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 200.23 | 19.02 | 2557.1 | 52.58 | 205.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 189.25 | 17.54 | 2705.4 | 57.00 | 223.8 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 186.74 | 17.30 | 2741.8 | 57.81 | 227.0 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 177.20 | 14.89 | 2889.4 | 67.16 | 263.0 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 169.54 | 13.08 | 3019.9 | 76.48 | 298.9 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 164.94 | 11.86 | 3104.1 | 84.35 | 329.0 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 162.70 | 11.78 | 3146.9 | 84.89 | 331.3 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + hipBLASLt BF16 调优 + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 163.00 | 11.82 | 3141.0 | 84.57 | 330.2 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.34.1rc1.dev0 (1a71c5098) | ROCm Attention + Triton/FLA + Graph + continuous batching + TP=1 | 4 | 10.3.0a20261111 | 3/10 | 171.27 | 13.83 | 2989.5 | 72.30 | 282.6 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 5235.69 | 30.25 | 97.8 | 33.06 | 198.8 |
| 2026-12-21 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 340.99 | 23.81 | 1501.5 | 42.00 | 327.5 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 335.01 | 20.87 | 1528.3 | 47.91 | 372.3 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + FlashAttention 2 + GDN QKVZ + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 329.99 | 20.54 | 1551.6 | 48.69 | 371.3 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.10 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 329.19 | 20.51 | 1555.3 | 48.76 | 378.8 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 319.56 | 20.48 | 1602.2 | 48.84 | 379.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 303.22 | 18.94 | 1688.5 | 52.80 | 410.2 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 298.15 | 18.64 | 1717.3 | 53.65 | 416.9 |
| 2026-12-22 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 残差加法与 RMSNorm 融合 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 280.08 | 16.52 | 1828.0 | 60.52 | 469.4 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 275.70 | 14.78 | 1857.1 | 67.67 | 523.4 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 270.47 | 13.56 | 1893.0 | 73.75 | 569.1 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 268.67 | 13.45 | 1905.7 | 74.37 | 573.7 |
| 2026-12-23 | Qwen3.8-27B | SmartLLM | QKV + Gate/Up + 5120 维 Add + RMSNorm 寄存器优化 + AITER GDN + LibTorch 2.16.0a0 与 FlashAttention 2 静态链接 + GDN QKVZ + GDN RMSNormGated 融合 + MLP SiLUAndMul 融合 + GDN CausalConv1d 融合 + QK RMSNorm、Partial RoPE、Gate 提取与 KV 写入融合 + GDN A/B 投影融合 + hipBLASLt BF16 调优 + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 270.37 | 12.91 | 1893.7 | 77.48 | 596.6 |
| 2026-12-21 | Qwen3.8-27B | vLLM 0.34.1rc1.dev0 (1a71c5098) | ROCm Attention + Triton/FLA + Graph + continuous batching + TP=1 | 8 | 10.3.0a20261111 | 3/10 | 259.86 | 15.43 | 1970.3 | 64.81 | 503.0 |

AMD 的 GDN CausalConv1d 融合采用 FP32 顺序累加。本次 BF16 实测中卷积缓存与原路径一致，固定输入的 batch 8 解码有 1/192 步预测不同，512 token HTTP 输出有 10/80 条完整文本与上次匹配。
AMD 的 GDN CausalConv1d 融合采用 FP32 顺序累加。2026-12-22 与上一阶段 MLP SiLUAndMul 版本对比时，BF16 卷积缓存一致，固定输入的 batch 8 解码有 1/192 步预测不同，512 token HTTP 输出有 10/80 条完整文本匹配。
2026-12-23 的 5120 维 Add + RMSNorm 寄存器优化与上一阶段 CausalConv1d 版本对比，固定输入下 2496 个预测 token ID 全部一致。按完整文本哈希及出现次数核对，HTTP 输出匹配 126/130，差异集中在 batch 4 的一轮请求。
2026-12-23 的 GDN A/B 投影融合与上一阶段 QK 融合版本对比，AMD 固定输入下 2496 个预测 token ID 全部一致，512 token HTTP 完整文本按哈希和出现次数匹配 64/130。单请求对照中，仅切换 Prefill 的 A/B 投影即可复现两版文本，首个不同的 token 位于第 23 位。
2026-12-23 的 hipBLASLt BF16 调优仅在 MI355X 和已验证的 hipBLASLt 1.5.0（2d3b6e98）上启用。与 GDN A/B 融合版相比，固定输入下 batch 1、4 的预测 ID 一致，batch 8 在 192 步中的第 53、162 步出现差异，批内 8 行重复。HTTP 完整文本按哈希及出现次数匹配 105/130。
