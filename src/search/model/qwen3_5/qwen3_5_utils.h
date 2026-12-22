#ifndef _QWEN3_5_UTILS_H__
#define _QWEN3_5_UTILS_H__

#include <torch/torch.h>
#include <optional>
#include <tuple>

#if USE_HIP || USE_SAIL
// 缩放系数为 1 + weight。传入 residual 时，将归一化前的和写回 residual。
torch::Tensor gpu_rms_norm(const torch::Tensor& x, const torch::Tensor& weight,
                           float eps, torch::Tensor* residual = nullptr);
torch::Tensor gpu_rms_norm_gated(const torch::Tensor& x, const torch::Tensor& gate,
                                 const torch::Tensor& weight, float eps);
#endif

#if USE_SAIL
// 输入每行 [24 × (Q, Gate), 4 × K, 4 × V]，返回 Q 和原始 Gate，直接更新 KV。
// 不支持的布局返回未定义的张量，不修改缓存。
std::pair<torch::Tensor, torch::Tensor> gpu_qk_rmsnorm_rope_gate_cache(
  const torch::Tensor& qkv, const torch::Tensor& qw, const torch::Tensor& kw, float eps,
  const torch::Tensor& cos, const torch::Tensor& sin, const torch::Tensor& positions,
  torch::Tensor& key, torch::Tensor& value);
torch::Tensor gpu_silu_and_mul(const torch::Tensor& gate_up);
std::vector<torch::Tensor> gpu_causal_conv1d_qkv(
  const torch::Tensor& x, const torch::Tensor& weight, torch::Tensor& state,
  int key_dim, const std::optional<torch::Tensor>& padding_mask);
#endif

#if USE_HIP_AITER_GDN
bool aiter_gdn_supported(const torch::Tensor& q);
#endif
#if USE_SAIL_PLA || USE_HIP_AITER_GDN
// Both kernels use grouped Q/K heads. The FP32 state is [B, HV, K, V].
torch::Tensor gpu_gdn_decode(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& A_log,
  const torch::Tensor& dt_bias, torch::Tensor& state);
std::tuple<torch::Tensor, std::optional<torch::Tensor>> gpu_gdn_prefill(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& g, const torch::Tensor& beta,
  const std::optional<torch::Tensor>& initial_state, bool output_final_state);
#endif

// Ref: transformers/models/qwen3_5/modeling_qwen3_5.py
// Q/K: [B, T, H, Dk], V: [B, T, H, Dv], g/beta: [B, T, H].
// Q/K heads are already expanded to match V. State: [B, H, Dk, Dv].
std::tuple<torch::Tensor, std::optional<torch::Tensor>> torch_recurrent_gated_delta_rule(
  const torch::Tensor& query,
  const torch::Tensor& key,
  const torch::Tensor& value,
  const torch::Tensor& g,
  const torch::Tensor& beta,
  const std::optional<torch::Tensor>& initial_state = std::nullopt,
  bool output_final_state = false,
  bool use_qk_l2norm_in_kernel = false
  );

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
