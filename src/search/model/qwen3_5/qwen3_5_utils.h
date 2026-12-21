#ifndef _QWEN3_5_UTILS_H__
#define _QWEN3_5_UTILS_H__

#include <torch/torch.h>
#include <optional>
#include <tuple>

#if USE_HIP || USE_SAIL
// 缩放系数为 1 + weight。传入 residual 时，将归一化前的和写回 residual。
torch::Tensor gpu_rms_norm(const torch::Tensor& x, const torch::Tensor& weight,
                           float eps, torch::Tensor* residual = nullptr);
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
