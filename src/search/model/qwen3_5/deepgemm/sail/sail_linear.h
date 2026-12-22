#pragma once

#include <optional>
#include <torch/types.h>

namespace smartllm {
// Bias-free [..., K] x [N, K]^T. Unsupported inputs return nullopt before launch.
std::optional<torch::Tensor> try_sail_bf16_linear(const torch::Tensor& input, const torch::Tensor& weight);
}  // namespace smartllm
