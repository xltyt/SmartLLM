#pragma once
#include <torch/torch.h>

namespace smartllm::hip_ops {
// Fixed for the lifetime of a process, including captured graphs. Set to 0
// only for reference/benchmark runs that need the original Torch operators.
bool enabled();
bool attention_enabled();
torch::Tensor decode_attention(const torch::Tensor& query, const torch::Tensor& key,
    const torch::Tensor& value, const torch::Tensor& positions, double scale);
torch::Tensor rms_norm(const torch::Tensor& input, const torch::Tensor& weight, float eps);
std::pair<torch::Tensor, torch::Tensor> add_rms_norm(
    const torch::Tensor& input, const torch::Tensor& residual,
    const torch::Tensor& weight, float eps);
torch::Tensor swiglu(const torch::Tensor& input);
std::pair<torch::Tensor, torch::Tensor> rotary(
    const torch::Tensor& query, const torch::Tensor& key,
    const torch::Tensor& cos, const torch::Tensor& sin);
}
