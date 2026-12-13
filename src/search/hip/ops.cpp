#include "ops.h"
#include "kernels.h"
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace smartllm::hip_ops {
namespace {
DType dtype(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda(), "HIP fusion requires a ROCm CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16,
              "HIP fusion supports FP32 and BF16 tensors");
  return x.scalar_type() == torch::kFloat32 ? DType::Float32 : DType::BFloat16;
}
void compatible(const torch::Tensor& x, const torch::Tensor& other) {
  TORCH_CHECK(x.device() == other.device() && x.scalar_type() == other.scalar_type(),
              "HIP fusion inputs must have the same device and dtype");
}
void check(hipError_t status) {
  TORCH_CHECK(status == hipSuccess, "HIP fusion launch failed: ", hipGetErrorString(status));
}
RopeLayout layout(const torch::Tensor& x) {
  TORCH_CHECK(x.dim() == 4 && x.stride(3) == 1 && x.size(3) > 0 && x.size(3) % 2 == 0,
              "RoPE inputs must be [B,H,S,D] with an even contiguous last dimension");
  return {x.size(0), x.size(1), x.size(2), x.size(3), x.stride(0), x.stride(1), x.stride(2)};
}
}
bool enabled() {
  static const bool value = [] {
    const char* option = std::getenv("SMARTLLM_HIP_FUSION");
    return !option || std::strcmp(option, "0") != 0;
  }();
  return value;
}
torch::Tensor rms_norm(const torch::Tensor& input, const torch::Tensor& weight, float eps) {
  const auto type = dtype(input);
  compatible(input, weight);
  TORCH_CHECK(input.dim() > 0 && weight.dim() == 1 && weight.numel() > 0 && input.size(-1) == weight.numel(),
              "RMSNorm input/weight shape mismatch");
  const c10::DeviceGuard guard(input.device());
  const auto x = input.contiguous(), w = weight.contiguous();
  auto output = torch::empty(input.sizes(), input.options());
  check(launch_rms(x.data_ptr(), nullptr, w.data_ptr(), output.data_ptr(), nullptr,
                  x.numel() / w.numel(), w.numel(), eps, type,
                  c10::cuda::getCurrentCUDAStream(input.device().index()).stream()));
  return output;
}
std::pair<torch::Tensor, torch::Tensor> add_rms_norm(
    const torch::Tensor& input, const torch::Tensor& residual, const torch::Tensor& weight, float eps) {
  const auto type = dtype(input);
  compatible(input, residual); compatible(input, weight);
  TORCH_CHECK(input.dim() > 0 && input.sizes() == residual.sizes() && weight.dim() == 1 && weight.numel() > 0
              && input.size(-1) == weight.numel(), "Add/RMSNorm input shape mismatch");
  const c10::DeviceGuard guard(input.device());
  const auto x = input.contiguous(), r = residual.contiguous(), w = weight.contiguous();
  auto output = torch::empty(input.sizes(), input.options());
  auto residual_output = torch::empty(input.sizes(), input.options());
  check(launch_rms(x.data_ptr(), r.data_ptr(), w.data_ptr(), output.data_ptr(), residual_output.data_ptr(),
                  x.numel() / w.numel(), w.numel(), eps, type,
                  c10::cuda::getCurrentCUDAStream(input.device().index()).stream()));
  return {output, residual_output};
}
torch::Tensor swiglu(const torch::Tensor& input) {
  const auto type = dtype(input);
  TORCH_CHECK(input.dim() > 0 && input.size(-1) > 0 && input.size(-1) % 2 == 0,
              "SwiGLU input must have an even last dimension");
  const c10::DeviceGuard guard(input.device());
  const auto x = input.contiguous();
  auto shape = input.sizes().vec(); shape.back() /= 2;
  auto output = torch::empty(shape, input.options());
  check(launch_swiglu(x.data_ptr(), output.data_ptr(), output.numel() / shape.back(), shape.back(), type,
                     c10::cuda::getCurrentCUDAStream(input.device().index()).stream()));
  return output;
}
std::pair<torch::Tensor, torch::Tensor> rotary(const torch::Tensor& query, const torch::Tensor& key,
                                             const torch::Tensor& cos, const torch::Tensor& sin) {
  const auto type = dtype(query);
  compatible(query, key); compatible(query, cos); compatible(query, sin);
  const auto q = layout(query), k = layout(key);
  TORCH_CHECK(q.batch == k.batch && q.sequence == k.sequence && q.dim == k.dim, "RoPE Q/K shape mismatch");
  TORCH_CHECK(cos.dim() == 3 && cos.sizes() == sin.sizes() && (cos.size(0) == 1 || cos.size(0) == q.batch)
              && cos.size(1) == q.sequence && cos.size(2) == q.dim, "RoPE cos/sin shape mismatch");
  const c10::DeviceGuard guard(query.device());
  const auto c = cos.contiguous(), s = sin.contiguous();
  auto qo = torch::empty(query.sizes(), query.options()), ko = torch::empty(key.sizes(), key.options());
  check(launch_rope(query.data_ptr(), key.data_ptr(), c.data_ptr(), s.data_ptr(), qo.data_ptr(), ko.data_ptr(),
                   q, k, cos.size(0), type, c10::cuda::getCurrentCUDAStream(query.device().index()).stream()));
  return {qo, ko};
}
}
