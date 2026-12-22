#include "sail_linear.h"
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <set>
#include <string_view>

namespace smartllm {
using Launch = hggcError_t(const void*, const void*, void*, int, int, int, int, hggcStream_t);
struct Plan { int n, k, last_m, blocks; Launch* launch; };
#include "sail_plans.inc"

std::optional<torch::Tensor> try_sail_bf16_linear(const torch::Tensor& input, const torch::Tensor& weight) {
  const auto n = weight.dim() == 2 ? weight.size(0) : 0;
  const auto k = input.dim() ? input.size(-1) : 0;
  const auto m = k ? input.numel() / k : 0;
  auto fallback = [&](const char* reason) {
    // 每个推理线程按原因和矩阵形状去重，限制可变长度请求产生的日志量。
    static thread_local std::set<std::tuple<std::string_view, int64_t, int64_t, int64_t>> warned;
    if (warned.size() < 32 && warned.emplace(reason, m, n, k).second) {
      TORCH_WARN("DeepGEMM fallback to torch::linear: ", reason, ", M=", m, ", N=", n, ", K=", k,
                 ", dtype=", input.scalar_type(), ", device=", input.device());
    }
    return std::nullopt;
  };
  if (input.dim() < 2 || weight.dim() != 2 || k != weight.size(1) || !m || !n)
    return fallback("unsupported shape");
  if (!input.is_cuda() || input.device() != weight.device()) return fallback("requires the same PPU");
  if (input.scalar_type() != torch::kBFloat16 || weight.scalar_type() != torch::kBFloat16)
    return fallback("requires BF16");
  if (!input.is_contiguous() || !weight.is_contiguous()) return fallback("non-contiguous tensor");
  if ((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(weight.data_ptr())) & 15)
    return fallback("requires 16-byte alignment");
  const auto* prop = at::cuda::getDeviceProperties(input.get_device());
  if (prop->major != 8 || prop->minor != 9 || prop->multiProcessorCount != 39)
    return fallback("requires SM 8.9 and 39 CUs");

  for (const auto& plan : plans) {
    if (n != plan.n || k != plan.k || m > plan.last_m) continue;
    const c10::cuda::CUDAGuard guard(input.device());
    auto shape = input.sizes().vec();
    shape.back() = n;
    auto out = torch::empty(shape, input.options());
    auto stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();
    C10_CUDA_CHECK(plan.launch(input.data_ptr(), weight.data_ptr(), out.data_ptr(), m, n, k, plan.blocks, stream));
    return out;
  }
  return fallback("no precompiled kernel for this shape");
}
}  // namespace smartllm
