#pragma once
#include <ATen/hip/detail/CublasLtUtils.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <torch/torch.h>
#include <string_view>

namespace smartllm {

// MI355X 离线实测。仅覆盖比默认算法更快的形状，其余保留 torch::linear。
inline int hip_bf16_solution(int64_t m, int64_t n, int64_t k) {
  if (m >= 6 && m <= 8 && k == 5120) {
    if (n == 16384 || n == 14336) return 18837;  // GDN QKVZ、Attention QKV
    if (n == 34816) return 18869;                // MLP Gate/Up
  }
  if (m >= 5 && m <= 8 && n == 5120 && k == 17408) return 18821;  // MLP Down
  if (m == 512 && n == 14336 && k == 5120) return 19424;
  if (m == 1536 && n == 34816 && k == 5120) return 19607;
  if (m == 3584 && n == 14336 && k == 5120) return 19620;
  if (m == 4096 && n == 5120 && (k == 6144 || k == 17408)) return 19612;
  return -1;
}

inline std::optional<torch::Tensor> try_hip_bf16_linear(const torch::Tensor& input, const torch::Tensor& weight) {
  if (input.dim() < 2 || weight.dim() != 2 || input.size(-1) != weight.size(1)) return std::nullopt;
  const auto n = weight.size(0), k = weight.size(1);
  const auto m = k ? input.numel() / k : 0;
  const int index = hip_bf16_solution(m, n, k);
  if (index < 0 || !input.is_cuda() || input.device() != weight.device() ||
      input.scalar_type() != torch::kBFloat16 || weight.scalar_type() != torch::kBFloat16 ||
      !input.is_contiguous() || !weight.is_contiguous() ||
      ((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(weight.data_ptr())) & 15))
    return std::nullopt;
  const auto* prop = at::cuda::getDeviceProperties(input.get_device());
  if (!std::string_view(prop->gcnArchName).starts_with("gfx950") ||
      std::string_view(prop->name).find("MI355X") == std::string_view::npos) return std::nullopt;

  const c10::DeviceGuard guard(input.device());
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  // Solution Index 只在同一个 hipBLASLt 构建中有效。
  static const bool compatible = [handle] {
    int version = 0;
    char revision[256] = {};
    return hipblasLtGetVersion(handle, &version) == HIPBLAS_STATUS_SUCCESS && version == 100500 &&
           hipblasLtGetGitRevision(handle, revision) == HIPBLAS_STATUS_SUCCESS &&
           std::string_view(revision) == "2d3b6e98";
  }();
  if (!compatible) return std::nullopt;

  // 按列主序计算 Yᵀ = W × Xᵀ，直接复用行主序的 W[N,K] 和 X[M,K]。
  using namespace at::cuda::blas::detail;
  CuBlasLtMatmulDescriptor op(HIPBLAS_COMPUTE_32F, HIP_R_32F);
  op.setAttribute(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T);
  CuBlasLtMatrixLayout a(HIP_R_16BF, k, n, k), b(HIP_R_16BF, k, m, k), c(HIP_R_16BF, n, m, n);
  std::vector<int> indices{index};
  std::vector<hipblasLtMatmulHeuristicResult_t> results;
  if (hipblaslt_ext::getAlgosFromIndex(handle, indices, results) != HIPBLAS_STATUS_SUCCESS ||
      results.size() != 1) return std::nullopt;
  auto& algo = results.front().algo;
  const float alpha = 1, beta = 0;
  size_t bytes = 0;
  if (hipblaslt_ext::matmulIsAlgoSupported(handle, op.descriptor(), &alpha, a.descriptor(), b.descriptor(),
        &beta, c.descriptor(), c.descriptor(), algo, bytes) != HIPBLAS_STATUS_SUCCESS ||
      bytes > at::cuda::getCUDABlasLtWorkspaceSize()) return std::nullopt;

  auto shape = input.sizes().vec();
  shape.back() = n;
  auto out = torch::empty(shape, input.options());
  auto workspace = bytes ? at::cuda::allocateCUDABlasWorkspace(bytes) : at::DataPtr{};
  auto stream = c10::hip::getCurrentHIPStream().stream();
  TORCH_CUDABLAS_CHECK(hipblasLtMatmul(handle, op.descriptor(), &alpha, weight.data_ptr(), a.descriptor(),
    input.data_ptr(), b.descriptor(), &beta, out.data_ptr(), c.descriptor(), out.data_ptr(), c.descriptor(),
    &algo, workspace.get(), bytes, stream));
  return out;
}
}  // namespace smartllm
