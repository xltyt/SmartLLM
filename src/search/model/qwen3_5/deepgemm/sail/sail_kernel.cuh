#pragma once
#include <algorithm>
#include <hggc_runtime.h>
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>

namespace smartllm {
template <typename Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sail_bf16_gemm(typename Kernel::Params params) {
  extern __shared__ char smem[];
  Kernel{}(params, smem);
}

// 这些投影的 K 都大于 2048，关闭 overlap，输出按 BF16 对齐存储。
template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages, bool Aligned, int Cache, bool Single>
hggcError_t launch(const void* a, const void* b, void* d, int m, int n, int k, int blocks, hggcStream_t stream) {
  using T = cutlass::bfloat16_t;
  using Tag = std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>;
  using Kernel = deep_gemm::BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages,
      true, false, Aligned, true, Tag, T, Cache, Single>;
  constexpr int bytes = 2 * std::max(BM * BN, Stages * (BM + BN) * BK);
  auto status = hggcFuncSetAttribute(sail_bf16_gemm<Kernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (status != hggcSuccess) return status;
  typename Kernel::Params args{static_cast<const T*>(a), static_cast<const T*>(b), static_cast<T*>(d),
      m, n, k, k, k, n, {uint32_t(m), uint32_t(n), uint32_t(k), nullptr}};
  sail_bf16_gemm<Kernel><<<blocks, Kernel::MaxThreadsPerBlock, bytes, stream>>>(args);
  return hggcGetLastError();
}
}  // namespace smartllm

#define SAIL_GEMM(NAME, ...) \
namespace smartllm { \
hggcError_t NAME(const void* a, const void* b, void* d, int m, int n, int k, int blocks, hggcStream_t stream) { \
  return launch<__VA_ARGS__>(a, b, d, m, n, k, blocks, stream); \
} \
}
