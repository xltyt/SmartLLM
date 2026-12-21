#include "qwen3_5_utils.h"
#include <c10/core/DeviceGuard.h>
#if USE_HIP
#include <hip/hip_runtime.h>
#include <hipcub/block/block_reduce.hpp>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
namespace block_ops = hipcub;
#elif USE_SAIL
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
namespace block_ops = cub;
#endif

// 一行一个 block。残差按模型精度写回，归约和 (1 + weight) 用 FP32。
template <typename T>
static __global__ void qwen35_rms_kernel(
    const T* x, const T* weight, const T* skip, T* sum, T* out, int width, float eps) {
  using Reduce = block_ops::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv_rms;
  const int64_t base = int64_t(blockIdx.x) * width;
  float acc = 0;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    T v = x[base + j];
    if (skip) {
      v = static_cast<T>(float(v) + float(skip[base + j]));
      sum[base + j] = v;
    }
    acc += float(v) * float(v);
  }
  const float total = Reduce(storage).Sum(acc);
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / width + eps);
  __syncthreads();
  const T* input = skip ? sum : x;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    out[base + j] = static_cast<T>(float(input[base + j]) * inv_rms * (1.0f + float(weight[j])));
  }
}

torch::Tensor gpu_rms_norm(const torch::Tensor& x, const torch::Tensor& weight,
                           float eps, torch::Tensor* residual) {
  TORCH_CHECK(x.is_cuda(), "RMSNorm requires a GPU tensor");
  const c10::DeviceGuard guard(x.device());
  const int width = x.size(-1);
  TORCH_CHECK(width > 0 && weight.numel() == width && weight.is_contiguous() &&
              weight.device() == x.device() && weight.scalar_type() == x.scalar_type(),
              "Invalid Qwen3.5 RMSNorm weight");
  TORCH_CHECK(!residual || (residual->sizes() == x.sizes() && residual->device() == x.device() &&
              residual->scalar_type() == x.scalar_type()), "Invalid Qwen3.5 residual");
  auto input = x.contiguous();
  auto output = torch::empty_like(input);
  auto skip = residual ? residual->contiguous() : torch::Tensor();
  auto sum = residual ? torch::empty_like(input) : torch::Tensor();
#if USE_HIP
  auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
#elif USE_SAIL
  auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
#endif
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "qwen35_rms_norm", [&] {
    qwen35_rms_kernel<scalar_t><<<input.numel() / width, 256, 0, stream>>>(
      input.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
      residual ? skip.data_ptr<scalar_t>() : nullptr, residual ? sum.data_ptr<scalar_t>() : nullptr,
      output.data_ptr<scalar_t>(), width, eps);
  });
#if USE_HIP && defined(C10_HIP_KERNEL_LAUNCH_CHECK)
  C10_HIP_KERNEL_LAUNCH_CHECK();
#else
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  if (residual) *residual = sum;
  return output;
}
