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

#if USE_SAIL
// GDN RMSNormGated 融合前，以下 Torch 实现仍用于 Qwen35RMSNormGated::forward 的回退路径（4a2d19a）
// auto x_f32 = x.to(torch::kFloat32);
// auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
// auto scaled = _weight * normed.to(x.scalar_type());
// return (scaled * torch::silu(gate.to(torch::kFloat32))).to(x.scalar_type());
// 每个 warp 处理一个 128 维的 V 头。Z 是 QKVZ 的切片，跨 token 保留原始步长。
template <typename T>
static __global__ void qwen35_rms_gated_kernel(
    const T* x, const T* gate, const T* weight, T* out, float eps,
    int64_t batch_stride, int64_t token_stride, int64_t head_stride) {
  const int col = threadIdx.x * 4;
  const int64_t row = (int64_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t base = row * 128 + col;
  const int64_t z_base = blockIdx.z * batch_stride + blockIdx.y * token_stride + blockIdx.x * head_stride + col;
  float v[4], sum = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = float(x[base + i]);
    sum += v[i] * v[i];
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + eps);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    // 对齐原路径的两次舍入。GDN 直接乘 weight，不加 1。
    const T normed = static_cast<T>(v[i] * inv_rms);
    const T scaled = static_cast<T>(float(normed) * float(weight[col + i]));
    const float z = float(gate[z_base + i]);
    out[base + i] = static_cast<T>(float(scaled) * (z / (1.f + expf(-z))));
  }
}

torch::Tensor gpu_rms_norm_gated(const torch::Tensor& x, const torch::Tensor& gate,
                                 const torch::Tensor& weight, float eps) {
  TORCH_CHECK(weight.numel() == 128 && weight.is_contiguous() && weight.device() == x.device(),
              "Invalid Qwen3.5 RMSNormGated weight");
  const c10::DeviceGuard guard(x.device());
  auto output = torch::empty_like(x);
  const dim3 grid(x.size(2), x.size(1), x.size(0));
  auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "qwen35_rms_norm_gated", [&] {
    qwen35_rms_gated_kernel<scalar_t><<<grid, 32, 0, stream>>>(
      x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
      output.data_ptr<scalar_t>(), eps, gate.stride(0), gate.stride(1), gate.stride(2));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

// 每行按 [gate, up] 排列，每个线程读写 8 个相邻的 BF16 / FP16 元素。
template <typename T>
struct alignas(16) SiluVec {
  T data[8];
};

template <typename T>
static __global__ void qwen35_silu_and_mul_kernel(
    const SiluVec<T>* gate_up, SiluVec<T>* out, int width) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const int64_t row = int64_t(blockIdx.y) * width;
  auto gate = gate_up[2 * row + col];
  const auto up = gate_up[2 * row + width + col];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = float(gate.data[i]);
    // 保留 torch::silu 的中间舍入，再乘 up。
    const T silu = static_cast<T>(v / (1.f + expf(-v)));
    gate.data[i] = static_cast<T>(float(silu) * float(up.data[i]));
  }
  out[row + col] = gate;
}

torch::Tensor gpu_silu_and_mul(const torch::Tensor& gate_up) {
  const c10::DeviceGuard guard(gate_up.device());
  auto shape = gate_up.sizes().vec();
  shape.back() /= 2;
  auto output = torch::empty(shape, gate_up.options());
  const int width = shape.back() / 8;
  const dim3 grid((width + 127) / 128, gate_up.numel() / gate_up.size(-1));
  auto stream = c10::cuda::getCurrentCUDAStream(gate_up.get_device()).stream();
  AT_DISPATCH_REDUCED_FLOATING_TYPES(gate_up.scalar_type(), "qwen35_silu_and_mul", [&] {
    qwen35_silu_and_mul_kernel<scalar_t><<<grid, 128, 0, stream>>>(
      reinterpret_cast<const SiluVec<scalar_t>*>(gate_up.data_ptr<scalar_t>()),
      reinterpret_cast<SiluVec<scalar_t>*>(output.data_ptr<scalar_t>()), width);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
#endif
