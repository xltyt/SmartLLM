#include "qwen3_5_utils.h"
#include <c10/core/DeviceGuard.h>
#include <climits>
#if USE_HIP
#include <hip/hip_runtime.h>
#include <hipcub/block/block_reduce.hpp>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
namespace block_ops = hipcub;
#elif USE_SAIL
// #include <cuda_runtime.h>
#include <hggc_runtime.h>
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

// 5120 维 Add + RMSNorm：每线程保留 20 个已舍入的残差和，归一化时无需再读 sum。
template <typename T>
static __global__ void qwen35_add_rms_5120_kernel(
    const T* __restrict__ x, const T* __restrict__ weight, const T* __restrict__ skip,
    T* __restrict__ sum, T* __restrict__ out, float eps) {
  using Reduce = block_ops::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv_rms;
  const int64_t base = int64_t(blockIdx.x) * 5120 + threadIdx.x;
  float values[20], scales[20], acc = 0;
  #pragma unroll
  for (int i = 0; i < 20; ++i) {
    const auto j = base + i * 256;
    const T v = static_cast<T>(float(x[j]) + float(skip[j]));
    sum[j] = v;
    values[i] = float(v);
    scales[i] = 1.0f + float(weight[threadIdx.x + i * 256]);
    acc += values[i] * values[i];
  }
  const float total = Reduce(storage).Sum(acc);
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / 5120.f + eps);
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 20; ++i) {
    out[base + i * 256] = static_cast<T>(values[i] * inv_rms * scales[i]);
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
    if (residual && width == 5120 && sizeof(scalar_t) == 2) {
      qwen35_add_rms_5120_kernel<scalar_t><<<input.numel() / width, 256, 0, stream>>>(
        input.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), skip.data_ptr<scalar_t>(),
        sum.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), eps);
      return;
    }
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

// 27B：每个 block 处理一个 token 的一个头。Q 头顺便提取 Gate，K 头同时写入 V。
template <typename T>
static __global__ void qwen35_qk_rope_kernel(
    const T* qkv, const T* qw, const T* kw, float eps, const T* cos, const T* sin,
    const int64_t* positions, int64_t pos_stride, int seq, bool shared_rope,
    int64_t length, int64_t head_stride, T* query, T* gate, T* key, T* value) {
  using Reduce = block_ops::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv_rms, rot[64];
  const int64_t batch = blockIdx.z, token = blockIdx.x;
  const int64_t row = batch * seq + token;
  const int h = blockIdx.y, d = threadIdx.x;
  const bool is_q = h < 24;
  const int64_t src = row * 14336 + (is_q ? h * 512 : 12288 + (h - 24) * 256) + d;
  const float x = float(qkv[src]);
  const float scale = 1.f + float((is_q ? qw : kw)[d]);
  const float total = Reduce(storage).Sum(x * x);
  if (d == 0) inv_rms = rsqrtf(total / 256.f + eps);
  __syncthreads();
  T y = static_cast<T>(x * inv_rms * scale);
  if (d < 64) rot[d] = float(y);
  __syncthreads();
  if (d < 64) {
    // NeoX 配对 0↔32 … 31↔63，保留原 Torch 两次乘法各自的舍入。
    const int64_t i = (shared_rope ? token : row) * 64 + d;
    const T a = static_cast<T>(rot[d] * float(cos[i]));
    const T b = static_cast<T>((d < 32 ? -rot[d + 32] : rot[d - 32]) * float(sin[i]));
    y = static_cast<T>(float(a) + float(b));
  }
  if (is_q) {
    // 与原路径的 cat 保持相同的 [B,H,S,D] 布局，Gate 按 [B,S,H*D] 写出。
    query[((batch * 24 + h) * seq + token) * 256 + d] = y;
    gate[(row * 24 + h) * 256 + d] = qkv[src + 256];
  } else {
    // Prefill 追加到有效前缀末尾。Graph 回放时从设备读取每行本次的写入位置。
    const int64_t pos = positions ? positions[batch * pos_stride] : length - seq + token;
    if (pos < 0 || pos >= length) return;
    const int64_t dst = (batch * 4 + h - 24) * head_stride + pos * 256 + d;
    key[dst] = y;
    value[dst] = qkv[src + 1024];
  }
}

std::pair<torch::Tensor, torch::Tensor> gpu_qk_rmsnorm_rope_gate_cache(
    const torch::Tensor& qkv, const torch::Tensor& qw, const torch::Tensor& kw, float eps,
    const torch::Tensor& cos, const torch::Tensor& sin, const torch::Tensor& positions,
    torch::Tensor& key, torch::Tensor& value) {
  if (!qkv.is_cuda() || qkv.dim() != 3 || qkv.size(2) != 14336 || !qkv.is_contiguous() ||
      (qkv.scalar_type() != torch::kBFloat16 && qkv.scalar_type() != torch::kHalf)) return {};
  const auto batch = qkv.size(0), seq = qkv.size(1);
  auto matches = [&](const torch::Tensor& t) {
    return t.device() == qkv.device() && t.scalar_type() == qkv.scalar_type();
  };
  if (batch < 1 || batch > 65535 || seq < 1 || seq > INT_MAX || qw.numel() != 256 || kw.numel() != 256 ||
      cos.dim() != 3 || (cos.size(0) != 1 && cos.size(0) != batch) || cos.size(1) != seq ||
      cos.size(2) != 64 || sin.sizes() != cos.sizes()) return {};
  for (const auto* t : {&qw, &kw, &cos, &sin}) {
    if (!matches(*t) || !t->is_contiguous()) return {};
  }
  if (!matches(key) || !matches(value) || key.dim() != 4 || key.size(0) != batch ||
      key.size(1) != 4 || key.size(2) < seq || key.size(3) != 256 || key.stride(3) != 1 ||
      key.stride(2) != 256 || key.stride(1) < key.size(2) * 256 || key.stride(0) != 4 * key.stride(1) ||
      value.sizes() != key.sizes() || value.strides() != key.strides()) return {};
  if (positions.defined() && (seq != 1 || positions.dim() != 1 || positions.device() != qkv.device() ||
      positions.scalar_type() != torch::kInt64 || (positions.numel() != 1 && positions.numel() != batch))) return {};
  const c10::DeviceGuard guard(qkv.device());
  auto query = torch::empty({batch, 24, seq, 256}, qkv.options());
  auto gate = torch::empty({batch, seq, 6144}, qkv.options());
#if USE_HIP
  auto stream = c10::hip::getCurrentHIPStream(qkv.get_device()).stream();
#else
  auto stream = c10::cuda::getCurrentCUDAStream(qkv.get_device()).stream();
#endif
  const dim3 grid(seq, 28, batch);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(qkv.scalar_type(), "qwen35_qk_rope", [&] {
    qwen35_qk_rope_kernel<scalar_t><<<grid, 256, 0, stream>>>(
      qkv.data_ptr<scalar_t>(), qw.data_ptr<scalar_t>(), kw.data_ptr<scalar_t>(), eps,
      cos.data_ptr<scalar_t>(), sin.data_ptr<scalar_t>(),
      positions.defined() ? positions.data_ptr<int64_t>() : nullptr,
      positions.defined() && positions.numel() > 1 ? positions.stride(0) : 0,
      seq, cos.size(0) == 1, key.size(2), key.stride(1), query.data_ptr<scalar_t>(),
      gate.data_ptr<scalar_t>(), key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>());
  });
#if USE_HIP && defined(C10_HIP_KERNEL_LAUNCH_CHECK)
  C10_HIP_KERNEL_LAUNCH_CHECK();
#else
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  return {query, gate};
}

// GDN RMSNormGated 融合前，以下 Torch 实现仍用于 Qwen35RMSNormGated::forward 的回退路径（4a2d19a）
// auto x_f32 = x.to(torch::kFloat32);
// auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
// auto scaled = _weight * normed.to(x.scalar_type());
// return (scaled * torch::silu(gate.to(torch::kFloat32))).to(x.scalar_type());
// 每组 32 个线程处理一个 128 维的 V 头。Z 是 QKVZ 的切片，跨 token 保留原始步长。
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
#if USE_HIP
  // MI355X 只用低 32 个 lane，按 ATen ROCm 的升序步长归约。
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    sum += __shfl_down_sync(0xffffffffULL, sum, offset, 32);
  }
  // 与 ATen 的 rsqrt_wrapper 一致，避免 rsqrtf 的尾数差异影响 BF16 舍入。
  const float inv_rms = ::rsqrt(__shfl_sync(0xffffffffULL, sum, 0, 32) / 128.f + eps);
#else
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + eps);
#endif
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
#if USE_HIP
  auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
#else
  auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
#endif
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "qwen35_rms_norm_gated", [&] {
    qwen35_rms_gated_kernel<scalar_t><<<grid, 32, 0, stream>>>(
      x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
      output.data_ptr<scalar_t>(), eps, gate.stride(0), gate.stride(1), gate.stride(2));
  });
#if USE_HIP && defined(C10_HIP_KERNEL_LAUNCH_CHECK)
  C10_HIP_KERNEL_LAUNCH_CHECK();
#else
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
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
#if USE_HIP
  auto stream = c10::hip::getCurrentHIPStream(gate_up.get_device()).stream();
#else
  auto stream = c10::cuda::getCurrentCUDAStream(gate_up.get_device()).stream();
#endif
  AT_DISPATCH_REDUCED_FLOATING_TYPES(gate_up.scalar_type(), "qwen35_silu_and_mul", [&] {
    qwen35_silu_and_mul_kernel<scalar_t><<<grid, 128, 0, stream>>>(
      reinterpret_cast<const SiluVec<scalar_t>*>(gate_up.data_ptr<scalar_t>()),
      reinterpret_cast<SiluVec<scalar_t>*>(output.data_ptr<scalar_t>()), width);
  });
#if USE_HIP && defined(C10_HIP_KERNEL_LAUNCH_CHECK)
  C10_HIP_KERNEL_LAUNCH_CHECK();
#else
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  return output;
}

// 一个线程沿时间轴滑动一个通道。只有首块读写历史，后续块从本次输入取前三项。
template <typename T, int Tile>
static __global__ void qwen35_causal_conv1d_kernel(
    const T* x, const T* weight, T* state, const int64_t* lengths,
    T* q, T* k, T* v, int channels, int key_dim, int seq_len,
    int64_t batch_stride, int64_t token_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int b = blockIdx.z;
  const int start = blockIdx.y * Tile;
  const T* input = x + b * batch_stride + c;
  T* cache = state + (int64_t(b) * channels + c) * 4;
  const T* w = weight + c * 4;
  const float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);
  float p0 = start == 0 ? float(cache[1]) : float(input[(start - 3) * token_stride]);
  float p1 = start == 0 ? float(cache[2]) : float(input[(start - 2) * token_stride]);
  float p2 = start == 0 ? float(cache[3]) : float(input[(start - 1) * token_stride]);

  // 按 [B, S, C] 分别写出连续 Q、K、V，避免 PLA / AITER 入口再做三次 contiguous。
  const int width = c < 2 * key_dim ? key_dim : channels - 2 * key_dim;
  T* out = c < key_dim ? q + c : (c < 2 * key_dim ? k + (c - key_dim) : v + (c - 2 * key_dim));
  out += (int64_t(b) * seq_len + start) * width;
  #pragma unroll
  for (int i = 0; i < Tile; ++i) {
    if (start + i >= seq_len) break;
    const float cur = float(input[(start + i) * token_stride]);
    // 先按卷积输出精度舍入，再用 FP32 计算 SiLU。
    const float y = float(static_cast<T>(p0 * w0 + p1 * w1 + p2 * w2 + cur * w3));
    out[i * width] = static_cast<T>(y / (1.f + expf(-y)));
    p0 = p1;
    p1 = p2;
    p2 = cur;
  }
  if (start == 0) {
    // 保留最后四个有效的卷积前输入。短序列从旧窗口左移，右侧 padding 不写入缓存。
    const int length = lengths ? int(lengths[b]) : seq_len;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = length - 4 + j;
      cache[j] = t < 0 ? cache[t + 4] : input[t * token_stride];
    }
  }
}

std::vector<torch::Tensor> gpu_causal_conv1d_qkv(
    const torch::Tensor& x, const torch::Tensor& weight, torch::Tensor& state,
    int key_dim, const std::optional<torch::Tensor>& padding_mask) {
  const c10::DeviceGuard guard(x.device());
  const int batch = x.size(0), seq_len = x.size(1), channels = x.size(2);
  TORCH_CHECK(weight.sizes() == torch::IntArrayRef({channels, 1, 4}) && weight.is_contiguous() &&
              weight.device() == x.device() && weight.scalar_type() == x.scalar_type(),
              "Invalid GDN convolution weight");
  TORCH_CHECK(state.sizes() == torch::IntArrayRef({batch, channels, 4}) &&
              state.device() == x.device() && state.scalar_type() == x.scalar_type(),
              "Invalid GDN convolution state");
  torch::Tensor lengths;
  if (padding_mask) {
    TORCH_CHECK(padding_mask->sizes() == torch::IntArrayRef({batch, seq_len}) &&
                padding_mask->device() == x.device(), "Invalid GDN padding mask");
    lengths = padding_mask->sum(1, false, torch::kInt64);
  }
  auto q = torch::empty({batch, seq_len, key_dim}, x.options());
  auto k = torch::empty_like(q);
  auto v = torch::empty({batch, seq_len, channels - 2 * key_dim}, x.options());
#if USE_HIP
  auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
#else
  auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
#endif
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "qwen35_causal_conv1d", [&] {
    auto launch = [&]<int Tile>() {
      const dim3 grid((channels + 127) / 128, (seq_len + Tile - 1) / Tile, batch);
      qwen35_causal_conv1d_kernel<scalar_t, Tile><<<grid, 128, 0, stream>>>(
        x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), state.data_ptr<scalar_t>(),
        lengths.defined() ? lengths.data_ptr<int64_t>() : nullptr,
        q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(),
        channels, key_dim, seq_len, x.stride(0), x.stride(1));
    };
    if (seq_len == 1) launch.template operator()<1>();
    else launch.template operator()<16>();
  });
#if USE_HIP && defined(C10_HIP_KERNEL_LAUNCH_CHECK)
  C10_HIP_KERNEL_LAUNCH_CHECK();
#else
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  return {q, k, v};
}
