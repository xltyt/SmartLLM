#include "kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

namespace smartllm::hip_ops {
namespace {
__device__ float warp_sum(float value) {
  for (int offset = warpSize / 2; offset; offset /= 2)
    value += __shfl_down(value, offset);
  return value;
}

template <typename T, bool Add>
__global__ void rms_kernel(const T* input, const T* residual, const T* weight,
                          T* output, T* residual_output, int64_t columns, float eps) {
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __shared__ float sums[8];
  __shared__ float inverse;
  float sum = 0;
  for (int64_t col = threadIdx.x; col < columns; col += blockDim.x) {
    const int64_t index = row * columns + col;
    T value = input[index];
    // Preserve BF16 residual-add rounding before calculating the norm.
    if constexpr (Add) value = T(float(value) + float(residual[index]));
    const float x = float(value);
    sum += x * x;
  }
  sum = warp_sum(sum);
  if (lane == 0) sums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = threadIdx.x < blockDim.x / warpSize ? sums[lane] : 0;
    sum = warp_sum(sum);
    if (lane == 0) inverse = rsqrtf(sum / float(columns) + eps);
  }
  __syncthreads();
  for (int64_t col = threadIdx.x; col < columns; col += blockDim.x) {
    const int64_t index = row * columns + col;
    T value = input[index];
    if constexpr (Add) {
      value = T(float(value) + float(residual[index]));
      residual_output[index] = value;
    }
    // HF rounds the normalized value to the input dtype before weight mul.
    const T normalized = T(float(value) * inverse);
    output[index] = T(float(normalized) * float(weight[col]));
  }
}

template <typename T>
__global__ void swiglu_kernel(const T* input, T* output, int64_t count, int64_t columns) {
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = index / columns, col = index % columns;
    const float gate = float(input[row * columns * 2 + col]);
    const T activated = T(gate / (1.0f + expf(-gate)));
    output[index] = T(float(activated) * float(input[row * columns * 2 + columns + col]));
  }
}

template <typename T>
__device__ T rotate_value(const T* input, const T* cos, const T* sin,
                         int64_t index, RopeLayout layout, int64_t cos_batch) {
  const int64_t col = index % layout.dim;
  const int64_t sequence = (index / layout.dim) % layout.sequence;
  const int64_t head = (index / (layout.dim * layout.sequence)) % layout.heads;
  const int64_t batch = index / (layout.dim * layout.sequence * layout.heads);
  const int64_t base = batch * layout.batch_stride + head * layout.head_stride
                     + sequence * layout.sequence_stride;
  const int64_t half = layout.dim / 2;
  const float rotated = col < half ? -float(input[base + col + half])
                                  : float(input[base + col - half]);
  const int64_t position = ((cos_batch == 1 ? 0 : batch) * layout.sequence + sequence) * layout.dim + col;
  const T left = T(float(input[base + col]) * float(cos[position]));
  const T right = T(rotated * float(sin[position]));
  return T(float(left) + float(right));
}

template <typename T>
__global__ void rope_kernel(const T* query, const T* key, const T* cos, const T* sin,
                           T* query_output, T* key_output, RopeLayout q, RopeLayout k,
                           int64_t cos_batch, int64_t q_count, int64_t total) {
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += int64_t(gridDim.x) * blockDim.x) {
    if (index < q_count) query_output[index] = rotate_value(query, cos, sin, index, q, cos_batch);
    else key_output[index - q_count] = rotate_value(key, cos, sin, index - q_count, k, cos_batch);
  }
}

// Split the key prefix into fixed-size tiles. Positions remain on device so
// graph replay can change every row's effective length without a host readback.
__device__ float warp_max(float value) {
  for (int offset = warpSize / 2; offset; offset /= 2)
    value = fmaxf(value, __shfl_down(value, offset));
  return value;
}
template <bool Maximum>
__device__ float block_reduce(float value, float* shared) {
  const int lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
  value = Maximum ? warp_max(value) : warp_sum(value);
  if (!lane) shared[warp] = value;
  __syncthreads();
  if (!warp) {
    value = lane < blockDim.x / warpSize ? shared[lane] : (Maximum ? -INFINITY : 0.f);
    value = Maximum ? warp_max(value) : warp_sum(value);
    if (!lane) shared[0] = value;
  }
  __syncthreads();
  value = shared[0];
  __syncthreads();
  return value;
}

template <typename T, int D>
__global__ void decode_attention_partial(const T* query, const T* key, const T* value,
    const int64_t* positions, int64_t position_count, float* partials,
    RopeLayout q, RopeLayout k, RopeLayout v, float scale, int parts) {
  constexpr int Tile = 128, Group = 16;
  const int batch = blockIdx.y, head = blockIdx.x, part = blockIdx.z;
  const int kv_head = head / (q.heads / k.heads);
  int64_t length = positions ? positions[position_count == 1 ? 0 : batch] + 1 : k.sequence;
  length = length < 0 ? 0 : (length > k.sequence ? k.sequence : length);
  float* out = partials + ((int64_t(batch) * q.heads + head) * parts + part) * (D + 2);
  if (int64_t(part) * Tile >= length) {
    if (threadIdx.x < D) out[threadIdx.x] = 0;
    if (!threadIdx.x) { out[D] = -INFINITY; out[D + 1] = 0; }
    return;
  }
  __shared__ float scores[Tile];
  __shared__ float reductions[8];
  const int lane = threadIdx.x % Group, group = threadIdx.x / Group;
  const T* qrow = query + batch * q.batch_stride + head * q.head_stride;
  const T* krow = key + batch * k.batch_stride + kv_head * k.head_stride;
  const T* vrow = value + batch * v.batch_stride + kv_head * v.head_stride;
  float qvalues[D / Group];
  #pragma unroll
  for (int d = 0; d < D / Group; ++d) qvalues[d] = float(qrow[lane + d * Group]);
  for (int token = group; token < Tile; token += 256 / Group) {
    const int64_t index = int64_t(part) * Tile + token;
    float dot = 0;
    if (index < length) {
      #pragma unroll
      for (int d = 0; d < D / Group; ++d)
        dot = fmaf(qvalues[d], float(krow[index * k.sequence_stride + lane + d * Group]), dot);
      #pragma unroll
      for (int offset = Group / 2; offset; offset /= 2) dot += __shfl_down(dot, offset, Group);
    }
    if (!lane) scores[token] = index < length ? dot * scale : -INFINITY;
  }
  __syncthreads();
  float maximum = threadIdx.x < Tile ? scores[threadIdx.x] : -INFINITY;
  maximum = block_reduce<true>(maximum, reductions);
  float weight = threadIdx.x < Tile ? expf(scores[threadIdx.x] - maximum) : 0;
  if (threadIdx.x < Tile) scores[threadIdx.x] = weight;
  float sum = block_reduce<false>(weight, reductions);
  if (!threadIdx.x) { out[D] = maximum; out[D + 1] = sum; }
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float numerator = 0;
    const int count = int(length - int64_t(part) * Tile < Tile ? length - int64_t(part) * Tile : Tile);
    for (int token = 0; token < count; ++token)
      numerator = fmaf(scores[token], float(vrow[(int64_t(part) * Tile + token) * v.sequence_stride + d]), numerator);
    out[d] = numerator;
  }
}

template <typename T, int D>
__global__ void decode_attention_merge(const float* partials, T* output, int heads, int parts) {
  const int row = blockIdx.x;
  const float* input = partials + int64_t(row) * parts * (D + 2);
  float maximum = -INFINITY;
  for (int p = 0; p < parts; ++p) maximum = fmaxf(maximum, input[p * (D + 2) + D]);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float numerator = 0, denominator = 0;
    for (int p = 0; p < parts; ++p) {
      const float sum = input[p * (D + 2) + D + 1];
      if (sum > 0) {
        const float factor = expf(input[p * (D + 2) + D] - maximum);
        numerator = fmaf(input[p * (D + 2) + d], factor, numerator);
        denominator = fmaf(sum, factor, denominator);
      }
    }
    output[int64_t(row) * D + d] = T(denominator > 0 ? numerator / denominator : 0);
  }
}

template <typename T, int D>
void decode_attention(const void* query, const void* key, const void* value,
    const int64_t* positions, int64_t position_count, void* output, float* partials,
    RopeLayout q, RopeLayout k, RopeLayout v, float scale, hipStream_t stream) {
  const int parts = (k.sequence + 127) / 128;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(decode_attention_partial<T, D>), dim3(q.heads, q.batch, parts),
      dim3(256), 0, stream, static_cast<const T*>(query), static_cast<const T*>(key),
      static_cast<const T*>(value), positions, position_count, partials, q, k, v, scale, parts);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(decode_attention_merge<T, D>), dim3(q.batch * q.heads),
      dim3(128), 0, stream, partials, static_cast<T*>(output), int(q.heads), parts);
}

template <typename T>
void rms(const void* x, const void* residual, const void* weight, void* out, void* residual_out,
         int64_t rows, int64_t columns, float eps, hipStream_t stream) {
  const int threads = columns <= 128 ? 128 : 256;
  if (residual)
    hipLaunchKernelGGL(HIP_KERNEL_NAME(rms_kernel<T, true>), dim3(rows), dim3(threads), 0, stream,
                      static_cast<const T*>(x), static_cast<const T*>(residual), static_cast<const T*>(weight),
                      static_cast<T*>(out), static_cast<T*>(residual_out), columns, eps);
  else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(rms_kernel<T, false>), dim3(rows), dim3(threads), 0, stream,
                      static_cast<const T*>(x), nullptr, static_cast<const T*>(weight), static_cast<T*>(out),
                      nullptr, columns, eps);
}
int blocks(int64_t count) { return int((count + 255) / 256 > 4096 ? 4096 : (count + 255) / 256); }
}

hipError_t launch_rms(const void* x, const void* residual, const void* weight, void* out,
                      void* residual_out, int64_t rows, int64_t columns, float eps,
                      DType dtype, hipStream_t stream) {
  if (!rows) return hipSuccess;
  if (dtype == DType::Float32) rms<float>(x, residual, weight, out, residual_out, rows, columns, eps, stream);
  else rms<hip_bfloat16>(x, residual, weight, out, residual_out, rows, columns, eps, stream);
  return hipGetLastError();
}
hipError_t launch_swiglu(const void* input, void* output, int64_t rows, int64_t columns,
                         DType dtype, hipStream_t stream) {
  if (!rows) return hipSuccess;
  const int64_t count = rows * columns;
  if (dtype == DType::Float32)
    hipLaunchKernelGGL(swiglu_kernel<float>, dim3(blocks(count)), dim3(256), 0, stream,
                      static_cast<const float*>(input), static_cast<float*>(output), count, columns);
  else
    hipLaunchKernelGGL(swiglu_kernel<hip_bfloat16>, dim3(blocks(count)), dim3(256), 0, stream,
                      static_cast<const hip_bfloat16*>(input), static_cast<hip_bfloat16*>(output), count, columns);
  return hipGetLastError();
}
hipError_t launch_rope(const void* query, const void* key, const void* cos, const void* sin,
                       void* query_output, void* key_output, RopeLayout q, RopeLayout k,
                       int64_t cos_batch, DType dtype, hipStream_t stream) {
  const int64_t q_count = q.batch * q.heads * q.sequence * q.dim;
  const int64_t total = q_count + k.batch * k.heads * k.sequence * k.dim;
  if (!total) return hipSuccess;
#define LAUNCH_ROPE(T) hipLaunchKernelGGL(rope_kernel<T>, dim3(blocks(total)), dim3(256), 0, stream, \
    static_cast<const T*>(query), static_cast<const T*>(key), static_cast<const T*>(cos), static_cast<const T*>(sin), \
    static_cast<T*>(query_output), static_cast<T*>(key_output), q, k, cos_batch, q_count, total)
  if (dtype == DType::Float32) { LAUNCH_ROPE(float); }
  else { LAUNCH_ROPE(hip_bfloat16); }
#undef LAUNCH_ROPE
  return hipGetLastError();
}
hipError_t launch_decode_attention(const void* query, const void* key, const void* value,
    const int64_t* positions, int64_t position_count, void* output, float* partials,
    RopeLayout q, RopeLayout k, RopeLayout v, float scale, DType dtype, hipStream_t stream) {
#define DECODE(T, D) decode_attention<T, D>(query, key, value, positions, position_count, output, partials, q, k, v, scale, stream)
#define DISPATCH(T) switch (q.dim) { case 64: DECODE(T, 64); break; case 128: DECODE(T, 128); break; case 256: DECODE(T, 256); break; default: return hipErrorInvalidValue; }
  if (dtype == DType::Float32) { DISPATCH(float); }
  else { DISPATCH(hip_bfloat16); }
#undef DISPATCH
#undef DECODE
  return hipGetLastError();
}

}
