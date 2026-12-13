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
}
