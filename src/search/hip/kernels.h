#pragma once
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace smartllm::hip_ops {
enum class DType { Float32, BFloat16 };
struct RopeLayout {
  int64_t batch, heads, sequence, dim;
  int64_t batch_stride, head_stride, sequence_stride;
};
hipError_t launch_rms(const void* input, const void* residual, const void* weight,
                      void* output, void* residual_output, int64_t rows,
                      int64_t columns, float eps, DType dtype, hipStream_t stream);
hipError_t launch_swiglu(const void* input, void* output, int64_t rows,
                         int64_t columns, DType dtype, hipStream_t stream);
hipError_t launch_rope(const void* query, const void* key, const void* cos,
                       const void* sin, void* query_output, void* key_output,
                       RopeLayout query_layout, RopeLayout key_layout,
                       int64_t cos_batch, DType dtype, hipStream_t stream);
hipError_t launch_decode_attention(const void* query, const void* key, const void* value,
    const int64_t* positions, int64_t position_count, void* output, float* partials,
    RopeLayout q, RopeLayout k, RopeLayout v, float scale, DType dtype, hipStream_t stream);
}
