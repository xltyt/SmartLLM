#include "qwen3_5_utils.h"
#include <cmath>
#if USE_SAIL_PLA
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// PLA v1.1.0 native ABI (flashqla/host/torch_extension_cute.cc and
// decode/v-last/fused_sigmoid_gating_v_last.cpp). No Python calls during inference.
void launch_chunk_local_cumsum_qk_norm_cute(
  const float*, const int*, const int*, float*, const void*, const void*, void*, void*,
  // int, int, int, int, int, cudaStream_t);
  int, int, int, int, int, hggcStream_t);
void launch_kkt_solve_cute(
  const void*, const float*, void*, const int*, const int*,
  // int, int, int, int, int, int, int, int, cudaStream_t);
  int, int, int, int, int, int, int, int, hggcStream_t);
void launch_fused_fwd_cp_cute(
  void*, const void*, const void*, const void*, const void*, const float*, const float*,
  const void*, void*, void*, const void*, bool, const int*, const int*, const int*, const int*,
  // const int*, const signed char*, int, int, int, int, int, float, int, int64_t, int, int, int, cudaStream_t);
  const int*, const signed char*, int, int, int, int, int, float, int, int64_t, int, int, int, hggcStream_t);
at::Tensor fused_sigmoid_gating_delta_rule_forward(
  const at::Tensor&, const at::Tensor&, const at::Tensor&, float, float,
  const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
  at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&,
  float, int, int, int, int, int, int, bool, bool, bool);

torch::Tensor gpu_gdn_decode(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& A_log,
  const torch::Tensor& dt_bias, torch::Tensor& state) {
  const c10::cuda::CUDAGuard guard(q.device());
  // state 已按 first_slot 截取。索引从 0 开始，Graph 回放时始终指向原缓存。
  auto slots = torch::arange(q.size(0), q.options().dtype(torch::kInt32));
  auto out = torch::empty(v.sizes(), v.options());
  fused_sigmoid_gating_delta_rule_forward(
    A_log, a, dt_bias, 1.f, 20.f, q.contiguous(), k.contiguous(), v.contiguous(), b,
    state, out, slots, {}, 1.f / std::sqrt(float(q.size(3))),
    1, q.size(0), q.size(2), v.size(2), q.size(3), v.size(3), true, true, false);
  return out;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> gpu_gdn_prefill(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& g, const torch::Tensor& beta,
  const std::optional<torch::Tensor>& initial_state, bool output_final_state) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int device = q.get_device();
  const auto* properties = at::cuda::getDeviceProperties(device);
  const int arch = properties->major * 10 + properties->minor;
  const int cu = properties->multiProcessorCount;
  const auto stream = c10::cuda::getCurrentCUDAStream(device).stream();
  const int dtype = q.scalar_type() == torch::kBFloat16 ? 1 : 0;
  const int batch = q.size(0), length = q.size(1), heads = v.size(2), groups = q.size(2);
  TORCH_CHECK(batch > 0 && length > 0 && heads == 48 && groups == 16 &&
              q.size(3) == 128 && v.size(3) == 128 && q.sizes() == k.sizes() &&
              v.size(0) == batch && v.size(1) == length && g.sizes() == beta.sizes() &&
              g.sizes() == v.sizes().slice(0, 3), "Invalid Qwen3.8-27B FlashQLA shape");
  TORCH_CHECK(g.is_contiguous() && q.scalar_type() == k.scalar_type() &&
              q.scalar_type() == v.scalar_type() && (dtype || q.scalar_type() == torch::kHalf),
              "FlashQLA requires contiguous log gates and matching BF16 or FP16 Q/K/V");
  const int tokens = batch * length;
  constexpr int chunk = 32;
  const int chunks_per_row = (length + chunk - 1) / chunk;
  const int chunks = batch * chunks_per_row;

  // 每行独立分块，右侧 padding 已由上层设置 g=0、beta=0，递推状态保持不变。
  auto indices = q.options().dtype(torch::kInt32);
  auto offsets = torch::arange(0, tokens + 1, length, indices);
  auto ids = torch::arange(chunks, indices);
  auto map = torch::stack({torch::floor_divide(ids, chunks_per_row), ids.remainder(chunks_per_row)}, 1);
  auto cumulative = torch::empty_like(g);
  auto q_norm = torch::empty(q.sizes(), q.options());
  auto k_norm = torch::empty(k.sizes(), k.options());
  launch_chunk_local_cumsum_qk_norm_cute(
    g.data_ptr<float>(), offsets.data_ptr<int>(), map.data_ptr<int>(), cumulative.data_ptr<float>(),
    q.contiguous().data_ptr(), k.contiguous().data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(),
    chunks, tokens, heads, groups, dtype, stream);

  auto beta_fp32 = beta.to(torch::kFloat32).contiguous();
  auto factors = torch::empty({tokens, heads, chunk}, q.options());
  launch_kkt_solve_cute(k_norm.data_ptr(), beta_fp32.data_ptr<float>(), factors.data_ptr(),
    offsets.data_ptr<int>(), map.data_ptr<int>(), heads, groups, chunks, tokens, dtype,
    device, cu, arch, stream);

  auto out = torch::empty(v.sizes(), v.options());
  std::optional<torch::Tensor> state;
  if (output_final_state) {
    state = torch::empty({batch, heads, q.size(3), v.size(3)}, q.options().dtype(torch::kFloat32));
  }
  // 非 indexed 接口的状态顺序为 [B, HV, K, V]，无需转置。
  launch_fused_fwd_cp_cute(
    out.data_ptr(), q_norm.data_ptr(), k_norm.data_ptr(), v.contiguous().data_ptr(), factors.data_ptr(),
    beta_fp32.data_ptr<float>(), cumulative.data_ptr<float>(),
    initial_state ? initial_state->data_ptr<float>() : nullptr, state ? state->data_ptr<float>() : nullptr,
    nullptr, nullptr, false, nullptr, offsets.data_ptr<int>(), nullptr, offsets.data_ptr<int>(),
    nullptr, nullptr, batch, tokens, batch, heads, groups, 1.f / std::sqrt(float(q.size(3))),
    dtype, heads * v.size(3), device, cu, arch, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, state};
}
#elif USE_HIP_AITER_GDN
#include <ATen/hip/HIPContextLight.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <mutex>
#include <string_view>
namespace {
struct GdnCode {
  const unsigned char* image;
  const char* name;
  unsigned threads, shared, bv;
};
#include "qwen35_aiter_gdn.inc"

// Each device loads its own module during eager warmup, before HIP Graph capture.
template <const GdnCode& code, typename... Args>
void launch_gdn(int device, dim3 grid, Args... args) {
  struct Kernel {
    std::once_flag once;
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    ~Kernel() { if (module) (void)hipModuleUnload(module); }
  };
  static std::vector<Kernel> kernels(torch::cuda::device_count());
  auto& kernel = kernels.at(device);
  std::call_once(kernel.once, [&] {
    C10_HIP_CHECK(hipModuleLoadData(&kernel.module, code.image));
    C10_HIP_CHECK(hipModuleGetFunction(&kernel.function, kernel.module, code.name));
  });
  // Triton's launch ABI appends global and profiling scratch pointers.
  void* scratch = nullptr;
  void* params[] = {&args..., &scratch, &scratch};
  auto stream = c10::hip::getCurrentHIPStream(device).stream();
  C10_HIP_CHECK(hipModuleLaunchKernel(kernel.function, grid.x, grid.y, grid.z,
    code.threads, 1, 1, code.shared, stream, params, nullptr));
}
}  // namespace

bool aiter_gdn_supported(const torch::Tensor& q) {
  if (q.scalar_type() != torch::kBFloat16) return false;
  const auto* props = at::cuda::getDeviceProperties(q.get_device());
  return std::string_view(props->gcnArchName).starts_with("gfx950");
}

torch::Tensor gpu_gdn_decode(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& A_log,
  const torch::Tensor& dt_bias, torch::Tensor& state) {
  const c10::DeviceGuard guard(q.device());
  const int batch = q.size(0);
  auto slots = torch::arange(batch, q.options().dtype(torch::kInt32));
  auto out = torch::empty(v.sizes(), v.options());
  // 每行使用已截取的槽位视图，在原 FP32 [B, HV, K, V] 状态上更新。
  launch_gdn<decode_code>(q.get_device(), dim3(1, 128 / decode_code.bv, batch * 48),
    A_log.data_ptr(), a.data_ptr(), dt_bias.data_ptr(), q.contiguous().data_ptr(),
    k.contiguous().data_ptr(), v.contiguous().data_ptr(), b.data_ptr(), out.data_ptr(),
    state.data_ptr<float>(), slots.data_ptr<int>(), batch);
  return out;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> gpu_gdn_prefill(
  const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
  const torch::Tensor& g, const torch::Tensor& beta,
  const std::optional<torch::Tensor>& initial_state, bool output_final_state) {
  const c10::DeviceGuard guard(q.device());
  const int batch = q.size(0), length = q.size(1);
  auto h0 = initial_state ? *initial_state :
    torch::zeros({batch, 48, 128, 128}, q.options().dtype(torch::kFloat32));
  auto ht = torch::empty_like(h0);
  auto out = torch::empty(v.sizes(), v.options());
  // AITER 在一个 kernel 内遍历 T，复用头内的 FP32 状态。padding 沿用 g=beta=0。
  launch_gdn<prefill_code>(q.get_device(), dim3(128 / prefill_code.bv, batch * 48),
    q.contiguous().data_ptr(), k.contiguous().data_ptr(), v.contiguous().data_ptr(),
    g.contiguous().data_ptr<float>(), beta.contiguous().data_ptr(), out.data_ptr(),
    h0.data_ptr<float>(), ht.data_ptr<float>(), length, batch);
  if (!output_final_state) return {out, std::nullopt};
  return {out, ht};
}
#endif

namespace {

torch::Tensor l2norm(const torch::Tensor& x, int64_t dim = -1, double eps = 1e-6) {
  auto inv_norm = torch::rsqrt((x * x).sum(dim, true) + eps);
  return x * inv_norm;
}

torch::Tensor to_head_first_float(const torch::Tensor& x) {
  return x.transpose(1, 2).to(torch::kFloat32).contiguous();
}

}  // namespace

std::tuple<torch::Tensor, std::optional<torch::Tensor>> torch_recurrent_gated_delta_rule(
  const torch::Tensor& query,
  const torch::Tensor& key,
  const torch::Tensor& value,
  const torch::Tensor& g,
  const torch::Tensor& beta,
  const std::optional<torch::Tensor>& initial_state,
  bool output_final_state,
  bool use_qk_l2norm_in_kernel
  ) {
  auto q = to_head_first_float(query);
  auto k = to_head_first_float(key);
  auto v = to_head_first_float(value);
  auto decay = to_head_first_float(g);
  auto betas = to_head_first_float(beta);

  if (use_qk_l2norm_in_kernel) {
    q = l2norm(q);
    k = l2norm(k);
  }
  q = q / std::sqrt(q.size(-1));

  auto last_recurrent_state = initial_state.has_value()
    ? initial_state->to(v)
    : torch::zeros({k.size(0), v.size(1), k.size(-1), v.size(-1)}, v.options());
  auto core_attn_out = torch::zeros_like(v);

  for (int64_t i = 0; i < k.size(2); ++i) {
    auto q_t = q.select(2, i);
    auto k_t = k.select(2, i);
    auto v_t = v.select(2, i);

    // Decay the state before predicting the current value with K.
    auto decay_t = decay.select(2, i).exp().unsqueeze(-1).unsqueeze(-1);
    last_recurrent_state = last_recurrent_state * decay_t;

    auto beta_t = betas.select(2, i).unsqueeze(-1);
    auto kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(-2);
    auto delta = (v_t - kv_mem) * beta_t;
    last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2);

    // Q reads the state after the delta update.
    core_attn_out.select(2, i).copy_((last_recurrent_state * q_t.unsqueeze(-1)).sum(-2));
  }

  core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(query.scalar_type());
  if (!output_final_state) {
    return {core_attn_out, std::nullopt};
  }
  return {core_attn_out, last_recurrent_state};
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
