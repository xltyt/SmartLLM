#include "qwen3_5_utils.h"
#include <cmath>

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
