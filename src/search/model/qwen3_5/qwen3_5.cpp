#include "qwen3_5.h"
#include "qwen3_5_utils.h"

Qwen35RMSNorm::Qwen35RMSNorm(int hidden_size, float eps, torch::TensorOptions tensor_options) :
  _eps(eps) {
  _weight = register_parameter("weight", torch::zeros({hidden_size}, tensor_options));
}

torch::Tensor Qwen35RMSNorm::forward(const torch::Tensor& x) {
  auto x_f32 = x.to(torch::kFloat32);
  auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
  return (normed * (1.0 + _weight.to(torch::kFloat32))).to(x.scalar_type());
}

Qwen35RMSNormGated::Qwen35RMSNormGated(int hidden_size, float eps, torch::TensorOptions tensor_options) :
  _eps(eps) {
  _weight = register_parameter("weight", torch::ones({hidden_size}, tensor_options));
}

torch::Tensor Qwen35RMSNormGated::forward(const torch::Tensor& x, const torch::Tensor& gate) {
  auto x_f32 = x.to(torch::kFloat32);
  auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
  auto scaled = _weight * normed.to(x.scalar_type());
  return (scaled * torch::silu(gate.to(torch::kFloat32))).to(x.scalar_type());
}

Qwen35GatedDeltaNet::Qwen35GatedDeltaNet(
  int hidden_size,
  int num_k_heads,
  int num_v_heads,
  int head_k_dim,
  int head_v_dim,
  int conv_kernel_size,
  float rms_norm_eps,
  torch::TensorOptions tensor_options
  ) : 
  _head_k_dim(head_k_dim),
  _head_v_dim(head_v_dim),
  _key_dim(num_k_heads * head_k_dim),
  _value_dim(num_v_heads * head_v_dim
  ) {
  TORCH_CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0, "GDN value heads must be divisible by key heads");
  _num_key_value_groups = num_v_heads / num_k_heads;
  const int conv_dim = 2 * _key_dim + _value_dim;
  auto make_linear = [&](int in, int out) {
    auto linear = torch::nn::Linear(torch::nn::LinearOptions(1, 1).bias(false));
    linear->options = torch::nn::LinearOptions(in, out).bias(false);
    linear->weight.set_data(torch::empty({out, in}, tensor_options));
    return linear;
  };
  in_proj_qkv = register_module("in_proj_qkv", make_linear(hidden_size, conv_dim));
  in_proj_z = register_module("in_proj_z", make_linear(hidden_size, _value_dim));
  in_proj_b = register_module("in_proj_b", make_linear(hidden_size, num_v_heads));
  in_proj_a = register_module("in_proj_a", make_linear(hidden_size, num_v_heads));
  conv1d = register_module("conv1d", torch::nn::Conv1d(
    torch::nn::Conv1dOptions(conv_dim, conv_dim, conv_kernel_size)
      .groups(conv_dim)
      .padding(conv_kernel_size - 1)
      .bias(false)));
  conv1d->to(tensor_options.device(), tensor_options.dtype().toScalarType());
  dt_bias = register_parameter("dt_bias", torch::ones({num_v_heads}, tensor_options));
  A_log = register_parameter("A_log", torch::empty({num_v_heads}, tensor_options));
  norm = register_module("norm", std::make_shared<Qwen35RMSNormGated>(head_v_dim, rms_norm_eps, tensor_options));
  out_proj = register_module("out_proj", make_linear(_value_dim, hidden_size));
}

torch::Tensor Qwen35GatedDeltaNet::forward(const torch::Tensor& hidden_states) {
  const auto batch_size = hidden_states.size(0);
  const auto seq_len = hidden_states.size(1);
  auto mixed_qkv = in_proj_qkv->forward(hidden_states).transpose(1, 2);
  auto z = in_proj_z->forward(hidden_states).reshape({-1, _head_v_dim});
  auto b = in_proj_b->forward(hidden_states);
  auto a = in_proj_a->forward(hidden_states);

  mixed_qkv = torch::silu(conv1d->forward(mixed_qkv).narrow(2, 0, seq_len)).transpose(1, 2);
  auto qkv = mixed_qkv.split_with_sizes({_key_dim, _key_dim, _value_dim}, -1);
  auto query = qkv[0].reshape({batch_size, seq_len, -1, _head_k_dim});
  auto key = qkv[1].reshape({batch_size, seq_len, -1, _head_k_dim});
  auto value = qkv[2].reshape({batch_size, seq_len, -1, _head_v_dim});
  auto beta = b.sigmoid();
  auto g = -A_log.to(torch::kFloat32).exp() * torch::softplus(a.to(torch::kFloat32) + dt_bias);
  if (_num_key_value_groups > 1) {
    query = query.repeat_interleave(_num_key_value_groups, 2);
    key = key.repeat_interleave(_num_key_value_groups, 2);
  }

  auto [output, state] = torch_recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    std::nullopt,
    false,
    true
    );
  output = norm->forward(output.reshape({-1, _head_v_dim}), z);
  return out_proj->forward(output.reshape({batch_size, seq_len, _value_dim}));
}

Qwen35DecoderLayer::Qwen35DecoderLayer(
  int hidden_size,
  float rms_norm_eps,
  torch::TensorOptions tensor_options
  ) {
  this->input_layernorm = register_module("input_layernorm", std::make_shared<Qwen35RMSNorm>(hidden_size, rms_norm_eps, tensor_options));
}

Qwen35Model::Qwen35Model(
  int vocab_size,
  int hidden_size,
  torch::TensorOptions tensor_options,
  float rms_norm_eps
  ) {
  auto options = torch::nn::EmbeddingOptions(vocab_size, hidden_size)
    ._weight(torch::empty({vocab_size, hidden_size}, tensor_options));
  this->embed_tokens = register_module("embed_tokens", torch::nn::Embedding(options));

  this->layers = register_module("layers", torch::nn::ModuleList());
  this->layers->push_back(std::make_shared<Qwen35DecoderLayer>(
    hidden_size,
    rms_norm_eps,
    tensor_options
    ));
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
