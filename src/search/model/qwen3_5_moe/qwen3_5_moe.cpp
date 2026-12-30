#include "qwen3_5_moe.h"
#include <set>

Qwen35MoeTopKRouter::Qwen35MoeTopKRouter(
  int hidden_size,
  int num_experts,
  int num_experts_per_tok,
  torch::TensorOptions tensor_options
  ) :
  _top_k(num_experts_per_tok) {
  
  TORCH_CHECK(hidden_size > 0 && _top_k > 0 && _top_k <= num_experts, "Invalid MoE router dimensions");
  // [256, hidden_size]
  _weight = register_parameter("weight", torch::empty({num_experts, hidden_size}, tensor_options));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> Qwen35MoeTopKRouter::forward(
  // [batch_size, seq_len, hidden_size]
  const torch::Tensor& hidden_states
  ) {
  TORCH_CHECK(hidden_states.dim() >= 2 && hidden_states.size(-1) == _weight.size(1), "Invalid router input shape ", hidden_states.sizes());
  // [batch_size * seq_len, hidden_size]
  auto input = hidden_states.reshape({-1, _weight.size(1)});
  // [batch_size * seq_len, 256]
  auto logits = torch::linear(input, _weight);
  // 先在全部专家上做 FP32 Softmax，再对选中的 K 个专家按 token 归一化。
  // [batch_size * seq_len, 256]
  auto probs = torch::softmax(logits, -1, torch::kFloat32);
  // [batch_size * seq_len, _top_k] = [batch_size * seq_len, 8]
  auto [weights, indices] = torch::topk(probs, _top_k, -1);
  // 归一化, [batch_size * seq_len, _top_k] / [batch_size * seq_len, 1] = [batch_size * seq_len, _top_k]
  weights = weights / weights.sum(-1, true);
  return {logits, weights.to(logits.scalar_type()), indices};
}

Qwen35MoeExperts::Qwen35MoeExperts(
  int hidden_size,
  int intermediate_size,
  int num_experts,
  torch::TensorOptions tensor_options
  ) {
  TORCH_CHECK(intermediate_size > 0, "Invalid MoE intermediate size");
  // 每层独立保存 E 个专家，分片内的 Gate/Up 已经沿中间维拼接。
  _gate_up_proj = register_parameter("gate_up_proj", torch::empty({num_experts, 2 * intermediate_size, hidden_size}, tensor_options));
  _down_proj = register_parameter("down_proj", torch::empty({num_experts, hidden_size, intermediate_size}, tensor_options));
}

static torch::nn::Linear make_linear(int in, int out, const torch::TensorOptions& tensor_options) {
  auto linear = torch::nn::Linear(torch::nn::LinearOptions(1, 1).bias(false));
  linear->options = torch::nn::LinearOptions(in, out).bias(false);
  linear->weight.set_data(torch::empty({out, in}, tensor_options));
  return linear;
}

Qwen35SparseMoeBlock::Qwen35SparseMoeBlock(
  int hidden_size,
  int num_experts,
  int num_experts_per_tok,
  int moe_intermediate_size,
  int shared_expert_intermediate_size,
  torch::TensorOptions tensor_options
  ) {
  _gate = register_module("gate", std::make_shared<Qwen35MoeTopKRouter>(
    hidden_size,
    num_experts,
    num_experts_per_tok,
    tensor_options
    ));
  _experts = register_module("experts", std::make_shared<Qwen35MoeExperts>(
    hidden_size,
    moe_intermediate_size,
    num_experts,
    tensor_options
    ));
  _shared_expert = register_module("shared_expert", std::make_shared<Qwen35MLP>(
    hidden_size,
    shared_expert_intermediate_size,
    tensor_options
    ));
  _shared_expert_gate = register_module("shared_expert_gate", make_linear(hidden_size, 1, tensor_options));
}

Qwen35MoeDecoderLayer::Qwen35MoeDecoderLayer(
  const std::string& layer_type,
  int hidden_size,
  int num_experts,
  int num_experts_per_tok,
  int moe_intermediate_size,
  int shared_expert_intermediate_size,
  float rms_norm_eps,
  int num_attention_heads,
  int num_key_value_heads,
  int head_dim,
  int linear_num_key_heads,
  int linear_num_value_heads,
  int linear_key_head_dim,
  int linear_value_head_dim,
  int linear_conv_kernel_dim,
  torch::TensorOptions tensor_options
  ) {
  _input_layernorm = register_module("input_layernorm", std::make_shared<Qwen35RMSNorm>(
    hidden_size, rms_norm_eps, tensor_options
    ));
  if (layer_type == "linear_attention") {
    _linear_attn = register_module("linear_attn", std::make_shared<Qwen35GatedDeltaNet>(
      hidden_size,
      linear_num_key_heads,
      linear_num_value_heads,
      linear_key_head_dim,
      linear_value_head_dim,
      linear_conv_kernel_dim,
      rms_norm_eps,
      tensor_options
      ));
  }
  else {
    TORCH_CHECK(layer_type == "full_attention", "Unknown layer type: ", layer_type);
    _self_attn = register_module("self_attn", std::make_shared<Qwen35Attention>(
      hidden_size,
      num_attention_heads,
      num_key_value_heads,
      head_dim,
      rms_norm_eps,
      tensor_options
      ));
  }
  _post_attention_layernorm = register_module("post_attention_layernorm", std::make_shared<Qwen35RMSNorm>(
    hidden_size, rms_norm_eps, tensor_options
    ));
  _mlp = register_module("mlp", std::make_shared<Qwen35SparseMoeBlock>(
    hidden_size,
    num_experts,
    num_experts_per_tok,
    moe_intermediate_size,
    shared_expert_intermediate_size,
    tensor_options
    ));
}

Qwen35MoeModel::Qwen35MoeModel(
  int vocab_size,
  int hidden_size,
  const std::vector<std::string>& layer_types,
  int num_experts,
  int num_experts_per_tok,
  int moe_intermediate_size,
  int shared_expert_intermediate_size,
  float rms_norm_eps,
  int num_attention_heads,
  int num_key_value_heads,
  int head_dim,
  int linear_num_key_heads,
  int linear_num_value_heads,
  int linear_key_head_dim,
  int linear_value_head_dim,
  int linear_conv_kernel_dim,
  torch::TensorOptions tensor_options
  ) {
  TORCH_CHECK(!layer_types.empty(), "Qwen3.5 MoE requires at least one layer");
  auto options = torch::nn::EmbeddingOptions(vocab_size, hidden_size)
    ._weight(torch::empty({vocab_size, hidden_size}, tensor_options));
  _embed_tokens = register_module("embed_tokens", torch::nn::Embedding(options));
  _layers = register_module("layers", torch::nn::ModuleList());
  for (const auto& layer_type : layer_types) {
    _layers->push_back(std::make_shared<Qwen35MoeDecoderLayer>(
      layer_type,
      hidden_size,
      num_experts,
      num_experts_per_tok,
      moe_intermediate_size,
      shared_expert_intermediate_size,
      rms_norm_eps,
      num_attention_heads,
      num_key_value_heads,
      head_dim,
      linear_num_key_heads,
      linear_num_value_heads,
      linear_key_head_dim,
      linear_value_head_dim,
      linear_conv_kernel_dim,
      tensor_options
      ));
  }
  _norm = register_module("norm", std::make_shared<Qwen35RMSNorm>(
    hidden_size, rms_norm_eps, tensor_options
    ));
}

Qwen35MoeForCausalLM::Qwen35MoeForCausalLM(
  int vocab_size,
  int hidden_size,
  const std::vector<std::string>& layer_types,
  int num_experts,
  int num_experts_per_tok,
  int moe_intermediate_size,
  int shared_expert_intermediate_size,
  float rms_norm_eps,
  int num_attention_heads,
  int num_key_value_heads,
  int head_dim,
  int linear_num_key_heads,
  int linear_num_value_heads,
  int linear_key_head_dim,
  int linear_value_head_dim,
  int linear_conv_kernel_dim,
  torch::TensorOptions tensor_options
  ) {
  auto backbone = register_module("model", std::make_shared<torch::nn::Module>());
  _model = backbone->register_module("language_model", std::make_shared<Qwen35MoeModel>(
    vocab_size,
    hidden_size,
    layer_types,
    num_experts,
    num_experts_per_tok,
    moe_intermediate_size,
    shared_expert_intermediate_size,
    rms_norm_eps,
    num_attention_heads,
    num_key_value_heads,
    head_dim,
    linear_num_key_heads,
    linear_num_value_heads,
    linear_key_head_dim,
    linear_value_head_dim,
    linear_conv_kernel_dim,
    tensor_options
    ));
  _lm_head = register_module("lm_head", make_linear(hidden_size, vocab_size, tensor_options));
}

void Qwen35MoeForCausalLM::load_weights(const std::string& model_dir, int load_threads) {
  // 单个分片允许缺键，所有分片读完后逐项检查文本模型的参数。
  std::set<std::string> loaded;
  WeightFilter filter = [&](const std::string& name, torch::Tensor&) {
    TORCH_CHECK(loaded.insert(name).second, "Duplicate weight: ", name);
    return true;
  };
  load_module_from_safetensors_dir({{*this, filter}}, model_dir, true, load_threads);
  for (const auto& param : named_parameters()) {
    TORCH_CHECK(loaded.count(param.key()), "Missing weight: ", param.key());
  }
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
