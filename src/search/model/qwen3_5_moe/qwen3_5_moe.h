#ifndef _QWEN3_5_MOE_H__
#define _QWEN3_5_MOE_H__

#include "model/qwen3_5/qwen3_5.h"

class Qwen35MoeTopKRouter : public torch::nn::Module {
public:
  Qwen35MoeTopKRouter(
    int hidden_size,
    int num_experts,
    int num_experts_per_tok,
    torch::TensorOptions tensor_options
    );
  // T 为展平后的 token 数。依次返回 logits [T, E]、归一化权重和专家编号 [T, K]。
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward(const torch::Tensor& hidden_states);

private:
  int _top_k;
  torch::Tensor _weight;
};

class Qwen35MoeExperts : public torch::nn::Module {
public:
  Qwen35MoeExperts(
    int hidden_size,
    int intermediate_size,
    int num_experts,
    torch::TensorOptions tensor_options
    );

private:
  torch::Tensor _gate_up_proj;
  torch::Tensor _down_proj;
};

class Qwen35SparseMoeBlock : public torch::nn::Module {
public:
  Qwen35SparseMoeBlock(
    int hidden_size,
    int num_experts,
    int num_experts_per_tok,
    int moe_intermediate_size,
    int shared_expert_intermediate_size,
    torch::TensorOptions tensor_options
    );

  std::shared_ptr<Qwen35MoeTopKRouter> _gate{nullptr};
  std::shared_ptr<Qwen35MoeExperts> _experts{nullptr};
  std::shared_ptr<Qwen35MLP> _shared_expert{nullptr};
  torch::nn::Linear _shared_expert_gate{nullptr};
};

class Qwen35MoeDecoderLayer : public torch::nn::Module {
public:
  Qwen35MoeDecoderLayer(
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
    );

  std::shared_ptr<Qwen35RMSNorm> _input_layernorm{nullptr};
  std::shared_ptr<Qwen35GatedDeltaNet> _linear_attn{nullptr};
  std::shared_ptr<Qwen35Attention> _self_attn{nullptr};
  std::shared_ptr<Qwen35RMSNorm> _post_attention_layernorm{nullptr};
  std::shared_ptr<Qwen35SparseMoeBlock> _mlp{nullptr};
};

class Qwen35MoeModel : public torch::nn::Module {
public:
  Qwen35MoeModel(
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
    );

  torch::nn::Embedding _embed_tokens{nullptr};
  torch::nn::ModuleList _layers{nullptr};
  std::shared_ptr<Qwen35RMSNorm> _norm{nullptr};
};

class Qwen35MoeForCausalLM : public torch::nn::Module {
public:
  Qwen35MoeForCausalLM(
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
    );
  // 加载全部文本层和 lm_head，视觉编码器与 MTP 不属于文本主干。
  void load_weights(const std::string& model_dir, int load_threads = 1);

  std::shared_ptr<Qwen35MoeModel> _model{nullptr};
  torch::nn::Linear _lm_head{nullptr};
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
