#ifndef _QWEN3_5_H__
#define _QWEN3_5_H__

#include "model/model.h"
#include <initializer_list>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

class Qwen35RMSNorm : public torch::nn::Module {
public:
  Qwen35RMSNorm(int hidden_size, float eps, torch::TensorOptions tensor_options);
  // 传入 residual 时融合残差加法，并返回归一化前的和给下一层。
  torch::Tensor forward(const torch::Tensor& x, torch::Tensor* residual = nullptr);
  const torch::Tensor& weight() const { return _weight; }
  float eps() const { return _eps; }

private:
#if USE_NPU
  torch::Tensor _scale;
#endif
  torch::Tensor _weight;
  float _eps;
};

class Qwen35RMSNormGated : public torch::nn::Module {
public:
  Qwen35RMSNormGated(int hidden_size, float eps, torch::TensorOptions tensor_options);
  torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& gate);

private:
  torch::Tensor _weight;
  float _eps;
};

class Qwen35GatedDeltaNet : public torch::nn::Module {
public:
  void prepare_fused_weights();
  Qwen35GatedDeltaNet(
    int hidden_size,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel_size,
    float rms_norm_eps,
    torch::TensorOptions tensor_options
    );
  // 仅缓存卷积前的 QKV。传入未定义的 Tensor 做 Prefill，后续调用原地更新。
  // mixed_qkv: [batch_size, conv_dim, seq_len]
  // conv_state: [batch_size, conv_dim, 4]
  // kernel_size: 4
  torch::Tensor causal_conv1d(const torch::Tensor& mixed_qkv, torch::Tensor* conv_state = nullptr,
                             const std::optional<torch::Tensor>& padding_mask = std::nullopt);
  // 增量推理时由调用方为每层保存两种状态。首次传入未定义的 Tensor，后续原地更新。
  // recurrent_state: FP32 [batch_size, num_v_heads, head_k_dim, head_v_dim]，27B 为 [B, 48, 128, 128]。
  torch::Tensor forward(
    const torch::Tensor& hidden_states,
    torch::Tensor* conv_state = nullptr,
    torch::Tensor* recurrent_state = nullptr,
    const std::optional<torch::Tensor>& padding_mask = std::nullopt
    );

private:
  int _head_k_dim;
  int _head_v_dim;
  int _key_dim;
  int _value_dim;
  int _num_key_value_groups;
  torch::nn::Linear in_proj_qkv{nullptr};
  torch::nn::Linear in_proj_z{nullptr};
  torch::Tensor _qkvz_weight;
  torch::Tensor _ab_weight;
#if USE_SAIL
  torch::Tensor _qkvzab_weight;
#endif
  torch::nn::Linear in_proj_b{nullptr};
  torch::nn::Linear in_proj_a{nullptr};
  torch::nn::Conv1d conv1d{nullptr};
  torch::Tensor dt_bias;
  torch::Tensor A_log;
  std::shared_ptr<Qwen35RMSNormGated> norm{nullptr};
  torch::nn::Linear out_proj{nullptr};
};

// 仅模型内部的因果注意力使用 FA。Prefill 按因果关系计算，Decode 按行给出有效 KV 长度。
struct Qwen35FlashAttention {
  std::optional<torch::Tensor> lengths;
};

class Qwen35Attention : public torch::nn::Module {
public:
  void prepare_fused_weights();
  Qwen35Attention(
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rms_norm_eps,
    torch::TensorOptions tensor_options,
    KVCache* kv_cache = nullptr,
    int kv_cache_idx = 0
    );
  std::tuple<torch::Tensor, torch::Tensor> forward(
    // [batch_size, seq_len, hidden_size]
    const torch::Tensor& hidden_states,
    const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
    const std::optional<torch::Tensor>& attention_mask,
    int start_pos = 0,
    const DecodeContext* decode_context = nullptr,
    const Qwen35FlashAttention* flash = nullptr
    );

private:
  KVCache* _kv_cache;
  int _kv_cache_idx;
  int _head_dim;
  int _num_key_value_groups;
  torch::Tensor _qkv_weight;
  torch::nn::Linear q_proj{nullptr};
  torch::nn::Linear k_proj{nullptr};
  torch::nn::Linear v_proj{nullptr};
  torch::nn::Linear o_proj{nullptr};
  std::shared_ptr<Qwen35RMSNorm> q_norm{nullptr};
  std::shared_ptr<Qwen35RMSNorm> k_norm{nullptr};
};

class Qwen35MLP : public torch::nn::Module {
public:
  Qwen35MLP(int hidden_size, int intermediate_size, torch::TensorOptions tensor_options);
  void prepare_fused_weights();
  torch::Tensor forward(const torch::Tensor& x);

private:
  torch::Tensor _gate_up_weight;
  torch::nn::Linear gate_proj{nullptr};
  torch::nn::Linear up_proj{nullptr};
  torch::nn::Linear down_proj{nullptr};
};

class Qwen35DecoderLayer : public torch::nn::Module {
public:
  // For UT Test
  Qwen35DecoderLayer(
    int hidden_size,
    float rms_norm_eps,
    torch::TensorOptions tensor_options
    );
  Qwen35DecoderLayer(
    const std::string& layer_type,
    int hidden_size,
    int intermediate_size,
    float rms_norm_eps,
    int num_attention_heads,
    int num_key_value_heads,
    int head_dim,
    int linear_num_key_heads,
    int linear_num_value_heads,
    int linear_key_head_dim,
    int linear_value_head_dim,
    int linear_conv_kernel_dim,
    torch::TensorOptions tensor_options,
    KVCache* kv_cache = nullptr,
    int kv_cache_idx = 0
    );
  // Self Attention 按 start_pos 写入 KVCache。GDN 增量推理时同时传入两种状态。
  torch::Tensor forward(
    const torch::Tensor& hidden_states,
    const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
    const std::optional<torch::Tensor>& attention_mask,
    int start_pos = 0,
    torch::Tensor* conv_state = nullptr,
    torch::Tensor* recurrent_state = nullptr,
    const DecodeContext* decode_context = nullptr,
    torch::Tensor* residual = nullptr,
    const Qwen35FlashAttention* flash = nullptr
    );

  std::shared_ptr<Qwen35RMSNorm> input_layernorm{nullptr};
  std::shared_ptr<Qwen35GatedDeltaNet> linear_attn{nullptr};
  std::shared_ptr<Qwen35Attention> self_attn{nullptr};
  std::shared_ptr<Qwen35RMSNorm> post_attention_layernorm{nullptr};
  std::shared_ptr<Qwen35MLP> mlp{nullptr};
};

class Qwen35RotaryEmbedding : public torch::nn::Module {
public:
  Qwen35RotaryEmbedding(
    int64_t head_dim,
    double rope_theta,
    double partial_rotary_factor,
    const std::vector<int64_t>& mrope_section,
    torch::Device device = torch::kCPU
    );
  static std::tuple<torch::Tensor, double> compute_default_rope_parameters(
    int64_t head_dim,
    double rope_theta,
    double partial_rotary_factor,
    torch::Device device
    );
  std::pair<torch::Tensor, torch::Tensor> forward(
    const torch::Tensor& x,
    const torch::Tensor& position_ids
    );

private:
  torch::Tensor _inv_freq;
  double _attention_scaling;
  std::vector<int64_t> _mrope_section;
};

class Qwen35Model : public torch::nn::Module {
public:
  // Single Layer
  Qwen35Model(
    int vocab_size,
    int hidden_size,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    float rms_norm_eps = 1e-6
    );
  Qwen35Model(
    int vocab_size,
    int hidden_size,
    const std::vector<std::string>& layer_types,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rms_norm_eps,
    int linear_num_key_heads,
    int linear_num_value_heads,
    int linear_key_head_dim,
    int linear_value_head_dim,
    int linear_conv_kernel_dim,
    double rope_theta,
    double partial_rotary_factor,
    const std::vector<int64_t>& mrope_section,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    KVCache* kv_cache = nullptr,
    int max_batch_size = 1
    );
  std::tuple<torch::Tensor, torch::Tensor> prepare(
    const std::vector<int64_t>& input_ids,
    int start_pos = 0
    );
  // 构造时传入 KVCache 即启用增量推理。start_pos 为 0 开始新请求，
  // 后续仅传入新增 token，由调用方按已处理的 token 数维护 start_pos。
  torch::Tensor forward(
    const std::vector<int64_t>& input_ids,
    int start_pos = 0
    );
  torch::Tensor forward(std::initializer_list<int64_t> ids, int start_pos = 0) {
    return forward(std::vector<int64_t>(ids), start_pos);
  }
  torch::Tensor forward(const std::vector<std::vector<int64_t>>& input_ids, int start_pos = 0, int64_t first_slot = 0);
  torch::Tensor forward_static_decode(const torch::Tensor& input_ids, const DecodeContext& context);

private:
  friend class Qwen35ForCausalLM;
  torch::Tensor forward_hidden(torch::Tensor hidden_states, const torch::Tensor& position_ids,
                               int start_pos, const std::optional<torch::Tensor>& padding_mask,
                               const DecodeContext* decode_context, int64_t first_slot = 0);
  bool _use_cache = false;
  bool _flash_supported = false;
  // 两组状态按 GDN 层的出现顺序使用相同的下标。
  std::vector<torch::Tensor> _conv_states;
  std::vector<torch::Tensor> _recurrent_states;
  torch::nn::Embedding embed_tokens{nullptr};
  torch::nn::ModuleList layers{nullptr};
  std::shared_ptr<Qwen35RMSNorm> norm{nullptr};
  std::shared_ptr<Qwen35RotaryEmbedding> rotary_emb{nullptr};
};

class Qwen35ForCausalLM : public LanguageModel {
public:
  Qwen35ForCausalLM(
    int vocab_size,
    int hidden_size,
    const std::vector<std::string>& layer_types,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rms_norm_eps,
    int linear_num_key_heads,
    int linear_num_value_heads,
    int linear_key_head_dim,
    int linear_value_head_dim,
    int linear_conv_kernel_dim,
    double rope_theta,
    double partial_rotary_factor,
    const std::vector<int64_t>& mrope_section,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    KVCache* kv_cache = nullptr,
    int max_batch_size = 1
    );
  // start_pos 按输入 token 数推进。logits_to_keep 只裁剪本次输出，0 表示保留全部。
  torch::Tensor forward(
    const std::vector<int64_t>& input_ids,
    int logits_to_keep = 1,
    int start_pos = 0
    ) override;
  torch::Tensor forward(std::initializer_list<int64_t> ids, int logits_to_keep = 1, int start_pos = 0) {
    return forward(std::vector<int64_t>(ids), logits_to_keep, start_pos);
  }
  torch::Tensor forward(
    const std::vector<std::vector<int64_t>>& input_ids,
    int logits_to_keep = 1,
    int start_pos = 0
    ) override {
    return forward(input_ids, logits_to_keep, start_pos, 0);
  }
  torch::Tensor forward(const std::vector<std::vector<int64_t>>& input_ids,
                        int logits_to_keep, int start_pos, int64_t first_slot);
  torch::Tensor forward_static_decode(const torch::Tensor&, const DecodeContext&) override;
  torch::Device device() const override { return lm_head->weight.device(); }
  void tie_weights() override;
  void prepare_fused_weights() override;

  std::shared_ptr<Qwen35Model> model{nullptr};
  torch::nn::Linear lm_head{nullptr};
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
