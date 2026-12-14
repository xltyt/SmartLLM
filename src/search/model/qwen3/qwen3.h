/****************************************************\
 *
 * Copyright (C) 2020 All Rights Reserved
 * Last modified: 2026.11.09 20:47:54
 *
\****************************************************/

#ifndef _QWEN3_H__
#define _QWEN3_H__

#define C10_USE_GLOG
#include <torch/torch.h>
#include <initializer_list>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include "layers/layer_norm.h"
#include "kv_cache.h"
#include "model/model.h"
#include "utils/model_utils.h"

// Ref:
//  transformers/models/qwen3/modeling_qwen3.py
//  https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/model.safetensors

class Qwen3Attention : public torch::nn::Module {
public:
  Qwen3Attention(
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rms_norm_eps,
    KVCache *kv_cache = NULL,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    c10::intrusive_ptr<c10d::Backend> attention_tp = nullptr
    );
  virtual ~Qwen3Attention();

public:
  // Shard complete Q/K/V heads and the corresponding o_proj input columns.
  static WeightFilter weight_filter(int tp_rank, int tp_size);
  void prepare_fused_weights();
  std::tuple<torch::Tensor, torch::Tensor> forward(
    const torch::Tensor& hidden_states,
    const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
    const std::optional<torch::Tensor>& attention_mask,
    int start_pos = 0,
    int layer_idx = -1,
    const DecodeContext* decode_context = nullptr
    );
  
private:  
  torch::nn::Linear q_proj{nullptr};
  torch::nn::Linear k_proj{nullptr};
  torch::nn::Linear v_proj{nullptr};
  torch::nn::Linear o_proj{nullptr};
  std::shared_ptr<RMSNorm> q_norm{nullptr};
  std::shared_ptr<RMSNorm> k_norm{nullptr};
  int _head_dim = 0;
	double _scaling = 0;
	int _num_key_value_groups = 0;
  KVCache *_kv_cache = NULL;
  torch::Tensor _qkv_weight;
  // Each rank caches only its local KV heads.
  c10::intrusive_ptr<c10d::Backend> _attention_tp;
};

class Qwen3MLP : public torch::nn::Module {
public:
  Qwen3MLP(
    int hidden_size,
    int intermediate_size,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    c10::intrusive_ptr<c10d::Backend> mlp_tp = nullptr
    );
  virtual ~Qwen3MLP();
  
public:  
  void prepare_fused_weights();
  torch::Tensor forward(const torch::Tensor& x);

private:
  torch::nn::Linear gate_proj{nullptr};
  torch::nn::Linear up_proj{nullptr};
  torch::nn::Linear down_proj{nullptr};
  torch::Tensor _gate_up_weight;
  // Null means TP=1. Attention and KV remain replicated.
  c10::intrusive_ptr<c10d::Backend> _mlp_tp;
};

class Qwen3DecoderLayer : public torch::nn::Module {
public:
  Qwen3DecoderLayer(
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rms_norm_eps,
    KVCache *kv_cache = NULL,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    c10::intrusive_ptr<c10d::Backend> mlp_tp = nullptr,
    c10::intrusive_ptr<c10d::Backend> attention_tp = nullptr
    );
  virtual ~Qwen3DecoderLayer();

public:  
  torch::Tensor forward(
    const torch::Tensor& hidden_states,
    const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
    const std::optional<torch::Tensor>& attention_mask,
    int start_pos = 0,
    int layer_idx = -1,
    const DecodeContext* decode_context = nullptr
    );
#if USE_NPU
  // normed is the attention input. residual is the pre-norm stream.
  // Returns {mlp_out, attn_residual}. The caller fuses attn_residual + mlp_out
  // with the next RMSNorm.
  std::pair<torch::Tensor, torch::Tensor> forward_split(
    const torch::Tensor& residual,
    const torch::Tensor& normed,
    const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
    const std::optional<torch::Tensor>& attention_mask,
    int start_pos = 0,
    int layer_idx = -1,
    const DecodeContext* decode_context = nullptr
    );
#endif

public:
  std::shared_ptr<RMSNorm> input_layernorm{nullptr};
  std::shared_ptr<Qwen3Attention> self_attn{nullptr};
  std::shared_ptr<RMSNorm> post_attention_layernorm{nullptr};
  std::shared_ptr<Qwen3MLP> mlp{nullptr};
};

class Qwen3RotaryEmbedding : public torch::nn::Module {
public:
  Qwen3RotaryEmbedding(
    int64_t head_dim,
    double rope_theta = 1000000.0,
    torch::Device device = torch::kCPU);

  //
  //  Computes the inverse frequencies according to the original RoPE implementation
  //  Args:
  //      config ([`~transformers.PreTrainedConfig`]):
  //          The model configuration.
  //      device (`torch.device`):
  //          The device to use for initialization of the inverse frequencies.
  //      seq_len (`int`, *optional*):
  //          The current sequence length. Unused for this type of RoPE.
  //  Returns:
  //      Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
  //      post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
  //
  static std::tuple<torch::Tensor, double> compute_default_rope_parameters(
    int64_t head_dim,
    double rope_theta,
    torch::Device device
    );

  std::pair<torch::Tensor, torch::Tensor> forward(
    const torch::Tensor& x,
    const torch::Tensor& position_ids
    );

  // Rebuild FP32 frequencies after moving the model or changing its dtype.
  void prepare_device(torch::Device device);

private:
  int64_t _head_dim;
  double _rope_theta;
  double _attention_scaling{1.0};
  torch::Tensor _inv_freq;
  torch::Tensor _original_inv_freq;
};


class Qwen3Model : public torch::nn::Module {
public:
  Qwen3Model(
    int vocab_size,
    int hidden_size,
    int num_layers,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rms_norm_eps,
    KVCache *kv_cache = NULL,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    c10::intrusive_ptr<c10d::Backend> mlp_tp = nullptr,
    c10::intrusive_ptr<c10d::Backend> attention_tp = nullptr
    );
  virtual ~Qwen3Model();
  
public:
  void prepare_fused_weights();
  std::tuple<torch::Tensor, torch::Tensor> prepare(
    const std::vector<int64_t>& input_ids,
    int start_pos = 0
    );
  torch::Tensor forward(
    const std::vector<int64_t>& input_ids,
    int start_pos = 0
    );
  // Nonempty rows are right-padded internally; every row shares start_pos.
  // Outputs after each row's input length are padding and must be ignored.
  torch::Tensor forward(
    const std::vector<std::vector<int64_t>>& input_ids,
    int start_pos = 0);
  // Preserve existing forward({token}, ...) calls after adding the batch overload.
  torch::Tensor forward(std::initializer_list<int64_t> input_ids, int start_pos = 0) {
    return forward(std::vector<int64_t>(input_ids), start_pos);
  }

  // Static KV decode entry: ids [B,1], positions [B] or shared [1], int64 on device.
  // This does not capture/replay a graph; other capture preparation is separate.
  // Position values must be in [0, context_len); no host value reads occur.
  torch::Tensor forward_static_decode(
    const torch::Tensor& input_ids,
    const DecodeContext& context);

private:
  torch::Tensor forward_hidden(
    torch::Tensor hidden_states,
    const torch::Tensor& position_ids,
    int start_pos,
    const DecodeContext* decode_context);
  KVCache* _kv_cache = nullptr;

public:
  torch::nn::Embedding embed_tokens{nullptr};
  torch::nn::ModuleList layers{nullptr};
  std::shared_ptr<RMSNorm> norm{nullptr};
  std::shared_ptr<Qwen3RotaryEmbedding> rotary_emb{nullptr};
};

class Qwen3ForCausalLM : public LanguageModel {
public:
  Qwen3ForCausalLM(
    int vocab_size,
    int hidden_size,
    int num_layers,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rms_norm_eps,
    KVCache *kv_cache = NULL,
    torch::TensorOptions tensor_options = torch::TensorOptions(),
    c10::intrusive_ptr<c10d::Backend> mlp_tp = nullptr,
    c10::intrusive_ptr<c10d::Backend> attention_tp = nullptr
    );
  ~Qwen3ForCausalLM() override;

  torch::Device device() const override;
  void tie_weights() override;

public:
  // MLP-only weight filter; Attention TP uses Qwen3Attention::weight_filter.
  static WeightFilter weight_filter(int tp_rank, int tp_size);
  void prepare_fused_weights() override;
  // Return logits using device-position KV writes and a fixed-length masked view.
  torch::Tensor forward_static_decode(
    const torch::Tensor& input_ids,
    const DecodeContext& context) override;
  torch::Tensor forward(
    const std::vector<int64_t>& input_ids,
    int logits_to_keep = 1,
    int start_pos = 0
    ) override;
  // Batch rows may have different lengths; padding outputs must be ignored.
  // Positive logits_to_keep selects each row's last valid tokens, right-padded
  // to min(logits_to_keep, longest row). Nonpositive values return all positions.
  torch::Tensor forward(
    const std::vector<std::vector<int64_t>>& input_ids,
    int logits_to_keep = 1,
    int start_pos = 0) override;
  torch::Tensor forward(std::initializer_list<int64_t> input_ids,
                        int logits_to_keep = 1, int start_pos = 0) {
    return forward(std::vector<int64_t>(input_ids), logits_to_keep, start_pos);
  }

public:
  std::shared_ptr<Qwen3Model> model{nullptr};
  torch::nn::Linear lm_head{nullptr};
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
