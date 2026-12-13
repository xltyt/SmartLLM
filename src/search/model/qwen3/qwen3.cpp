#include "qwen3.h"
#include "safetensors.hh"
#include <fstream>
#include <algorithm>
#include <vector>
#include <limits>
#include <timer.h>
#include "utils/model_utils.h"
#if USE_GPU
#include <ATen/Context.h>
#endif
#if USE_NPU
#include <torch_npu/csrc/aten/CustomFunctions.h>
#elif USE_HIP
#include "hip/ops.h"
#endif

namespace {

torch::nn::Linear make_linear(
    int64_t in_features,
    int64_t out_features,
    const torch::TensorOptions& options,
    bool bias = false) {
  auto linear = torch::nn::Linear(torch::nn::LinearOptions(1, 1).bias(bias));
  torch::NoGradGuard no_grad;
  linear->options = torch::nn::LinearOptions(in_features, out_features).bias(bias);
  linear->weight.set_data(torch::empty({out_features, in_features}, options));
  if (bias) {
    linear->bias.set_data(torch::empty({out_features}, options));
  }
  return linear;
}

torch::nn::Embedding make_embedding(
    int64_t num_embeddings,
    int64_t embedding_dim,
    const torch::TensorOptions& options) {
  auto embedding = torch::nn::Embedding(1, 1);
  torch::NoGradGuard no_grad;
  embedding->weight.set_data(torch::empty({num_embeddings, embedding_dim}, options));
  return embedding;
}

}  // namespace

// ============ Attention ============
Qwen3Attention::Qwen3Attention(
  int hidden_size,
  int num_heads,
  int num_kv_heads,
  int head_dim,
  float rms_norm_eps,
  KVCache *kv_cache /*= NULL*/,
  torch::TensorOptions tensor_options /*= torch::TensorOptions()*/,
  c10::intrusive_ptr<c10d::Backend> attention_tp /*= nullptr*/
  ) {
  _attention_tp = std::move(attention_tp);
  const int tp_size = _attention_tp ? _attention_tp->getSize() : 1;
  if (_attention_tp) {
    TORCH_CHECK(tp_size > 0 && num_heads > 0 && num_kv_heads > 0 &&
                num_heads % num_kv_heads == 0 &&
                num_heads % tp_size == 0 && num_kv_heads % tp_size == 0,
                "Attention Q/KV heads must form complete GQA groups and be divisible by TP size");
  }
  num_heads /= tp_size;
  num_kv_heads /= tp_size;
  //int head_dim = hidden_size / num_heads;
  //LOG(INFO) << "Qwen3Attention hidden_size[" << hidden_size << "] num_heads[" << num_heads << "] head_dim[" << head_dim << "]";
  this->q_proj = register_module("q_proj", make_linear(
    hidden_size, num_heads * head_dim, tensor_options, false
    ));
  this->k_proj = register_module("k_proj", make_linear(
    hidden_size, num_kv_heads * head_dim, tensor_options, false
    ));
  this->v_proj = register_module("v_proj", make_linear(
    hidden_size, num_kv_heads * head_dim, tensor_options, false
    ));
  this->o_proj = register_module("o_proj", make_linear(
    num_heads * head_dim, hidden_size, tensor_options, false
    ));
  this->q_norm = register_module("q_norm", std::make_shared<RMSNorm>(head_dim, rms_norm_eps));
  this->k_norm = register_module("k_norm", std::make_shared<RMSNorm>(head_dim, rms_norm_eps));
  _head_dim = head_dim;
  _scaling = std::pow(head_dim, -0.5);
  _num_key_value_groups = num_heads / num_kv_heads;
  _kv_cache = kv_cache;
}

Qwen3Attention::~Qwen3Attention() {
}

// Rotates half the hidden dims of the input.
inline torch::Tensor rotate_half(const torch::Tensor& x) {
    int64_t half_dim = x.size(-1) / 2;
    auto x1 = x.slice(-1, 0, half_dim);
    auto x2 = x.slice(-1, half_dim);
    return torch::cat({-x2, x1}, /*dim=*/-1);
}

//
//  Applies Rotary Position Embedding to the query and key tensors.
//
//  Args:
//      q (`torch.Tensor`): The query tensor.
//      k (`torch.Tensor`): The key tensor.
//      cos (`torch.Tensor`): The cosine part of the rotary embedding.
//      sin (`torch.Tensor`): The sine part of the rotary embedding.
//      unsqueeze_dim (`int`, *optional*, defaults to 1):
//          The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
//          sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
//          that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
//          k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
//          cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
//          the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
//  Returns:
//      `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
//

inline std::pair<torch::Tensor, torch::Tensor> apply_rotary_pos_emb(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cos,
    const torch::Tensor& sin) 
{
#if USE_NPU
    {
      auto cos_npu = cos.dim() == 3 ? cos.unsqueeze(1) : cos;  // [B, S, D] -> [B, 1, S, D]
      auto sin_npu = sin.dim() == 3 ? sin.unsqueeze(1) : sin;
      auto q_embed = at_npu::native::custom_ops::npu_rotary_mul(query, cos_npu, sin_npu, "half");
      auto k_embed = at_npu::native::custom_ops::npu_rotary_mul(key, cos_npu, sin_npu, "half");
      return {q_embed, k_embed};
    }
#else
#if USE_HIP
    if (smartllm::hip_ops::enabled() && query.is_cuda())
      return smartllm::hip_ops::rotary(query, key, cos, sin);
#endif
    // cos, sin 形状通常为 [batch, 1, seq_len, head_dim] 或 [1, 1, seq_len, head_dim]
    auto cos_view = cos.dim() == 3 ? cos.unsqueeze(1) : cos;
    auto sin_view = sin.dim() == 3 ? sin.unsqueeze(1) : sin;
    auto q_embed = (query * cos_view) + (rotate_half(query) * sin_view);
    auto k_embed = (key * cos_view) + (rotate_half(key) * sin_view);
    return {q_embed, k_embed};
#endif
}

// This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
// num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
inline torch::Tensor repeat_kv(const torch::Tensor& hidden_states, int64_t n_rep) {
    if (n_rep == 1) {
        return hidden_states;
    }
    // 输入维度: [batch, num_key_value_heads, slen, head_dim]
    int64_t batch = hidden_states.size(0);
    int64_t num_kv_heads = hidden_states.size(1);
    int64_t slen = hidden_states.size(2);
    int64_t head_dim = hidden_states.size(3);

    // unsqueeze(2) 扩展并在第 2 维 expand，最后 reshape 合并维度
    return hidden_states.unsqueeze(2)
        .expand({batch, num_kv_heads, n_rep, slen, head_dim})
        .reshape({batch, num_kv_heads * n_rep, slen, head_dim});
}

inline std::pair<torch::Tensor, torch::Tensor> eager_attention_forward(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    int64_t num_key_value_groups,
    const std::optional<torch::Tensor>& attention_mask = std::nullopt,
    double scaling = 0.0,
    double dropout = 0.0,
    bool is_training = false)
{
    // 如果没有传入 scaling，默认使用 1.0 / sqrt(head_dim)
    if (scaling <= 0.0) {
        scaling = 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    }

    // 1. 对 key 和 value 进行 GQA 头维度扩展
    // 变换后维度: [batch, num_heads, kv_len, head_dim]
    auto key_states = repeat_kv(key, num_key_value_groups);
    auto value_states = repeat_kv(value, num_key_value_groups);

    // 2. 计算 Attention 原始权重: Q · K^T * scaling
    // query: [B, N, Q_len, D]
    // key_states.transpose(2, 3): [B, N, D, KV_len]
    // attn_weights: [B, N, Q_len, KV_len]
    auto attn_weights = torch::matmul(query, key_states.transpose(2, 3)) * scaling;

    // 3. 叠加 Attention Mask (通常在 Prefill 时包含负无穷 -inf)
    if (attention_mask.has_value() && attention_mask->defined()) {
        if (attention_mask->scalar_type() == torch::kBool) {
          attn_weights = attn_weights.masked_fill(*attention_mask, -std::numeric_limits<float>::infinity());
        }
        else {
          attn_weights = attn_weights + attention_mask->to(attn_weights.dtype());
        }
    }

    // 4. 数值稳定 Softmax：强制以 FP32 计算指数与累加，然后转回原始数据类型
    attn_weights = torch::softmax(attn_weights, /*dim=*/-1, /*dtype=*/torch::kFloat32).to(query.dtype());

    // 5. Dropout (推理时 dropout=0.0 或 is_training=false，底层会自动跳过)
    if (dropout > 0.0 && is_training) {
        attn_weights = torch::dropout(attn_weights, dropout, is_training);
    }

    // 6. 加权求和得到输出: attn_weights · V
    // value_states: [B, N, KV_len, D]
    // attn_output: [B, N, Q_len, D]
    auto attn_output = torch::matmul(attn_weights, value_states.to(attn_weights.dtype()));

    // 7. 转置并确保内存连续: [B, N, Q_len, D] -> [B, Q_len, N, D]
    attn_output = attn_output.transpose(1, 2).contiguous();

    return {attn_output, attn_weights};
}

#if USE_GPU
static void enable_gpu_flash_sdp_once() {
    static bool enabled = false;
    if (enabled) {
        return;
    }
    at::globalContext().setSDPUseFlash(true);
    at::globalContext().setSDPUseMemEfficient(false);
    at::globalContext().setSDPUseMath(false);
    enabled = true;
}

// GPU fused attention via libtorch SDPA Flash backend (FlashAttention-class kernel).
// CPU keeps eager_attention_forward unchanged.
inline std::pair<torch::Tensor, torch::Tensor> gpu_flash_attention_forward(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    int64_t num_key_value_groups,
    const std::optional<torch::Tensor>& attention_mask,
    double scaling = 0.0)
{
    (void)attention_mask;
    enable_gpu_flash_sdp_once();
    if (scaling <= 0.0) {
        scaling = 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    }

    // Decode attends to the full KV cache prefix; prefill uses causal FA.
    const bool is_causal = query.size(2) > 1;
    const bool enable_gqa = num_key_value_groups > 1;

    auto attn_output = at::scaled_dot_product_attention(
        query,
        key,
        value,
        c10::nullopt,  // attn_mask
        0.0,  // dropout_p
        is_causal,  // is_causal
        scaling,  // scale
        enable_gqa);  // enable_gqa

    attn_output = attn_output.transpose(1, 2).contiguous();
    return {attn_output, torch::Tensor()};
}
#endif

#if USE_NPU
inline std::pair<torch::Tensor, torch::Tensor> npu_flash_attention_forward(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    int64_t num_key_value_groups,
    const std::optional<torch::Tensor>& attention_mask,
    double scaling = 0.0)
{
    // FIA rejects FP32 inputs; keep the diagnostic path in FP32 on the NPU.
    if (query.scalar_type() == torch::kFloat32) {
        return eager_attention_forward(query, key, value, num_key_value_groups,
                                       attention_mask, scaling);
    }
    (void)num_key_value_groups;
    if (scaling <= 0.0) {
        scaling = 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    }

    //auto q = query.contiguous();
    //auto k = key.contiguous();
    //auto v = value.contiguous();
    auto q = query;
    auto k = key;
    auto v = value;
    const int64_t num_heads = q.size(1);
    const int64_t num_kv_heads = k.size(1);
    std::optional<at::Tensor> atten_mask;
    if (attention_mask.has_value() && attention_mask->defined()) {
        // FIA only accepts BOOL/INT8/UINT8. True means masked.
        const auto& mask = *attention_mask;
        if (mask.scalar_type() == torch::kBool ||
            mask.scalar_type() == torch::kChar ||
            mask.scalar_type() == torch::kByte) {
            atten_mask = mask.contiguous();
        } else {
            atten_mask = mask.ne(0).contiguous();
        }
    }

    auto result = at_npu::native::custom_ops::npu_fused_infer_attention_score(
        q,
        k,
        v,
        {},  // pse_shift
        atten_mask,  // atten_mask
        ::std::nullopt,  // actual_seq_lengths
        ::std::nullopt,  // actual_seq_lengths_kv
        {},  // dequant_scale1
        {},  // quant_scale1
        {},  // dequant_scale2
        {},  // quant_scale2
        {},  // quant_offset2
        {},  // antiquant_scale
        {},  // antiquant_offset
        {},  // key_antiquant_scale
        {},  // key_antiquant_offset
        {},  // value_antiquant_scale
        {},  // value_antiquant_offset
        {},  // block_table
        {},  // query_padding_size
        {},  // kv_padding_size
        {},  // key_shared_prefix
        {},  // value_shared_prefix
        ::std::nullopt,  // actual_shared_prefix_len
        {},  // query_rope
        {},  // key_rope
        {},  // key_rope_antiquant_scale
        num_heads,  // num_heads
        scaling,  // scale
        2147483647,  // pre_tokens
        2147483647,  // next_tokens
        "BNSD",  // input_layout
        num_kv_heads,  // num_key_value_heads
        0);  // sparse_mode

    auto attn_output = std::get<0>(result).transpose(1, 2).contiguous();
    return {attn_output, torch::Tensor()};
}
#endif
  
WeightFilter Qwen3Attention::weight_filter(int tp_rank, int tp_size) {
  TORCH_CHECK(tp_size > 0 && tp_rank >= 0 && tp_rank < tp_size, "Invalid Attention TP rank/size");
  if (tp_size == 1) {
    return {};
  }
  return [tp_rank, tp_size](const std::string& name, torch::Tensor& weight) {
    for (const auto& projection : {std::string("q_proj"), std::string("k_proj"), std::string("v_proj"), std::string("o_proj")}) {
      const auto suffix = ".self_attn." + projection + ".weight";
      if (name == projection + ".weight" ||
          name == "self_attn." + projection + ".weight" ||
          (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
          ) {
        const int dim = projection == "o_proj" ? 1 : 0;
        TORCH_CHECK(weight.dim() == 2 && weight.size(dim) % tp_size == 0, "Attention weight cannot be evenly sharded: ", name);
        const auto size = weight.size(dim) / tp_size;
        weight = weight.narrow(dim, tp_rank * size, size).contiguous();
        break;
      }
    }
    return true;
  };
}

void Qwen3Attention::prepare_fused_weights() {
#if USE_NPU || USE_HIP
#if USE_HIP
  if (!smartllm::hip_ops::enabled() || !this->q_proj->weight.is_cuda()) return;
#endif
  if (!_qkv_weight.defined()) {
    torch::NoGradGuard no_grad;
    _qkv_weight = torch::cat({this->q_proj->weight, this->k_proj->weight, this->v_proj->weight}, /*dim=*/0);
#if USE_HIP
    // Keep checkpoint parameter names/shapes while sharing packed storage.
    // Retaining the original allocations would duplicate all QKV weights.
    const int64_t q_rows = q_proj->weight.size(0), k_rows = k_proj->weight.size(0);
    q_proj->weight.set_data(_qkv_weight.narrow(0, 0, q_rows));
    k_proj->weight.set_data(_qkv_weight.narrow(0, q_rows, k_rows));
    v_proj->weight.set_data(_qkv_weight.narrow(0, q_rows + k_rows, v_proj->weight.size(0)));
#endif
  }
#endif
}

std::tuple<torch::Tensor, torch::Tensor> Qwen3Attention::forward(
  const torch::Tensor& hidden_states,
  const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
  const std::optional<torch::Tensor>& attention_mask,
  int start_pos /*= 0*/,
  int layer_idx /*= -1*/,
  const DecodeContext* decode_context /*= nullptr*/
  ) {

  int64_t batch_size = hidden_states.size(0);
  int64_t seq_len = hidden_states.size(1);
  std::vector<int64_t> hidden_shape = {batch_size, seq_len, -1, _head_dim};

  torch::Tensor q_projected;
  torch::Tensor k_projected;
  torch::Tensor value_states;
#if USE_NPU || USE_HIP
#if USE_HIP
  if (smartllm::hip_ops::enabled() && hidden_states.is_cuda())
#endif
  {
    // auto q_projected = this->q_proj->forward(hidden_states).view(hidden_shape);
    // auto k_projected = this->k_proj->forward(hidden_states).view(hidden_shape);
    // auto value_states = this->v_proj->forward(hidden_states).view(hidden_shape).transpose(1, 2);
    auto qkv = torch::linear(hidden_states, _qkv_weight);
#if 1
    const int64_t q_out = this->q_proj->weight.size(0);
    const int64_t k_out = this->k_proj->weight.size(0);
    q_projected = qkv.slice(-1, 0, q_out).contiguous().view(hidden_shape);
    k_projected = qkv.slice(-1, q_out, q_out + k_out).contiguous().view(hidden_shape);
    value_states = qkv.slice(-1, q_out + k_out, qkv.size(-1)).contiguous().view(hidden_shape).transpose(1, 2);
#else
    const int64_t num_heads = this->q_proj->weight.size(0) / _head_dim;
    const int64_t num_kv_heads = this->k_proj->weight.size(0) / _head_dim;
    // Last-dim stride stays 1, so q/k RMSNorm reads each head without a pack copy.
    auto qkv_heads = qkv.view({batch_size, seq_len, num_heads + 2 * num_kv_heads, _head_dim});
    q_projected = qkv_heads.narrow(/*dim=*/2, 0, num_heads);
    k_projected = qkv_heads.narrow(/*dim=*/2, num_heads, num_kv_heads);
    value_states = qkv_heads.narrow(/*dim=*/2, num_heads + num_kv_heads, num_kv_heads).transpose(1, 2);
#endif
  }
#endif
#if !USE_NPU
#if USE_HIP
  else
#endif
  {
    q_projected = this->q_proj->forward(hidden_states).view(hidden_shape);
    k_projected = this->k_proj->forward(hidden_states).view(hidden_shape);
    value_states = this->v_proj->forward(hidden_states).view(hidden_shape).transpose(1, 2);
  }
#endif
  auto query_states = this->q_norm->forward(q_projected).transpose(1, 2);
  auto key_states = this->k_norm->forward(k_projected).transpose(1, 2);
  
  //LOG(INFO) << "Attention Position Emb";
  const torch::Tensor& position_embeddings_cos = std::get<0>(position_embeddings);
  const torch::Tensor& position_embeddings_sin = std::get<1>(position_embeddings);
  //const torch::Tensor& position_embeddings_sin = std::get<0>(position_embeddings);

  //LOG(INFO) << "Attention Rotary Postion";
  std::tie(query_states, key_states) = apply_rotary_pos_emb(
    query_states,
    key_states,
    position_embeddings_cos,
    position_embeddings_sin
    );
  
  //LOG(INFO) << "Attention Update KV";
  if (_kv_cache != NULL) {
    if (decode_context != nullptr) {
      std::tie(key_states, value_states) = _kv_cache->update_static(
        layer_idx, key_states, value_states, *decode_context);
    }
    else {
      std::tie(key_states, value_states) = _kv_cache->update(layer_idx, key_states, value_states, start_pos);
    }
  }

  //LOG(INFO) << "Attention Eager";
#if USE_GPU
  auto [attn_output, attn_weights] = gpu_flash_attention_forward(
    query_states,
    key_states,
    value_states,
    _num_key_value_groups,
    attention_mask,
    _scaling
  );
#elif USE_NPU
  auto [attn_output, attn_weights] = npu_flash_attention_forward(
    query_states,
    key_states,
    value_states,
    _num_key_value_groups,
    attention_mask,
    _scaling
  );
#elif USE_HIP
  torch::Tensor attn_output, attn_weights;
  if (smartllm::hip_ops::attention_enabled() && seq_len == 1 &&
      (_head_dim == 64 || _head_dim == 128 || _head_dim == 256)) {
    attn_output = smartllm::hip_ops::decode_attention(query_states, key_states, value_states,
        decode_context ? decode_context->positions : torch::Tensor(), _scaling);
    attn_output = attn_output.transpose(1, 2).contiguous();
  }
  else if (smartllm::hip_ops::attention_enabled() && seq_len > 1 &&
           start_pos == 0 && key_states.size(2) == seq_len) {
    // Full causal prefill has no cached prefix. ROCm LibTorch selects its
    // fused SDPA backend, retaining GQA instead of materializing repeated K/V.
    attn_output = at::scaled_dot_product_attention(query_states, key_states, value_states,
        c10::nullopt, 0.0, true, _scaling, _num_key_value_groups > 1);
    attn_output = attn_output.transpose(1, 2).contiguous();
  }
  else {
    std::tie(attn_output, attn_weights) = eager_attention_forward(
        query_states, key_states, value_states, _num_key_value_groups,
        attention_mask, _scaling, 0.0, false);
  }
#else
  auto [attn_output, attn_weights] = eager_attention_forward(
    query_states,
    key_states,
    value_states,
		_num_key_value_groups,
    attention_mask,
    _scaling,
    0.0,
		false
  );
#endif

  //LOG(INFO) << "Attention Output";
  attn_output = attn_output.reshape({batch_size, seq_len, -1}).contiguous();
  attn_output = this->o_proj(attn_output);
  if (_attention_tp && _attention_tp->getSize() > 1) {
    std::vector<torch::Tensor> tensors{attn_output};
    c10d::AllreduceOptions options;
    options.reduceOp = c10d::ReduceOp::SUM;
    TORCH_CHECK(_attention_tp->allreduce(tensors, options)->wait(), "Attention allreduce failed");
  }
  return {attn_output, attn_weights};
}

// ============ MLP ============
//
// See Gaussian Error Linear Units (Hendrycks et al., https://arxiv.org/abs/1606.08415) where the SiLU (Sigmoid Linear
// Unit) was originally introduced and coined, and see Sigmoid-Weighted Linear Units for Neural Network Function
// Approximation in Reinforcement Learning (Elfwing et al., https://arxiv.org/abs/1702.03118) and Swish: a Self-Gated
// Activation Function (Ramachandran et al., https://arxiv.org/abs/1710.05941v1) where the SiLU was experimented with
// later.
//
class SiLUActivation : public torch::nn::Module {
public:
  torch::Tensor forward(const torch::Tensor& input) {
    return torch::nn::functional::silu(input);
  }
};

Qwen3MLP::Qwen3MLP(
  int hidden_size,
  int intermediate_size,
  torch::TensorOptions tensor_options /*= torch::TensorOptions()*/,
  c10::intrusive_ptr<c10d::Backend> mlp_tp /*= nullptr*/
  ) {
  _mlp_tp = std::move(mlp_tp);
  const int tp_size = _mlp_tp ? _mlp_tp->getSize() : 1;
  TORCH_CHECK(tp_size > 0 && intermediate_size > 0 && intermediate_size % tp_size == 0,
              "MLP intermediate size must be divisible by TP size");
  intermediate_size /= tp_size;
  this->gate_proj = register_module("gate_proj", make_linear(
    hidden_size, intermediate_size, tensor_options, false
    ));
  this->up_proj = register_module("up_proj", make_linear(
    hidden_size, intermediate_size, tensor_options, false
    ));
  this->down_proj = register_module("down_proj", make_linear(
    intermediate_size, hidden_size, tensor_options, false
    ));
}

Qwen3MLP::~Qwen3MLP() {
}

void Qwen3MLP::prepare_fused_weights() {
#if USE_NPU || USE_HIP
#if USE_HIP
  if (!smartllm::hip_ops::enabled() || !this->gate_proj->weight.is_cuda()) return;
#endif
  if (!_gate_up_weight.defined()) {
    torch::NoGradGuard no_grad;
    _gate_up_weight = torch::cat({this->gate_proj->weight, this->up_proj->weight}, /*dim=*/0);
#if USE_HIP
    const int64_t rows = gate_proj->weight.size(0);
    gate_proj->weight.set_data(_gate_up_weight.narrow(0, 0, rows));
    up_proj->weight.set_data(_gate_up_weight.narrow(0, rows, rows));
#endif
  }
#endif
}
  
torch::Tensor Qwen3MLP::forward(const torch::Tensor& x) {
  torch::Tensor output;
#if USE_NPU
  //{
  //  // auto fused = torch::cat({this->gate_proj(x), this->up_proj(x)}, /*dim=*/-1);
  //  // return this->down_proj(at_npu::native::custom_ops::npu_swiglu(fused, /*dim=*/-1));
  //  auto fused = torch::linear(x, _gate_up_weight);
  //  return this->down_proj(at_npu::native::custom_ops::npu_swiglu(fused, /*dim=*/-1));
  //}
  auto fused = torch::linear(x, _gate_up_weight);
  output = this->down_proj(at_npu::native::custom_ops::npu_swiglu(fused, /*dim=*/-1));
#else
#if USE_HIP
  if (smartllm::hip_ops::enabled() && x.is_cuda()) {
    auto fused = torch::linear(x, _gate_up_weight);
    output = this->down_proj(smartllm::hip_ops::swiglu(fused));
  }
  else
#endif
  {
    SiLUActivation silu;
    output = this->down_proj(silu.forward(this->gate_proj(x)) * this->up_proj(x));
  }
#endif
  if (_mlp_tp && _mlp_tp->getSize() > 1) {
    std::vector<torch::Tensor> tensors{output};
    c10d::AllreduceOptions options;
    options.reduceOp = c10d::ReduceOp::SUM;
    // HCCL wait orders the current stream after reduction, before residual/norm.
    TORCH_CHECK(_mlp_tp->allreduce(tensors, options)->wait(), "MLP allreduce failed");
  }
  return output;
}

// ============ Decoder Layer ============
Qwen3DecoderLayer::Qwen3DecoderLayer(
  int hidden_size,
  int num_heads,
  int num_kv_heads,
  int head_dim,
  int intermediate_size,
  float rms_norm_eps,
  KVCache *kv_cache /*= NULL*/,
  torch::TensorOptions tensor_options /*= torch::TensorOptions()*/,
  c10::intrusive_ptr<c10d::Backend> mlp_tp /*= nullptr*/,
  c10::intrusive_ptr<c10d::Backend> attention_tp /*= nullptr*/
  ) {
  this->input_layernorm = register_module("input_layernorm", std::make_shared<RMSNorm>(hidden_size, rms_norm_eps));
  this->self_attn = register_module("self_attn", std::make_shared<Qwen3Attention>(
    hidden_size,
    num_heads,
    num_kv_heads,
    head_dim,
    rms_norm_eps,
    kv_cache,
    tensor_options,
    attention_tp
    ));
  this->post_attention_layernorm = register_module("post_attention_layernorm", std::make_shared<RMSNorm>(hidden_size, rms_norm_eps));
  this->mlp = register_module("mlp", std::make_shared<Qwen3MLP>(hidden_size, intermediate_size, tensor_options, mlp_tp));
}

Qwen3DecoderLayer::~Qwen3DecoderLayer() {
}

#if USE_NPU || USE_HIP
std::pair<torch::Tensor, torch::Tensor> Qwen3DecoderLayer::forward_split(
  const torch::Tensor& residual,
  const torch::Tensor& normed,
  const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
  const std::optional<torch::Tensor>& attention_mask,
  int start_pos /*= 0*/,
  int layer_idx /*= -1*/,
  const DecodeContext* decode_context /*= nullptr*/
  ) {
  torch::Tensor attn_out, attn_weights;
  std::tie(attn_out, attn_weights) = this->self_attn->forward(
    normed,
    position_embeddings,
    attention_mask,
    start_pos,
    layer_idx,
    decode_context
    );

  torch::Tensor mlp_in, rstd, attn_residual;
#if USE_NPU
  std::tie(mlp_in, rstd, attn_residual) =
    at_npu::native::custom_ops::npu_add_rms_norm(
      residual,
      attn_out,
      this->post_attention_layernorm->get_weight(),
      this->post_attention_layernorm->get_eps()
      );
#else
  std::tie(mlp_in, attn_residual) = smartllm::hip_ops::add_rms_norm(
      residual, attn_out, this->post_attention_layernorm->get_weight(),
      this->post_attention_layernorm->get_eps());
#endif
  return {this->mlp->forward(mlp_in), attn_residual};
}
#endif

torch::Tensor Qwen3DecoderLayer::forward(
  const torch::Tensor& hidden_states,
  const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
  const std::optional<torch::Tensor>& attention_mask,
  int start_pos /*= 0*/,
  int layer_idx /*= -1*/,
  const DecodeContext* decode_context /*= nullptr*/
  ) {
#if USE_NPU || USE_HIP
#if USE_HIP
  if (smartllm::hip_ops::enabled() && hidden_states.is_cuda()) {
#endif
  auto normed = this->input_layernorm->forward(hidden_states);
  auto [mlp_out, attn_residual] = this->forward_split(
    hidden_states,
    normed,
    position_embeddings,
    attention_mask,
    start_pos,
    layer_idx,
    decode_context
    );
  return attn_residual + mlp_out;
#if USE_HIP
  }
#endif
#endif
#if !USE_NPU
  //uint64_t time_start = mycommon::getMilliTime();
  //LOG(INFO) << "Qwen3DecoderLayer::forward layer_norm Input [" << format_tensor(hidden_states) << "]";
  auto hidden_states_new = this->input_layernorm->forward(hidden_states);
  //uint64_t time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "input layernorm Time[" << time_used << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward layer_norm Input2 [" << format_tensor(hidden_states) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward layer_norm Output [" << format_tensor(hidden_states_new) << "]";
  
  // Self Attention
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn hidden_states_new [" << format_tensor(hidden_states_new) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn position_embeddings_cos [" << format_tensor(std::get<0>(position_embeddings)) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn position_embeddings_sin [" << format_tensor(std::get<1>(position_embeddings)) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn attention_mask [" << format_tensor(attention_mask.value()) << "]";
  //time_start = mycommon::getMilliTime();
  torch::Tensor attn_weights;
  std::tie(hidden_states_new, attn_weights) = this->self_attn->forward(
    hidden_states_new,
    position_embeddings,
    attention_mask,
    start_pos,
    layer_idx,
    decode_context
    );
  //time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "attn Time[" << time_used << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn attn_output [" << format_tensor(hidden_states_new) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward self_attn attn_weights [" << format_tensor(attn_weights) << "]";
  //LOG(INFO) << "Qwen3DecoderLayer::forward post_norm ori [" << format_tensor(hidden_states) << "]";
  hidden_states_new = hidden_states + hidden_states_new;
  
  // Fully Connected
  auto residual = hidden_states_new;
  //time_start = mycommon::getMilliTime();
  //LOG(INFO) << "Qwen3DecoderLayer::forward post_norm Input [" << format_tensor(hidden_states_new) << "]";
  hidden_states_new = this->post_attention_layernorm->forward(hidden_states_new);
  //time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "post layer norm Time[" << time_used << "]";
  //time_start = mycommon::getMilliTime();
  //LOG(INFO) << "Qwen3DecoderLayer::forward post_norm Output [" << format_tensor(hidden_states_new) << "]";
  hidden_states_new = this->mlp->forward(hidden_states_new);
  //time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "mlp Time[" << time_used << "]";
  hidden_states_new = residual + hidden_states_new;
  return hidden_states_new;
#endif
}

// ============ RotaryEmbedding ============
Qwen3RotaryEmbedding::Qwen3RotaryEmbedding(
  int64_t head_dim,
  double rope_theta /*= 1000000.0*/,
  torch::Device device /*= torch::kCPU*/
  ) {
  _head_dim = head_dim;
  _rope_theta = rope_theta;
  auto [computed_inv_freq, factor] = compute_default_rope_parameters(head_dim, rope_theta, device);
  _attention_scaling = factor;

  _inv_freq = register_buffer("inv_freq", computed_inv_freq);
  _original_inv_freq = register_buffer("original_inv_freq", computed_inv_freq.clone());
}

std::tuple<torch::Tensor, double> Qwen3RotaryEmbedding::compute_default_rope_parameters(
  int64_t head_dim,
  double rope_theta,
  torch::Device device) {
  
  auto arange_tensor = torch::arange(0, head_dim, 2, torch::TensorOptions().dtype(torch::kInt64).device(device));
  auto exponent = arange_tensor.to(torch::kFloat32) / static_cast<double>(head_dim);
  auto inv_freq = 1.0 / torch::pow(rope_theta, exponent);
  double attention_factor = 1.0;
  return std::make_tuple(inv_freq, attention_factor);
}

void Qwen3RotaryEmbedding::prepare_device(torch::Device device) {
  if (_inv_freq.device() != device || _inv_freq.scalar_type() != torch::kFloat32) {
    torch::NoGradGuard no_grad;
    auto values = compute_default_rope_parameters(_head_dim, _rope_theta, device);
    _inv_freq.set_data(std::get<0>(values));
    _original_inv_freq.set_data(std::get<0>(values).clone());
  }
}

std::pair<torch::Tensor, torch::Tensor> Qwen3RotaryEmbedding::forward(
  const torch::Tensor& x,
  const torch::Tensor& position_ids
  ) {
  torch::NoGradGuard no_grad;

  TORCH_CHECK(_inv_freq.device() == x.device() && _inv_freq.scalar_type() == torch::kFloat32,
              "RoPE frequencies must be FP32 on the input device; call prepare_device() before forward");
  int64_t batch_size = position_ids.size(0);
  auto inv_freq_expanded = _inv_freq
    .unsqueeze(0).unsqueeze(-1)
    .expand({batch_size, -1, 1});

  auto position_ids_expanded = position_ids.unsqueeze(1).to(torch::kFloat32);

  auto freqs = torch::matmul(inv_freq_expanded, position_ids_expanded).transpose(1, 2);

  auto emb = torch::cat({freqs, freqs}, /*dim=*/-1);

  auto cos = (emb.cos() * _attention_scaling).to(x.dtype());
  auto sin = (emb.sin() * _attention_scaling).to(x.dtype());

  return {cos, sin};
}

// ============ Model ============

inline torch::Tensor make_causal_mask(
  int64_t seq_len,
  torch::Dtype dtype = torch::kFloat32,
  torch::Device device = torch::kCPU
  ) {
  // 1. 在 Softmax 中使用 -1e4f 或 -1e9f 足以让概率彻底归零，同时避免极端下溢
  constexpr float MIN_VAL = -1e4f;

  // 2. 创建 seq_len x seq_len 的常数矩阵
  auto mask = torch::full({seq_len, seq_len}, MIN_VAL, torch::dtype(dtype).device(device));

  // 3. triu(1) 仅保留对角线上方为 MIN_VAL，其余位置清零
  mask = torch::triu(mask, /*diagonal=*/1);

  // 4. unsqueeze 扩展至 [1, 1, seq_len, seq_len]
  return mask.unsqueeze(0).unsqueeze(0);
}

Qwen3Model::Qwen3Model(
  int vocab_size,
  int hidden_size,
  int num_layers,
  int num_heads,
  int num_kv_heads,
  int head_dim,
  int intermediate_size,
  float rms_norm_eps,
  KVCache *kv_cache /*= NULL*/,
  torch::TensorOptions tensor_options /*= torch::TensorOptions()*/,
  c10::intrusive_ptr<c10d::Backend> mlp_tp /*= nullptr*/,
  c10::intrusive_ptr<c10d::Backend> attention_tp /*= nullptr*/
  ) {
  _kv_cache = kv_cache;
  this->embed_tokens = register_module("embed_tokens", make_embedding(
    vocab_size, hidden_size, tensor_options
    ));

  this->layers = register_module("layers", torch::nn::ModuleList());
  for (int i = 0; i < num_layers; i++) {
    this->layers->push_back(std::make_shared<Qwen3DecoderLayer>(
      hidden_size,
      num_heads,
      num_kv_heads,
      head_dim,
      intermediate_size,
      rms_norm_eps,
      kv_cache,
      tensor_options,
      mlp_tp,
      attention_tp
      ));
  }

  this->norm = register_module("norm", std::make_shared<RMSNorm>(hidden_size, rms_norm_eps));
    
  this->rotary_emb = register_module("rotary_emb", std::make_shared<Qwen3RotaryEmbedding>(head_dim, 1000000.0, tensor_options.device()));
}

Qwen3Model::~Qwen3Model() {
}

void Qwen3Model::prepare_fused_weights() {
  this->rotary_emb->prepare_device(this->embed_tokens->weight.device());
  for (int i = 0; i < this->layers->size(); i++) {
    Qwen3DecoderLayer *layer = (Qwen3DecoderLayer *)this->layers[i].get();
    layer->self_attn->prepare_fused_weights();
    layer->mlp->prepare_fused_weights();
  }
}

std::tuple<torch::Tensor, torch::Tensor> Qwen3Model::prepare(
  const std::vector<int64_t>& input_ids,
  int start_pos /*= 0*/
  ) {

  auto device = this->embed_tokens->weight.device();
  torch::Tensor tensor_input_ids = torch::from_blob(
    (void *)input_ids.data(), 
    {1, static_cast<int64_t>(input_ids.size())}, 
    torch::kInt64
    ).to(device);
  auto inputs_embeds = this->embed_tokens->forward(tensor_input_ids);

  int64_t seq_len = inputs_embeds.size(1);

  auto position_ids = torch::arange(seq_len, torch::device(inputs_embeds.device()).dtype(torch::kInt64)) + start_pos;

  position_ids = position_ids.unsqueeze(0);

  return std::make_tuple(inputs_embeds, position_ids);
}

torch::Tensor Qwen3Model::forward(
  const std::vector<int64_t>& input_ids,
  int start_pos /*= 0*/
  ) {
  
  auto [hidden_states, position_ids] = prepare(input_ids, start_pos);
  return forward_hidden(hidden_states, position_ids, start_pos, nullptr);
}

torch::Tensor Qwen3Model::forward(
    const std::vector<std::vector<int64_t>>& input_ids, int start_pos) {
  TORCH_CHECK(!input_ids.empty() && !input_ids.front().empty(), "Batch input must be nonempty");
  const int64_t batch_size = input_ids.size();
  int64_t seq_len = 0;
  for (const auto& row : input_ids) {
    TORCH_CHECK(!row.empty(), "Batch input rows must be nonempty");
    seq_len = std::max(seq_len, static_cast<int64_t>(row.size()));
  }
  TORCH_CHECK(start_pos >= 0, "Invalid start position");
  std::vector<int64_t> flat_ids;
  flat_ids.reserve(batch_size * seq_len);
  for (const auto& row : input_ids) {
    for (int64_t id : row) {
      TORCH_CHECK(id >= 0 && id < embed_tokens->weight.size(0), "Token is outside the vocabulary");
      flat_ids.push_back(id);
    }
    // Right padding is after every valid query, so the causal mask excludes it.
    flat_ids.insert(flat_ids.end(), seq_len - row.size(), 0);
  }
  const auto device = embed_tokens->weight.device();
  auto ids = torch::tensor(flat_ids, torch::TensorOptions().dtype(torch::kInt64))
    .view({batch_size, seq_len}).to(device);
  auto hidden_states = embed_tokens->forward(ids);
  auto positions = (torch::arange(seq_len, ids.options()) + start_pos)
    .unsqueeze(0).expand({batch_size, seq_len});
  return forward_hidden(hidden_states, positions, start_pos, nullptr);
}

torch::Tensor Qwen3Model::forward_static_decode(
    const torch::Tensor& input_ids, const DecodeContext& context) {
  torch::NoGradGuard no_grad;
  const auto device = this->embed_tokens->weight.device();
#if USE_GPU
  TORCH_CHECK(false, "Static decode supports CPU and NPU builds only");
#endif
  TORCH_CHECK(_kv_cache != nullptr, "Static decode needs a KV cache");
  TORCH_CHECK(context.context_len > 0, "Invalid decode context length");
  TORCH_CHECK(input_ids.defined() && input_ids.dim() == 2 && input_ids.size(0) > 0 &&
              input_ids.size(1) == 1 &&
              input_ids.scalar_type() == torch::kInt64 && input_ids.device() == device,
              "Static token input must be int64 [B,1] on the model device");
  TORCH_CHECK(context.positions.defined() && context.positions.dim() == 1 &&
              (context.positions.numel() == 1 || context.positions.numel() == input_ids.size(0)) &&
              context.positions.scalar_type() == torch::kInt64 && context.positions.device() == device,
              "Static positions must be int64 [B] or shared [1] on the model device");
  auto hidden_states = this->embed_tokens->forward(input_ids);
  return forward_hidden(hidden_states, context.positions.view({-1,1}), 0, &context);
}

torch::Tensor Qwen3Model::forward_hidden(
    torch::Tensor hidden_states, const torch::Tensor& position_ids,
    int start_pos, const DecodeContext* decode_context) {
  
  //uint64_t time_start = mycommon::getMilliTime();
  auto position_embeddings = this->rotary_emb->forward(hidden_states, position_ids);
  //uint64_t time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "rotary_emb Time[" << time_used << "]";
  
  bool is_decode = (hidden_states.size(1) == 1 && start_pos > 0);

  //LOG(INFO) << "Decode[" << is_decode << "]";

  std::optional<torch::Tensor> attention_mask;
  if (decode_context != nullptr) {
    // Future cache slots may contain another request's data: always mask them.
    auto slots = torch::arange(decode_context->context_len, position_ids.options());
    attention_mask = slots.view({1,1,1,-1}).gt(decode_context->positions.view({-1,1,1,1}));
  }
  else if (!is_decode) {
    attention_mask = make_causal_mask(hidden_states.size(1), hidden_states.scalar_type(), hidden_states.device());
    if (_kv_cache != nullptr && start_pos > 0) {
      auto prefix = torch::zeros({1, 1, hidden_states.size(1), start_pos}, attention_mask->options());
      attention_mask = torch::cat({prefix, *attention_mask}, -1);
    }
  }
  
  //time_start = mycommon::getMilliTime();
#if USE_NPU || USE_HIP
#if USE_HIP
  if (smartllm::hip_ops::enabled() && hidden_states.is_cuda()) {
#endif
  const int num_layers = this->layers->size();
  auto *first = (Qwen3DecoderLayer *)this->layers[0].get();
  torch::Tensor normed = first->input_layernorm->forward(hidden_states);
  for (int i = 0; i < num_layers; i++) {
    Qwen3DecoderLayer *layer = (Qwen3DecoderLayer *)this->layers[i].get();
    torch::Tensor mlp_out, attn_residual;
    std::tie(mlp_out, attn_residual) = layer->forward_split(
      hidden_states,
      normed,
      position_embeddings,
      attention_mask,
      start_pos,
      i,
      decode_context
      );
    RMSNorm *next_norm = this->norm.get();
    if (i + 1 < num_layers) {
      Qwen3DecoderLayer *next = (Qwen3DecoderLayer *)this->layers[i + 1].get();
      next_norm = next->input_layernorm.get();
    }
    torch::Tensor rstd;
#if USE_NPU
    std::tie(normed, rstd, hidden_states) =
      at_npu::native::custom_ops::npu_add_rms_norm(
        attn_residual,
        mlp_out,
        next_norm->get_weight(),
        next_norm->get_eps()
        );
#else
    std::tie(normed, hidden_states) = smartllm::hip_ops::add_rms_norm(
        attn_residual, mlp_out, next_norm->get_weight(), next_norm->get_eps());
#endif
  }
  // normed is RMSNorm(attn_residual + mlp_out). The last call uses the final norm,
  // so this is the tensor lm_head consumes.
  return normed;
#if USE_HIP
  }
#endif
#endif
#if !USE_NPU
  for (int i = 0; i < this->layers->size(); i++) {
    Qwen3DecoderLayer *layer = (Qwen3DecoderLayer *)this->layers[i].get();
    hidden_states = layer->forward(
      hidden_states,
      position_embeddings,
      attention_mask,
      start_pos,
      i,
      decode_context
      );
  }
  //time_used = mycommon::getMilliTime() - time_start;
  //LOG(INFO) << "layer Time[" << time_used << "]";
  hidden_states = this->norm->forward(hidden_states);
  
  return hidden_states;
#endif
}

// ============ Top-level Model ============
Qwen3ForCausalLM::Qwen3ForCausalLM(
  int vocab_size,
  int hidden_size,
  int num_layers,
  int num_heads,
  int num_kv_heads,
  int head_dim,
  int intermediate_size,
  float rms_norm_eps,
  KVCache *kv_cache /*= NULL*/,
  torch::TensorOptions tensor_options /*= torch::TensorOptions()*/,
  c10::intrusive_ptr<c10d::Backend> mlp_tp /*= nullptr*/,
  c10::intrusive_ptr<c10d::Backend> attention_tp /*= nullptr*/
  ) {
  this->model = register_module("model", std::make_shared<Qwen3Model>(
    vocab_size,
    hidden_size,
    num_layers,
    num_heads,
    num_kv_heads,
    head_dim,
    intermediate_size,
    rms_norm_eps,
    kv_cache,
    tensor_options,
    mlp_tp,
    attention_tp
    ));

  this->lm_head = register_module("lm_head", make_linear(
    hidden_size, vocab_size, tensor_options, false
    ));
}

Qwen3ForCausalLM::~Qwen3ForCausalLM() {
}
  
WeightFilter Qwen3ForCausalLM::weight_filter(int tp_rank, int tp_size) {
  TORCH_CHECK(tp_size > 0 && tp_rank >= 0 && tp_rank < tp_size, "Invalid Qwen3 TP rank/size");
  if (tp_size == 1) {
    return {};
  }
  return [tp_rank, tp_size](const std::string& name, torch::Tensor& weight) {
    // Checkpoint Linear weights are [out_features, in_features].
    for (const auto& projection : {std::string("gate_proj"), std::string("up_proj"), std::string("down_proj")}) {
      const auto suffix = ".mlp." + projection + ".weight";
      if (name == projection + ".weight" ||
          name == "mlp." + projection + ".weight" ||
          (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
          ) {
        const int dim = projection == "down_proj" ? 1 : 0;
        TORCH_CHECK(weight.dim() == 2 && weight.size(dim) % tp_size == 0, "MLP weight cannot be evenly sharded: ", name);
        const auto size = weight.size(dim) / tp_size;
        weight = weight.narrow(dim, tp_rank * size, size).contiguous();
        break;
      }
    }
    return true;
  };
}

void Qwen3ForCausalLM::prepare_fused_weights() {
  return this->model->prepare_fused_weights();
}
  
torch::Tensor Qwen3ForCausalLM::forward_static_decode(
    const torch::Tensor& input_ids, const DecodeContext& context) {
  torch::NoGradGuard no_grad;
  return this->lm_head(this->model->forward_static_decode(input_ids, context));
}

torch::Tensor Qwen3ForCausalLM::forward(
  const std::vector<int64_t>& input_ids,
  int logits_to_keep /*= 1*/,
  int start_pos /*= 0*/
  ) {
  torch::NoGradGuard no_grad;
  auto hidden_states = this->model->forward(
    input_ids,
    start_pos
    );
  
  int64_t seq_len = hidden_states.size(1);
  torch::Tensor target_states;
  if (logits_to_keep > 0 && logits_to_keep < seq_len) {
    // 在序列维度 (dim=1) 上切片截取最后的 logits_to_keep 个 Token, 截取后形状为: [batch_size, logits_to_keep, hidden_size]
    // slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    // logits = self.lm_head(hidden_states[:, slice_indices, :])
    target_states = hidden_states.slice(
      1,                        // dim
      seq_len - logits_to_keep, // start
      seq_len                   // end
      );
  }
  else {
    target_states = hidden_states;
  }
  return this->lm_head(target_states);
}


torch::Tensor Qwen3ForCausalLM::forward(
    const std::vector<std::vector<int64_t>>& input_ids, int logits_to_keep, int start_pos) {
  torch::NoGradGuard no_grad;
  auto hidden_states = model->forward(input_ids, start_pos);
  const int64_t seq_len = hidden_states.size(1);
  if (logits_to_keep > 0 && logits_to_keep < seq_len) {
    const bool equal_lengths = std::all_of(input_ids.begin(), input_ids.end(),
      [seq_len](const auto& row) { return static_cast<int64_t>(row.size()) == seq_len; });
    if (equal_lengths) {
      hidden_states = hidden_states.slice(1, seq_len - logits_to_keep, seq_len);
    }
    else {
      auto selected = torch::zeros({hidden_states.size(0), logits_to_keep, hidden_states.size(2)},
                                   hidden_states.options());
      for (int64_t b = 0; b < hidden_states.size(0); ++b) {
        const int64_t length = input_ids[b].size();
        const int64_t keep = std::min<int64_t>(logits_to_keep, length);
        selected[b].narrow(0, 0, keep).copy_(hidden_states[b].slice(0, length - keep, length));
      }
      hidden_states = selected;
    }
  }
  return lm_head(hidden_states);
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
