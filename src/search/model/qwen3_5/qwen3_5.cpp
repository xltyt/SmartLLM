#include "qwen3_5.h"
#include "qwen3_5_utils.h"
#include "kv_cache.h"
#include <algorithm>
#include <cmath>
#if USE_SAIL
#include "deepgemm/sail/sail_linear.h"
#elif USE_HIPBLASLT
#include "deepgemm/hip/hip_linear.h"
#endif
#if USE_NPU
#include <torch_npu/csrc/aten/CustomFunctions.h>
#endif

Qwen35RMSNorm::Qwen35RMSNorm(int hidden_size, float eps, torch::TensorOptions tensor_options) :
  _eps(eps) {
  _weight = register_parameter("weight", torch::zeros({hidden_size}, tensor_options));
}

torch::Tensor Qwen35RMSNorm::forward(const torch::Tensor& x, torch::Tensor* residual) {
  // Add + RMSNorm 融合前，残差加法由调用方完成（4847908）
  // auto x_f32 = x.to(torch::kFloat32);
  // auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
  // return (normed * (1.0 + _weight.to(torch::kFloat32))).to(x.scalar_type());
#if USE_NPU
  if (x.device().is_privateuseone()) {
    if (!_scale.defined()) {
      _scale = 1.0 + _weight;
    }
    if (residual) {
      auto [normed, rstd, sum] = at_npu::native::custom_ops::npu_add_rms_norm(*residual, x, _scale, _eps);
      *residual = sum;
      return normed;
    }
    return std::get<0>(at_npu::native::custom_ops::npu_rms_norm(x.contiguous(), _scale, _eps));
  }
#elif USE_HIP || USE_SAIL
  if (x.is_cuda()) {
    return gpu_rms_norm(x, _weight, _eps, residual);
  }
#endif
  if (residual) *residual = *residual + x;
  auto x_f32 = (residual ? *residual : x).to(torch::kFloat32);
  auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
  return (normed * (1.0 + _weight.to(torch::kFloat32))).to(x.scalar_type());
}

Qwen35RMSNormGated::Qwen35RMSNormGated(int hidden_size, float eps, torch::TensorOptions tensor_options) :
  _eps(eps) {
  _weight = register_parameter("weight", torch::ones({hidden_size}, tensor_options));
}

torch::Tensor Qwen35RMSNormGated::forward(const torch::Tensor& x, const torch::Tensor& gate) {
#if USE_HIP || USE_SAIL
  if (x.is_cuda() && x.dim() == 4 && x.size(-1) == 128 && x.is_contiguous() &&
      x.numel() > 0 && x.size(0) <= 65535 && x.size(1) <= 65535 &&
      (x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kHalf) &&
      gate.sizes() == x.sizes() && gate.stride(-1) == 1 && gate.device() == x.device() &&
      gate.scalar_type() == x.scalar_type() && _weight.scalar_type() == x.scalar_type()) {
    return gpu_rms_norm_gated(x, gate, _weight, _eps);
  }
#endif
  auto x_f32 = x.to(torch::kFloat32);
  auto normed = x_f32 * torch::rsqrt(x_f32.pow(2).mean(-1, true) + _eps);
  auto scaled = _weight * normed.to(x.scalar_type());
  return (scaled * torch::silu(gate.to(torch::kFloat32))).to(x.scalar_type());
}

// All projections created by make_linear are bias-free.
static torch::Tensor qwen35_linear(const torch::Tensor& input, const torch::Tensor& weight) {
#if USE_SAIL
  if (auto out = smartllm::try_sail_bf16_linear(input, weight)) return *out;
#elif USE_HIPBLASLT
  if (auto out = smartllm::try_hip_bf16_linear(input, weight)) return *out;
#endif
  return torch::linear(input, weight);
}

static torch::nn::Linear make_linear(int in, int out, const torch::TensorOptions& tensor_options) {
  auto linear = torch::nn::Linear(torch::nn::LinearOptions(1, 1).bias(false));
  linear->options = torch::nn::LinearOptions(in, out).bias(false);
  linear->weight.set_data(torch::empty({out, in}, tensor_options));
  return linear;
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
  _value_dim(num_v_heads * head_v_dim) {

  TORCH_CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0, "GDN value heads must be divisible by key heads");
  _num_key_value_groups = num_v_heads / num_k_heads;
  const int conv_dim = 2 * _key_dim + _value_dim;
  in_proj_qkv = register_module("in_proj_qkv", make_linear(hidden_size, conv_dim, tensor_options));
  in_proj_z = register_module("in_proj_z", make_linear(hidden_size, _value_dim, tensor_options));
  in_proj_b = register_module("in_proj_b", make_linear(hidden_size, num_v_heads, tensor_options));
  in_proj_a = register_module("in_proj_a", make_linear(hidden_size, num_v_heads, tensor_options));
  conv1d = register_module("conv1d", torch::nn::Conv1d(
    torch::nn::Conv1dOptions(conv_dim, conv_dim, conv_kernel_size)
      .groups(conv_dim)
      .padding(conv_kernel_size - 1)
      .bias(false)));
  conv1d->to(tensor_options.device(), tensor_options.dtype().toScalarType());
  dt_bias = register_parameter("dt_bias", torch::ones({num_v_heads}, tensor_options));
  A_log = register_parameter("A_log", torch::empty({num_v_heads}, tensor_options));
  norm = register_module("norm", std::make_shared<Qwen35RMSNormGated>(head_v_dim, rms_norm_eps, tensor_options));
  out_proj = register_module("out_proj", make_linear(_value_dim, hidden_size, tensor_options));
}

torch::Tensor Qwen35GatedDeltaNet::causal_conv1d(
  const torch::Tensor& mixed_qkv,
  torch::Tensor* conv_state,
  const std::optional<torch::Tensor>& padding_mask
  ) {
  const auto seq_len = mixed_qkv.size(2);
  const auto kernel_size = conv1d->weight.size(2);
  if (conv_state && conv_state->defined()) {
    // 拼接历史输入，更新窗口，只保留新增位置的卷积输出。首次 Prefill 的预分配窗口全为零。
    // conv_state [batch_size, conv_dim, kernel_size] 与 mixed_qkv [batch_size, conv_dim, seq_len] 沿时间轴拼接。
    auto input = torch::cat({*conv_state, mixed_qkv}, 2);
    if (padding_mask) {
      // 拼接后的每行从有效长度 L 开始取 K 个位置，跳过右侧 padding。
      auto lengths = padding_mask->sum(1, true, torch::kInt64);
      auto indices = lengths + torch::arange(kernel_size, lengths.options());
      conv_state->copy_(input.gather(2, indices.unsqueeze(1).expand_as(*conv_state)));
    }
    else {
      conv_state->copy_(input.slice(2, -kernel_size));
    }
    // 无填充，out 为 [batch_size, conv_dim, seq_len + 1]。27B 单 token 解码时为 [batch_size, 10240, 2]。
    auto out = torch::nn::functional::conv1d(
      // [batch_size, conv_dim, kernel_size + seq_len]，27B 单 token 解码时为 [batch_size, 10240, 5]
      input,
      // [conv_dim, 1, kernel_size]，27B 为 [10240, 1, 4]
      conv1d->weight,
      // conv_dim 组，每组一个通道
      torch::nn::functional::Conv1dFuncOptions().groups(input.size(1))
      );
    // 丢弃首个旧位置，保留本次输入对应的 [batch_size, conv_dim, seq_len]。
    return torch::silu(out.slice(2, -seq_len));
  }
  if (conv_state) {
    // Prefill：保留末尾 kernel_size 个位置，短序列左侧补零。
    const auto keep = std::min(seq_len, kernel_size);
    *conv_state = mixed_qkv.new_zeros({mixed_qkv.size(0), mixed_qkv.size(1), kernel_size});
    conv_state->slice(2, -keep).copy_(mixed_qkv.slice(2, -keep));
  }
  // 两侧各填充 kernel_size - 1 个零，卷积后 [batch_size, C, seq_len + kernel_size - 1]，取前 seq_len 个位置得到 [batch_size, C, seq_len]。
  return torch::silu(conv1d->forward(mixed_qkv).narrow(2, 0, seq_len));
}

torch::Tensor Qwen35GatedDeltaNet::forward(
  const torch::Tensor& hidden_states,
  torch::Tensor* conv_state,
  torch::Tensor* recurrent_state,
  const std::optional<torch::Tensor>& padding_mask
  ) {
  const auto batch_size = hidden_states.size(0);
  const auto seq_len = hidden_states.size(1);
  // 在更新卷积窗口前检查历史矩阵，避免错误的 batch 或头数被广播。
  std::optional<torch::Tensor> initial_state;
  TORCH_CHECK(!recurrent_state || recurrent_state != conv_state, "GDN states must be distinct");
  if (recurrent_state && recurrent_state->defined()) {
    const int64_t shape[] = {batch_size, _value_dim / _head_v_dim, _head_k_dim, _head_v_dim};
    TORCH_CHECK(recurrent_state->sizes() == torch::IntArrayRef(shape),
                "Expected GDN recurrent_state shape ", torch::IntArrayRef(shape),
                ", got ", recurrent_state->sizes());
    TORCH_CHECK(recurrent_state->scalar_type() == torch::kFloat32, "GDN recurrent_state must be FP32");
    TORCH_CHECK(recurrent_state->device() == hidden_states.device(), "GDN recurrent_state device mismatch");
    initial_state = *recurrent_state;
  }

  // GDN QKVZ 融合前，QKV 和 Z 分别投影，Z 展平为二维（35ba00c）
  // auto mixed_qkv = in_proj_qkv->forward(hidden_states).transpose(1, 2);
  // auto z = in_proj_z->forward(hidden_states).reshape({-1, _head_v_dim});
  const bool decode = seq_len == 1 && initial_state && !padding_mask;
  torch::Tensor mixed_qkv, z, ab;
  if (_qkvz_weight.defined()) {
    // auto qkvz = torch::linear(hidden_states, _qkvz_weight);
    torch::Tensor qkvz;
#if USE_SAIL
    // 仅小批量 Decode 合并 A/B。未命中 DeepGEMM 时沿用两次投影。
    if (decode && batch_size <= 16 && _qkvzab_weight.defined()) {
      if (auto packed = smartllm::try_sail_bf16_linear(hidden_states, _qkvzab_weight)) {
        qkvz = packed->narrow(-1, 0, _qkvz_weight.size(0));
        ab = packed->narrow(-1, _qkvz_weight.size(0), _ab_weight.size(0));
      }
    }
#endif
    if (!qkvz.defined()) qkvz = qwen35_linear(hidden_states, _qkvz_weight);
    const auto conv_dim = in_proj_qkv->weight.size(0);
    mixed_qkv = qkvz.narrow(-1, 0, conv_dim);
    z = qkvz.narrow(-1, conv_dim, _value_dim);
  }
  else {
    mixed_qkv = in_proj_qkv->forward(hidden_states);
    z = in_proj_z->forward(hidden_states);
  }
  // 保留 batch 和序列维度，避免展平跨行的 Z 切片时触发拷贝。
  z = z.view({batch_size, seq_len, -1, _head_v_dim});
  // auto b = in_proj_b->forward(hidden_states);
  // auto a = in_proj_a->forward(hidden_states);
  torch::Tensor a, b;
  if (_ab_weight.defined()) {
    if (!ab.defined()) ab = torch::linear(hidden_states, _ab_weight);
    const auto heads = in_proj_a->weight.size(0);
    // PLA 和 AITER Decode 需要连续的 A/B。多行时一次转排，单行和 Prefill 只取视图。
    if (decode) {
      auto planes = ab.view({batch_size, 2, heads}).transpose(0, 1).contiguous();
      a = planes[0].unsqueeze(1);
      b = planes[1].unsqueeze(1);
    }
    else {
      a = ab.narrow(-1, 0, heads);
      b = ab.narrow(-1, heads, heads);
    }
  }
  else {
    b = in_proj_b->forward(hidden_states);
    a = in_proj_a->forward(hidden_states);
  }

  std::vector<torch::Tensor> qkv;
#if USE_HIP || USE_SAIL
  if (mixed_qkv.is_cuda() && mixed_qkv.stride(-1) == 1 && conv1d->weight.size(2) == 4 &&
      (mixed_qkv.scalar_type() == torch::kBFloat16 || mixed_qkv.scalar_type() == torch::kHalf) &&
      conv_state && conv_state->defined() && conv_state->is_contiguous() &&
      (!padding_mask || padding_mask->scalar_type() == torch::kBool) &&
      batch_size > 0 && batch_size <= 65535 && seq_len > 0 && seq_len <= 65535) {
    qkv = gpu_causal_conv1d_qkv(mixed_qkv, conv1d->weight, *conv_state, _key_dim, padding_mask);
  }
  else
#endif
  {
    // causal_conv1d 输入和输出均为 [batch_size, conv_dim, seq_len]，转置后为 [batch_size, seq_len, conv_dim]。
    // QKVZ 融合前，QKV 在投影后已经转置（35ba00c）
    // mixed_qkv = causal_conv1d(mixed_qkv, conv_state, padding_mask).transpose(1, 2);
    // 卷积融合前的 Torch 路径（2b7cbea），保留给无缓存及其他配置。
    mixed_qkv = causal_conv1d(mixed_qkv.transpose(1, 2), conv_state, padding_mask).transpose(1, 2);
    qkv = mixed_qkv.split_with_sizes({_key_dim, _key_dim, _value_dim}, -1);
  }
  auto query = qkv[0].reshape({batch_size, seq_len, -1, _head_k_dim});
  auto key = qkv[1].reshape({batch_size, seq_len, -1, _head_k_dim});
  auto value = qkv[2].reshape({batch_size, seq_len, -1, _head_v_dim});
  auto project = [&](const torch::Tensor& output) {
    // QKVZ 融合前，递推输出与二维 Z 对齐（35ba00c）
    // auto normed = norm->forward(output.reshape({-1, _head_v_dim}), z);
    auto normed = norm->forward(output.reshape_as(z), z);
    // return out_proj->forward(normed.reshape({batch_size, seq_len, _value_dim}));
    return qwen35_linear(normed.reshape({batch_size, seq_len, _value_dim}), out_proj->weight);
  };
#if USE_SAIL_PLA || USE_HIP_AITER_GDN
  // 专用算子直接处理 27B 的分组头。其他配置保留原始递推。
  const bool use_fused_gdn = query.is_cuda() && query.size(2) == 16 && value.size(2) == 48 &&
    _head_k_dim == 128 && _head_v_dim == 128 && (!initial_state || initial_state->is_contiguous()) &&
#if USE_HIP_AITER_GDN
    aiter_gdn_supported(query);
#else
    (query.scalar_type() == torch::kBFloat16 || query.scalar_type() == torch::kHalf);
#endif
  // Decode 接收原始 a/b，在当前槽位视图上直接更新状态。
  if (use_fused_gdn && decode) {
    return project(gpu_gdn_decode(query, key, value, a, b, A_log, dt_bias, *initial_state));
  }
#else
  constexpr bool use_fused_gdn = false;
#endif
  auto beta = b.sigmoid();
  auto g = -A_log.to(torch::kFloat32).exp() * torch::softplus(a.to(torch::kFloat32) + dt_bias);
  if (padding_mask) {
    // padding 不衰减历史，也不写入新值：exp(g) = 1，beta = 0。
    auto padding = padding_mask->eq(0).unsqueeze(-1);
    g.masked_fill_(padding, 0);
    beta.masked_fill_(padding, 0);
  }
  // 接入 PLA / AITER 前，Prefill 和 Decode 都先扩展 Q、K，再逐 token 递推（51b82ca）
  // if (_num_key_value_groups > 1) {
  //   query = query.repeat_interleave(_num_key_value_groups, 2);
  //   key = key.repeat_interleave(_num_key_value_groups, 2);
  // }
  // auto [output, state] = torch_recurrent_gated_delta_rule(
  //   query,
  //   key,
  //   value,
  //   g,
  //   beta,
  //   initial_state,
  //   recurrent_state != nullptr,
  //   true
  //   );
  if (!use_fused_gdn && _num_key_value_groups > 1) {
    query = query.repeat_interleave(_num_key_value_groups, 2);
    key = key.repeat_interleave(_num_key_value_groups, 2);
  }

  // Prefill 从零矩阵开始，Decode 或后续分块从上一次的最终矩阵继续递推。
  auto [output, state] =
#if USE_SAIL_PLA || USE_HIP_AITER_GDN
    use_fused_gdn ? gpu_gdn_prefill(query, key, value, g, beta, initial_state, recurrent_state != nullptr) :
#endif
    torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state, recurrent_state != nullptr, true);
  if (recurrent_state) {
    if (recurrent_state->defined()) {
      recurrent_state->copy_(state.value());
    }
    else {
      *recurrent_state = state.value();
    }
  }
  // 接入专用递推前，输出处理尚未提取为 Prefill 和 Decode 共用的 project（51b82ca）
  // output = norm->forward(output.reshape({-1, _head_v_dim}), z);
  // return out_proj->forward(output.reshape({batch_size, seq_len, _value_dim}));
  return project(output);
}

Qwen35Attention::Qwen35Attention(
  int hidden_size,
  int num_heads,
  int num_kv_heads,
  int head_dim,
  float rms_norm_eps,
  torch::TensorOptions tensor_options,
  KVCache* kv_cache,
  int kv_cache_idx
  ) :
  _kv_cache(kv_cache),
  _kv_cache_idx(kv_cache_idx),
  _head_dim(head_dim) {

  TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0, "Invalid GQA head counts");
  _num_key_value_groups = num_heads / num_kv_heads;
  q_proj = register_module("q_proj", make_linear(hidden_size, num_heads * head_dim * 2, tensor_options));
  k_proj = register_module("k_proj", make_linear(hidden_size, num_kv_heads * head_dim, tensor_options));
  v_proj = register_module("v_proj", make_linear(hidden_size, num_kv_heads * head_dim, tensor_options));
  o_proj = register_module("o_proj", make_linear(num_heads * head_dim, hidden_size, tensor_options));
  q_norm = register_module("q_norm", std::make_shared<Qwen35RMSNorm>(head_dim, rms_norm_eps, tensor_options));
  k_norm = register_module("k_norm", std::make_shared<Qwen35RMSNorm>(head_dim, rms_norm_eps, tensor_options));
}

// 沿最后一维平分旋转部分，将 [x1, x2] 变换为 [-x2, x1]。
static torch::Tensor rotate_half(const torch::Tensor& x) {
  auto halves = x.chunk(2, -1);
  return torch::cat({-halves[1], halves[0]}, -1);
}

static std::pair<torch::Tensor, torch::Tensor> apply_rotary_pos_emb(
  const torch::Tensor& query,
  const torch::Tensor& key,
  const torch::Tensor& cos,
  const torch::Tensor& sin
  ) {
  // 1. 将 cos、sin 从 [B, S, rotary_dim] 扩展到 [B, 1, S, rotary_dim]，沿注意力头广播。
  auto cos_view = cos.unsqueeze(1);
  auto sin_view = sin.unsqueeze(1);

  // 2. Partial RoPE 只旋转 Q、K 每个头的前 rotary_dim 维。
  const auto rotary_dim = cos.size(-1);
  auto q_rot = query.slice(-1, 0, rotary_dim);
  auto k_rot = key.slice(-1, 0, rotary_dim);
  auto q_embed = q_rot * cos_view + rotate_half(q_rot) * sin_view;
  auto k_embed = k_rot * cos_view + rotate_half(k_rot) * sin_view;

  // 3. 拼回未旋转的部分，保持 Q、K 的原始形状。
  return {torch::cat({q_embed, query.slice(-1, rotary_dim)}, -1),
          torch::cat({k_embed, key.slice(-1, rotary_dim)}, -1)};
}

#if USE_QWEN35_FA && USE_HIP
// src/3rd_party/flash-attention/pkg/csrc/flash_attn_ck/flash_api.cpp
// CK exports these C++ entry points from flash_attn_2_cuda.
std::vector<at::Tensor> mha_fwd(
  at::Tensor&, const at::Tensor&, const at::Tensor&,
  std::optional<at::Tensor>&, std::optional<at::Tensor>&,
  float, float, bool, int, int, float, bool, std::optional<at::Generator>);
std::vector<at::Tensor> mha_fwd_kvcache(
  at::Tensor&, const at::Tensor&, const at::Tensor&,
  std::optional<const at::Tensor>&, std::optional<const at::Tensor>&, std::optional<const at::Tensor>&,
  std::optional<const at::Tensor>&, std::optional<const at::Tensor>&, std::optional<const at::Tensor>&,
  std::optional<const at::Tensor>&, std::optional<at::Tensor>&, std::optional<at::Tensor>&,
  std::optional<at::Tensor>&, float, bool, int, int, float, bool, int);
#endif

#if USE_QWEN35_FA
static torch::Tensor flash_attention_forward(
  const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
  const Qwen35FlashAttention& flash, double scale) {
  const c10::DeviceGuard guard(query.device());
  // [B,H,T,D] -> [B,T,H,D] 仅调整 stride，保留 4 个 KV 头。KV 已由上层写入。
  auto q = query.transpose(1, 2);
  auto k = key.transpose(1, 2);
  auto v = value.transpose(1, 2);
#if USE_SAIL
  // SAIL FA3 比上游多了可选参数 s_aux，按注册的 schema 补齐默认值。
  static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("flash_attn_3::fwd", "");
  c10::Stack args{q, k, v};
  op.schema().checkAndNormalizeInputs(args, {
    {"seqused_k", flash.lengths}, {"softmax_scale", scale}, {"is_causal", !flash.lengths.has_value()}
  });
  op.callBoxed(&args);
  return args.front().toTensor();
#elif USE_HIP
  std::optional<at::Tensor> out, alibi;
  if (!flash.lengths) {
    return mha_fwd(q, k, v, out, alibi, 0.f, scale, true, -1, -1, 0.f, false, std::nullopt)[0];
  }
  std::optional<const at::Tensor> none, lengths = *flash.lengths;
  std::optional<at::Tensor> block_table;
  return mha_fwd_kvcache(q, k, v, none, none, lengths, none, none, none, none,
                         block_table, alibi, out, scale, false, -1, -1, 0.f, false, 0)[0];
#endif
}
#endif

static std::pair<torch::Tensor, torch::Tensor> eager_attention_forward(
  const torch::Tensor& query,
  const torch::Tensor& key,
  const torch::Tensor& value,
  int64_t num_key_value_groups,
  const std::optional<torch::Tensor>& attention_mask,
  double scaling
  ) {
  // 1. 按 GQA 分组扩展 K、V，使其头数与 Q 一致
  auto key_states = key.repeat_interleave(num_key_value_groups, 1);
  auto value_states = value.repeat_interleave(num_key_value_groups, 1);

  // 2. 计算缩放后的注意力分数 Q · K^T * scaling，形状为 [B, N, Q_len, KV_len]
  auto attn_weights = torch::matmul(query, key_states.transpose(2, 3)) * scaling;

  // 3. 叠加 Attention Mask，屏蔽不可见的位置
  if (attention_mask.has_value()) {
    attn_weights = attn_weights + attention_mask.value();
  }

  // 4. 沿 KV 维度用 FP32 计算 Softmax，再转回 Q 的数据类型
  attn_weights = torch::softmax(attn_weights, -1, torch::kFloat32).to(query.scalar_type());

  // 5. 对 V 加权求和，转置为 [B, Q_len, N, D] 并保证内存连续
  auto attn_output = torch::matmul(attn_weights, value_states).transpose(1, 2).contiguous();
  return {attn_output, attn_weights};
}

// 权重加载完成后按输出维拼接。原参数指向相应切片，保留 checkpoint 名称，释放旧存储。
static torch::Tensor pack_projections(std::vector<torch::Tensor> weights) {
  torch::NoGradGuard no_grad;
  auto packed = torch::cat(weights, 0);
  int64_t offset = 0;
  for (auto& weight : weights) {
    const auto rows = weight.size(0);
    weight.set_data(packed.narrow(0, offset, rows));
    offset += rows;
  }
  return packed;
}

void Qwen35GatedDeltaNet::prepare_fused_weights() {
  if (!_qkvz_weight.defined()) {
#if USE_SAIL
    const auto& qkv = in_proj_qkv->weight;
    const auto rows = qkv.size(0) + in_proj_z->weight.size(0);
    if (qkv.is_cuda() && qkv.scalar_type() == torch::kBFloat16 && qkv.size(1) == 5120 &&
        rows == 16384 && in_proj_a->weight.size(0) == 48) {
      // Prefill 和 Decode 共用一份存储，保留原参数名及 QKVZ、AB 两个连续权重视图。
      _qkvzab_weight = pack_projections({qkv, in_proj_z->weight, in_proj_a->weight, in_proj_b->weight});
      _qkvz_weight = _qkvzab_weight.narrow(0, 0, rows);
      _ab_weight = _qkvzab_weight.narrow(0, rows, _qkvzab_weight.size(0) - rows);
      return;
    }
#endif
    _qkvz_weight = pack_projections({in_proj_qkv->weight, in_proj_z->weight});
#if USE_HIP || USE_SAIL
    if (in_proj_a->weight.is_cuda()) {
      _ab_weight = pack_projections({in_proj_a->weight, in_proj_b->weight});
    }
#endif
  }
}

void Qwen35Attention::prepare_fused_weights() {
  if (!_qkv_weight.defined()) {
    _qkv_weight = pack_projections({q_proj->weight, k_proj->weight, v_proj->weight});
  }
}

std::tuple<torch::Tensor, torch::Tensor> Qwen35Attention::forward(
  const torch::Tensor& hidden_states,
  const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
  const std::optional<torch::Tensor>& attention_mask,
  int start_pos /*= 0*/,
  const DecodeContext* decode_context,
  const Qwen35FlashAttention* flash
  ) {
  const auto batch_size = hidden_states.size(0);
  const auto seq_len = hidden_states.size(1);
  // Self Attention QKV 融合前，三次独立投影，Q 投影包含每个头的 gate（4847908）
  // auto q_gate = q_proj->forward(hidden_states).view({batch_size, seq_len, -1, 2 * _head_dim}).chunk(2, -1);
  // auto query = q_norm->forward(q_gate[0]).transpose(1, 2);
  // auto gate = q_gate[1].reshape({batch_size, seq_len, -1});
  // auto key = k_norm->forward(k_proj->forward(hidden_states).view({batch_size, seq_len, -1, _head_dim})).transpose(1, 2);
  // auto value = v_proj->forward(hidden_states).view({batch_size, seq_len, -1, _head_dim}).transpose(1, 2);
  torch::Tensor q, k, v;
  if (_qkv_weight.defined()) {
    // auto qkv = torch::linear(hidden_states, _qkv_weight);
    auto qkv = qwen35_linear(hidden_states, _qkv_weight);
    const auto q_size = q_proj->weight.size(0);
    const auto k_size = k_proj->weight.size(0);
#if (USE_HIP || USE_SAIL) && USE_QWEN35_FA
    // 仅对 27B 的打包投影直接写 KV，其他布局继续走下方原实现。
    if (flash && _kv_cache && _head_dim == 256 && q_size == 12288 && k_size == 1024 &&
        start_pos >= 0 && (!decode_context || decode_context->positions.defined())) {
      const auto& [cos, sin] = position_embeddings;
      auto [key, value] = _kv_cache->layer_view(
        _kv_cache_idx, decode_context ? decode_context->context_len : start_pos + seq_len);
      auto [query, gate] = gpu_qk_rmsnorm_rope_gate_cache(
        qkv, q_norm->weight(), k_norm->weight(), q_norm->eps(), cos, sin,
        decode_context ? decode_context->positions : torch::Tensor(), key, value);
      if (query.defined()) {
        auto out = flash_attention_forward(query, key, value, *flash, std::pow(_head_dim, -0.5));
        return {qwen35_linear(out.reshape_as(gate) * gate.sigmoid(), o_proj->weight), torch::Tensor()};
      }
    }
#endif
    q = qkv.narrow(-1, 0, q_size);
    k = qkv.narrow(-1, q_size, k_size);
    v = qkv.narrow(-1, q_size + k_size, v_proj->weight.size(0));
  }
  else {
    q = q_proj->forward(hidden_states);
    k = k_proj->forward(hidden_states);
    v = v_proj->forward(hidden_states);
  }
  // Qwen3.5 每个 Q 头内依次存放 query 和 gate。
  auto q_gate = q.view({batch_size, seq_len, -1, 2 * _head_dim}).chunk(2, -1);
  auto query = q_norm->forward(q_gate[0]).transpose(1, 2);
  auto gate = q_gate[1].reshape({batch_size, seq_len, -1});
  auto key = k_norm->forward(k.view({batch_size, seq_len, -1, _head_dim})).transpose(1, 2);
  auto value = v.view({batch_size, seq_len, -1, _head_dim}).transpose(1, 2);

  std::tie(query, key) = apply_rotary_pos_emb(
    query, key, std::get<0>(position_embeddings), std::get<1>(position_embeddings)
    );

  // 缓存旋转后的 K 和原始 V。
  if (decode_context) {
    std::tie(key, value) = _kv_cache->update_static(_kv_cache_idx, key, value, *decode_context);
  }
  else if (_kv_cache) {
    std::tie(key, value) = _kv_cache->update(_kv_cache_idx, key, value, start_pos);
  }

  // 接入 FlashAttention 前，统一使用 eager attention（e875ae6）
  // auto [attn_output, attn_weights] = eager_attention_forward(
  //   query, key, value, _num_key_value_groups, attention_mask, std::pow(_head_dim, -0.5)
  //   );
  const double scale = std::pow(_head_dim, -0.5);
  torch::Tensor attn_output, attn_weights;
#if USE_QWEN35_FA
  if (flash) {
    attn_output = flash_attention_forward(query, key, value, *flash, scale);
  }
  else
#endif
  {
    std::tie(attn_output, attn_weights) = eager_attention_forward(
      query, key, value, _num_key_value_groups, attention_mask, scale);
  }
  attn_output = attn_output.reshape({batch_size, seq_len, -1});
  // return {o_proj->forward(attn_output * gate.sigmoid()), attn_weights};
  return {qwen35_linear(attn_output * gate.sigmoid(), o_proj->weight), attn_weights};
}

Qwen35MLP::Qwen35MLP(int hidden_size, int intermediate_size, torch::TensorOptions tensor_options) {
  gate_proj = register_module("gate_proj", make_linear(hidden_size, intermediate_size, tensor_options));
  up_proj = register_module("up_proj", make_linear(hidden_size, intermediate_size, tensor_options));
  down_proj = register_module("down_proj", make_linear(intermediate_size, hidden_size, tensor_options));
}

void Qwen35MLP::prepare_fused_weights() {
  if (!_gate_up_weight.defined()) {
    _gate_up_weight = pack_projections({gate_proj->weight, up_proj->weight});
  }
}

torch::Tensor Qwen35MLP::forward(const torch::Tensor& x) {
  // MLP Gate/Up 分别投影（4847908）。
  // return down_proj->forward(torch::silu(gate_proj->forward(x)) * up_proj->forward(x));
  if (_gate_up_weight.defined()) {
    // 只合并 Gate/Up 投影，SiLU 和乘法仍分开执行（fa42153）。
    // auto gate_up = torch::linear(x, _gate_up_weight).chunk(2, -1);
    // return down_proj->forward(torch::silu(gate_up[0]) * gate_up[1]);
    // auto packed = torch::linear(x, _gate_up_weight);
    auto packed = qwen35_linear(x, _gate_up_weight);
#if USE_HIP || USE_SAIL
    // 每行的 Gate 和 Up 各按 8 个元素一组处理，grid.y 对应 token 数。
    if (packed.is_cuda() && packed.is_contiguous() && packed.numel() > 0 && packed.size(-1) % 16 == 0 &&
        packed.numel() / packed.size(-1) <= 65535 &&
        (packed.scalar_type() == torch::kBFloat16 || packed.scalar_type() == torch::kHalf)) {
      // return down_proj->forward(gpu_silu_and_mul(packed));
      return qwen35_linear(gpu_silu_and_mul(packed), down_proj->weight);
    }
#endif
    auto gate_up = packed.chunk(2, -1);
    return down_proj->forward(torch::silu(gate_up[0]) * gate_up[1]);
  }
  return down_proj->forward(torch::silu(gate_proj->forward(x)) * up_proj->forward(x));
}

Qwen35DecoderLayer::Qwen35DecoderLayer(
  int hidden_size,
  float rms_norm_eps,
  torch::TensorOptions tensor_options
  ) {
  this->input_layernorm = register_module("input_layernorm", std::make_shared<Qwen35RMSNorm>(hidden_size, rms_norm_eps, tensor_options));
}

Qwen35DecoderLayer::Qwen35DecoderLayer(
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
  KVCache* kv_cache,
  int kv_cache_idx
  ) :
  Qwen35DecoderLayer(hidden_size, rms_norm_eps, tensor_options) {

  if (layer_type == "linear_attention") {
    linear_attn = register_module("linear_attn", std::make_shared<Qwen35GatedDeltaNet>(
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
    self_attn = register_module("self_attn", std::make_shared<Qwen35Attention>(
      hidden_size,
      num_attention_heads,
      num_key_value_heads,
      head_dim,
      rms_norm_eps,
      tensor_options,
      kv_cache,
      kv_cache_idx
      ));
  }
  post_attention_layernorm = register_module("post_attention_layernorm", std::make_shared<Qwen35RMSNorm>(
    hidden_size,
    rms_norm_eps,
    tensor_options
    ));
  mlp = register_module("mlp", std::make_shared<Qwen35MLP>(
    hidden_size,
    intermediate_size,
    tensor_options
    ));
}

torch::Tensor Qwen35DecoderLayer::forward(
  const torch::Tensor& hidden_states,
  const std::tuple<torch::Tensor, torch::Tensor>& position_embeddings,
  const std::optional<torch::Tensor>& attention_mask,
  int start_pos,
  torch::Tensor* conv_state,
  torch::Tensor* recurrent_state,
  const DecodeContext* decode_context,
  torch::Tensor* residual,
  const Qwen35FlashAttention* flash
  ) {
  TORCH_CHECK(linear_attn || self_attn, "Decoder forward requires a complete layer configuration");
  // 跨层残差融合前，输入已包含上一层的残差（4847908）
  // auto x = input_layernorm->forward(hidden_states);
  auto skip = residual ? *residual : torch::Tensor();
  torch::Tensor x;
  if (skip.defined()) {
    x = input_layernorm->forward(hidden_states, &skip);
  }
  else {
    skip = hidden_states;
    x = input_layernorm->forward(hidden_states);
  }
  if (linear_attn) {
    // GDN 使用二维 padding mask，Self Attention 使用加法因果掩码。
    if (attention_mask.has_value()) {
      x = (x * attention_mask->unsqueeze(-1)).to(x.scalar_type());
    }
    TORCH_CHECK((conv_state == nullptr) == (recurrent_state == nullptr), "GDN conv_state and recurrent_state must be supplied together");
    TORCH_CHECK(!conv_state || conv_state->defined() == recurrent_state->defined(), "GDN conv_state and recurrent_state must be initialized or reset together");
    x = linear_attn->forward(x, conv_state, recurrent_state, attention_mask);
  }
  else {
    x = std::get<0>(self_attn->forward(x, position_embeddings, attention_mask, start_pos, decode_context, flash));
  }
  // 跨层残差融合前，两次残差加法都在当前层完成（4847908）
  // auto residual = hidden_states + x;
  // return residual + mlp->forward(post_attention_layernorm->forward(residual));
  auto output = mlp->forward(post_attention_layernorm->forward(x, &skip));
  if (residual) {
    // 将 MLP 的残差加法交给下一层的输入 RMSNorm，末层交给最终 RMSNorm。
    *residual = skip;
    return output;
  }
  return skip + output;
}

Qwen35RotaryEmbedding::Qwen35RotaryEmbedding(
  int64_t head_dim,
  double rope_theta,
  double partial_rotary_factor,
  const std::vector<int64_t>& mrope_section,
  torch::Device device
  ) : _mrope_section(mrope_section) {
  TORCH_CHECK(_mrope_section.size() == 3, "MRoPE requires three sections");
  auto [inv_freq, factor] = compute_default_rope_parameters(head_dim, rope_theta, partial_rotary_factor, device);
  _inv_freq = register_buffer("inv_freq", inv_freq);
  _attention_scaling = factor;
}

std::tuple<torch::Tensor, double> Qwen35RotaryEmbedding::compute_default_rope_parameters(
  int64_t head_dim,
  double rope_theta,
  double partial_rotary_factor,
  torch::Device device
  ) {
  // Partial RoPE 只为参与旋转的维度计算逆频率。
  const auto dim = static_cast<int64_t>(head_dim * partial_rotary_factor);
  TORCH_CHECK(dim > 0 && dim <= head_dim && dim % 2 == 0, "Invalid rotary dimension");
  auto indices = torch::arange(0, dim, 2, torch::dtype(torch::kFloat32).device(device));
  return {1.0 / torch::pow(rope_theta, indices / dim), 1.0};
}

std::pair<torch::Tensor, torch::Tensor> Qwen35RotaryEmbedding::forward(
  const torch::Tensor& x,
  const torch::Tensor& position_ids
  ) {
  torch::NoGradGuard no_grad;
  // 纯文本 [B, S] 的三个位置轴相同，只需计算一次。
  auto freqs = position_ids.unsqueeze(-1).to(torch::kFloat32) * _inv_freq.to(x.device(), torch::kFloat32);
  if (position_ids.dim() == 3) {
    // [3, B, S] 按 T、H、W 交错排列，保留 T 并替换 H、W 对应的频率。
    TORCH_CHECK(position_ids.size(0) == 3, "Expected three MRoPE position axes");
    auto thw = freqs[0];
    for (int axis = 1; axis < 3; ++axis) {
      const auto end = _mrope_section[axis] * 3;
      thw.slice(-1, axis, end, 3).copy_(freqs[axis].slice(-1, axis, end, 3));
    }
    freqs = thw;
  }
  // [B, S, rotary_dim / 2] -> [B, S, rotary_dim]
  auto emb = torch::cat({freqs, freqs}, -1);
  return {(emb.cos() * _attention_scaling).to(x.scalar_type()),
          (emb.sin() * _attention_scaling).to(x.scalar_type())};
}

// ============ Model ============

inline torch::Tensor make_causal_mask(
  int64_t seq_len,
  torch::Dtype dtype = torch::kFloat32,
  torch::Device device = torch::kCPU,
  int64_t start_pos = 0
  ) {
  // 1. 在 Softmax 中使用 -1e4f 或 -1e9f 足以让概率彻底归零，同时避免极端下溢
  constexpr float MIN_VAL = -1e4f;

  // 2. 创建 seq_len x (start_pos + seq_len) 的常数矩阵
  auto mask = torch::full({seq_len, start_pos + seq_len}, MIN_VAL, torch::dtype(dtype).device(device));

  // 3. triu(start_pos + 1) 仅保留偏移后对角线上方为 MIN_VAL，其余位置清零
  mask = torch::triu(mask, /*diagonal=*/start_pos + 1);

  // 4. unsqueeze 扩展至 [1, 1, seq_len, start_pos + seq_len]
  return mask.unsqueeze(0).unsqueeze(0);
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

Qwen35Model::Qwen35Model(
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
  torch::TensorOptions tensor_options,
  KVCache* kv_cache,
  int max_batch_size
  ) :
  _use_cache(kv_cache != nullptr),
  _flash_supported(num_heads == 24 && num_kv_heads == 4 && head_dim == 256) {

  TORCH_CHECK(max_batch_size > 0, "max_batch_size must be positive");
  auto options = torch::nn::EmbeddingOptions(vocab_size, hidden_size)
    ._weight(torch::empty({vocab_size, hidden_size}, tensor_options));
  this->embed_tokens = register_module("embed_tokens", torch::nn::Embedding(options));

  this->layers = register_module("layers", torch::nn::ModuleList());
  // Self Attention 和 GDN 分别按出现顺序连续编号，各层独立保存历史。
  const int conv_dim = 2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim;
  int kv_cache_idx = 0;
  for (const auto& layer_type : layer_types) {
    const int cache_idx = layer_type == "full_attention" ? kv_cache_idx++ : -1;
    if (_use_cache && layer_type == "linear_attention") {
      _conv_states.emplace_back(torch::zeros({
        max_batch_size,
        conv_dim,
        linear_conv_kernel_dim
        },
        tensor_options
        ));
      _recurrent_states.emplace_back(torch::zeros({
        max_batch_size,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim
        },
        tensor_options.dtype(torch::kFloat32)
        ));
    }
    this->layers->push_back(std::make_shared<Qwen35DecoderLayer>(
      layer_type,
      hidden_size,
      intermediate_size,
      rms_norm_eps,
      num_heads,
      num_kv_heads,
      head_dim,
      linear_num_key_heads,
      linear_num_value_heads,
      linear_key_head_dim,
      linear_value_head_dim,
      linear_conv_kernel_dim,
      tensor_options,
      kv_cache,
      cache_idx
      ));
  }

  this->norm = register_module("norm", std::make_shared<Qwen35RMSNorm>(hidden_size, rms_norm_eps, tensor_options));
  this->rotary_emb = std::make_shared<Qwen35RotaryEmbedding>(
    head_dim,
    rope_theta,
    partial_rotary_factor,
    mrope_section,
    tensor_options.device()
    );
}

std::tuple<torch::Tensor, torch::Tensor> Qwen35Model::prepare(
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

torch::Tensor Qwen35Model::forward(
  const std::vector<int64_t>& input_ids,
  int start_pos
  ) {
  TORCH_CHECK(!input_ids.empty(), "Input tokens must be nonempty");
  torch::NoGradGuard no_grad;
  auto [hidden_states, position_ids] = prepare(input_ids, start_pos);
  return forward_hidden(hidden_states, position_ids, start_pos, std::nullopt, nullptr);
}

torch::Tensor Qwen35Model::forward(const std::vector<std::vector<int64_t>>& input_ids, int start_pos, int64_t first_slot) {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(!input_ids.empty(), "Batch input must be nonempty");
  const int64_t batch_size = input_ids.size();
  std::vector<int64_t> lengths;
  for (const auto& row : input_ids) {
    TORCH_CHECK(!row.empty(), "Batch input rows must be nonempty");
    lengths.push_back(row.size());
  }
  const auto seq_len = *std::max_element(lengths.begin(), lengths.end());
  std::vector<int64_t> flat_ids(batch_size * seq_len, 0);
  for (int64_t i = 0; i < batch_size; ++i) {
    std::copy(input_ids[i].begin(), input_ids[i].end(), flat_ids.begin() + i * seq_len);
  }
  auto ids = torch::tensor(flat_ids, torch::kInt64).view({batch_size, seq_len}).to(embed_tokens->weight.device());
  auto offsets = torch::arange(seq_len, ids.options());
  auto positions = (offsets + start_pos).unsqueeze(0).expand({batch_size, seq_len});
  std::optional<torch::Tensor> padding_mask;
  if (*std::min_element(lengths.begin(), lengths.end()) != seq_len) {
    padding_mask = offsets < torch::tensor(lengths, ids.options()).unsqueeze(1);
  }
  return forward_hidden(embed_tokens->forward(ids), positions, start_pos, padding_mask, nullptr, first_slot);
}

torch::Tensor Qwen35Model::forward_static_decode(const torch::Tensor& input_ids, const DecodeContext& context) {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(_use_cache && input_ids.dim() == 2 && input_ids.size(1) == 1 && input_ids.size(0) > 0,
              "Batch decode requires a KV cache and input IDs [B,1]");
  const auto& positions = context.positions;
  TORCH_CHECK(positions.dim() == 1 && (positions.numel() == input_ids.size(0) || positions.numel() == 1) &&
              positions.scalar_type() == torch::kInt64 && positions.device() == input_ids.device(),
              "Decode positions must be int64 [B] or [1] on the input device");
  return forward_hidden(embed_tokens->forward(input_ids), positions.view({-1, 1}), 0, std::nullopt, &context);
}

torch::Tensor Qwen35Model::forward_hidden(
  torch::Tensor hidden_states,
  const torch::Tensor& position_ids,
  int start_pos,
  const std::optional<torch::Tensor>& padding_mask,
  const DecodeContext* decode_context,
  int64_t first_slot
  ) {
  TORCH_CHECK(rotary_emb && norm, "Model forward requires a complete model configuration");
  TORCH_CHECK(start_pos == 0 || _use_cache, "Incremental inference requires a KVCache");
  TORCH_CHECK(start_pos >= 0, "start_pos must be nonnegative");
  TORCH_CHECK(first_slot >= 0, "first_slot must be nonnegative");
  const auto batch_size = hidden_states.size(0);
  if (_use_cache && !decode_context && start_pos == 0) {
    for (size_t i = 0; i < _conv_states.size(); ++i) {
      _conv_states[i].narrow(0, first_slot, batch_size).zero_();
      _recurrent_states[i].narrow(0, first_slot, batch_size).zero_();
    }
  }

  auto position_embeddings = this->rotary_emb->forward(hidden_states, position_ids);
  std::optional<torch::Tensor> attention_mask;
  std::optional<Qwen35FlashAttention> flash;
#if USE_QWEN35_FA
  if (_flash_supported && hidden_states.is_cuda() &&
      (hidden_states.scalar_type() == torch::kBFloat16 || hidden_states.scalar_type() == torch::kHalf)) {
    flash.emplace();
    if (decode_context) {
      // 当前 token 已写入 KV，长度包含当前位置。只算一次，所有层共用，Graph 回放时随 positions 更新。
      flash->lengths = (decode_context->positions.expand({batch_size}) + 1).to(torch::kInt32);
    }
  }
  else
#endif
  if (decode_context) {
    // 每行只读到自己的当前位置，屏蔽较短请求的 padding 和旧 KV。
    auto slots = torch::arange(decode_context->context_len, position_ids.options());
    auto future = slots.view({1, 1, 1, -1}) > position_ids.view({-1, 1, 1, 1});
    attention_mask = torch::zeros(future.sizes(), hidden_states.options()).masked_fill_(future, -1e4f);
  }
  else {
    attention_mask = make_causal_mask(
      hidden_states.size(1),
      hidden_states.scalar_type(),
      hidden_states.device(),
      start_pos
      );
  }

  torch::Tensor residual;
  size_t gdn_idx = 0;
  for (size_t i = 0; i < this->layers->size(); i++) {
    Qwen35DecoderLayer *layer = (Qwen35DecoderLayer *)this->layers[i].get();
    torch::Tensor conv_state, recurrent_state;
    const bool use_gdn_cache = _use_cache && layer->linear_attn;
    if (use_gdn_cache) {
      conv_state = _conv_states[gdn_idx].narrow(0, first_slot, batch_size);
      recurrent_state = _recurrent_states[gdn_idx].narrow(0, first_slot, batch_size);
      ++gdn_idx;
    }
    hidden_states = layer->forward(
      hidden_states,
      position_embeddings,
      layer->self_attn ? attention_mask : padding_mask,
      start_pos,
      use_gdn_cache ? &conv_state : nullptr,
      use_gdn_cache ? &recurrent_state : nullptr,
      decode_context,
      &residual,
      flash ? &*flash : nullptr
      );
  }
  // 跨层残差融合前，末层已完成残差加法（4847908）
  // hidden_states = this->norm->forward(hidden_states);
  // return hidden_states;
  return norm->forward(hidden_states, residual.defined() ? &residual : nullptr);
}

// ============ Top-level Model ============
Qwen35ForCausalLM::Qwen35ForCausalLM(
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
  torch::TensorOptions tensor_options,
  KVCache* kv_cache,
  int max_batch_size
  ) {
  auto backbone = register_module("model", std::make_shared<torch::nn::Module>());
  this->model = backbone->register_module("language_model", std::make_shared<Qwen35Model>(
    vocab_size,
    hidden_size,
    layer_types,
    num_heads,
    num_kv_heads,
    head_dim,
    intermediate_size,
    rms_norm_eps,
    linear_num_key_heads,
    linear_num_value_heads,
    linear_key_head_dim,
    linear_value_head_dim,
    linear_conv_kernel_dim,
    rope_theta,
    partial_rotary_factor,
    mrope_section,
    tensor_options,
    kv_cache,
    max_batch_size
    ));
  this->lm_head = register_module("lm_head", make_linear(hidden_size, vocab_size, tensor_options));
}

torch::Tensor Qwen35ForCausalLM::forward(
  const std::vector<int64_t>& input_ids,
  int logits_to_keep /*= 1*/,
  int start_pos /*= 0*/
  ) {
  torch::NoGradGuard no_grad;
  auto hidden_states = this->model->forward(input_ids, start_pos);

  int64_t seq_len = hidden_states.size(1);
  torch::Tensor target_states;
  if (logits_to_keep > 0 && logits_to_keep < seq_len) {
    // 在序列维度上截取最后 logits_to_keep 个 token，形状为 [batch_size, logits_to_keep, hidden_size]。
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

torch::Tensor Qwen35ForCausalLM::forward(
  const std::vector<std::vector<int64_t>>& input_ids,
  int logits_to_keep,
  int start_pos,
  int64_t first_slot
  ) {
  if (input_ids.size() == 1 && first_slot == 0) {
    return forward(input_ids.front(), logits_to_keep, start_pos);
  }
  torch::NoGradGuard no_grad;
  auto hidden_states = model->forward(input_ids, start_pos, first_slot);
  if (logits_to_keep > 0 && logits_to_keep < hidden_states.size(1)) {
    // 取每行最后的有效 token，不能直接取右侧 padding。
    auto selected = torch::zeros({hidden_states.size(0), logits_to_keep, hidden_states.size(2)}, hidden_states.options());
    for (int64_t i = 0; i < hidden_states.size(0); ++i) {
      const int64_t length = input_ids[i].size();
      const auto keep = std::min<int64_t>(length, logits_to_keep);
      selected[i].narrow(0, 0, keep).copy_(hidden_states[i].slice(0, length - keep, length));
    }
    hidden_states = selected;
  }
  return lm_head(hidden_states);
}

torch::Tensor Qwen35ForCausalLM::forward_static_decode(const torch::Tensor& input_ids, const DecodeContext& context) {
  torch::NoGradGuard no_grad;
  return lm_head(model->forward_static_decode(input_ids, context));
}

void Qwen35ForCausalLM::tie_weights() {
  lm_head->weight.copy_(model->embed_tokens->weight);
}

void Qwen35ForCausalLM::prepare_fused_weights() {
  for (auto& module : *model->layers) {
    auto* layer = module->as<Qwen35DecoderLayer>();
    if (layer->self_attn) {
      layer->self_attn->prepare_fused_weights();
    }
    if (layer->linear_attn) {
      layer->linear_attn->prepare_fused_weights();
    }
    layer->mlp->prepare_fused_weights();
  }
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
