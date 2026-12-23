#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <file_utils.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <timer.h>
#include "token/qwen_token.h"
#include "utils/model_utils.h"
#include <torch/script.h>
#include "kv_cache.h"
#include "model/qwen3_5/qwen3_5.h"
#if USE_SAIL
#include "deepgemm/sail/sail_linear.h"
#elif USE_HIPBLASLT
#include "deepgemm/hip/hip_linear.h"
#endif
#if USE_HIP || USE_SAIL
#include "model/qwen3_5/qwen3_5_utils.h"
#endif
#if USE_NPU
#include <torch_npu/torch_npu.h>

static bool npu_initialized = false;
#endif

#if USE_HIPBLASLT
TEST(Model, Qwen35HipBlasLt) {
  torch::NoGradGuard no_grad;
  auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto x = torch::randn({8, 1, 5120}, opts);
  auto w = torch::randn({16384, 5120}, opts);
  EXPECT_FALSE(smartllm::try_hip_bf16_linear(x.narrow(0, 0, 4), w));
  EXPECT_FALSE(smartllm::try_hip_bf16_linear(x, w.narrow(0, 0, 96)));
  EXPECT_FALSE(smartllm::try_hip_bf16_linear(x, torch::empty({5120, 16384}, opts).t()));
  auto out = smartllm::try_hip_bf16_linear(x, w);
  if (!out) GTEST_SKIP() << "No compatible MI355X hipBLASLt solution";
  ASSERT_TRUE(torch::equal(*out, torch::linear(x, w)));
}
#endif

TEST(Model, Qwen35ModelEmb) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_embed.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto ids = data.at("ids").toTensor();
  auto ref = data.at("ref").toTensor();
  auto weight = data.at("weight").toTensor();

  torch::NoGradGuard no_grad;
  Qwen35Model model(weight.size(0), weight.size(1), weight.options());
  auto emb = model.named_children()["embed_tokens"]->as<torch::nn::Embedding>();
  ASSERT_NE(emb, nullptr);
  emb->weight.copy_(weight);
  auto out = emb->forward(ids);
  ASSERT_TRUE(check_close("out", out, ref, 1e-5, 1e-5));
}

TEST(Model, Qwen35ModelLayerInputLayer0) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_input_layernorm_0.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto input = data.at("input").toTensor();
  auto ref = data.at("ref").toTensor();
  auto weight = data.at("weight").toTensor();

  torch::NoGradGuard no_grad;
  Qwen35Model model(data.at("vocab_size").toInt(), weight.size(0), weight.options(),
                    data.at("eps").toDouble());
  model.named_parameters()["layers.0.input_layernorm.weight"].copy_(weight);
  auto layer = model.named_modules("", false)["layers.0"]->as<Qwen35DecoderLayer>();
  ASSERT_NE(layer, nullptr);
  auto out = layer->input_layernorm->forward(input);
  ASSERT_EQ(out.scalar_type(), input.scalar_type());
  ASSERT_TRUE(check_close("out", out, ref, 1e-5, 1e-5));
}

#if USE_SAIL
TEST(Model, Qwen35DeepGemmFallback) {
  torch::NoGradGuard no_grad;
  const auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  // 小模型的投影尺寸不在预编译表里。打包后仍应得到原始 Linear 的结果。
  Qwen35MLP mlp(64, 128, opts);
  for (auto& weight : mlp.parameters()) weight.fill_(1);
  auto x = torch::ones({1, 2, 64}, opts);
  auto ref = mlp.forward(x);
  mlp.prepare_fused_weights();
  ASSERT_TRUE(torch::equal(mlp.forward(x), ref));
  ASSERT_TRUE(torch::equal(mlp.forward(x), ref));
}
#endif

TEST(Model, Qwen35ModelLayerGDN0) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_gdn_0.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto input = data.at("input").toTensor();
  auto ref = data.at("ref").toTensor();
  auto weights = data.at("weights").toGenericDict();

  torch::NoGradGuard no_grad;
  Qwen35GatedDeltaNet gdn(
    input.size(-1),
    data.at("num_k_heads").toInt(),
    data.at("num_v_heads").toInt(),
    data.at("head_k_dim").toInt(),
    data.at("head_v_dim").toInt(),
    data.at("conv_kernel_size").toInt(),
    data.at("eps").toDouble(),
    input.options()
    );
  auto params = gdn.named_parameters();
  ASSERT_EQ(params.size(), weights.size());
  for (auto& param : params) {
    param.value().copy_(weights.at(param.key()).toTensor());
  }
  ASSERT_EQ(0, mycommon::file_read("./test_gdn_recurrent_state_0.pt", content));
  auto cached = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto hidden = cached.at("input").toTensor();
#if USE_SAIL
  // 使用同一层真实权重，对比合并的 QKVZ 投影，覆盖 Prefill 和单 token Decode。
  const auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  const auto w = torch::cat({params["in_proj_qkv.weight"], params["in_proj_z.weight"]}, 0).to(options);
  // test_gdn_0.pt 可能只有一个 token，改用已有的多 token 缓存样本。
  const auto x = hidden.to(options).contiguous();
  ASSERT_GT(x.size(1), 1);
  for (const auto& step : {x, x.narrow(1, 0, 1).contiguous()}) {
    SCOPED_TRACE(step.size(1));
    auto actual = smartllm::try_sail_bf16_linear(step, w);
    ASSERT_TRUE(actual.has_value()) << "QKVZ did not run DeepGEMM";
    ASSERT_EQ(actual->scalar_type(), torch::kBFloat16);
    ASSERT_EQ(actual->device(), step.device());
    ASSERT_TRUE(check_close("deepgemm_qkvz", actual->cpu(), torch::linear(step, w).cpu(), 1.0 / 128, 1e-3));
  }
  // 真实权重，单独检查末尾 96 列，避免 QKVZ 的大张量掩盖 A/B 错位。
  auto ab = torch::cat({params["in_proj_a.weight"], params["in_proj_b.weight"]}, 0).to(options);
  auto packed = torch::cat({w, ab}, 0);
  auto rows = x.reshape({-1, 5120}).repeat({16, 1});
  for (int batch : {1, 4, 8, 16}) {
    SCOPED_TRACE(batch);
    auto step = rows.narrow(0, 0, batch).unsqueeze(1);
    auto actual = smartllm::try_sail_bf16_linear(step, packed);
    auto qkvz = smartllm::try_sail_bf16_linear(step, w);
    ASSERT_TRUE(actual && qkvz);
    ASSERT_TRUE(torch::equal(actual->narrow(-1, 0, w.size(0)), *qkvz));
    auto tail = actual->narrow(-1, w.size(0), ab.size(0));
    ASSERT_TRUE(check_close("deepgemm_ab", tail.cpu(), torch::linear(step, ab).cpu(), 1.0 / 128, 1e-3));
  }
#endif
  auto out = gdn.forward(input);
  ASSERT_EQ(out.scalar_type(), ref.scalar_type());
  // Transformers uses chunked prefill. The recurrent scan can round differently in BF16.
  const double rtol = ref.scalar_type() == torch::kBFloat16 ? 1.0 / 128 : 1e-5;
  ASSERT_TRUE(check_close("out", out, ref, rtol, 1e-5));

  // 复用 27B 第 0 层权重，比较短 Prefill、连续 Decode 和 Transformers 全量结果。
  torch::Tensor conv_state, recurrent_state;
  auto output = torch::empty_like(hidden);
  for (int64_t start = 0; start < hidden.size(1); ) {
    const auto length = start == 0 ? 3 : 1;
    auto step = gdn.forward(hidden.narrow(1, start, length), &conv_state, &recurrent_state);
    output.narrow(1, start, length).copy_(step);
    start += length;
  }
  ASSERT_EQ(recurrent_state.scalar_type(), torch::kFloat32);
  ASSERT_TRUE(torch::equal(conv_state, cached.at("conv_state").toTensor()));
  ASSERT_TRUE(check_close("recurrent_state", recurrent_state, cached.at("recurrent_state").toTensor(), 1e-5, 1e-6));
  ASSERT_TRUE(check_close("cached_output", output, cached.at("output").toTensor(), rtol, 1e-5));
}

TEST(Model, Qwen35ModelLayerGDN0ConvState) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_gdn_conv_state_0.pt", content));
  auto data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto conv_input = data.at("input").toTensor();
  auto conv_ref = data.at("ref").toTensor();
  auto weight = data.at("weight").toTensor();
  const auto kernel_size = weight.size(2);
  ASSERT_GT(conv_input.size(2), kernel_size);

  torch::NoGradGuard no_grad;
  Qwen35GatedDeltaNet gdn(
    data.at("hidden_size").toInt(),
    data.at("num_k_heads").toInt(),
    data.at("num_v_heads").toInt(),
    data.at("head_k_dim").toInt(),
    data.at("head_v_dim").toInt(),
    kernel_size,
    data.at("eps").toDouble(),
    conv_input.options()
    );
  gdn.named_parameters()["conv1d.weight"].copy_(weight);

  // 每个切分点先 Prefill，再逐 token Decode，检查卷积输出及每步的输入窗口。
  auto padded = torch::constant_pad_nd(conv_input, {kernel_size - 1, 0});
#if USE_HIP || USE_SAIL
  const int key_dim = data.at("num_k_heads").toInt() * data.at("head_k_dim").toInt();
  auto x = conv_input.transpose(1, 2).contiguous().to(torch::kCUDA);
  auto w = weight.to(torch::kCUDA);
#endif
  for (int64_t prefix = 1; prefix < conv_input.size(2); ++prefix) {
    SCOPED_TRACE(prefix);
    torch::Tensor conv_state;
#if USE_HIP || USE_SAIL
    auto state = torch::zeros({x.size(0), x.size(2), kernel_size}, x.options());
#endif
    auto output = torch::empty_like(conv_ref);
    for (int64_t start = 0; start < conv_input.size(2); ) {
      const auto end = start == 0 ? prefix : start + 1;
      SCOPED_TRACE(start);
      auto step = gdn.causal_conv1d(conv_input.slice(2, start, end), &conv_state);
#if USE_HIP || USE_SAIL
      auto qkv = gpu_causal_conv1d_qkv(x.slice(1, start, end), w, state, key_dim, std::nullopt);
      ASSERT_TRUE(torch::equal(torch::cat(qkv, -1).transpose(1, 2).cpu(), step));
      ASSERT_TRUE(torch::equal(state.cpu(), conv_state));
#endif
      output.slice(2, start, end).copy_(step);
      ASSERT_TRUE(torch::equal(conv_state, padded.narrow(2, end - 1, kernel_size)));
      start = end;
    }
    ASSERT_TRUE(check_close("conv_output", output, conv_ref, 1e-5, 1e-5));
  }
}

#if USE_HIP || USE_SAIL
TEST(Model, Qwen35ModelLayerGDN0PackedAB) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  Qwen35GatedDeltaNet gdn(5120, 16, 48, 128, 128, 4, 1e-6, opts);
  for (auto& param : gdn.parameters()) param.normal_(0, 0.02);
  // 每行输入不同，检查 Decode 不会将上一行的 B 当成下一行的 A。
  auto input = torch::randn({4, 5, 5120}, opts);
  auto run = [&] {
    torch::Tensor conv, state;
    auto prefill = gdn.forward(input.narrow(1, 0, 4), &conv, &state);
    auto step = gdn.forward(input.narrow(1, 4, 1).contiguous(), &conv, &state);
    return std::vector<torch::Tensor>{prefill, step, state};
  };
  auto ref = run();
  gdn.prepare_fused_weights();
  auto actual = run();
  for (size_t i = 0; i < ref.size(); ++i) {
    SCOPED_TRACE(i);
    ASSERT_TRUE(check_close("packed_ab", actual[i].cpu(), ref[i].cpu(), 1.0 / 128, 1e-3));
  }
}
#endif

TEST(Model, Qwen35ModelLayerGDN0RecurrentState) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  // 两个 batch、K/V 头数和维度均不同，防止矩阵方向错误被方阵掩盖。
  auto input = torch::randn({2, 7, 12});
  Qwen35GatedDeltaNet gdn(12, 2, 4, 3, 5, 4, 1e-6, input.options());
  for (auto& param : gdn.parameters()) {
    param.normal_(0, 0.2);
  }
  auto full = gdn.forward(input);
  // 覆盖短前缀、刚好填满卷积窗口、长前缀，以及多 token 续算。
  for (const auto& chunks : std::vector<std::vector<int64_t>>{
         {1, 1, 1, 1, 1, 1, 1}, {3, 2, 2}, {4, 1, 1, 1}, {5, 1, 1}}) {
    torch::Tensor conv_state, recurrent_state;
    int64_t start = 0;
    for (auto length : chunks) {
      SCOPED_TRACE(start);
      SCOPED_TRACE(length);
      auto previous = recurrent_state;
      auto step = gdn.forward(input.narrow(1, start, length), &conv_state, &recurrent_state);
      ASSERT_TRUE(torch::allclose(step, full.narrow(1, start, length), 1e-5, 1e-6));
      ASSERT_EQ(recurrent_state.sizes().vec(), (std::vector<int64_t>{2, 4, 3, 5}));
      ASSERT_EQ(recurrent_state.scalar_type(), torch::kFloat32);
      if (previous.defined()) {
        ASSERT_EQ(previous.data_ptr(), recurrent_state.data_ptr());
      }
      start += length;
      torch::Tensor ref_conv, ref_state;
      gdn.forward(input.narrow(1, 0, start), &ref_conv, &ref_state);
      ASSERT_TRUE(torch::allclose(conv_state, ref_conv, 1e-5, 1e-6));
      ASSERT_TRUE(torch::allclose(recurrent_state, ref_state, 1e-5, 1e-6));
    }
  }

  // 固定卷积历史，仅清空递推矩阵，验证下一步确实使用了历史矩阵。
  torch::Tensor conv_state, recurrent_state;
  gdn.forward(input.narrow(1, 0, 4), &conv_state, &recurrent_state);
  auto same_conv = conv_state.clone();
  auto next = input.narrow(1, 4, 1);
  auto continued = gdn.forward(next, &conv_state, &recurrent_state);
  torch::Tensor reset;
  auto restarted = gdn.forward(next, &same_conv, &reset);
  ASSERT_TRUE(torch::equal(conv_state, same_conv));
  ASSERT_FALSE(torch::allclose(continued, restarted));
}

TEST(Model, Qwen35ModelLayerGDN0InvalidState) {
  torch::NoGradGuard no_grad;
  auto input = torch::zeros({2, 1, 12});
  Qwen35GatedDeltaNet gdn(12, 2, 4, 3, 5, 4, 1e-6, input.options());
  // 拒绝可被广播的错误 batch 和低精度矩阵，不能提前推进卷积窗口。
  torch::Tensor conv_state;
  ASSERT_THROW(gdn.forward(input, &conv_state, &conv_state), c10::Error);
  auto bad = torch::zeros({1, 4, 3, 5});
  ASSERT_THROW(gdn.forward(input, &conv_state, &bad), c10::Error);
  bad = torch::zeros({2, 4, 3, 5}, torch::kBFloat16);
  ASSERT_THROW(gdn.forward(input, &conv_state, &bad), c10::Error);
  ASSERT_FALSE(conv_state.defined());
}

TEST(Model, Qwen35ModelLayerAttn3) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_self_attn_3.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto hidden_states = data.at("hidden_states").toTensor();
  auto position_embeddings = std::make_tuple(data.at("position_embeddings_cos").toTensor(),
                                             data.at("position_embeddings_sin").toTensor());
  auto attention_mask = data.at("attention_mask").toTensor();
  auto weights = data.at("weights").toGenericDict();

  torch::NoGradGuard no_grad;
  Qwen35Attention attn(
    hidden_states.size(-1),
    data.at("num_heads").toInt(),
    data.at("num_kv_heads").toInt(),
    data.at("head_dim").toInt(),
    data.at("eps").toDouble(),
    hidden_states.options()
    );
  auto params = attn.named_parameters();
  ASSERT_EQ(params.size(), weights.size());
  for (auto& param : params) {
    param.value().copy_(weights.at(param.key()).toTensor());
  }
  auto [attn_output, attn_weights] = attn.forward(hidden_states, position_embeddings, attention_mask);
  ASSERT_TRUE(check_close("attn_output", attn_output, data.at("output_attn_output").toTensor(), 1e-5, 1e-5));
  ASSERT_TRUE(check_close("attn_weights", attn_weights, data.at("output_attn_weights").toTensor(), 1e-5, 1e-5));
}

TEST(Model, Qwen35ModelLayerAttn3Cache) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_self_attn_3.pt", content));
  auto data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto hidden_states = data.at("hidden_states").toTensor();
  auto cos = data.at("position_embeddings_cos").toTensor();
  auto sin = data.at("position_embeddings_sin").toTensor();
  auto mask = data.at("attention_mask").toTensor();
  auto weights = data.at("weights").toGenericDict();
  const int seq_len = hidden_states.size(1);
  const int num_kv_heads = data.at("num_kv_heads").toInt();
  const int head_dim = data.at("head_dim").toInt();
  ASSERT_GE(seq_len, 3);

  torch::NoGradGuard no_grad;
  KVCache cache(1, 1, num_kv_heads, head_dim, seq_len, hidden_states.scalar_type(), hidden_states.device());
  Qwen35Attention attn(
    hidden_states.size(-1),
    data.at("num_heads").toInt(),
    num_kv_heads,
    head_dim,
    data.at("eps").toDouble(),
    hidden_states.options(),
    &cache,
    0
    );
  for (auto& param : attn.named_parameters()) {
    param.value().copy_(weights.at(param.key()).toTensor());
  }

  // 先 Prefill，再连续 Decode 两步，逐段对比 Python 全量因果 Attention。
  for (int start = 0; start < seq_len; ) {
    const int end = start == 0 ? seq_len - 2 : start + 1;
    SCOPED_TRACE(start);
    std::optional<torch::Tensor> attention_mask;
    if (start == 0) {
      attention_mask = mask.slice(2, 0, end).slice(3, 0, end);
    }
    auto [output, scores] = attn.forward(
      hidden_states.slice(1, start, end),
      {cos.slice(1, start, end), sin.slice(1, start, end)},
      attention_mask,
      start
      );
    auto ref_output = data.at("output_attn_output").toTensor().slice(1, start, end);
    auto ref_weights = data.at("output_attn_weights").toTensor().slice(2, start, end).slice(3, 0, end);
    ASSERT_TRUE(check_close("cached_attn_output", output, ref_output, 1e-5, 1e-5));
    ASSERT_TRUE(check_close("cached_attn_weights", scores, ref_weights, 1e-5, 1e-5));
    start = end;
  }
#if USE_HIP || USE_SAIL
  // 复用第 3 层权重和位置，逐元素检查融合后的 Q、Gate 和实际写入的 K/V。
  const auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto w = [&](const char* name) { return weights.at(name).toTensor().to(opts); };
  auto qkv = torch::linear(hidden_states.to(opts), torch::cat({w("q_proj.weight"), w("k_proj.weight"), w("v_proj.weight")}));
  auto qw = w("q_norm.weight"), kw = w("k_norm.weight");
  const float eps = data.at("eps").toDouble();
  auto c = cos.to(opts), s = sin.to(opts);
  auto reference = [&](torch::Tensor x, torch::Tensor weight) {
    auto y = gpu_rms_norm(x, weight, eps);
    auto halves = y.narrow(-1, 0, 64).chunk(2, -1);
    auto rotated = torch::cat({-halves[1], halves[0]}, -1);
    return torch::cat({y.narrow(-1, 0, 64) * c.unsqueeze(2) + rotated * s.unsqueeze(2),
                       y.slice(-1, 64)}, -1).transpose(1, 2);
  };
  KVCache device_cache(1, 1, num_kv_heads, head_dim, seq_len + 1, torch::kBFloat16, opts.device());
  auto [key, value] = device_cache.layer_view(0, seq_len);
  auto [query, gate] = gpu_qk_rmsnorm_rope_gate_cache(qkv, qw, kw, eps, c, s, {}, key, value);
  ASSERT_TRUE(query.defined());
  auto qg = qkv.narrow(-1, 0, 12288).view({1, seq_len, 24, 512}).chunk(2, -1);
  ASSERT_TRUE(torch::equal(query, reference(qg[0], qw)));
  ASSERT_TRUE(torch::equal(gate, qg[1].reshape_as(gate)));
  // 擦掉中间一个位置，再用单 token Decode 写回。其余位置应保持原值。
  key.select(2, 1).zero_();
  value.select(2, 1).zero_();
  auto [q1, g1] = gpu_qk_rmsnorm_rope_gate_cache(
    qkv.narrow(1, 1, 1), qw, kw, eps, c.narrow(1, 1, 1), s.narrow(1, 1, 1),
    torch::ones({1}, opts.dtype(torch::kInt64)), key, value);
  ASSERT_TRUE(torch::equal(q1, query.narrow(2, 1, 1)));
  ASSERT_TRUE(torch::equal(g1, gate.narrow(1, 1, 1)));
  ASSERT_TRUE(torch::equal(key, reference(qkv.narrow(-1, 12288, 1024).view({1, seq_len, 4, 256}), kw)));
  ASSERT_TRUE(torch::equal(value, qkv.slice(-1, 13312).view({1, seq_len, 4, 256}).transpose(1, 2)));
#endif
}

TEST(Model, Qwen35AttentionCacheIndices) {
  torch::NoGradGuard no_grad;
  // 故意使用不等间隔的层排列，模型层 1、2 分别写入缓存槽 0、1。
  const std::vector<std::string> types{"linear_attention", "full_attention", "full_attention"};
  KVCache cache(2, 1, 1, 4, 2);
  Qwen35Model model(8, 8, types, 2, 1, 4, 16, 1e-6, 1, 2, 4, 4, 4, 10000, 1.0, {1, 1, 0},
                    torch::dtype(torch::kFloat32), &cache);
  auto params = model.named_parameters();
  for (auto& param : params) {
    param.value().zero_();
  }
  params["embed_tokens.weight"].fill_(1);
  params["layers.1.self_attn.v_proj.weight"].fill_(1.0 / 8);
  params["layers.2.self_attn.v_proj.weight"].fill_(2.0 / 8);
  model.forward({1});

  // 追加一个位置，检查两个槽的首个 V 是否分别来自对应的层。
  auto zeros = torch::zeros({1, 1, 1, 4});
  for (int i = 0; i < 2; ++i) {
    auto [key, value] = cache.update(i, zeros, zeros, 1);
    ASSERT_TRUE(torch::allclose(value.select(2, 0), torch::full({1, 1, 4}, float(i + 1))));
  }
}

static void check_decoder_layer(int layer_idx, const std::string& layer_type) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_layer_" + std::to_string(layer_idx) + ".pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  ASSERT_EQ(data.at("layer_type").toStringRef(), layer_type);
  auto hidden_states = data.at("norm_input").toTensor();
  auto position_embeddings = std::make_tuple(data.at("position_embeddings_cos").toTensor(),
                                             data.at("position_embeddings_sin").toTensor());
  auto attention_mask = data.at("attention_mask").toOptional<torch::Tensor>();
  auto weights = data.at("weights").toGenericDict();

  torch::NoGradGuard no_grad;
  Qwen35DecoderLayer layer(
    layer_type,
    hidden_states.size(-1),
    data.at("intermediate_size").toInt(),
    data.at("eps").toDouble(),
    data.at("num_heads").toInt(),
    data.at("num_kv_heads").toInt(),
    data.at("head_dim").toInt(),
    data.at("num_k_heads").toInt(),
    data.at("num_v_heads").toInt(),
    data.at("head_k_dim").toInt(),
    data.at("head_v_dim").toInt(),
    data.at("conv_kernel_size").toInt(),
    hidden_states.options()
    );
  auto params = layer.named_parameters();
  ASSERT_EQ(params.size(), weights.size());
  for (auto& param : params) {
    param.value().copy_(weights.at(param.key()).toTensor());
  }

  auto mlp_output = layer.mlp->forward(data.at("mlp_input").toTensor());
  ASSERT_TRUE(check_close("mlp_output", mlp_output, data.at("mlp_output").toTensor(), 1e-5, 1e-5));
  auto layer_output = layer.forward(hidden_states, position_embeddings, attention_mask);
  auto ref = data.at("layer_output").toTensor();
  ASSERT_EQ(layer_output.scalar_type(), ref.scalar_type());
  // BF16 rounding differences between chunked and recurrent GDN propagate through the MLP.
  const bool bf16_gdn = layer.linear_attn && ref.scalar_type() == torch::kBFloat16;
  ASSERT_TRUE(check_close("layer_output", layer_output, ref,
                          bf16_gdn ? 1.0 / 128 : 1e-5, bf16_gdn ? 1.0 / 256 : 1e-5));
}

TEST(Model, Qwen35ModelLayer0) {
  check_decoder_layer(0, "linear_attention");
}

TEST(Model, Qwen35ModelLayer3) {
  check_decoder_layer(3, "full_attention");
}

TEST(Model, Qwen35RotaryEmb) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_rotary_emb.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto hidden_states = data.at("hidden_states").toTensor();
  std::vector<int64_t> mrope_section;
  for (const auto& section : data.at("mrope_section").toListRef()) {
    mrope_section.push_back(section.toInt());
  }
  Qwen35RotaryEmbedding rotary_emb(
    data.at("head_dim").toInt(),
    data.at("rope_theta").toDouble(),
    data.at("partial_rotary_factor").toDouble(),
    mrope_section,
    hidden_states.device()
    );
  for (const auto* name : {"text", "mrope"}) {
    SCOPED_TRACE(name);
    auto sample = data.at(name).toGenericDict();
    auto [cos, sin] = rotary_emb.forward(hidden_states, sample.at("position_ids").toTensor());
    ASSERT_EQ(cos.scalar_type(), hidden_states.scalar_type());
    ASSERT_EQ(sin.scalar_type(), hidden_states.scalar_type());
    ASSERT_TRUE(check_close("output_cos", cos, sample.at("output_cos").toTensor(), 1e-5, 1e-5));
    ASSERT_TRUE(check_close("output_sin", sin, sample.at("output_sin").toTensor(), 1e-5, 1e-5));
  }
}

TEST(Model, Qwen35AttentionMask) {
  std::string content;
  mycommon::file_read("./test_rotary_emb.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto ref_hidden_states = data.at("hidden_states").toTensor();
	auto ref_position_ids = data.at("position_ids").toTensor();

  auto weight = data.at("weight").toTensor();
  torch::NoGradGuard no_grad;
  Qwen35Model model(weight.size(0), weight.size(1), weight.options());
  model.named_parameters()["embed_tokens.weight"].copy_(weight);

  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  auto [hidden_states, position_ids] = model.prepare(input_ids);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("hidden_states", hidden_states, ref_hidden_states, rtol, atol));
	ASSERT_EQ(true, check_close("position_ids", position_ids, ref_position_ids, rtol, atol));
}

// 使用相同权重的两套小模型，独立比较无缓存全量前向和增量前向。
class Qwen35CacheTest : public testing::Test {
protected:
  static constexpr int max_batch_size = 3;
  KVCache cache{2, max_batch_size, 1, 8, 8};
  const std::vector<std::string> types{"linear_attention", "full_attention", "linear_attention", "full_attention"};
  const std::vector<int64_t> ids{4, 8, 1, 6, 3, 9, 2, 7};
  Qwen35ForCausalLM full{32, 16, types, 2, 1, 8, 32, 1e-6, 1, 2, 4, 4, 4, 10000, 0.5, {1, 1, 0},
                         torch::dtype(torch::kFloat32)};
  Qwen35ForCausalLM cached{32, 16, types, 2, 1, 8, 32, 1e-6, 1, 2, 4, 4, 4, 10000, 0.5, {1, 1, 0},
                           torch::dtype(torch::kFloat32), &cache, max_batch_size};

  void SetUp() override {
    torch::NoGradGuard no_grad;
    cache.set_batch_size(1);
    torch::manual_seed(42);
    auto params = cached.named_parameters();
    for (auto& param : full.named_parameters()) {
      param.value().normal_(0, 0.15);
      params[param.key()].copy_(param.value());
    }
    cached.prepare_fused_weights();
  }
};

TEST_F(Qwen35CacheTest, Model) {
  torch::NoGradGuard no_grad;
  auto ref = full.model->forward(ids);
  // 短前缀、单 token Decode、带历史的多 token 分块，第二轮从位置 0 重置。
  for (const auto& chunks : std::vector<std::vector<int>>{{3, 1, 1, 1, 1, 1}, {1, 3, 2, 2}}) {
    int start = 0;
    for (int len : chunks) {
      SCOPED_TRACE(start);
      std::vector<int64_t> input(ids.begin() + start, ids.begin() + start + len);
      auto out = cached.model->forward(input, start);
      ASSERT_TRUE(check_close("cached_hidden", out, ref.narrow(1, start, len), 1e-5, 1e-5));
      start += len;
    }
  }
}

TEST_F(Qwen35CacheTest, ModelPositions) {
  ASSERT_THROW(full.model->forward({1}, 1), c10::Error);
  ASSERT_THROW(cached.model->forward({1}, -1), c10::Error);
  cached.model->forward({1, 2});
  auto out = cached.model->forward({3}, 2);
  ASSERT_TRUE(check_close("continued", out, full.model->forward({1, 2, 3}).narrow(1, 2, 1), 1e-5, 1e-5));
}

TEST_F(Qwen35CacheTest, CausalLM) {
  auto ref = full.forward(ids, /*logits_to_keep=*/0);
  ASSERT_EQ(ref.sizes().vec(), (std::vector<int64_t>{1, 8, 32}));
  // Prefill 只返回最后一行 logits，但三个输入都应写入缓存。
  auto logits = cached.forward({ids[0], ids[1], ids[2]});
  ASSERT_TRUE(check_close("prefill_logits", logits, ref.narrow(1, 2, 1), 1e-5, 1e-5));
  for (int i = 3; i < ids.size(); ++i) {
    SCOPED_TRACE(i);
    logits = cached.forward({ids[i]}, /*logits_to_keep=*/1, i);
    auto expected = ref.narrow(1, i, 1);
    ASSERT_TRUE(check_close("decode_logits", logits, expected, 1e-5, 1e-5));
    ASSERT_TRUE(torch::equal(logits.argmax(-1), expected.argmax(-1)));
  }
  // 新请求复用同一模型，0 保留本次分块的全部输出，2 只保留最后两行。
  auto next = full.forward({5, 4, 3, 2, 1}, 0);
  ASSERT_TRUE(check_close("reset_logits", cached.forward({5, 4}, 0), next.narrow(1, 0, 2), 1e-5, 1e-5));
  ASSERT_TRUE(check_close("last_two", cached.forward({3, 2, 1}, 2, 2), next.narrow(1, 3, 2), 1e-5, 1e-5));
}

static std::shared_ptr<Qwen35ForCausalLM> InitModel(const std::string& dir, torch::Device device = torch::kCPU,
                                                   KVCache* kv_cache = nullptr) {
  static std::shared_ptr<Qwen35ForCausalLM> cached_model;
  // 带缓存的实例引用调用方的 KVCache，不能保存到静态变量中。
  if (!kv_cache && device.is_cpu() && cached_model) {
    return cached_model;
  }
  cached_model.reset();
  auto config = nlohmann::json::parse(std::ifstream(dir + "/config.json")).at("text_config");
  const auto& rope = config.at("rope_parameters");
  auto model = std::make_shared<Qwen35ForCausalLM>(
    config.at("vocab_size").get<int>(),
    config.at("hidden_size").get<int>(),
    config.at("layer_types").get<std::vector<std::string>>(),
    config.at("num_attention_heads").get<int>(),
    config.at("num_key_value_heads").get<int>(),
    config.at("head_dim").get<int>(),
    config.at("intermediate_size").get<int>(),
    config.at("rms_norm_eps").get<float>(),
    config.at("linear_num_key_heads").get<int>(),
    config.at("linear_num_value_heads").get<int>(),
    config.at("linear_key_head_dim").get<int>(),
    config.at("linear_value_head_dim").get<int>(),
    config.at("linear_conv_kernel_dim").get<int>(),
    rope.at("rope_theta").get<double>(),
    rope.at("partial_rotary_factor").get<double>(),
    rope.at("mrope_section").get<std::vector<int64_t>>(),
    torch::dtype(torch::kBFloat16).device(device),
    kv_cache
    );
  load_module_from_safetensors_dir(*model, dir);
  model->eval();
  model->prepare_fused_weights();
  if (!kv_cache && device.is_cpu()) {
    cached_model = model;
  }
  return model;
}

TEST(Model, Qwen35Model) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_model.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto ids = data.at("ids").toTensor();
  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());

  torch::NoGradGuard no_grad;
  auto model = InitModel(data.at("model_dir").toStringRef());
  auto output = model->model->forward(input_ids);
  auto ref = data.at("last_hidden_state").toTensor();
  ASSERT_EQ(output.scalar_type(), ref.scalar_type());
  ASSERT_TRUE(check_close("last_hidden_state", output, ref, 1e-4, 1e-4));
}

TEST(Model, Qwen35Lm) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_lm.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto ids = data.at("ids").toTensor();
  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());

  torch::NoGradGuard no_grad;
  auto model = InitModel(data.at("model_dir").toStringRef());
  auto output = model->forward(input_ids, /*logits_to_keep=*/0);
  auto ref = data.at("logits").toTensor();
  ASSERT_EQ(output.scalar_type(), ref.scalar_type());
  ASSERT_TRUE(check_close("logits", output, ref, 1e-4, 1e-4));
}

TEST(Model, Qwen35ModelCache) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_model.pt", content));
  auto data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto ids = data.at("ids").toTensor().contiguous();
  const int seq_len = ids.numel();
  ASSERT_GE(seq_len, 4);
  auto ref = data.at("last_hidden_state").toTensor();
  const std::string dir = data.at("model_dir").toStringRef();
  auto config = nlohmann::json::parse(std::ifstream(dir + "/config.json")).at("text_config");
  const auto types = config.at("layer_types").get<std::vector<std::string>>();
  KVCache cache(std::count(types.begin(), types.end(), "full_attention"), 1,
                config.at("num_key_value_heads").get<int>(), config.at("head_dim").get<int>(),
                seq_len, torch::kBFloat16);
  auto lm = InitModel(dir, torch::kCPU, &cache);
  auto tokens = ids.data_ptr<int64_t>();
  // 最后三个位置逐 token 续算，逐段对比最终 RMSNorm 输出。
  for (int start = 0; start < seq_len; ) {
    SCOPED_TRACE(start);
    const int end = start == 0 ? seq_len - 3 : start + 1;
    std::vector<int64_t> input(tokens + start, tokens + end);
    auto hidden = lm->model->forward(input, start);
    ASSERT_TRUE(check_close("cached_hidden", hidden, ref.slice(1, start, end), 1e-4, 1e-4));
    start = end;
  }
}

TEST(Model, Qwen35LmCache) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_lm.pt", content));
  auto data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto ids = data.at("ids").toTensor().contiguous();
  const int seq_len = ids.numel();
  ASSERT_GE(seq_len, 4);
  auto ref = data.at("logits").toTensor();
  const std::string dir = data.at("model_dir").toStringRef();
  auto config = nlohmann::json::parse(std::ifstream(dir + "/config.json")).at("text_config");
  const auto types = config.at("layer_types").get<std::vector<std::string>>();
  KVCache cache(std::count(types.begin(), types.end(), "full_attention"), 1,
                config.at("num_key_value_heads").get<int>(), config.at("head_dim").get<int>(),
                seq_len, torch::kBFloat16);
  auto lm = InitModel(dir, torch::kCPU, &cache);
  auto tokens = ids.data_ptr<int64_t>();
  // 固定输入，逐步对比最后一行 logits 和选出的 token。
  for (int start = 0; start < seq_len; ) {
    SCOPED_TRACE(start);
    const int end = start == 0 ? seq_len - 3 : start + 1;
    std::vector<int64_t> input(tokens + start, tokens + end);
    auto logits = lm->forward(input, /*logits_to_keep=*/1, start);
    auto expected = ref.narrow(1, end - 1, 1);
    ASSERT_TRUE(check_close("cached_logits", logits, expected, 1e-4, 1e-4));
    ASSERT_TRUE(torch::equal(logits.argmax(-1), expected.argmax(-1)));
    start = end;
  }
}

static torch::Device runner_device() {
  torch::Device device(torch::kCPU);
#if USE_NPU
  const char* name = std::getenv("NPU_TEST_DEVICE");
  const std::string device_name = name ? name : "npu:0";
  if (!npu_initialized) {
    torch_npu::init_npu(device_name);
    npu_initialized = true;
  }
  device = torch::Device(device_name);
#elif USE_SAIL || USE_HIP
  device = torch::Device(torch::kCUDA, 0);
#endif
  return device;
}

TEST(Model, Qwen35Runner) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_runner.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto ids = data.at("ids").toTensor();
  auto max_new_tokens = data.at("max_length").toInt();
  auto ref_output = data.at("output").toTensor();
  std::vector<int64_t> current_tokens(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  std::vector<int64_t> ref_output_ids(ref_output.data_ptr<int64_t>(), ref_output.data_ptr<int64_t>() + ref_output.numel());

  torch::NoGradGuard no_grad;
  const auto device = runner_device();
  LOG(INFO) << "Qwen35Runner device[" << device << "]";
  auto model = InitModel(data.at("model_dir").toStringRef(), device);
  QwenToken token(data.at("model_dir").toStringRef());
  uint64_t time_used = 0;
  for (int64_t step = 0; step < max_new_tokens; ++step) {
    const auto begin = mycommon::getMicroTime();
    auto logits = model->forward(current_tokens, /*logits_to_keep=*/1);
    // 贪心生成下一个 token。
    const int64_t next_token = logits.argmax(-1).item<int64_t>();
    time_used += mycommon::getMicroTime() - begin;
    ASSERT_EQ(logits.device(), device);
    current_tokens.push_back(next_token);
    LOG(INFO) << "Step[" << step << "] Token[" << next_token << "]";
    if (token.is_eos(next_token)) {
      break;
    }
  }
  LOG(INFO) << "Qwen35Runner time_us[" << time_used << "] input[" << ids.numel()
            << "] generated[" << current_tokens.size() - ids.numel() << "]";
  std::vector<size_t> run_ids(current_tokens.begin(), current_tokens.end());
  LOG(INFO) << token.decode(run_ids);
  ASSERT_EQ(current_tokens, ref_output_ids);
}

TEST(Model, Qwen35RunnerCache) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_runner.pt", content));
  auto data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  const std::string dir = data.at("model_dir").toStringRef();
  auto ids = data.at("ids").toTensor().contiguous();
  auto expected = data.at("output").toTensor().contiguous();
  const std::vector<int64_t> ref_output_ids(expected.data_ptr<int64_t>(), expected.data_ptr<int64_t>() + expected.numel());
  auto ref = data.at("logits").toTensor().to(torch::kFloat32);
  const int max_new_tokens = data.at("max_length").toInt();
  ASSERT_GT(ids.numel(), 0);
  ASSERT_GT(max_new_tokens, 0);
  ASSERT_EQ(expected.numel(), ids.numel() + ref.size(1));
  std::vector<int64_t> prompt(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  std::vector<int64_t> output = prompt;

  torch::NoGradGuard no_grad;
  const auto device = runner_device();
  auto config = nlohmann::json::parse(std::ifstream(dir + "/config.json")).at("text_config");
  const auto types = config.at("layer_types").get<std::vector<std::string>>();
  KVCache cache(std::count(types.begin(), types.end(), "full_attention"), 1,
                config.at("num_key_value_heads").get<int>(), config.at("head_dim").get<int>(),
                ids.numel() + max_new_tokens - 1, torch::kBFloat16, device);
  auto model = InitModel(dir, device, &cache);
  QwenToken token(dir);
  uint64_t time_used = 0;
  int start_pos = 0;
  auto input = prompt;
  for (int step = 0; step < max_new_tokens; ++step) {
    SCOPED_TRACE(step);
    ASSERT_LT(step, ref.size(1));
    // Prefill 消费完整提示词，之后只传上一步实际选出的 token。
    const auto begin = mycommon::getMicroTime();
    auto logits = model->forward(input, /*logits_to_keep=*/1, start_pos);
    const int64_t next = logits.argmax(-1).item<int64_t>();
    time_used += mycommon::getMicroTime() - begin;
    ASSERT_EQ(logits.device(), device);
    ASSERT_TRUE(check_close("runner_logits", logits.cpu().to(torch::kFloat32), ref.narrow(1, step, 1), 1e-4, 1e-4));
    ASSERT_EQ(next, ref_output_ids[output.size()]);
    output.push_back(next);
    if (token.is_eos(next)) {
      break;
    }
    start_pos += input.size();
    input = {next};
  }
  ASSERT_EQ(output, ref_output_ids);
  LOG(INFO) << "Qwen35RunnerCache time_us[" << time_used << "] input[" << prompt.size()
            << "] generated[" << output.size() - prompt.size() << "]";

  // 同一实例从位置 0 重新开始，首包结果不能受上个请求影响。
  auto restarted = model->forward(prompt, 1, 0);
  ASSERT_TRUE(check_close("restart_logits", restarted.cpu().to(torch::kFloat32), ref.narrow(1, 0, 1), 1e-4, 1e-4));
}

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
#if USE_NPU
  if (npu_initialized) {
    torch::npu::synchronize();
    torch_npu::finalize_npu();
  }
#endif
  return result;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
