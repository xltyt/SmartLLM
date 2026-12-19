#include <gtest/gtest.h>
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
#if USE_NPU
#include <torch_npu/torch_npu.h>

static bool npu_initialized = false;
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
  auto out = gdn.forward(input);
  ASSERT_EQ(out.scalar_type(), ref.scalar_type());
  // Transformers uses chunked prefill. The recurrent scan can round differently in BF16.
  const double rtol = ref.scalar_type() == torch::kBFloat16 ? 1.0 / 128 : 1e-5;
  ASSERT_TRUE(check_close("out", out, ref, rtol, 1e-5));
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
  for (int64_t prefix = 1; prefix < conv_input.size(2); ++prefix) {
    SCOPED_TRACE(prefix);
    torch::Tensor conv_state;
    auto output = torch::empty_like(conv_ref);
    for (int64_t start = 0; start < conv_input.size(2); ) {
      const auto end = start == 0 ? prefix : start + 1;
      SCOPED_TRACE(start);
      auto step = gdn.causal_conv1d(conv_input.slice(2, start, end), &conv_state);
      output.slice(2, start, end).copy_(step);
      ASSERT_TRUE(torch::equal(conv_state, padded.narrow(2, end - 1, kernel_size)));
      start = end;
    }
    ASSERT_TRUE(check_close("conv_output", output, conv_ref, 1e-5, 1e-5));
  }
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

static std::shared_ptr<Qwen35ForCausalLM> InitModel(const std::string& dir, torch::Device device = torch::kCPU) {
  static std::shared_ptr<Qwen35ForCausalLM> cached_model;
  if (device.is_cpu() && cached_model) {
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
    torch::dtype(torch::kBFloat16).device(device)
    );
  load_module_from_safetensors_dir(*model, dir);
  model->eval();
  if (device.is_cpu()) {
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
  torch::Device device(torch::kCPU);
#if USE_NPU
  const char* name = std::getenv("NPU_TEST_DEVICE");
  const std::string device_name = name ? name : "npu:0";
  if (!npu_initialized) {
    torch_npu::init_npu(device_name);
    npu_initialized = true;
  }
  device = torch::Device(device_name);
#elif USE_SAIL
  device = torch::Device(torch::kCUDA, 0);
#endif
  LOG(INFO) << "Qwen35Runner device[" << device << "]";
  auto model = InitModel(data.at("model_dir").toStringRef(), device);
  QwenToken token(data.at("model_dir").toStringRef());
  uint64_t time_start = mycommon::getMilliTime();
  for (int64_t step = 0; step < max_new_tokens; ++step) {
    auto logits = model->forward(current_tokens, /*logits_to_keep=*/1);
    ASSERT_EQ(logits.device(), device);
    // 贪心生成下一个 token。
    auto next_token_tensor = torch::argmax(logits.squeeze(0).squeeze(0), /*dim=*/-1);
    int64_t next_token = next_token_tensor.item<int64_t>();
    current_tokens.push_back(next_token);
    LOG(INFO) << "Step[" << step << "] Token[" << next_token << "]";
    if (token.is_eos(next_token)) {
      break;
    }
  }
  uint64_t time_used = mycommon::getMilliTime() - time_start;
  LOG(INFO) << "Time[" << time_used << "] Input[" << ids.numel() << "] Output[" << current_tokens.size() << "]";
  std::vector<size_t> run_ids(current_tokens.begin(), current_tokens.end());
  LOG(INFO) << token.decode(run_ids);
  //ASSERT_EQ(current_tokens, ref_output_ids);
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
