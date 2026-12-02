/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.11.11 10:19:24
 *
\****************************************************/

#include <gtest/gtest.h>
#include <gflags/gflags.h>
#include <cstdlib>
#include <cstdio>
#define C10_USE_GLOG
#include <torch/torch.h>
#include <torch/script.h>
#include <glog/logging.h>
#include <nlohmann/json.hpp>
#if USE_GPU
#include <torch/cuda.h>
#endif
#if USE_NPU
#include <torch_npu/torch_npu.h>
#endif
#include <file_utils.h>
#include <string_utils.h>
#include <timer.h>
#include "utils/model_utils.h"
#include "model/qwen3/qwen3.h"
#include "token/qwen_token.h"
#include <algorithm>
#include <cmath>
#include <limits>

DEFINE_bool(decode_graph, false, "Use NPU graph for single-token decode; prefill remains eager");

namespace {

#if USE_NPU
// TorchNPU caches runtime/stream state. Do not finalize it between suites or
// gtest repetitions: subsequent init_npu() does not recreate a usable context.
bool npu_initialized = false;

torch::Device prepare_test_npu() {
  const char* name = getenv("NPU_TEST_DEVICE");
  const torch::Device device(name ? name : "npu:0");
  if (!npu_initialized) {
    torch_npu::init_npu(device);
    npu_initialized = true;
  }
  return device;
}
#endif

}  // namespace

Qwen3ForCausalLM *_model = NULL;
void InitModel() {
	if (_model) {
    return;
  }
  char *model_name_p = getenv("MODEL_NAME");
  std::string model_name(NULL == model_name_p ? "" : model_name_p);
  auto config = nlohmann::json::parse(std::ifstream("/data/" + model_name + "/config.json"));
  _model = new Qwen3ForCausalLM(
    config["vocab_size"],
    config["hidden_size"],
    config["num_hidden_layers"],
    config["num_attention_heads"],
    config["num_key_value_heads"],
    config["head_dim"],
    config["intermediate_size"],
    config["rms_norm_eps"]
    );
  //load_module_from_safetensors(*_model, "/data/" + model_name + "/model.safetensors");
  load_module_from_safetensors_dir(*_model, "/data/" + model_name);
  if (config["tie_word_embeddings"]) {
    // Exception: a leaf Variable that requires grad is being used in an in-place operation.
    torch::NoGradGuard no_grad;
    _model->lm_head->weight.copy_(_model->model->embed_tokens->weight);
    LOG(INFO) << "Load LM Head Finished";
  }
  {
    torch::NoGradGuard no_grad;
    for (auto& param : _model->parameters()) {
      if (!param.is_contiguous()) {
        param.data() = param.data().contiguous();
      }
    }
  }
  _model->eval();
  LOG(INFO) << "Model Loaded";
}

TEST(Model, Qwen3) {
  char *model_name_p = getenv("MODEL_NAME");
  std::string model_name(NULL == model_name_p ? "" : model_name_p);
  auto config = nlohmann::json::parse(
  std::ifstream("/data/" + model_name + "/config.json"));
  int vocab_size = config["vocab_size"];
  int hidden_size = config["hidden_size"];
  int num_layers = config["num_hidden_layers"];
  int num_heads = config["num_attention_heads"];
  int num_kv_heads = config["num_key_value_heads"];
  int head_dim = config["head_dim"];
  int intermediate_size = config["intermediate_size"];
  float rms_norm_eps = config["rms_norm_eps"];
  bool tie_word_embeddings = config.value("tie_word_embeddings", false);

  Qwen3ForCausalLM model(
    vocab_size,
    hidden_size,
    num_layers,
    num_heads,
    num_kv_heads,
    head_dim,
    intermediate_size,
    rms_norm_eps
    );
  //load_module_from_safetensors(model, "/data/" + model_name + "/model.safetensors");
  load_module_from_safetensors_dir(model, "/data/" + model_name);
  {
    torch::NoGradGuard no_grad;
    for (auto& param : model.parameters()) {
      if (!param.is_contiguous()) {
        param.data() = param.data().contiguous();
      }
    }
  }
  model.eval();
  for (const auto& p : model.named_parameters()) {
    LOG(INFO) << "Key[" << p.key() << "] Shape[" << p.value().sizes() << "]";
  }
}

TEST(Model, Qwen3ModelEmb) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_embed.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto ref = data.at("ref").toTensor();
	auto weight = data.at("weight").toTensor();

  auto out = _model->model->embed_tokens->forward(ids);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("out", out, ref, rtol, atol));
}

TEST(Model, Qwen3ModelLayerInputLayer0) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_input_layernorm_0.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto input = data.at("input").toTensor();
	auto ref = data.at("ref").toTensor();
  
  auto out = ((Qwen3DecoderLayer *)_model->model->layers[0].get())->input_layernorm->forward(input);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("out", out, ref, rtol, atol));
}

TEST(Model, Qwen3ModelLayerAttn0) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_self_attn_0.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto hidden_states = data.at("hidden_states").toTensor();
	auto position_embeddings = std::make_tuple(data.at("position_embeddings_cos").toTensor(), data.at("position_embeddings_sin").toTensor());
	auto attention_mask = data.at("attention_mask").toTensor();
	auto ref_output_attn_output = data.at("output_attn_output").toTensor();
	auto ref_output_attn_weights = data.at("output_attn_weights").toTensor();
	
  auto [attn_output, attn_weights]  = ((Qwen3DecoderLayer *)_model->model->layers[0].get())->self_attn->forward(hidden_states, position_embeddings, attention_mask);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("attn_output", attn_output, ref_output_attn_output, rtol, atol));
	ASSERT_EQ(true, check_close("attn_weights", attn_weights, ref_output_attn_weights, rtol, atol));
}

TEST(Model, Qwen3ModelLayer0) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_layer_0.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto hidden_states = data.at("norm_input").toTensor();
	auto position_embeddings = std::make_tuple(data.at("position_embeddings_cos").toTensor(), data.at("position_embeddings_sin").toTensor());
	auto attention_mask = data.at("attention_mask").toTensor();
	auto ref_attn_output = data.at("attn_output").toTensor();
	auto ref_layer_output = data.at("layer_output").toTensor();
  
  //LOG(INFO) << "Test layer_norm Input [" << format_tensor(data.at("norm_input").toTensor()) << "]";
  //LOG(INFO) << "Test layer_norm Output [" << format_tensor(data.at("norm_output").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn hidden_states [" << format_tensor(data.at("hidden_states").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn position_embeddings_cos [" << format_tensor(data.at("position_embeddings_cos").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn position_embeddings_sin [" << format_tensor(data.at("position_embeddings_sin").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn attention_mask [" << format_tensor(data.at("attention_mask").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn attn_output [" << format_tensor(data.at("attn_output").toTensor()) << "]";
  //LOG(INFO) << "Test self_attn attn_weights [" << format_tensor(data.at("attn_weights").toTensor()) << "]";
  //LOG(INFO) << "Test post_norm Input [" << format_tensor(data.at("post_norm_input").toTensor()) << "]";
  //LOG(INFO) << "Test post_norm Output [" << format_tensor(data.at("post_norm_output").toTensor()) << "]";
  
  auto layer_output = ((Qwen3DecoderLayer *)_model->model->layers[0].get())->forward(hidden_states, position_embeddings, attention_mask);
  //LOG(INFO) << "Out[" << format_tensor(layer_output) << "]";
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("layer_output", layer_output, ref_layer_output, rtol, atol));
}

TEST(Model, Qwen3ModelLayer1) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_layer_0.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto hidden_states = data.at("norm_input").toTensor();
	auto position_embeddings = std::make_tuple(data.at("position_embeddings_cos").toTensor(), data.at("position_embeddings_sin").toTensor());
	auto attention_mask = data.at("attention_mask").toTensor();
	auto ref_attn_output_0 = data.at("attn_output").toTensor();
	auto ref_layer_output_0 = data.at("layer_output").toTensor();
  
  mycommon::file_read("./test_layer_1.pt", content);
  torch::IValue ivalue_1 = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue_1.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data_1 = ivalue_1.toGenericDict();
	auto ref_layer_output_1 = data_1.at("layer_output").toTensor();
  
  auto layer_output_0 = ((Qwen3DecoderLayer *)_model->model->layers[0].get())->forward(hidden_states, position_embeddings, attention_mask);
  auto layer_output_1 = ((Qwen3DecoderLayer *)_model->model->layers[1].get())->forward(layer_output_0, position_embeddings, attention_mask);
  
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("layer_output", layer_output_1, ref_layer_output_1, rtol, atol));
}

TEST(Model, Qwen3RotaryEmb) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_rotary_emb.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto hidden_states = data.at("hidden_states").toTensor();
	auto position_ids = data.at("position_ids").toTensor();
	auto ref_output_cos = data.at("output_cos").toTensor();
	auto ref_output_sin = data.at("output_sin").toTensor();
  
  auto [output_cos, output_sin] = (_model->model->rotary_emb.get())->forward(hidden_states, position_ids);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("output_cos", output_cos, ref_output_cos, rtol, atol));
	ASSERT_EQ(true, check_close("output_sin", output_sin, ref_output_sin, rtol, atol));
}

TEST(Model, Qwen3AttentionMask) {
  InitModel();
  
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

  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  auto [hidden_states, position_ids] = _model->model->prepare(input_ids);
  double rtol = 1e-5;
	double atol = 1e-5;
	ASSERT_EQ(true, check_close("hidden_states", hidden_states, ref_hidden_states, rtol, atol));
	ASSERT_EQ(true, check_close("position_ids", position_ids, ref_position_ids, rtol, atol));
}

TEST(Model, Qwen3Model) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_model.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto ref_last_hidden_state = data.at("last_hidden_state").toTensor();

  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  auto last_hidden_state = _model->model->forward(input_ids);
  double rtol = 1e-4;
	double atol = 1e-4;
	ASSERT_EQ(true, check_close("last_hidden_state", last_hidden_state, ref_last_hidden_state, rtol, atol));
}

TEST(Model, Qwen3Lm) {
  InitModel();
  
  std::string content;
  mycommon::file_read("./test_lm.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto ref_logits = data.at("logits").toTensor();

  std::vector<int64_t> input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  auto logits = _model->forward(input_ids, 0);
  double rtol = 1e-4;
	double atol = 1e-4;
	ASSERT_EQ(true, check_close("logits", logits, ref_logits, rtol, atol));
}

TEST(Model, Qwen3Runner) {
  InitModel();
  char *model_name_p = getenv("MODEL_NAME");
  std::string model_name(NULL == model_name_p ? "" : model_name_p);
  
  std::string content;
  mycommon::file_read("./test_runner.pt", content);
  torch::IValue ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  if (!ivalue.isGenericDict()) {
    LOG(WARNING) << "Loaded data is not a dictionary!";
    ASSERT_EQ(true, false);
  }
	auto data = ivalue.toGenericDict();
	auto ids = data.at("ids").toTensor();
	auto max_new_tokens = data.at("max_length").toInt();
	auto ref_output = data.at("output").toTensor();
  std::vector<int64_t> ref_output_ids(ref_output.data_ptr<int64_t>(), ref_output.data_ptr<int64_t>() + ref_output.numel());
  
  std::vector<int64_t> ref_input_ids(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + ids.numel());
  //auto logits = _model->forward(ref_input_ids);
  //auto token_ids_tensor = torch::argmax(logits, /*dim=*/-1);
  ////std::vector<int64_t> token_ids(token_ids_tensor.data_ptr<int64_t>(), token_ids_tensor.data_ptr<int64_t>() + token_ids_tensor.numel());
  //double rtol = 1e-4;
	//double atol = 1e-4;
	//ASSERT_EQ(true, check_close("token_ids", token_ids_tensor, ref_output, rtol, atol));
  
  uint64_t time_start = mycommon::getMilliTime();
  std::vector<int64_t> current_tokens = ref_input_ids;
  for (int step = 0; step < max_new_tokens - 1; ++step) {
    //auto input_ids = torch::from_blob(
    //  current_tokens.data(), 
    //  {1, static_cast<int64_t>(current_tokens.size())}, 
    //  torch::kInt64
    //).clone();
    //auto logits = _model->forward(input_ids, /*logits_to_keep=*/1);
    auto logits = _model->forward(current_tokens, /*logits_to_keep=*/1);

    // 贪心
    auto next_token_tensor = torch::argmax(logits.squeeze(0).squeeze(0), /*dim=*/-1);
    int64_t next_token = next_token_tensor.item<int64_t>();

    current_tokens.push_back(next_token);

    LOG(INFO) << "Step[" << step << "] Token[" << next_token << "]";

    if (next_token == 151643 || next_token == 151645) {
      LOG(INFO) << "EOS End";
      break;
    }
  }
  uint64_t time_used = mycommon::getMilliTime() - time_start;
  LOG(INFO) << "Time[" << time_used << "] Input[" << ref_input_ids.size() << "] Output[" << current_tokens.size() << "]";
  QwenToken token("/data/" + model_name);
  std::vector<size_t> run_ids;
  for (auto _ : current_tokens) {
    run_ids.push_back(_);
  }
  std::string my_text = token.decode(run_ids);
  LOG(INFO) << my_text;
  ASSERT_EQ(current_tokens, ref_output_ids);
}

int64_t greedy_token_id(const torch::Tensor& logits) {
  return torch::argmax(logits.reshape({-1})).item<int64_t>();
}

#if !USE_GPU
class Qwen3StaticDecode : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
#if USE_NPU
    device = prepare_test_npu();
#endif
  }

  static void TearDownTestSuite() {
#if USE_NPU
    torch::npu::synchronize();
#endif
  }

  static torch::Device device;
};

torch::Device Qwen3StaticDecode::device = torch::Device(torch::kCPU);

class Qwen3Batch : public Qwen3StaticDecode {
protected:
  void SetUp() override {
    torch::NoGradGuard no_grad;
    torch::manual_seed(177);
    single_cache = std::make_unique<KVCache>(2, 1, 2, 16, 32, torch::kBFloat16, device);
    batch_cache = std::make_unique<KVCache>(2, 2, 2, 16, 32, torch::kBFloat16, device);
    single = std::make_unique<Qwen3ForCausalLM>(64, 32, 2, 4, 2, 16, 64, 1e-6f, single_cache.get());
    batch = std::make_unique<Qwen3ForCausalLM>(64, 32, 2, 4, 2, 16, 64, 1e-6f, batch_cache.get());
    for (auto& parameter : single->named_parameters()) {
      if (parameter.key().find("norm") != std::string::npos) {
        parameter.value().fill_(1);
      }
      else {
        parameter.value().normal_(0, .05);
      }
    }
    auto weights = single->named_parameters();
    for (auto& parameter : batch->named_parameters()) {
      parameter.value().copy_(weights[parameter.key()]);
    }
    for (auto* model : {single.get(), batch.get()}) {
      model->eval();
      model->to(device);
      model->to(torch::kBFloat16);
      model->prepare_fused_weights();
    }
  }

  void ExpectClose(const torch::Tensor& actual, const torch::Tensor& expected) {
    ASSERT_EQ(actual.sizes(), expected.sizes());
    auto a = actual.to(torch::kCPU).to(torch::kFloat32);
    auto b = expected.to(torch::kCPU).to(torch::kFloat32);
    EXPECT_TRUE(torch::allclose(a, b, 1e-2, 1e-3))
      << "max_abs_error=" << (a - b).abs().max().item<float>();
  }

  std::unique_ptr<KVCache> single_cache;
  std::unique_ptr<KVCache> batch_cache;
  std::unique_ptr<Qwen3ForCausalLM> single;
  std::unique_ptr<Qwen3ForCausalLM> batch;
};

TEST_F(Qwen3Batch, ForwardMatchesIndividualRowsAndRowOrder) {
  std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 6, 11}};
  for (int order = 0; order < 2; ++order) {
    for (int keep : {0, 1, 2}) {
      batch_cache->reset();
      auto actual = batch->forward(prompts, keep);
      ASSERT_EQ(actual.size(0), 2);
      ASSERT_EQ(actual.size(1), keep == 0 ? 3 : keep);
      ASSERT_EQ(actual.size(2), 64);
      for (int b = 0; b < 2; ++b) {
        single_cache->reset();
        ExpectClose(actual.narrow(0, b, 1), single->forward(prompts[b], keep));
      }
    }
    std::swap(prompts[0], prompts[1]);
  }
  single_cache->reset();
  auto legacy = single->forward({1, 4, 9});
  single_cache->reset();
  ExpectClose(single->forward(std::vector<std::vector<int64_t>>{{1, 4, 9}}), legacy);
}

TEST_F(Qwen3Batch, CachedChunkMatchesFullPrefill) {
  const std::vector<std::vector<int64_t>> prompts{{1, 4, 9, 12}, {2, 6, 11, 15}};
  auto expected = batch->forward(prompts, 0).slice(1, 2, 4).clone();
  batch_cache->reset();
  (void)batch->forward(std::vector<std::vector<int64_t>>{{1, 4}, {2, 6}});
  auto actual = batch->forward(std::vector<std::vector<int64_t>>{{9, 12}, {11, 15}}, 0, 2);
  ExpectClose(actual, expected);
}

TEST_F(Qwen3Batch, TeacherForcingWithIndependentPositionsAndStaleTail) {
  const std::vector<std::vector<int64_t>> prompts{{1, 4, 9, 12, 17}, {2, 6, 11, 15, 23}};
  std::vector<torch::Tensor> expected[2];
  for (int b = 0; b < 2; ++b) {
    single_cache->reset();
    const int length = b == 0 ? 3 : 5;
    (void)single->forward(std::vector<int64_t>(prompts[b].begin(), prompts[b].begin() + length));
    for (int step = 0; step < 6; ++step) {
      const int64_t teacher_token = (step * 7 + b * 13 + 3) % 64;
      expected[b].push_back(single->forward({teacher_token}, 1, length + step).clone());
    }
  }
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  for (int run = 0; run < 2; ++run) {
    // The second pass retains nonzero KV from the previous pass. Row A also
    // has two prefilled future positions that must be masked from its decode.
    (void)batch->forward(prompts);
    for (int step = 0; step < 6; ++step) {
      auto ids = torch::tensor({(step * 7 + 3) % 64, (step * 7 + 16) % 64}, options).view({2, 1});
      auto positions = torch::tensor({3 + step, 5 + step}, options);
      auto actual = batch->forward_static_decode(ids, DecodeContext{positions, 32});
      for (int b = 0; b < 2; ++b) {
        SCOPED_TRACE("run=" + std::to_string(run) + " row=" + std::to_string(b) + " step=" + std::to_string(step));
        ExpectClose(actual.narrow(0, b, 1), expected[b][step]);
      }
    }
  }
}

TEST_F(Qwen3Batch, GreedyGenerationMatchesIndividualRows) {
  const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 6, 11}};
  std::vector<int64_t> expected[2];
  for (int b = 0; b < 2; ++b) {
    single_cache->reset();
    auto logits = single->forward(prompts[b]);
    for (int step = 0; step < 6; ++step) {
      auto token = greedy_token_id(logits);
      expected[b].push_back(token);
      if (step < 5) {
        logits = single->forward({token}, 1, 3 + step);
      }
    }
  }
  auto logits = batch->forward(prompts);
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  for (int step = 0; step < 6; ++step) {
    auto ids = torch::argmax(logits, -1);
    auto host_ids = ids.to(torch::kCPU);
    for (int b = 0; b < 2; ++b) {
      EXPECT_EQ(host_ids[b][0].item<int64_t>(), expected[b][step]) << "row=" << b << " step=" << step;
    }
    if (step < 5) {
      auto positions = torch::full({2}, 3 + step, options);
      logits = batch->forward_static_decode(ids, DecodeContext{positions, 32});
    }
  }
}

TEST_F(Qwen3Batch, PaddedForwardMatchesIndividualRows) {
  std::vector<std::vector<int64_t>> prompts{{0}, {2, 0, 11, 15, 23}};
  for (int order = 0; order < 2; ++order) {
    for (int start : {0, 2}) {
      for (int keep : {0, 1, 2, 5, 8}) {
        batch_cache->reset();
        if (start) {
          (void)batch->forward(std::vector<std::vector<int64_t>>{{7, 8}, {7, 8}});
        }
        auto actual = batch->forward(prompts, keep, start);
        ASSERT_EQ(actual.size(0), 2);
        ASSERT_EQ(actual.size(1), keep > 0 && keep < 5 ? keep : 5);
        ASSERT_EQ(actual.size(2), 64);
        for (int b = 0; b < 2; ++b) {
          single_cache->reset();
          if (start) {
            (void)single->forward({7, 8});
          }
          auto expected = single->forward(prompts[b], keep, start);
          SCOPED_TRACE("order=" + std::to_string(order) + " start=" + std::to_string(start) + " keep=" + std::to_string(keep));
          ExpectClose(actual.narrow(0, b, 1).narrow(1, 0, expected.size(1)), expected);
        }
      }
    }
    std::swap(prompts[0], prompts[1]);
  }
}

TEST_F(Qwen3Batch, PaddedPrefillThenDecodeMatchesIndividualRows) {
  const std::vector<std::vector<int64_t>> prompts{{1}, {2, 6, 11, 15, 23}};
  std::vector<torch::Tensor> expected[2];
  for (int b = 0; b < 2; ++b) {
    single_cache->reset();
    expected[b].push_back(single->forward(prompts[b]).clone());
    for (int step = 0; step < 6; ++step) {
      const int64_t token = (step * 7 + b * 13 + 3) % 64;
      expected[b].push_back(single->forward({token}, 1, prompts[b].size() + step).clone());
    }
  }
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  for (int run = 0; run < 2; ++run) {
    // Keep the previous run's KV tail to exercise masking past the real lengths.
    auto logits = batch->forward(prompts);
    for (int b = 0; b < 2; ++b) {
      ExpectClose(logits.narrow(0, b, 1), expected[b][0]);
    }
    for (int step = 0; step < 6; ++step) {
      auto ids = torch::tensor({(step * 7 + 3) % 64, (step * 7 + 16) % 64}, options).view({2, 1});
      auto positions = torch::tensor({1 + step, 5 + step}, options);
      logits = batch->forward_static_decode(ids, DecodeContext{positions, 32});
      for (int b = 0; b < 2; ++b) {
        SCOPED_TRACE("run=" + std::to_string(run) + " row=" + std::to_string(b) + " step=" + std::to_string(step));
        ExpectClose(logits.narrow(0, b, 1), expected[b][step + 1]);
      }
    }
  }
}


TEST_F(Qwen3Batch, RejectsInvalidBatchShapes) {
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{}, {}}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}, {}}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}, std::vector<int64_t>(33, 2)}), std::length_error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}, {64}}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}, {-1}}), c10::Error);
  EXPECT_THROW(batch->forward(std::vector<std::vector<int64_t>>{{1}, {2}}, 1, 32), std::length_error);
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  auto ids = torch::zeros({2, 1}, options);
  DecodeContext context{torch::zeros({2}, options), 32};
  EXPECT_THROW(batch->forward_static_decode(torch::zeros({2, 2}, options), context), c10::Error);
  EXPECT_THROW(batch->forward_static_decode(torch::zeros({1, 1}, options), context), c10::Error);
  EXPECT_THROW(batch->forward_static_decode(ids, DecodeContext{torch::zeros({3}, options), 32}), c10::Error);
  EXPECT_THROW(batch->forward_static_decode(ids, DecodeContext{torch::zeros({2, 1}, options), 32}), c10::Error);
}

#endif

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (argc > 1) {
    std::fprintf(stderr, "Unexpected positional argument: %s\n", argv[1]);
    return 2;
  }
  if (FLAGS_decode_graph) {
#if !USE_NPU
    std::fprintf(stderr, "--decode_graph=true requires an NPU build\n");
    return 2;
#endif
    // TorchNPU capture requires queue mode. Configure it before NPU startup;
    // only the explicit command-line flag selects the graph execution path.
    if (setenv("TASK_QUEUE_ENABLE", "1", 1) != 0) {
      std::perror("Cannot configure TASK_QUEUE_ENABLE for NPU graph");
      return 2;
    }
  }
  std::fprintf(stderr, "Qwen3 mode: prefill=eager, decode=%s\n",
               FLAGS_decode_graph ? "graph" : "static-eager");
  const int result = RUN_ALL_TESTS();
#if USE_NPU
  if (npu_initialized) {
    try {
      torch::npu::synchronize();
      torch_npu::finalize_npu();
    }
    catch (const std::exception& error) {
      std::fprintf(stderr, "NPU shutdown failed: %s\n", error.what());
      return 1;
    }
  }
#endif
  return result;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
