/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.12.09 03:21:52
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
#include <torch_npu/csrc/distributed/ProcessGroupHCCL.hpp>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <unistd.h>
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
#include <array>
#include <sstream>
#include <thread>

DEFINE_bool(decode_graph, false, "Use NPU graph for single-token decode; prefill remains eager");
DEFINE_string(dtype, "fp32", "Computation dtype for Runner/TP tests: fp32 or bf16");
DEFINE_string(tp_devices, "", "Two logical NPU IDs for the single-process TP tests, e.g. 0,1");
DEFINE_string(tp_model_path, "/data/Qwen3-4B", "Checkpoint for the two-NPU TP tests");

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

#if !USE_GPU && !USE_HIP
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


#if USE_NPU
// --tp_devices=0,1 --gtest_filter=Qwen3TensorParallel.MlpOnly --tp_model_path=/data/models/Qwen3-4B/
TEST(Qwen3TensorParallel, MlpOnly) {
  if (FLAGS_tp_devices.empty()) {
    GTEST_SKIP() << "Requires --tp_devices with two logical NPU IDs";
  }
  if (FLAGS_tp_model_path.empty()) {
    GTEST_SKIP() << "Requires --tp_model_path with model path";
  }
  const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
  const double rtol = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double mlp_atol = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double logits_atol = FLAGS_dtype == "fp32" ? 1e-4 : 0.15;
  std::array<int, 2> devices{};
  std::istringstream input(FLAGS_tp_devices);
  char separator = 0;
  ASSERT_TRUE(input >> devices[0] >> separator >> devices[1]);
  ASSERT_EQ(separator, ',');
  ASSERT_TRUE((input >> std::ws).eof());
  ASSERT_GE(devices[0], 0);
  ASSERT_GE(devices[1], 0);
  ASSERT_NE(devices[0], devices[1]);
  ASSERT_FALSE(FLAGS_decode_graph) << "Validate eager MLP TP before graph support";
  // Initialize the process runtime once; worker threads only select their device.
  if (!npu_initialized) {
    torch_npu::init_npu(devices[0]);
    npu_initialized = true;
  }
  auto store = c10::make_intrusive<c10d::HashStore>();
  store->setTimeout(std::chrono::seconds(120));
  std::array<c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL>, 2> groups;
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    auto options = c10d_npu::ProcessGroupHCCL::Options::create();
    options->timeout = std::chrono::seconds(120);
    options->opTimeout = std::chrono::seconds(120);
    // Each thread owns one rank; neither group is a process-wide default group.
    options->global_ranks_in_group = {0, 1};
    options->group_id = "mlp_tp_threads";
    groups[rank] = c10::make_intrusive<c10d_npu::ProcessGroupHCCL>(store, rank, 2, options);
  }
  const auto config = nlohmann::json::parse(std::ifstream(FLAGS_tp_model_path + "/config.json"));
  const int layers = config["num_hidden_layers"];
  const int hidden = config["hidden_size"];
  const int kv_heads = config["num_key_value_heads"];
  const int head_dim = config["head_dim"];
  const int intermediate = config["intermediate_size"];
  std::array<std::unique_ptr<KVCache>, 2> single_caches, parallel_caches;
  std::array<std::unique_ptr<Qwen3ForCausalLM>, 2> singles, parallels;
  std::vector<WeightTarget> load_targets;
  for (int rank = 0; rank < 2; ++rank) {
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    c10_npu::NPUGuard guard(device);
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    // Attention/KV remain full-sized; only MLP parameters use local rank shapes.
    single_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads, head_dim, 16, dtype, device);
    parallel_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads, head_dim, 16, dtype, device);
    auto make_model = [&](KVCache& cache, c10::intrusive_ptr<c10d::Backend> tp) {
      auto model = std::make_unique<Qwen3ForCausalLM>(
        config["vocab_size"],
        hidden,
        layers,
        config["num_attention_heads"],
        kv_heads,
        head_dim,
        intermediate,
        config["rms_norm_eps"],
        &cache,
        options,
        tp
        );
      model->to(device, dtype);
      return model;
    };
    singles[rank] = make_model(*single_caches[rank], nullptr);
    parallels[rank] = make_model(*parallel_caches[rank], groups[rank]);
    load_targets.push_back({*singles[rank]});
    load_targets.push_back({*parallels[rank], Qwen3ForCausalLM::weight_filter(rank, 2)});
  }
  // Read each checkpoint shard once for all four models on the two ranks.
  load_module_from_safetensors_dir(load_targets, FLAGS_tp_model_path);
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    for (auto* model : {singles[rank].get(), parallels[rank].get()}) {
      if (config.value("tie_word_embeddings", false)) {
        model->lm_head->weight.copy_(model->model->embed_tokens->weight);
      }
      model->eval();
      model->prepare_fused_weights();
    }
  }
  auto run_rank = [&](int rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    const auto& group = groups[rank];
    const auto& single = singles[rank];
    const auto& parallel = parallels[rank];
    LOG(INFO) << "MLP TP rank=" << rank << " pid=" << getpid()
              << " thread=" << std::this_thread::get_id() << " device=" << device << " dtype=" << FLAGS_dtype;
    // Test Reduce
    std::vector<torch::Tensor> probe{torch::full({16}, rank + 1, options)};
    ASSERT_TRUE(group->allreduce(probe)->wait());
    ASSERT_TRUE(torch::equal(probe[0].cpu(), torch::full({16}, 3, dtype)));
    EXPECT_THROW(Qwen3MLP(8, 3, options, group), c10::Error);

    // Check Parameter
    const auto full_weights = single->named_parameters();
    const auto sharded_weights = parallel->named_parameters();
    const std::string prefix = "model.layers.0.";
    EXPECT_EQ(sharded_weights[prefix + "mlp.gate_proj.weight"].size(0), intermediate / 2);
    EXPECT_EQ(sharded_weights[prefix + "mlp.up_proj.weight"].size(0), intermediate / 2);
    EXPECT_EQ(sharded_weights[prefix + "mlp.down_proj.weight"].size(1), intermediate / 2);
    EXPECT_TRUE(torch::equal(full_weights[prefix + "self_attn.q_proj.weight"],
                             sharded_weights[prefix + "self_attn.q_proj.weight"]));

    // MLP
    auto* full_layer = static_cast<Qwen3DecoderLayer*>(single->model->layers[0].get());
    auto* tp_layer = static_cast<Qwen3DecoderLayer*>(parallel->model->layers[0].get());
    for (int length : {1, 7}) {
      auto input = ((torch::arange(2 * length * hidden, torch::kFloat32).remainder(37) - 18) / 32)
        .view({2, length, hidden}).to(device, dtype);
      auto expected = full_layer->mlp->forward(input).cpu().to(torch::kFloat32);
      auto actual = tp_layer->mlp->forward(input).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("MLP TP length=" + std::to_string(length), actual, expected, rtol, mlp_atol));
    }

    // Fixed tokens isolate TP errors from autoregressive sampling differences.
    const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 6, 11, 15, 23}};
    auto expected = single->forward(prompts).cpu().to(torch::kFloat32);
    auto actual = parallel->forward(prompts).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("MLP TP prefill", actual, expected, rtol, logits_atol));
    auto ids_options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    for (int step = 0; step < 4; ++step) {
      auto ids = torch::tensor({3 + step * 7, 16 + step * 7}, ids_options).view({2, 1});
      auto positions = torch::tensor({3 + step, 5 + step}, ids_options);
      DecodeContext context{positions, 16};
      expected = single->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      actual = parallel->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("MLP TP decode=" + std::to_string(step), actual, expected, rtol, logits_atol));
    }
    torch::npu::synchronize(devices[rank]);
  };
  std::array<std::thread, 2> workers;
  for (int rank = 0; rank < 2; ++rank) {
    workers[rank] = std::thread([&, rank] {
      try {
        run_rank(rank);
      }
      catch (const std::exception& error) {
        ADD_FAILURE() << "rank=" << rank << ": " << error.what();
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    parallels[rank].reset();
    singles[rank].reset();
    parallel_caches[rank].reset();
    single_caches[rank].reset();
    groups[rank].reset();
  }
}

// First-layer Attention and full-model logits: real weights, no KV cache.
// --tp_devices=0,1 --gtest_filter=Qwen3TensorParallel.AttentionNoCache --tp_model_path=/data/models/Qwen3-4B/ --dtype=fp32
TEST(Qwen3TensorParallel, AttentionNoCache) {
  if (FLAGS_tp_devices.empty()) {
    GTEST_SKIP() << "Requires --tp_devices with two logical NPU IDs";
  }
  if (FLAGS_tp_model_path.empty()) {
    GTEST_SKIP() << "Requires --tp_model_path with model path";
  }
  const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
  const double tolerance = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double logits_atol = FLAGS_dtype == "fp32" ? 1e-4 : 0.15;
  std::array<int, 2> devices{};
  std::istringstream input(FLAGS_tp_devices);
  char separator = 0;
  ASSERT_TRUE(input >> devices[0] >> separator >> devices[1]);
  ASSERT_EQ(separator, ',');
  ASSERT_TRUE((input >> std::ws).eof());
  ASSERT_GE(devices[0], 0);
  ASSERT_GE(devices[1], 0);
  ASSERT_NE(devices[0], devices[1]);
  ASSERT_FALSE(FLAGS_decode_graph) << "AttentionNoCache tests eager execution only";
  if (!npu_initialized) {
    torch_npu::init_npu(devices[0]);
    npu_initialized = true;
  }
  const auto config = nlohmann::json::parse(std::ifstream(FLAGS_tp_model_path + "/config.json"));
  const int layers = config["num_hidden_layers"];
  const int hidden = config["hidden_size"];
  const int heads = config["num_attention_heads"];
  const int kv_heads = config["num_key_value_heads"];
  const int head_dim = config["head_dim"];
  const float eps = config["rms_norm_eps"];
  auto store = c10::make_intrusive<c10d::HashStore>();
  store->setTimeout(std::chrono::seconds(120));
  std::array<c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL>, 2> groups;
  std::array<std::unique_ptr<Qwen3ForCausalLM>, 2> singles, parallels;
  std::vector<WeightTarget> load_targets;
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    auto group_options = c10d_npu::ProcessGroupHCCL::Options::create();
    group_options->timeout = std::chrono::seconds(120);
    group_options->opTimeout = std::chrono::seconds(120);
    group_options->global_ranks_in_group = {0, 1};
    group_options->group_id = "attention_tp_no_cache";
    groups[rank] = c10::make_intrusive<c10d_npu::ProcessGroupHCCL>(store, rank, 2, group_options);
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    const auto options = torch::TensorOptions().device(device).dtype(dtype);
    EXPECT_THROW(Qwen3Attention(hidden, 3, 2, head_dim, eps, nullptr, options, groups[rank]), c10::Error);
    EXPECT_THROW(Qwen3Attention(hidden, 6, 3, head_dim, eps, nullptr, options, groups[rank]), c10::Error);
    EXPECT_THROW(Qwen3Attention(hidden, 6, 4, head_dim, eps, nullptr, options, groups[rank]), c10::Error);
    auto make_model = [&](c10::intrusive_ptr<c10d::Backend> tp) {
      auto model = std::make_unique<Qwen3ForCausalLM>(
        config["vocab_size"],
        hidden,
        layers,
        heads,
        kv_heads,
        head_dim,
        config["intermediate_size"],
        eps,
        nullptr,
        options,
        nullptr,
        tp
        );
      model->to(device, dtype);
      return model;
    };
    singles[rank] = make_model(nullptr);
    parallels[rank] = make_model(groups[rank]);
    load_targets.push_back({*singles[rank]});
    load_targets.push_back({*parallels[rank], Qwen3Attention::weight_filter(rank, 2)});
  }
  load_module_from_safetensors_dir(load_targets, FLAGS_tp_model_path);
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    for (auto* model : {singles[rank].get(), parallels[rank].get()}) {
      if (config.value("tie_word_embeddings", false)) {
        model->lm_head->weight.copy_(model->model->embed_tokens->weight);
      }
      model->eval();
      model->prepare_fused_weights();
    }
    auto* full_layer = static_cast<Qwen3DecoderLayer*>(singles[rank]->model->layers[0].get());
    auto* tp_layer = static_cast<Qwen3DecoderLayer*>(parallels[rank]->model->layers[0].get());
    const auto full = full_layer->self_attn->named_parameters();
    const auto local = tp_layer->self_attn->named_parameters();
    for (const auto& p : full) {
      const auto name = p.key();
      auto expected = p.value();
      if (name == "o_proj.weight") {
        expected = expected.narrow(1, rank * heads / 2 * head_dim, heads / 2 * head_dim);
      }
      else if (name == "q_proj.weight") {
        expected = expected.narrow(0, rank * heads / 2 * head_dim, heads / 2 * head_dim);
      }
      else if (name == "k_proj.weight" || name == "v_proj.weight") {
        expected = expected.narrow(0, rank * kv_heads / 2 * head_dim, kv_heads / 2 * head_dim);
      }
      ASSERT_EQ(local[name].sizes(), expected.sizes()) << name;
      ASSERT_TRUE(torch::equal(local[name], expected)) << name;
    }
    EXPECT_TRUE(torch::equal(full_layer->mlp->named_parameters()["gate_proj.weight"], tp_layer->mlp->named_parameters()["gate_proj.weight"]));
  }
  auto run_rank = [&](int rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    const auto& single = singles[rank];
    const auto& parallel = parallels[rank];
    auto* full_layer = static_cast<Qwen3DecoderLayer*>(single->model->layers[0].get());
    auto* tp_layer = static_cast<Qwen3DecoderLayer*>(parallel->model->layers[0].get());
    // Batch 1.
    for (int length : {1, 7, 31}) {
      for (int position_offset : {0, 11}) {
        auto hidden_states = ((torch::arange(length * hidden, torch::kFloat32).remainder(37) - 18) / 32).view({1, length, hidden}).to(device, dtype);
        auto positions = torch::arange(position_offset, position_offset + length, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0);
        auto [cos, sin] = single->model->rotary_emb->forward(hidden_states, positions);
        auto mask = torch::ones({length, length}, torch::TensorOptions().dtype(torch::kBool).device(device)).triu(1).view({1, 1, length, length});
        auto expected = std::get<0>(full_layer->self_attn->forward(hidden_states, {cos, sin}, mask)).cpu().to(torch::kFloat32);
        auto actual = std::get<0>(tp_layer->self_attn->forward(hidden_states, {cos, sin}, mask)).cpu().to(torch::kFloat32);
        const auto label = "Attention TP rank=" + std::to_string(rank) + " length=" + std::to_string(length) + " position=" + std::to_string(position_offset);
        EXPECT_TRUE(check_close(label, actual, expected, tolerance, tolerance));
      }
    }
    // Batch 2: per-row positions match Model.forward(batch).
    const int batch_size = 2;
    for (int length : {1, 7, 31}) {
      for (int position_offset : {0, 11}) {
        auto hidden_states = ((torch::arange(batch_size * length * hidden, torch::kFloat32).remainder(37) - 18) / 32).view({batch_size, length, hidden}).to(device, dtype);
        auto positions = torch::arange(position_offset, position_offset + length, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0).expand({batch_size, length});
        auto [cos, sin] = single->model->rotary_emb->forward(hidden_states, positions);
        auto mask = torch::ones({length, length}, torch::TensorOptions().dtype(torch::kBool).device(device)).triu(1).view({1, 1, length, length});
        auto expected = std::get<0>(full_layer->self_attn->forward(hidden_states, {cos, sin}, mask)).cpu().to(torch::kFloat32);
        auto actual = std::get<0>(tp_layer->self_attn->forward(hidden_states, {cos, sin}, mask)).cpu().to(torch::kFloat32);
        const auto label = "Attention TP batch=2 rank=" + std::to_string(rank) + " length=" + std::to_string(length) + " position=" + std::to_string(position_offset);
        EXPECT_TRUE(check_close(label, actual, expected, tolerance, tolerance));
      }
    }
    // Recompute the full prefix each step; no KV cache or sampling divergence.
    // Batch 1
    std::vector<int64_t> prompt{1, 4, 9};
    auto expected = single->forward(prompt).cpu().to(torch::kFloat32);
    auto actual = parallel->forward(prompt).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("Attention TP full-model prefill", actual, expected, tolerance, logits_atol));
    for (int step = 0; step < 4; ++step) {
      prompt.push_back(3 + step * 7);
      expected = single->forward(prompt).cpu().to(torch::kFloat32);
      actual = parallel->forward(prompt).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("Attention TP full-model no-cache step=" + std::to_string(step),
                              actual, expected, tolerance, logits_atol));
    }
    // Recompute the full prefix each step; no KV cache or sampling divergence.
    // Batch 2
    std::vector<std::vector<int64_t>> batch_prompts{{1, 4, 9}, {2, 6, 11, 15, 23}};
    expected = single->forward(batch_prompts).cpu().to(torch::kFloat32);
    actual = parallel->forward(batch_prompts).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("Attention TP full-model batch=2 prefill", actual, expected, tolerance, logits_atol));
    for (int step = 0; step < 4; ++step) {
      batch_prompts[0].push_back(3 + step * 7);
      batch_prompts[1].push_back(16 + step * 7);
      expected = single->forward(batch_prompts).cpu().to(torch::kFloat32);
      actual = parallel->forward(batch_prompts).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("Attention TP full-model batch=2 no-cache step=" + std::to_string(step),
                              actual, expected, tolerance, logits_atol));
    }
    torch::npu::synchronize(devices[rank]);
  };
  std::array<std::thread, 2> workers;
  for (int rank = 0; rank < 2; ++rank) {
    workers[rank] = std::thread([&, rank] {
      try {
        run_rank(rank);
      } catch (const std::exception& error) {
        ADD_FAILURE() << "rank=" << rank << ": " << error.what();
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    parallels[rank].reset();
    singles[rank].reset();
    groups[rank].reset();
  }
}

// Full-model Attention TP with rank-local KV cache; MLP stays replicated.
// --tp_devices=0,1 --gtest_filter=Qwen3TensorParallel.AttentionKVCache --tp_model_path=/data/models/Qwen3-4B/ --dtype=fp32
TEST(Qwen3TensorParallel, AttentionKVCache) {
  if (FLAGS_tp_devices.empty()) {
    GTEST_SKIP() << "Requires --tp_devices with two logical NPU IDs";
  }
  if (FLAGS_tp_model_path.empty()) {
    GTEST_SKIP() << "Requires --tp_model_path with model path";
  }
  const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
  const double rtol = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double logits_atol = FLAGS_dtype == "fp32" ? 1e-4 : 0.15;
  std::array<int, 2> devices{};
  std::istringstream input(FLAGS_tp_devices);
  char separator = 0;
  ASSERT_TRUE(input >> devices[0] >> separator >> devices[1]);
  ASSERT_EQ(separator, ',');
  ASSERT_TRUE((input >> std::ws).eof());
  ASSERT_GE(devices[0], 0);
  ASSERT_GE(devices[1], 0);
  ASSERT_NE(devices[0], devices[1]);
  ASSERT_FALSE(FLAGS_decode_graph) << "AttentionKVCache tests eager execution only";
  // Initialize the process runtime once; worker threads only select their device.
  if (!npu_initialized) {
    torch_npu::init_npu(devices[0]);
    npu_initialized = true;
  }
  auto store = c10::make_intrusive<c10d::HashStore>();
  store->setTimeout(std::chrono::seconds(120));
  std::array<c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL>, 2> groups;
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    auto options = c10d_npu::ProcessGroupHCCL::Options::create();
    options->timeout = std::chrono::seconds(120);
    options->opTimeout = std::chrono::seconds(120);
    // Each thread owns one rank; neither group is a process-wide default group.
    options->global_ranks_in_group = {0, 1};
    options->group_id = "attention_tp_kv_cache";
    groups[rank] = c10::make_intrusive<c10d_npu::ProcessGroupHCCL>(store, rank, 2, options);
  }
  const auto config = nlohmann::json::parse(std::ifstream(FLAGS_tp_model_path + "/config.json"));
  const int layers = config["num_hidden_layers"];
  const int hidden = config["hidden_size"];
  const int kv_heads = config["num_key_value_heads"];
  const int head_dim = config["head_dim"];
  const int intermediate = config["intermediate_size"];
  std::array<std::unique_ptr<KVCache>, 2> single_caches, parallel_caches;
  std::array<std::unique_ptr<Qwen3ForCausalLM>, 2> singles, parallels;
  std::vector<WeightTarget> load_targets;
  for (int rank = 0; rank < 2; ++rank) {
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    c10_npu::NPUGuard guard(device);
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    // Cache heads follow the same contiguous head shard as Attention weights.
    single_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads, head_dim, 16, dtype, device);
    parallel_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads / 2, head_dim, 16, dtype, device);
    auto make_model = [&](KVCache& cache, c10::intrusive_ptr<c10d::Backend> tp) {
      auto model = std::make_unique<Qwen3ForCausalLM>(
        config["vocab_size"],
        hidden,
        layers,
        config["num_attention_heads"],
        kv_heads,
        head_dim,
        intermediate,
        config["rms_norm_eps"],
        &cache,
        options,
        nullptr,
        tp
        );
      model->to(device, dtype);
      return model;
    };
    singles[rank] = make_model(*single_caches[rank], nullptr);
    parallels[rank] = make_model(*parallel_caches[rank], groups[rank]);
    load_targets.push_back({*singles[rank]});
    load_targets.push_back({*parallels[rank], Qwen3Attention::weight_filter(rank, 2)});
  }
  // Read each checkpoint shard once for all four models on the two ranks.
  load_module_from_safetensors_dir(load_targets, FLAGS_tp_model_path);
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    for (auto* model : {singles[rank].get(), parallels[rank].get()}) {
      if (config.value("tie_word_embeddings", false)) {
        model->lm_head->weight.copy_(model->model->embed_tokens->weight);
      }
      model->eval();
      model->prepare_fused_weights();
    }
  }
  auto run_rank = [&](int rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    const auto& single = singles[rank];
    const auto& parallel = parallels[rank];
    // Batch 1: prefill and ordinary eager KV append.
    single_caches[rank]->set_batch_size(1);
    parallel_caches[rank]->set_batch_size(1);
    const std::vector<int64_t> prompt{1, 4, 9};
    auto expected = single->forward(prompt).cpu().to(torch::kFloat32);
    auto actual = parallel->forward(prompt).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("KV TP batch=1 prefill", actual, expected, rtol, logits_atol));
    for (int step = 0; step < 4; ++step) {
      expected = single->forward({3 + step * 7}, 1, 3 + step).cpu().to(torch::kFloat32);
      actual = parallel->forward({3 + step * 7}, 1, 3 + step).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("KV TP batch=1 decode=" + std::to_string(step), actual, expected, rtol, logits_atol));
    }
    // Batch 2: padded prefill and static KV writes at each row's position.
    single_caches[rank]->reset();
    parallel_caches[rank]->reset();
    single_caches[rank]->set_batch_size(2);
    parallel_caches[rank]->set_batch_size(2);
    // Fixed tokens isolate TP errors from autoregressive sampling differences.
    const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 6, 11, 15, 23}};
    expected = single->forward(prompts).cpu().to(torch::kFloat32);
    actual = parallel->forward(prompts).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("KV TP batch=2 prefill", actual, expected, rtol, logits_atol));
    auto ids_options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    for (int step = 0; step < 4; ++step) {
      auto ids = torch::tensor({3 + step * 7, 16 + step * 7}, ids_options).view({2, 1});
      auto positions = torch::tensor({3 + step, 5 + step}, ids_options);
      DecodeContext context{positions, 16};
      expected = single->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      actual = parallel->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("KV TP batch=2 decode=" + std::to_string(step), actual, expected, rtol, logits_atol));
    }
    torch::npu::synchronize(devices[rank]);
  };
  std::array<std::thread, 2> workers;
  for (int rank = 0; rank < 2; ++rank) {
    workers[rank] = std::thread([&, rank] {
      try {
        run_rank(rank);
      }
      catch (const std::exception& error) {
        ADD_FAILURE() << "rank=" << rank << ": " << error.what();
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    parallels[rank].reset();
    singles[rank].reset();
    parallel_caches[rank].reset();
    single_caches[rank].reset();
    groups[rank].reset();
  }
}

// Full-model MLP + Attention TP with rank-local KV cache.
// --tp_devices=0,1 --gtest_filter=Qwen3TensorParallel.MlpAttentionKVCache --tp_model_path=/data/models/Qwen3-4B/ --dtype=fp32
TEST(Qwen3TensorParallel, MlpAttentionKVCache) {
  if (FLAGS_tp_devices.empty()) {
    GTEST_SKIP() << "Requires --tp_devices with two logical NPU IDs";
  }
  if (FLAGS_tp_model_path.empty()) {
    GTEST_SKIP() << "Requires --tp_model_path with model path";
  }
  const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
  const double rtol = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double logits_atol = FLAGS_dtype == "fp32" ? 1e-4 : 0.15;
  std::array<int, 2> devices{};
  std::istringstream input(FLAGS_tp_devices);
  char separator = 0;
  ASSERT_TRUE(input >> devices[0] >> separator >> devices[1]);
  ASSERT_EQ(separator, ',');
  ASSERT_TRUE((input >> std::ws).eof());
  ASSERT_GE(devices[0], 0);
  ASSERT_GE(devices[1], 0);
  ASSERT_NE(devices[0], devices[1]);
  ASSERT_FALSE(FLAGS_decode_graph) << "MlpAttentionKVCache tests eager execution only";
  // Initialize the process runtime once; worker threads only select their device.
  if (!npu_initialized) {
    torch_npu::init_npu(devices[0]);
    npu_initialized = true;
  }
  auto store = c10::make_intrusive<c10d::HashStore>();
  store->setTimeout(std::chrono::seconds(120));
  std::array<c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL>, 2> groups;
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    auto options = c10d_npu::ProcessGroupHCCL::Options::create();
    options->timeout = std::chrono::seconds(120);
    options->opTimeout = std::chrono::seconds(120);
    // Each thread owns one rank; neither group is a process-wide default group.
    options->global_ranks_in_group = {0, 1};
    options->group_id = "mlp_attention_tp_kv_cache";
    groups[rank] = c10::make_intrusive<c10d_npu::ProcessGroupHCCL>(store, rank, 2, options);
  }
  const auto config = nlohmann::json::parse(std::ifstream(FLAGS_tp_model_path + "/config.json"));
  const int layers = config["num_hidden_layers"];
  const int hidden = config["hidden_size"];
  const int kv_heads = config["num_key_value_heads"];
  const int head_dim = config["head_dim"];
  const int intermediate = config["intermediate_size"];
  std::array<std::unique_ptr<KVCache>, 2> single_caches, parallel_caches;
  std::array<std::unique_ptr<Qwen3ForCausalLM>, 2> singles, parallels;
  std::vector<WeightTarget> load_targets;
  for (int rank = 0; rank < 2; ++rank) {
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    c10_npu::NPUGuard guard(device);
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    // Cache heads follow the same contiguous head shard as Attention weights.
    single_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads, head_dim, 16, dtype, device);
    parallel_caches[rank] = std::make_unique<KVCache>(layers, 2, kv_heads / 2, head_dim, 16, dtype, device);
    auto make_model = [&](KVCache& cache, c10::intrusive_ptr<c10d::Backend> tp) {
      auto model = std::make_unique<Qwen3ForCausalLM>(
        config["vocab_size"],
        hidden,
        layers,
        config["num_attention_heads"],
        kv_heads,
        head_dim,
        intermediate,
        config["rms_norm_eps"],
        &cache,
        options,
        tp,
        tp
        );
      model->to(device, dtype);
      return model;
    };
    singles[rank] = make_model(*single_caches[rank], nullptr);
    parallels[rank] = make_model(*parallel_caches[rank], groups[rank]);
    load_targets.push_back({*singles[rank]});
    // Compose the existing filters; Attention and MLP share the same TP group.
    auto attention_filter = Qwen3Attention::weight_filter(rank, 2);
    auto mlp_filter = Qwen3ForCausalLM::weight_filter(rank, 2);
    load_targets.push_back({*parallels[rank],
      [attention_filter, mlp_filter](const std::string& name, torch::Tensor& weight) {
        return attention_filter(name, weight) && mlp_filter(name, weight);
      }});
  }
  // Read each checkpoint shard once for all four models on the two ranks.
  load_module_from_safetensors_dir(load_targets, FLAGS_tp_model_path);
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    for (auto* model : {singles[rank].get(), parallels[rank].get()}) {
      if (config.value("tie_word_embeddings", false)) {
        model->lm_head->weight.copy_(model->model->embed_tokens->weight);
      }
      model->eval();
      model->prepare_fused_weights();
    }
  }
  auto run_rank = [&](int rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    torch::NoGradGuard no_grad;
    const auto device = torch::Device("npu:" + std::to_string(devices[rank]));
    const auto& single = singles[rank];
    const auto& parallel = parallels[rank];
    // Batch 1: prefill and ordinary eager KV append.
    single_caches[rank]->set_batch_size(1);
    parallel_caches[rank]->set_batch_size(1);
    const std::vector<int64_t> prompt{1, 4, 9};
    auto expected = single->forward(prompt).cpu().to(torch::kFloat32);
    auto actual = parallel->forward(prompt).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("MLP+Attention+KV TP batch=1 prefill", actual, expected, rtol, logits_atol));
    for (int step = 0; step < 4; ++step) {
      expected = single->forward({3 + step * 7}, 1, 3 + step).cpu().to(torch::kFloat32);
      actual = parallel->forward({3 + step * 7}, 1, 3 + step).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("MLP+Attention+KV TP batch=1 decode=" + std::to_string(step), actual, expected, rtol, logits_atol));
    }
    // Batch 2: padded prefill and static KV writes at each row's position.
    single_caches[rank]->reset();
    parallel_caches[rank]->reset();
    single_caches[rank]->set_batch_size(2);
    parallel_caches[rank]->set_batch_size(2);
    // Fixed tokens isolate TP errors from autoregressive sampling differences.
    const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 6, 11, 15, 23}};
    expected = single->forward(prompts).cpu().to(torch::kFloat32);
    actual = parallel->forward(prompts).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("MLP+Attention+KV TP batch=2 prefill", actual, expected, rtol, logits_atol));
    auto ids_options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    for (int step = 0; step < 4; ++step) {
      auto ids = torch::tensor({3 + step * 7, 16 + step * 7}, ids_options).view({2, 1});
      auto positions = torch::tensor({3 + step, 5 + step}, ids_options);
      DecodeContext context{positions, 16};
      expected = single->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      actual = parallel->forward_static_decode(ids, context).cpu().to(torch::kFloat32);
      EXPECT_TRUE(check_close("MLP+Attention+KV TP batch=2 decode=" + std::to_string(step), actual, expected, rtol, logits_atol));
    }
    torch::npu::synchronize(devices[rank]);
  };
  std::array<std::thread, 2> workers;
  for (int rank = 0; rank < 2; ++rank) {
    workers[rank] = std::thread([&, rank] {
      try {
        run_rank(rank);
      }
      catch (const std::exception& error) {
        ADD_FAILURE() << "rank=" << rank << ": " << error.what();
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  for (int rank = 0; rank < 2; ++rank) {
    c10_npu::NPUGuard guard(devices[rank]);
    parallels[rank].reset();
    singles[rank].reset();
    parallel_caches[rank].reset();
    single_caches[rank].reset();
    groups[rank].reset();
  }
}

#endif

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_dtype != "fp32" && FLAGS_dtype != "bf16") {
    std::fprintf(stderr, "--dtype must be fp32 or bf16, got: %s\n", FLAGS_dtype.c_str());
    return 2;
  }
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
