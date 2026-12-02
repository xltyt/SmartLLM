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
#include "graph.h"
#include "runner.h"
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

constexpr int kRefMantissaBits = 7;
constexpr float kAllowGapUlp = 4.0f;
constexpr float kMaxAbsLimit = 2.0f;

float binary_ulp(float x, int mantissa_bits = kRefMantissaBits) {
  if (!std::isfinite(x)) {
    return std::numeric_limits<float>::infinity();
  }
  x = std::fabs(x);
  if (x == 0.0f) {
    return std::ldexp(1.0f, -mantissa_bits);
  }
  int exp = 0;
  std::frexp(x, &exp);
  return std::ldexp(1.0f, exp - 1 - mantissa_bits);
}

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

inline void sync_device() {
#if USE_GPU
  torch::cuda::synchronize();
#elif USE_NPU
  torch::npu::synchronize();
#endif
}

int64_t greedy_token_id(const torch::Tensor& logits) {
  return torch::argmax(logits.reshape({-1})).item<int64_t>();
}

class Qwen3RunnerCache : public ::testing::Test {
 protected:
  static constexpr int kMaxSeqLen = 2048;

  static void SetUpTestSuite() {
    LOG(INFO) << "num_threads: " << torch::get_num_threads();
    LOG(INFO) << "num_interop_threads: " << torch::get_num_interop_threads();
    LOG(INFO) << "MKL available: " << at::hasMKL();
    LOG(INFO) << "MKL-DNN available: " << at::hasMKLDNN();
    char *model_name_p = getenv("MODEL_NAME");
    model_name = (NULL == model_name_p ? "" : model_name_p);

#if USE_NPU
    LOG(INFO) << "Init NPU...";
    device = prepare_test_npu();
    LOG(INFO) << "Init NPU Finished";
#elif USE_GPU
    device = torch::Device(torch::kCUDA);
#else
    device = torch::Device(torch::kCPU);
#endif

#if USE_NPU
    const auto dtype = torch::kBFloat16;
#else
    const auto dtype = torch::kHalf;
#endif
    runner = std::make_unique<Runner>("/data/" + model_name, device, dtype,
                                          kMaxSeqLen, FLAGS_decode_graph);
    LOG(INFO) << "Model Loaded";
  }

  static void TearDownTestSuite() { runner.reset(); }

  void SetUp() override {
    ASSERT_NE(runner, nullptr);
    runner->reset();
  }

  static std::string model_name;
  static torch::Device device;
  static std::unique_ptr<Runner> runner;
};

std::string Qwen3RunnerCache::model_name;
torch::Device Qwen3RunnerCache::device = torch::Device(torch::kCPU);
std::unique_ptr<Runner> Qwen3RunnerCache::runner;

TEST_F(Qwen3RunnerCache, Correctness) {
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
  ASSERT_TRUE(mycommon::file_exist("./test_runner_logits.pt")) << "Run test_runner.py to generate reference logits";
  mycommon::file_read("./test_runner_logits.pt", content);
  auto logits_data = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end())).toGenericDict();
  auto ref_logits = logits_data.at("logits").toTensor();
  ASSERT_TRUE(torch::equal(logits_data.at("output").toTensor(), ref_output)) << "Reference logits are stale";
  ASSERT_EQ(ref_logits.dim(), 2);
  ASSERT_EQ(ref_logits.size(0), ref_output_ids.size() - ref_input_ids.size());
  auto config = nlohmann::json::parse(std::ifstream("/data/" + model_name + "/config.json"));
  ASSERT_EQ(ref_logits.size(1), config["vocab_size"].get<int64_t>());
  const int64_t prompt_len = static_cast<int64_t>(ref_input_ids.size());
  const int64_t gen_len = std::min(
    static_cast<int64_t>(max_new_tokens),
    static_cast<int64_t>(ref_output_ids.size()) - prompt_len);
  ASSERT_EQ(gen_len, ref_logits.size(0));
  ASSERT_GT(gen_len, 0);
  ASSERT_LE(prompt_len + gen_len - 1, kMaxSeqLen);
  const int64_t replays_before = runner->replay_count();

  std::vector<int64_t> greedy_tokens = ref_input_ids;
  float max_abs_err = 0.0f;
  float mean_abs_sum = 0.0f;
  float max_large_ulp_err = 0.0f;
  int64_t max_abs_step = -1;
  int64_t max_ulp_step = -1;
  int match_count = 0;
  int allowed_mismatch = 0;
  int hard_mismatch = 0;
  int64_t first_mismatch_step = -1;

  auto eval_step = [&](int64_t step, const torch::Tensor& step_logits) {
    const int64_t expected = ref_output_ids[prompt_len + step];
    auto scores = step_logits.reshape({-1}).to(torch::kCPU).to(torch::kFloat32);
    auto ref_scores = ref_logits[step].to(torch::kFloat32);
    const int64_t selected = torch::argmax(scores).item<int64_t>();
    greedy_tokens.push_back(selected);

    auto diff = (scores - ref_scores).abs();
    const float step_max_abs = diff.max().item<float>();
    const float step_mean_abs = diff.mean().item<float>();
    mean_abs_sum += step_mean_abs;
    if (step_max_abs > max_abs_err) {
      max_abs_err = step_max_abs;
      max_abs_step = step;
    }

    const float ref_peak = ref_scores.abs().max().item<float>();
    const float step_max_ulp = step_max_abs / binary_ulp(std::max(ref_peak, 1.0f));
    if (step_max_ulp > max_large_ulp_err) {
      max_large_ulp_err = step_max_ulp;
      max_ulp_step = step;
    }

    auto [ref_topk_values, ref_topk_indices] = torch::topk(ref_scores, 2);
    const float ref_gap = (ref_topk_values[0] - ref_topk_values[1]).item<float>();
    const float ref_gap_ulp = ref_gap / binary_ulp(ref_topk_values[0].item<float>());
    const int64_t ref_top1 = ref_topk_indices[0].item<int64_t>();
    const int64_t ref_top2 = ref_topk_indices[1].item<int64_t>();
    const bool in_ref_top2 = selected == ref_top1 || selected == ref_top2;
    const bool mismatch = selected != expected;
    if (!mismatch) {
      ++match_count;
      return selected;
    }
    if (first_mismatch_step < 0) {
      first_mismatch_step = step;
    }
    const bool allowed = in_ref_top2 && ref_gap_ulp <= kAllowGapUlp;
    if (allowed) {
      ++allowed_mismatch;
    } else {
      ++hard_mismatch;
    }
    auto [actual_topk_values, actual_topk_indices] = torch::topk(scores, 2);
    LOG(INFO) << (allowed ? "Allowed" : "Hard")
              << " mismatch step[" << step << "] expected[" << expected
              << "] selected[" << selected << "] in_ref_top2[" << in_ref_top2
              << "] ref_gap[" << ref_gap << "] ref_gap_ulp[" << ref_gap_ulp << "]";
    LOG(INFO) << "Reference Top2[" << ref_top1 << ":"
              << ref_topk_values[0].item<float>() << ", " << ref_top2 << ":"
              << ref_topk_values[1].item<float>() << "]";
    LOG(INFO) << "Actual Top2[" << actual_topk_indices[0].item<int64_t>() << ":"
              << actual_topk_values[0].item<float>() << ", "
              << actual_topk_indices[1].item<int64_t>() << ":"
              << actual_topk_values[1].item<float>() << "]";
    LOG(INFO) << "Candidate delta expected["
              << scores[expected].item<float>() - ref_scores[expected].item<float>()
              << "] selected["
              << scores[selected].item<float>() - ref_scores[selected].item<float>()
              << "]";
    return selected;
  };

  auto logits = runner->prefill(ref_input_ids);
  eval_step(0, logits);
  int64_t feed = ref_output_ids[prompt_len];
  for (int64_t step = 1; step < gen_len; ++step) {
    if (feed == 151643 || feed == 151645) {
      LOG(INFO) << "EOS End at teacher-force step[" << step - 1 << "]";
      break;
    }
    logits = runner->decode(feed, prompt_len + step - 1);
    eval_step(step, logits);
    feed = ref_output_ids[prompt_len + step];
  }
  const int eval_steps = match_count + allowed_mismatch + hard_mismatch;
  if (runner->graph_enabled()) {
    if (eval_steps > 1) {
      EXPECT_EQ(runner->capture_count(), 1);
    }
    EXPECT_EQ((runner->replay_count() - replays_before), std::max(eval_steps - 1, 0));
  }
  const float mean_abs_err = mean_abs_sum / std::max(eval_steps, 1);
  LOG(INFO) << "Eval match[" << match_count
            << "] allowed_mismatch[" << allowed_mismatch
            << "] hard_mismatch[" << hard_mismatch
            << "] first_mismatch_step[" << first_mismatch_step
            << "] max_abs[" << max_abs_err << "]@step[" << max_abs_step
            << "] mean_abs[" << mean_abs_err
            << "] max_ulp_at_peak[" << max_large_ulp_err << "]@step[" << max_ulp_step
            << "] allow_gap_ulp[" << kAllowGapUlp << "]";
  QwenToken token("/data/" + model_name);
  std::vector<size_t> run_ids;
  for (auto id : greedy_tokens) {
    run_ids.push_back(static_cast<size_t>(id));
  }
  std::vector<size_t> ref_run_ids;
  for (auto id : ref_output_ids) {
    ref_run_ids.push_back(static_cast<size_t>(id));
  }
  LOG(INFO) << "Ori[" << token.decode(ref_run_ids) << "]";
  LOG(INFO) << "Our[" << token.decode(run_ids) << "]";
  LOG(INFO) << "Ori[" << mycommon::str_join(ref_output_ids) << "]";
  LOG(INFO) << "Our[" << mycommon::str_join(greedy_tokens) << "]";
  EXPECT_EQ(hard_mismatch, 0) << "Greedy argmax left reference top2 while top2 gap was > "
                              << kAllowGapUlp << " ULP";
  EXPECT_LE(max_abs_err, kMaxAbsLimit) << "Teacher-force logits max abs error too large";
}

TEST_F(Qwen3RunnerCache, Perf) {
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
  const int64_t prompt_len = static_cast<int64_t>(ref_input_ids.size());
  const int64_t gen_len = std::min(
    static_cast<int64_t>(max_new_tokens),
    static_cast<int64_t>(ref_output_ids.size()) - prompt_len);
  ASSERT_GT(gen_len, 0);
  ASSERT_LT(prompt_len, kMaxSeqLen);
  ASSERT_LE(prompt_len + gen_len - 1, kMaxSeqLen);
  const int64_t replays_before = runner->replay_count();

  {
    auto warmup_logits = runner->prefill(ref_input_ids);
    const int64_t warmup_token = greedy_token_id(warmup_logits);
    (void)runner->decode(warmup_token, prompt_len);
    sync_device();
    runner->reset();
  }

  constexpr int kPerfRuns = 5;
  uint64_t time_prefill_sum = 0;
  uint64_t time_decode_sum = 0;
  int64_t gen_tokens = 0;
  for (int run = 0; run < kPerfRuns; ++run) {
    sync_device();
    uint64_t time_start = mycommon::getMilliTime();
    auto logits = runner->prefill(ref_input_ids);
    sync_device();
    const uint64_t time_prefill = mycommon::getMilliTime() - time_start;

    std::vector<int64_t> greedy_tokens = ref_input_ids;
    time_start = mycommon::getMilliTime();
    for (int64_t step = 0; step < gen_len; ++step) {
      const int64_t next_token = greedy_token_id(logits);
      greedy_tokens.push_back(next_token);
      if (step + 1 >= gen_len) {
        break;
      }
      logits = runner->decode(next_token, prompt_len + step);
    }
    sync_device();
    const uint64_t time_decode = mycommon::getMilliTime() - time_start;
    gen_tokens = static_cast<int64_t>(greedy_tokens.size()) - prompt_len;
    time_prefill_sum += time_prefill;
    time_decode_sum += time_decode;
    runner->reset();
  }

  if (runner->graph_enabled()) {
    EXPECT_EQ(runner->capture_count(), 1);
    EXPECT_EQ((runner->replay_count() - replays_before), 1 + kPerfRuns * (gen_len - 1));
    LOG(INFO) << "Graph captures[" << runner->capture_count()
              << "] replays[" << (runner->replay_count() - replays_before) << "]";
  }
  const float time_prefill = static_cast<float>(time_prefill_sum) / kPerfRuns;
  const float time_decode = static_cast<float>(time_decode_sum) / kPerfRuns;
  LOG(INFO) << "DecodeGraph[" << (runner->graph_enabled() ? "on" : "off") << "] "
            << "Runs[" << kPerfRuns << "] "
            << "TTFT[" << time_prefill << "] "
            << "Decode Time[" << time_decode << "] "
            << "TPOT[" << (time_decode / std::max(gen_tokens, static_cast<int64_t>(1))) << "] "
            << "PrefillPerf[" << ((float)prompt_len * 1000 / time_prefill) << "] "
            << "OutPerf[" << ((float)gen_tokens * 1000 / time_decode) << "] "
            << "Input[" << prompt_len << "] "
            << "Output[" << gen_tokens << "]";
}

TEST_F(Qwen3RunnerCache, ResetReusesGraphAndClearsRequest) {
  EXPECT_THROW(runner->prefill({}), c10::Error);
  EXPECT_THROW(runner->decode(1, kMaxSeqLen), c10::Error);
  EXPECT_THROW(runner->decode(-1, 0), c10::Error);
  EXPECT_THROW(runner->decode(1, -1), c10::Error);
  const std::vector<int64_t> prompt{1, 4, 9};
  auto first_prefill = runner->prefill(prompt).clone();
  auto first_decode = runner->decode(7, 3).clone();
  const int64_t captures = runner->capture_count();
  // Leave a different, longer request in the cache before reusing the runner.
  runner->reset();
  (void)runner->prefill({2, 5, 8, 11, 14});
  (void)runner->decode(17, 5);
  runner->reset();
  auto next_prefill = runner->prefill(prompt);
  auto next_decode = runner->decode(7, 3);
  EXPECT_TRUE(torch::equal(first_prefill, next_prefill));
  EXPECT_TRUE(torch::equal(first_decode, next_decode));
  EXPECT_EQ(runner->capture_count(), captures);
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

TEST_F(Qwen3StaticDecode, RunnerBatchesMatchSingleRowsAndReuseGraph) {
  const char* name = std::getenv("MODEL_NAME");
  std::string path = std::string("/data/") + (name ? name : "Qwen3-0.6B");
#if USE_NPU
  const auto dtype = torch::kBFloat16;
#else
  const auto dtype = torch::kHalf;
#endif
  Runner runner(path, device, dtype, 32, FLAGS_decode_graph, 4);
  const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 5, 8, 11, 14}};
  const std::vector<std::vector<int64_t>> forced{{7, 10, 13}, {6, 12, 18}};
  std::vector<std::vector<torch::Tensor>> reference(2);
  for (size_t b = 0; b < prompts.size(); ++b) {
    runner.reset();
    reference[b].push_back(runner.prefill(prompts[b]).to(torch::kCPU).clone());
    for (size_t step = 0; step < forced[b].size(); ++step) {
      reference[b].push_back(runner.decode(forced[b][step], prompts[b].size() + step)
        .to(torch::kCPU).clone());
    }
  }
  const auto captures = runner.capture_count();
  int64_t expected_captures = captures;
  bool captured[5] = {false, true, false, false, false};
  for (const std::vector<size_t>& order : {std::vector<size_t>{0, 1},
                                         std::vector<size_t>{1, 0, 1},
                                         std::vector<size_t>{1, 0, 1, 0},
                                         std::vector<size_t>{1, 0},
                                         std::vector<size_t>{0, 1, 0},
                                         std::vector<size_t>{0, 1, 0, 1}}) {
    std::vector<std::vector<int64_t>> batch;
    for (auto b : order) {
      batch.push_back(prompts[b]);
    }
    runner.reset();
    auto actual = runner.prefill(batch);
    const auto replays_before = runner.replay_count();
    EXPECT_THROW(runner.decode(1, 0), c10::Error);
    EXPECT_THROW(runner.decode(std::vector<int64_t>{1}, std::vector<int64_t>{0}), c10::Error);
    for (size_t step = 0; step <= forced[0].size(); ++step) {
      ASSERT_EQ(actual.size(0), order.size());
      ASSERT_EQ(actual.size(1), 1);
      for (size_t row = 0; row < order.size(); ++row) {
        auto a = actual.narrow(0, row, 1).to(torch::kCPU).to(torch::kFloat32);
        auto e = reference[order[row]][step].to(torch::kFloat32);
        EXPECT_TRUE(torch::allclose(a, e, 0.03, 0.15))
          << "row=" << row << " step=" << step
          << " max_error=" << (a - e).abs().max().item<float>();
      }
      if (step < forced[0].size()) {
        std::vector<int64_t> tokens, positions;
        for (auto b : order) {
          tokens.push_back(forced[b][step]);
          positions.push_back(prompts[b].size() + step);
        }
        actual = runner.decode(tokens, positions);
      }
    }
    if (FLAGS_decode_graph) {
      if (!captured[order.size()]) {
        ++expected_captures;
        captured[order.size()] = true;
      }
      EXPECT_EQ(runner.capture_count(), expected_captures);
      EXPECT_EQ(runner.replay_count(), replays_before + forced[0].size());
    }
    else {
      EXPECT_EQ(runner.capture_count(), 0);
      EXPECT_EQ(runner.replay_count(), 0);
    }
  }
  runner.reset();
  auto again = runner.prefill(prompts[0]).to(torch::kCPU);
  EXPECT_TRUE(torch::equal(again, reference[0][0]));
  again = runner.decode(forced[0][0], prompts[0].size()).to(torch::kCPU);
  EXPECT_TRUE(torch::equal(again, reference[0][1]));
  EXPECT_EQ(runner.capture_count(), captures + (FLAGS_decode_graph ? 3 : 0));
  EXPECT_THROW(runner.prefill(std::vector<std::vector<int64_t>>{{1}, {2}, {3}, {4}, {5}}), c10::Error);
  EXPECT_THROW(runner.prefill(std::vector<std::vector<int64_t>>{{1}, {}}), c10::Error);
}

TEST_F(Qwen3StaticDecode, DevicePositionUpdatesTheRequestedSlot) {
  torch::NoGradGuard no_grad;
  KVCache cache(1, 1, 2, 8, 16, torch::kBFloat16, device);
  auto position = torch::full({1}, 2, torch::TensorOptions().dtype(torch::kInt64).device(device));
  DecodeContext context{position, 8};
  auto key = torch::full({1, 2, 1, 8}, 3.0f, torch::TensorOptions().dtype(torch::kBFloat16).device(device));
  auto value = key + 1;
  auto first = cache.update_static(0, key, value, context);
  const void* key_address = first.first.data_ptr();
  const void* value_address = first.second.data_ptr();
  position.fill_(5);
  auto second = cache.update_static(0, key + 4, value + 4, context);
  EXPECT_EQ(key_address, second.first.data_ptr());
  EXPECT_EQ(value_address, second.second.data_ptr());
  EXPECT_TRUE(torch::equal(second.first.select(2, 2), key.squeeze(2)));
  EXPECT_TRUE(torch::equal(second.first.select(2, 5), (key + 4).squeeze(2)));
  EXPECT_TRUE(torch::equal(second.second.select(2, 2), value.squeeze(2)));
  EXPECT_TRUE(torch::equal(second.second.select(2, 5), (value + 4).squeeze(2)));
  EXPECT_EQ(second.first.size(2), 8);
  EXPECT_EQ(second.second.size(2), 8);
  KVCache eager_cache(1, 1, 2, 8, 16, torch::kBFloat16, device);
  (void)eager_cache.update(0, key, value, 2);
  auto expected = eager_cache.update(0, key + 4, value + 4, 5);
  EXPECT_TRUE(torch::equal(second.first.narrow(2, 0, 6), expected.first));
  EXPECT_TRUE(torch::equal(second.second.narrow(2, 0, 6), expected.second));
  EXPECT_THROW(cache.update_static(0, key, value, DecodeContext{position, 17}), c10::Error);
}

TEST_F(Qwen3StaticDecode, DistinctRowsAndCapacityBoundary) {
  torch::NoGradGuard no_grad;
  // Different values across batches/heads expose flattened-row indexing mistakes.
  KVCache cache(1, 2, 3, 8, 16, torch::kBFloat16, device);
  KVCache expected_cache(1, 2, 3, 8, 16, torch::kBFloat16, device);
  auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto key = torch::arange(96, options).view({2, 3, 1, 16}).slice(3, 0, 16, 2);
  auto value = key + 100;
  ASSERT_FALSE(key.is_contiguous());
  auto position = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(device));
  DecodeContext context{position, 8};
  auto first = cache.update_static(0, key, value, context);
  (void)expected_cache.update(0, key, value, 0);
  const void* key_address = first.first.data_ptr();
  const void* value_address = first.second.data_ptr();
  for (int slot : {5, 5, 15}) {
    position.fill_(slot);
    if (slot == 15) {
      context.context_len = 16;
    }
    key.add_(1);
    value.add_(1);
    auto actual = cache.update_static(0, key, value, context);
    auto expected = expected_cache.update(0, key, value, slot);
    EXPECT_EQ(actual.first.data_ptr(), key_address);
    EXPECT_EQ(actual.second.data_ptr(), value_address);
    EXPECT_TRUE(torch::equal(actual.first.narrow(2, 0, slot + 1), expected.first));
    EXPECT_TRUE(torch::equal(actual.second.narrow(2, 0, slot + 1), expected.second));
  }
  cache.reset();
  auto actual = cache.update_static(0, key, value, context);
  expected_cache.reset();
  auto expected = expected_cache.update(0, key, value, 15);
  EXPECT_TRUE(torch::equal(actual.first, expected.first));
  EXPECT_TRUE(torch::equal(actual.second, expected.second));
}

TEST_F(Qwen3StaticDecode, MatchesEagerAcrossPositionsAndStaleCacheTail) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(177);
  KVCache cache(2, 1, 2, 16, 32, torch::kBFloat16, device);
  Qwen3ForCausalLM model(64, 32, 2, 4, 2, 16, 64, 1e-6f, &cache);
  for (auto& parameter : model.named_parameters()) {
    if (parameter.key().find("norm") != std::string::npos) {
      parameter.value().fill_(1);
    }
    else {
      parameter.value().normal_(0, .05);
    }
  }
  model.eval();
  auto original_frequency = model.named_buffers()["model.rotary_emb.inv_freq"].clone();
  model.to(device);
  model.to(torch::kBFloat16);
  model.prepare_fused_weights();
  auto frequency = model.named_buffers()["model.rotary_emb.inv_freq"];
  EXPECT_EQ(frequency.device(), device);
  EXPECT_EQ(frequency.scalar_type(), torch::kFloat32);
  EXPECT_TRUE(torch::allclose(frequency.cpu(), original_frequency, 1e-6, 1e-8));
  auto original_buffer = model.named_buffers()["model.rotary_emb.original_inv_freq"];
  EXPECT_EQ(original_buffer.device(), device);
  EXPECT_EQ(original_buffer.scalar_type(), torch::kFloat32);
  EXPECT_TRUE(torch::equal(original_buffer, frequency));
  const void* frequency_address = frequency.data_ptr();
  const std::vector<int64_t> prompt{1, 4, 9};
  std::vector<torch::Tensor> expected;
  (void)model.forward(prompt);
  for (int pos = 3; pos < 20; ++pos) {
    expected.push_back(model.forward({(pos * 7) % 64}, 1, pos).clone());
  }
  // Preserve the old, nonzero suffix, then overwrite only the new prefix.
  (void)model.forward(prompt);
  auto token = torch::zeros({1,1}, torch::TensorOptions().dtype(torch::kInt64).device(device));
  auto position = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(device));
  DecodeContext context{position, 32};
  for (int pos = 3; pos < 20; ++pos) {
    token.fill_((pos * 7) % 64);
    position.fill_(pos);
    auto actual = model.forward_static_decode(token, context);
    // BF16 attention kernels can round differently for different KV lengths.
    auto actual_fp32 = actual.to(torch::kFloat32);
    auto expected_fp32 = expected[pos - 3].to(torch::kFloat32);
    EXPECT_TRUE(torch::allclose(actual_fp32, expected_fp32, 1e-2, 1e-3))
      << "position " << pos
      << ", max_abs_error " << (actual_fp32 - expected_fp32).abs().max().item<float>();
  }
#if USE_NPU
  if (FLAGS_decode_graph) {
    DecodeGraph graph(model, 32);
    EXPECT_THROW(graph.forward(1, -1), c10::Error);
    EXPECT_THROW(graph.forward(1, 32), c10::Error);
    EXPECT_THROW(graph.forward(64, 3), c10::Error);
    std::vector<torch::Tensor> retained;
    for (int run = 0; run < 2; ++run) {
      if (run == 1) {
        cache.reset();
      }
      (void)model.forward(prompt);
      for (int pos = 3; pos < 20; ++pos) {
        auto actual = graph.forward((pos * 7) % 64, pos);
        EXPECT_TRUE(torch::allclose(actual.to(torch::kFloat32),
                                  expected[pos - 3].to(torch::kFloat32), 1e-2, 1e-3))
          << "graph run " << run << ", position " << pos;
        if (run == 0) {
          retained.push_back(actual);
        }
      }
    }
    for (size_t i = 0; i < retained.size(); ++i) {
      EXPECT_TRUE(torch::allclose(retained[i].to(torch::kFloat32),
                                expected[i].to(torch::kFloat32), 1e-2, 1e-3));
    }
    EXPECT_EQ(graph.capture_count(), 1);
    EXPECT_EQ(graph.replay_count(), 34);
  }
#else
  EXPECT_FALSE(DecodeGraph::supported());
  EXPECT_THROW(DecodeGraph(model, 32), c10::Error);
#endif
  EXPECT_EQ(frequency_address, model.named_buffers()["model.rotary_emb.inv_freq"].data_ptr());
}

TEST_F(Qwen3StaticDecode, IndependentBatchPositions) {
  torch::NoGradGuard no_grad;
  KVCache cache(1, 2, 3, 8, 16, torch::kBFloat16, device);
  auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto key = torch::arange(48, options).view({2, 3, 1, 8}) + 1;
  auto value = key + 50;
  auto positions = torch::tensor({1, 6}, torch::TensorOptions().dtype(torch::kInt64).device(device));
  auto actual = cache.update_static(0, key, value, DecodeContext{positions, 16});
  for (int b = 0; b < 2; ++b) {
    int position = b == 0 ? 1 : 6;
    EXPECT_TRUE(torch::equal(actual.first[b].select(1, position), key[b].squeeze(1)));
    EXPECT_TRUE(torch::equal(actual.second[b].select(1, position), value[b].squeeze(1)));
    EXPECT_EQ(actual.first[b].select(1, b == 0 ? 6 : 1).abs().sum().item<float>(), 0);
  }
}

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

#if USE_NPU
TEST_F(Qwen3Batch, GraphMatchesStaticDecodeAcrossIndependentPositions) {
  if (!FLAGS_decode_graph) {
    GTEST_SKIP() << "Enable --decode_graph to validate graph replay";
  }
  const std::vector<std::vector<int64_t>> prompts{{1}, {2, 6, 11, 15, 23}};
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  std::vector<torch::Tensor> expected;
  (void)batch->forward(prompts);
  // The longer row reaches the last cache slot (31).
  for (int step = 0; step < 27; ++step) {
    auto ids = torch::tensor({(step * 7 + 3) % 64, (step * 7 + 16) % 64}, options).view({2, 1});
    auto positions = torch::tensor({1 + step, 5 + step}, options);
    expected.push_back(batch->forward_static_decode(ids, DecodeContext{positions, 32}).clone());
  }
  DecodeGraph graph(*batch, 32, 2);
  EXPECT_THROW(graph.forward(1, 1), c10::Error);
  EXPECT_THROW(graph.forward(std::vector<int64_t>{1, 2}, std::vector<int64_t>{1}), c10::Error);
  EXPECT_THROW(graph.forward(std::vector<int64_t>{1, 2}, std::vector<int64_t>{1, 32}), c10::Error);
  EXPECT_THROW(graph.forward(std::vector<int64_t>{1, 64}, std::vector<int64_t>{1, 5}), c10::Error);
  EXPECT_EQ(graph.capture_count(), 0);
  std::vector<torch::Tensor> retained;
  for (int run = 0; run < 2; ++run) {
    if (run == 1) {
      batch_cache->reset();
    }
    // Run 0 deliberately leaves the old KV tail intact, exercising the mask.
    (void)batch->forward(prompts);
    for (int step = 0; step < 27; ++step) {
      auto actual = graph.forward(std::vector<int64_t>{(step * 7 + 3) % 64, (step * 7 + 16) % 64},
                                  std::vector<int64_t>{1 + step, 5 + step});
      SCOPED_TRACE("run=" + std::to_string(run) + " step=" + std::to_string(step));
      ExpectClose(actual, expected[step]);
      if (run == 0) {
        retained.push_back(actual);
      }
    }
  }
  for (size_t step = 0; step < retained.size(); ++step) {
    ExpectClose(retained[step], expected[step]);
  }
  EXPECT_EQ(graph.capture_count(), 1);
  EXPECT_EQ(graph.replay_count(), 54);
}
#endif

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
    if (!DecodeGraph::supported()) {
      std::fprintf(stderr, "--decode_graph=true requires an NPU build\n");
      return 2;
    }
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
