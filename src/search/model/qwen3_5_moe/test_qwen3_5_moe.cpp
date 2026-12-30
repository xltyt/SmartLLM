#include <gtest/gtest.h>
#include <file_utils.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include "utils/model_utils.h"
#include <torch/script.h>
#include "model/qwen3_5_moe/qwen3_5_moe.h"

static std::shared_ptr<Qwen35MoeForCausalLM> InitModel(const std::string& dir) {
  static std::string cached_dir;
  static std::shared_ptr<Qwen35MoeForCausalLM> cached_model;
  if (cached_model && cached_dir == dir) {
    return cached_model;
  }
  cached_model.reset();
  std::ifstream file(dir + "/config.json");
  TORCH_CHECK(file.is_open(), "Cannot open model config: ", dir, "/config.json");
  auto config = nlohmann::json::parse(file);
  TORCH_CHECK(config.at("model_type") == "qwen3_5_moe", "Expected qwen3_5_moe");
  const auto& text = config.at("text_config");
  const auto layer_types = text.at("layer_types").get<std::vector<std::string>>();
  TORCH_CHECK(layer_types.size() == text.at("num_hidden_layers").get<size_t>(), "Invalid Qwen3.5 MoE layer_types");
  auto model = std::make_shared<Qwen35MoeForCausalLM>(
    text.at("vocab_size").get<int>(),
    text.at("hidden_size").get<int>(),
    layer_types,
    text.at("num_experts").get<int>(),
    text.at("num_experts_per_tok").get<int>(),
    text.at("moe_intermediate_size").get<int>(),
    text.at("shared_expert_intermediate_size").get<int>(),
    text.at("rms_norm_eps").get<float>(),
    text.at("num_attention_heads").get<int>(),
    text.at("num_key_value_heads").get<int>(),
    text.at("head_dim").get<int>(),
    text.at("linear_num_key_heads").get<int>(),
    text.at("linear_num_value_heads").get<int>(),
    text.at("linear_key_head_dim").get<int>(),
    text.at("linear_value_head_dim").get<int>(),
    text.at("linear_conv_kernel_dim").get<int>(),
    torch::dtype(torch::kBFloat16).device(torch::kCPU)
    );
  model->load_weights(dir);
  model->eval();
  cached_model = model;
  cached_dir = dir;
  return cached_model;
}

TEST(Model, Qwen35MoeModelLoad) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_model_load.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto samples = data.at("samples").toGenericDict();

  torch::NoGradGuard no_grad;
  auto lm = InitModel(data.at("model_dir").toStringRef());
  auto params = lm->named_parameters();
  ASSERT_EQ(params.size(), samples.size());
  for (const auto& param : params) {
    SCOPED_TRACE(param.key());
    ASSERT_TRUE(samples.contains(param.key()));
    auto flat = param.value().view({-1});
    auto values = torch::stack({flat[0], flat[flat.numel() / 2], flat[flat.numel() - 1]});
    ASSERT_TRUE(torch::equal(values, samples.at(param.key()).toTensor()));
  }
}

TEST(Model, Qwen35MoeRouter) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_router.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto data = ivalue.toGenericDict();
  auto routers = data.at("routers").toGenericDict();
  const int64_t tokens = data.at("ids").toTensor().numel();

  torch::NoGradGuard no_grad;
  auto lm = InitModel(data.at("model_dir").toStringRef());
  auto& layers = lm->_model->_layers;
  ASSERT_EQ(layers->size(), static_cast<size_t>(data.at("num_layers").toInt()));
  ASSERT_EQ(layers->size(), routers.size());
  // 逐层使用 Python 整模前向时记录的真实输入，隔离上游计算误差。
  for (size_t i = 0; i < layers->size(); ++i) {
    SCOPED_TRACE(i);
    auto ref = routers.at(std::to_string(i)).toGenericDict();
    auto& layer = layers->at<Qwen35MoeDecoderLayer>(i);
    auto [logits, weights, indices] = layer._mlp->_gate->forward(ref.at("input").toTensor());
    auto ref_logits = ref.at("logits").toTensor();
    auto ref_weights = ref.at("weights").toTensor();
    auto ref_indices = ref.at("indices").toTensor();
    ASSERT_EQ(logits.size(0), tokens);
    ASSERT_EQ(logits.scalar_type(), ref_logits.scalar_type());
    ASSERT_EQ(weights.scalar_type(), ref_weights.scalar_type());
    ASSERT_EQ(indices.scalar_type(), ref_indices.scalar_type());
    ASSERT_TRUE(check_close("router_logits", logits, ref_logits, 1e-4, 1e-4));
    ASSERT_EQ(indices.sizes(), ref_indices.sizes());
    ASSERT_EQ(weights.sizes(), ref_weights.sizes());
    // 同分时 Top-K 返回顺序可能不同，按专家编号对齐后再比较对应的权重。
    auto [ids, order] = indices.sort(-1);
    auto [ref_ids, ref_order] = ref_indices.sort(-1);
    for (int64_t token = 0; token < tokens; ++token) {
      ASSERT_TRUE(torch::equal(ids[token], ref_ids[token])) << "token=" << token << " actual=" << ids[token] << " expected=" << ref_ids[token];
    }
    ASSERT_TRUE(check_close("router_weights", weights.gather(-1, order), ref_weights.gather(-1, ref_order), 1e-4, 1e-4));
  }
}

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
