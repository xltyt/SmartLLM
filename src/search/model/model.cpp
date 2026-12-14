#include "model.h"
#include <nlohmann/json.hpp>
#include "qwen3/qwen3.h"

std::unique_ptr<LanguageModel> create_model(
    const nlohmann::json& config, KVCache* kv_cache, torch::TensorOptions options,
    c10::intrusive_ptr<c10d::Backend> tp, WeightFilter& weight_filter) {
  const auto type = config.value("model_type", std::string());
  TORCH_CHECK(type == "qwen3", "Unsupported model_type: ", type);
  auto model = std::make_unique<Qwen3ForCausalLM>(
    config.at("vocab_size"),
    config.at("hidden_size"),
    config.at("num_hidden_layers"),
    config.at("num_attention_heads"),
    config.at("num_key_value_heads"),
    config.at("head_dim"),
    config.at("intermediate_size"),
    config.at("rms_norm_eps"),
    kv_cache,
    options,
    tp,
    tp
    );
  const int tp_size = tp ? tp->getSize() : 1;
  if (tp_size > 1) {
    auto attention_filter = Qwen3Attention::weight_filter(tp->getRank(), tp_size);
    auto mlp_filter = Qwen3ForCausalLM::weight_filter(tp->getRank(), tp_size);
    weight_filter = [attention_filter, mlp_filter](const std::string& name, torch::Tensor& weight) {
      return attention_filter(name, weight) && mlp_filter(name, weight);
    };
  }
  return model;
}
