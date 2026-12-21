#include "model.h"
#include <nlohmann/json.hpp>
#include "qwen3/qwen3.h"
#include "qwen3_5/qwen3_5.h"

std::unique_ptr<LanguageModel> create_model(
  const nlohmann::json& config,
  KVCache* kv_cache,
  torch::TensorOptions options,
  c10::intrusive_ptr<c10d::Backend> tp,
  WeightFilter& weight_filter,
  int max_batch_size
  ) {

  const auto type = config.value("model_type", std::string());
  weight_filter = {};
  if (type == "qwen3") {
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
  else if (type == "qwen3_5") {
    // GDN 和门控 Attention 需要各自的 TP 切分规则，不能套用 Qwen3 的权重过滤器。
    TORCH_CHECK(!tp, "Qwen3.5 does not support tensor parallelism");
    const auto& text = config.at("text_config");
    const auto& rope = text.at("rope_parameters");
    return std::make_unique<Qwen35ForCausalLM>(
      text.at("vocab_size").get<int>(),
      text.at("hidden_size").get<int>(),
      text.at("layer_types").get<std::vector<std::string>>(),
      text.at("num_attention_heads").get<int>(),
      text.at("num_key_value_heads").get<int>(),
      text.at("head_dim").get<int>(),
      text.at("intermediate_size").get<int>(),
      text.at("rms_norm_eps").get<float>(),
      text.at("linear_num_key_heads").get<int>(),
      text.at("linear_num_value_heads").get<int>(),
      text.at("linear_key_head_dim").get<int>(),
      text.at("linear_value_head_dim").get<int>(),
      text.at("linear_conv_kernel_dim").get<int>(),
      rope.at("rope_theta").get<double>(),
      rope.at("partial_rotary_factor").get<double>(),
      rope.at("mrope_section").get<std::vector<int64_t>>(),
      options,
      kv_cache,
      max_batch_size
      );
  }
  TORCH_CHECK(false, "Unsupported model_type: ", type);
}
