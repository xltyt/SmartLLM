#include <gtest/gtest.h>
#include <file_utils.h>
#include "utils/model_utils.h"
#include <torch/script.h>
#include "model/qwen3_5/qwen3_5.h"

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

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
