#include <gtest/gtest.h>
#include <file_utils.h>
#include "utils/model_utils.h"
#include <torch/script.h>
#include "model/qwen3_5/qwen3_5_utils.h"

TEST(Model, RecurrentGatedDeltaRule) {
  std::string content;
  ASSERT_EQ(0, mycommon::file_read("./test_recurrent_gated_delta_rule.pt", content));
  auto ivalue = torch::jit::pickle_load(std::vector<char>(content.begin(), content.end()));
  ASSERT_TRUE(ivalue.isGenericDict());
  auto cases = ivalue.toGenericDict();
  ASSERT_FALSE(cases.empty());

  for (const auto& item : cases) {
    const auto& name = item.key().toStringRef();
    SCOPED_TRACE(name);
    auto data = item.value().toGenericDict();
    auto query = data.at("query").toTensor();
    auto key = data.at("key").toTensor();
    auto value = data.at("value").toTensor();
    auto g = data.at("g").toTensor();
    auto beta = data.at("beta").toTensor();
    auto initial_state = data.at("initial_state").toOptional<torch::Tensor>();
    auto saved = initial_state ? initial_state->clone() : torch::Tensor();
    bool normalize = data.at("use_qk_l2norm_in_kernel").toBool();
    auto ref = data.at("output").toTensor();
    auto ref_state = data.at("state").toOptional<torch::Tensor>();

    auto [output, state] = torch_recurrent_gated_delta_rule(
      query, key, value, g, beta, initial_state, ref_state.has_value(), normalize
      );
    ASSERT_TRUE(check_close("output", output, ref, 1e-5, 1e-6));
    if (initial_state) {
      ASSERT_TRUE(torch::equal(*initial_state, saved));
    }
    ASSERT_EQ(state.has_value(), ref_state.has_value());
    if (ref_state) {
      ASSERT_TRUE(check_close("state", *state, *ref_state, 1e-5, 1e-6));
    }

    if (name == "prefill_then_decode") {
      auto [prefix, cache] = torch_recurrent_gated_delta_rule(
        query.slice(1, 0, -1), key.slice(1, 0, -1), value.slice(1, 0, -1),
        g.slice(1, 0, -1), beta.slice(1, 0, -1), initial_state, true, normalize
        );
      auto [last, final_state] = torch_recurrent_gated_delta_rule(
        query.slice(1, -1), key.slice(1, -1), value.slice(1, -1),
        g.slice(1, -1), beta.slice(1, -1), cache, true, normalize
        );
      ASSERT_TRUE(check_close("prefill_then_decode", torch::cat({prefix, last}, 1), ref, 1e-5, 1e-6));
      ASSERT_TRUE(check_close("final_state", final_state.value(), ref_state.value(), 1e-5, 1e-6));
    }
  }
}

int main(int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
