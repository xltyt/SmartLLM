#include <gtest/gtest.h>
#include <torch/torch.h>
#include <cmath>
#include "ops.h"
#include "model/qwen3/qwen3.h"

namespace {
torch::Tensor reference_norm(const torch::Tensor& x, const torch::Tensor& weight) {
  auto f = x.to(torch::kFloat32);
  return (f * torch::rsqrt(f.pow(2).mean(-1, true) + 1e-6)).to(x.scalar_type()) * weight;
}
void close(const torch::Tensor& actual, const torch::Tensor& expected) {
  auto a = actual.to(torch::kFloat32), b = expected.to(torch::kFloat32);
  EXPECT_TRUE(torch::allclose(a, b, actual.scalar_type() == torch::kFloat32 ? 1e-5 : .01,
                             actual.scalar_type() == torch::kFloat32 ? 1e-6 : .001))
      << "max_abs=" << (a-b).abs().max().item<float>();
}
}
TEST(HipFusion, NormAndResidualPreserveInputs) {
  torch::NoGradGuard guard;
  torch::manual_seed(123);
  for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
    auto options = torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, 0));
    for (int width : {16, 128, 2560}) {
      auto x = torch::randn({2, 8, width}, options).transpose(0, 1);
      auto residual = torch::randn_like(x);
      auto weight = torch::randn({width}, options);
      auto original = x.clone(), original_residual = residual.clone();
      close(smartllm::hip_ops::rms_norm(x, weight, 1e-6f), reference_norm(x, weight));
      auto [output, sum] = smartllm::hip_ops::add_rms_norm(x, residual, weight, 1e-6f);
      EXPECT_TRUE(torch::equal(sum, x + residual));
      close(output, reference_norm(x + residual, weight));
      EXPECT_TRUE(torch::equal(x, original));
      EXPECT_TRUE(torch::equal(residual, original_residual));
    }
  }
}
TEST(HipFusion, SwiGLUMatchesTorch) {
  torch::NoGradGuard guard;
  torch::manual_seed(123);
  for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
    auto options = torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, 0));
    for (int rows : {1, 8, 17}) {
      auto input = torch::randn({rows, 2 * 4864}, options);
      auto expected = torch::silu(input.narrow(-1, 0, 4864)) * input.narrow(-1, 4864, 4864);
      close(smartllm::hip_ops::swiglu(input), expected);
    }
  }
}
TEST(HipFusion, RotaryHandlesGQAAndBatchBroadcast) {
  torch::NoGradGuard guard;
  torch::manual_seed(123);
  for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
    auto options = torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, 0));
    for (int sequence : {1, 17, 512}) {
      for (int cos_batch : {1, 2}) {
        auto q = torch::randn({2, sequence, 16, 128}, options).transpose(1, 2);
        auto k = torch::randn({2, sequence, 4, 128}, options).transpose(1, 2);
        auto cos = torch::randn({cos_batch, sequence, 128}, options);
        auto sin = torch::randn_like(cos);
        auto reference = [&](const torch::Tensor& x) {
          auto rotated = torch::cat({-x.narrow(-1, 64, 64), x.narrow(-1, 0, 64)}, -1);
          return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1);
        };
        auto [qo, ko] = smartllm::hip_ops::rotary(q, k, cos, sin);
        EXPECT_TRUE(torch::equal(qo, reference(q)));
        EXPECT_TRUE(torch::equal(ko, reference(k)));
      }
    }
  }
}
TEST(HipFusion, RejectsInvalidShapesAndDtypes) {
  auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::Device(torch::kCUDA, 0));
  auto x = torch::zeros({2, 128}, options), weight = torch::ones({128}, options);
  EXPECT_THROW(smartllm::hip_ops::rms_norm(x, torch::ones({64}, options), 1e-6f), c10::Error);
  EXPECT_THROW(smartllm::hip_ops::add_rms_norm(x, x.narrow(0, 0, 1), weight, 1e-6f), c10::Error);
  EXPECT_THROW(smartllm::hip_ops::swiglu(x.narrow(-1, 0, 127)), c10::Error);
  EXPECT_THROW(smartllm::hip_ops::rms_norm(x.to(torch::kInt64), weight, 1e-6f), c10::Error);
}

TEST(HipFusion, PackedWeightsShareStorageAndPreserveCheckpointValues) {
  torch::NoGradGuard guard;
  torch::manual_seed(123);
  const auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::Device(torch::kCUDA, 0));
  Qwen3ForCausalLM model(64, 32, 2, 4, 2, 16, 64, 1e-6f, nullptr, options);
  model.to(options.device());
  model.to(torch::kBFloat16);
  std::vector<torch::Tensor> original;
  for (auto& parameter : model.parameters()) {
    parameter.normal_(0, .05);
    original.push_back(parameter.cpu().clone());
  }
  model.eval();
  model.prepare_fused_weights();
  auto parameters = model.named_parameters();
  const auto prefix = std::string("model.layers.0.");
  auto q = parameters[prefix + "self_attn.q_proj.weight"];
  auto k = parameters[prefix + "self_attn.k_proj.weight"];
  auto v = parameters[prefix + "self_attn.v_proj.weight"];
  auto gate = parameters[prefix + "mlp.gate_proj.weight"];
  auto up = parameters[prefix + "mlp.up_proj.weight"];
  EXPECT_EQ(q.storage().unsafeGetStorageImpl(), k.storage().unsafeGetStorageImpl());
  EXPECT_EQ(q.storage().unsafeGetStorageImpl(), v.storage().unsafeGetStorageImpl());
  EXPECT_EQ(gate.storage().unsafeGetStorageImpl(), up.storage().unsafeGetStorageImpl());
  size_t index = 0;
  for (auto& parameter : model.parameters()) EXPECT_TRUE(torch::equal(parameter.cpu(), original[index++]));
  const auto* packed = q.data_ptr();
  model.prepare_fused_weights();
  EXPECT_EQ(parameters[prefix + "self_attn.q_proj.weight"].data_ptr(), packed);
}

TEST(HipFusion, DecodeAttentionGQAUsesEachRowsValidPrefix) {
  torch::NoGradGuard guard;
  torch::manual_seed(321);
  for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
    auto options = torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, 0));
    for (int batch : {1, 4, 8}) {
      for (int dim : {64, 128, 256}) {
        const int length = 2051;
        auto q = torch::randn({batch, 2, 16, dim}, options).narrow(1, 1, 1).transpose(1, 2);
        auto k = torch::randn({batch + 2, length, 4, dim}, options).narrow(0, 1, batch).transpose(1, 2);
        auto v = torch::randn_like(k);
        std::vector<int64_t> ends;
        for (int b = 0; b < batch; ++b) ends.push_back(batch == 1 ? 2050 : (b * 293) % length);
        auto positions = torch::tensor(ends, torch::TensorOptions().dtype(torch::kInt64)).to(options.device());
        for (int b = 0; b < batch; ++b) {
          k[b].narrow(1, ends[b] + 1, length - ends[b] - 1).fill_(NAN);
          v[b].narrow(1, ends[b] + 1, length - ends[b] - 1).fill_(NAN);
        }
        auto actual = smartllm::hip_ops::decode_attention(q, k, v, positions, 1.0 / std::sqrt(double(dim)));
        std::vector<torch::Tensor> rows;
        for (int b = 0; b < batch; ++b) {
          auto key = k[b].narrow(1, 0, ends[b] + 1).to(torch::kFloat32).repeat_interleave(4, 0);
          auto value = v[b].narrow(1, 0, ends[b] + 1).to(torch::kFloat32).repeat_interleave(4, 0);
          auto scores = torch::matmul(q[b].to(torch::kFloat32), key.transpose(1, 2)) / std::sqrt(double(dim));
          rows.push_back(torch::matmul(torch::softmax(scores, -1), value));
        }
        close(actual, torch::stack(rows).to(dtype));
      }
    }
  }
}

TEST(HipFusion, DecodeAttentionSupportsSharedLengthAndRejectsInvalidLayouts) {
  torch::NoGradGuard guard;
  auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::Device(torch::kCUDA, 0));
  auto q = torch::randn({2, 4, 1, 128}, options);
  auto k = torch::randn({2, 2, 129, 128}, options), v = torch::randn_like(k);
  auto positions = torch::tensor({128}, torch::TensorOptions().dtype(torch::kInt64)).to(options.device());
  close(smartllm::hip_ops::decode_attention(q, k, v, {}, .125),
        smartllm::hip_ops::decode_attention(q, k, v, positions, .125));
  EXPECT_THROW(smartllm::hip_ops::decode_attention(q, k, v, positions.cpu(), .125), c10::Error);
  EXPECT_THROW(smartllm::hip_ops::decode_attention(q.narrow(1, 0, 3), k, v, positions, .125), c10::Error);
  EXPECT_THROW(smartllm::hip_ops::decode_attention(q, k, v, positions, 0), c10::Error);
}
