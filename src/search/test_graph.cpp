#include <gtest/gtest.h>
#include <gflags/gflags.h>
#include <cstdlib>
#include <cstdio>
#define C10_USE_GLOG
#include <torch/torch.h>
#if USE_NPU
#include <torch_npu/torch_npu.h>
#elif USE_HIP
#include <torch/cuda.h>
#include <c10/hip/HIPGuard.h>
#endif
#include "graph.h"
#include "model/qwen3/qwen3.h"

DEFINE_bool(decode_graph, false, "Use NPU/HIP graph for single-token decode; prefill remains eager");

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

#if !USE_GPU
class GraphTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
#if USE_NPU
    device = prepare_test_npu();
#elif USE_HIP
    device = torch::Device(torch::kCUDA, 0);
#endif
  }

  static void TearDownTestSuite() {
#if USE_NPU
    torch::npu::synchronize();
#elif USE_HIP
    torch::cuda::synchronize();
#endif
  }

  static torch::Device device;
};

torch::Device GraphTest::device = torch::Device(torch::kCPU);

TEST_F(GraphTest, MatchesEagerAcrossPositionsAndStaleCacheTail) {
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
#if USE_NPU || USE_HIP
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

#if USE_NPU || USE_HIP
class GraphBatchTest : public GraphTest {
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

TEST_F(GraphBatchTest, GraphMatchesStaticDecodeAcrossIndependentPositions) {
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

TEST_F(GraphBatchTest, TokenOutputsMatchArgmaxAndSurviveReplay) {
  if (!FLAGS_decode_graph) {
    GTEST_SKIP() << "Enable --decode_graph to validate token output";
  }
  torch::NoGradGuard no_grad;
  const std::vector<std::vector<int64_t>> prompts{{1}, {2, 6, 11, 15, 23}};
  auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  std::vector<torch::Tensor> expected;
  (void)batch->forward(prompts);
  for (int step = 0; step < 27; ++step) {
    auto ids = torch::tensor({(step * 7 + 3) % 64, (step * 7 + 16) % 64}, options).view({2, 1});
    auto positions = torch::tensor({1 + step, 5 + step}, options);
    expected.push_back(torch::argmax(batch->forward_static_decode(ids, DecodeContext{positions, 32}), -1).cpu());
  }
  DecodeGraph graph(*batch, 32, 2, DecodeGraph::Output::TokenIds);
  std::vector<torch::Tensor> retained;
  for (int run = 0; run < 2; ++run) {
    if (run == 1) {
      batch_cache->reset();
    }
    (void)batch->forward(prompts);
    for (int step = 0; step < 27; ++step) {
      auto actual = graph.forward(std::vector<int64_t>{(step * 7 + 3) % 64, (step * 7 + 16) % 64},
                                  std::vector<int64_t>{1 + step, 5 + step});
      ASSERT_EQ(actual.scalar_type(), torch::kInt64);
      ASSERT_EQ(actual.numel(), 2);
      ASSERT_EQ(actual.dim(), 2);
      ASSERT_EQ(actual.size(1), 1);
      EXPECT_TRUE(torch::equal(actual.cpu(), expected[step])) << "run=" << run << " step=" << step;
      if (run == 0) {
        retained.push_back(actual);
      }
    }
  }
  for (size_t step = 0; step < retained.size(); ++step) {
    EXPECT_TRUE(torch::equal(retained[step].cpu(), expected[step]));
  }
  EXPECT_EQ(graph.capture_count(), 1);
  EXPECT_EQ(graph.replay_count(), 54);
  DecodeGraph discard(*batch, 32, 2, DecodeGraph::Output::Discard);
  (void)batch->forward(prompts);
  EXPECT_FALSE(discard.forward(std::vector<int64_t>{3, 16}, std::vector<int64_t>{1, 5}).defined());
  EXPECT_FALSE(discard.forward(std::vector<int64_t>{10, 23}, std::vector<int64_t>{2, 6}).defined());
  EXPECT_EQ(discard.capture_count(), 1);
  EXPECT_EQ(discard.replay_count(), 2);
}

#if USE_HIP
TEST_F(GraphTest, EightRowsReplayAcrossStreamsAndCacheReset) {
  if (!FLAGS_decode_graph) GTEST_SKIP() << "Requires --decode_graph";
  torch::NoGradGuard no_grad;
  torch::manual_seed(177);
  KVCache cache(2, 8, 2, 16, 32, torch::kBFloat16, device);
  Qwen3ForCausalLM model(64, 32, 2, 4, 2, 16, 64, 1e-6f, &cache);
  for (auto& item : model.named_parameters()) {
    if (item.key().find("norm") != std::string::npos) item.value().fill_(1);
    else item.value().normal_(0, .05);
  }
  model.eval();
  model.to(device);
  model.to(torch::kBFloat16);
  model.prepare_fused_weights();
  std::vector<std::vector<int64_t>> prompts;
  for (int row = 0; row < 8; ++row) prompts.emplace_back(1 + row % 5, row + 1);
  const auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  std::vector<torch::Tensor> expected, retained;
  auto inputs = [&](int step, std::vector<int64_t>& tokens, std::vector<int64_t>& positions) {
    for (int row = 0; row < 8; ++row) {
      tokens.push_back(20 + row + step);
      positions.push_back(prompts[row].size() + step);
    }
  };
  (void)model.forward(prompts);
  for (int step = 0; step < 4; ++step) {
    std::vector<int64_t> tokens, positions;
    inputs(step, tokens, positions);
    expected.push_back(model.forward_static_decode(
        torch::tensor(tokens, options).view({8, 1}),
        DecodeContext{torch::tensor(positions, options), 32}).cpu());
  }
  DecodeGraph graph(model, 32, 8);
  const auto alternate = c10::cuda::getStreamFromPool(false, device.index());
  for (int run = 0; run < 2; ++run) {
    cache.reset();
    (void)model.forward(prompts);
    for (int step = 0; step < 4; ++step) {
      std::vector<int64_t> tokens, positions;
      inputs(step, tokens, positions);
      // Explicitly order the preceding prefill before using another stream.
      torch::cuda::synchronize(device.index());
      std::optional<c10::cuda::CUDAStreamGuard> guard;
      if (step % 2) guard.emplace(alternate);
      auto output = graph.forward(tokens, positions);
      EXPECT_TRUE(torch::equal(output.cpu(), expected[step]));
      if (!run) retained.push_back(output);
    }
  }
  for (int step = 0; step < 4; ++step) EXPECT_TRUE(torch::equal(retained[step].cpu(), expected[step]));
  EXPECT_EQ(graph.capture_count(), 1);
  EXPECT_EQ(graph.replay_count(), 8);
}
#endif

#endif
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
      std::fprintf(stderr, "--decode_graph=true requires an NPU or HIP build\n");
      return 2;
    }
#if USE_NPU
    // TorchNPU capture requires queue mode. Configure it before NPU startup;
    // only the explicit command-line flag selects the graph execution path.
    if (setenv("TASK_QUEUE_ENABLE", "1", 1) != 0) {
      std::perror("Cannot configure TASK_QUEUE_ENABLE for NPU graph");
      return 2;
    }
#endif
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
