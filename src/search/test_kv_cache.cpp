#include <gtest/gtest.h>
#include <gflags/gflags.h>
#include <cstdlib>
#include <cstdio>
#define C10_USE_GLOG
#include <torch/torch.h>
#if USE_NPU
#include <torch_npu/torch_npu.h>
#endif
#include "kv_cache.h"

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

#if !USE_GPU
class KVCacheTest : public ::testing::Test {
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

torch::Device KVCacheTest::device = torch::Device(torch::kCPU);

TEST_F(KVCacheTest, DevicePositionUpdatesTheRequestedSlot) {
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

TEST_F(KVCacheTest, DistinctRowsAndCapacityBoundary) {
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

TEST_F(KVCacheTest, IndependentBatchPositions) {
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
TEST_F(KVCacheTest, SlotResetAndRangeDoNotTouchNeighbors) {
  torch::NoGradGuard no_grad;
  KVCache cache(1, 3, 2, 8, 8, torch::kBFloat16, device);
  auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto key = torch::arange(96, options).view({3, 2, 2, 8}) + 1;
  auto value = key + 100;
  auto all = cache.update(0, key, value, 0);
  cache.reset_slots(1, 1);
  EXPECT_TRUE(torch::equal(all.first[0], key[0]));
  EXPECT_TRUE(torch::equal(all.first[2], key[2]));
  EXPECT_EQ(all.first[1].abs().sum().item<float>(), 0);
  cache.set_batch_range(1, 1);
  auto replacement = torch::full({1, 2, 1, 8}, 7, options);
  (void)cache.update(0, replacement, replacement + 100, 0);
  EXPECT_TRUE(torch::equal(all.first[1].narrow(1, 0, 1), replacement[0]));
  EXPECT_TRUE(torch::equal(all.first[0], key[0]));
  EXPECT_TRUE(torch::equal(all.second[2], value[2]));
  cache.set_batch_size(3);
  auto positions = torch::tensor({2, 1, 3}, torch::TensorOptions().dtype(torch::kInt64).device(device));
  auto decoded = torch::full({3, 2, 1, 8}, 9, options);
  auto actual = cache.update_static(0, decoded, decoded + 100, DecodeContext{positions, 8});
  EXPECT_TRUE(torch::equal(actual.first[0].select(1, 2), decoded[0].squeeze(1)));
  EXPECT_TRUE(torch::equal(actual.first[1].select(1, 1), decoded[1].squeeze(1)));
  EXPECT_TRUE(torch::equal(actual.first[2].select(1, 3), decoded[2].squeeze(1)));
  EXPECT_THROW(cache.set_batch_range(2, 2), c10::Error);
  EXPECT_THROW(cache.reset_slots(-1, 1), c10::Error);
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
