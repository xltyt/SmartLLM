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
#if USE_GPU || USE_HIP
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
#include <sstream>
#include <filesystem>
#if USE_HIP
#include "hip/ops.h"
#endif

DEFINE_bool(decode_graph, false, "Use NPU/HIP graph for single-token decode; prefill remains eager");
DEFINE_string(tp_devices, "", "Device IDs for threaded Runner tests, e.g. 0,1");
DEFINE_string(tp_model_path, "/data/Qwen3-0.6B", "Checkpoint for threaded Runner tests");
DEFINE_string(dtype, "fp32", "Computation dtype for Runner/MLP TP tests: fp32 or bf16");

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

torch::Device prepare_test_device() {
#if USE_NPU
  return prepare_test_npu();
#elif USE_HIP
  return torch::Device(torch::kCUDA, 0);
#else
  return torch::Device(torch::kCPU);
#endif
}

constexpr float kAllowGapUlp = 4.0f;
constexpr float kMaxAbsLimit = 2.0f;
#if USE_HIP
// HF itself differs by 0.28125 for BF16 scalar versus batch-2 GEMMs on gfx950.
// Same-batch HF references below check the HIP path independently of this bound.
constexpr double kCrossBatchAtol = 0.5;
#else
constexpr double kCrossBatchAtol = 0.15;
#endif

float binary_ulp(float x) {
  const int mantissa_bits = FLAGS_dtype == "fp32" ? 23 : 7;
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

inline void sync_device() {
#if USE_GPU || USE_HIP
  torch::cuda::synchronize();
#elif USE_NPU
  torch::npu::synchronize();
#endif
}

int64_t greedy_token_id(const torch::Tensor& logits) {
  return torch::argmax(logits.reshape({-1})).item<int64_t>();
}

class RunnerTest : public ::testing::Test {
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
#elif USE_HIP
    device = prepare_test_device();
#elif USE_GPU
    device = torch::Device(torch::kCUDA);
#else
    device = torch::Device(torch::kCPU);
#endif

    const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
    std::vector<int> devices;
    if (!FLAGS_tp_devices.empty()) {
      std::istringstream input(FLAGS_tp_devices);
      int id;
      while (input >> id) {
        devices.push_back(id);
        if (input.peek() == ',') input.get();
      }
      TORCH_CHECK(input.eof(), "Invalid --tp_devices");
    }
    runner = std::make_unique<Runner>("/data/" + model_name, device, dtype,
                                          kMaxSeqLen, FLAGS_decode_graph, 1, devices);
    LOG(INFO) << "Model Loaded dtype=" << FLAGS_dtype;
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

std::string RunnerTest::model_name;
torch::Device RunnerTest::device = torch::Device(torch::kCPU);
std::unique_ptr<Runner> RunnerTest::runner;

TEST_F(RunnerTest, Correctness) {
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
  ASSERT_EQ(ref_logits.scalar_type(), FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16)
    << "Regenerate references with model/qwen3/test_runner.py --dtype=" << FLAGS_dtype;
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
#if !USE_GPU
    const double rtol = FLAGS_dtype == "fp32" ? 1e-4 : 1e-5;
    const double atol = FLAGS_dtype == "fp32" ? 1e-4 : 1e-5;
    bool strict_reference = FLAGS_tp_devices.empty();
#if USE_HIP
    // Packed BF16 GEMMs select different reduction kernels. Keep strict
    // checks for the original path and for FP32 mathematical validation.
    strict_reference = strict_reference &&
        (!smartllm::hip_ops::enabled() || FLAGS_dtype == "fp32");
#endif
    if (strict_reference) {
      EXPECT_TRUE(torch::allclose(scores, ref_scores, rtol, atol))
        << "logits step=" << step << " max_abs=" << step_max_abs;
    }
#endif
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

TEST_F(RunnerTest, Perf) {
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

TEST_F(RunnerTest, ResetReusesGraphAndClearsRequest) {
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
class RunnerBatchTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
#if USE_NPU || USE_HIP
    device = prepare_test_device();
#endif
  }

  static void TearDownTestSuite() {
#if USE_NPU
    torch::npu::synchronize();
#endif
  }

  static torch::Device device;
};

torch::Device RunnerBatchTest::device = torch::Device(torch::kCPU);

TEST_F(RunnerBatchTest, RunnerBatchesMatchSingleRowsAndReuseGraph) {
  const char* name = std::getenv("MODEL_NAME");
  std::string path = std::string("/data/") + (name ? name : "Qwen3-0.6B");
#if USE_NPU || USE_HIP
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
      EXPECT_TRUE(torch::allclose(a, e, 0.03, kCrossBatchAtol))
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
TEST_F(RunnerBatchTest, SlotPrefillPreservesActiveRowsAndReusesGraphs) {
  torch::NoGradGuard no_grad;
  const char* name = std::getenv("MODEL_NAME");
  std::string path = std::string("/data/") + (name ? name : "Qwen3-0.6B");
#if USE_NPU || USE_HIP
  const auto dtype = torch::kBFloat16;
#else
  const auto dtype = torch::kHalf;
#endif
  Runner runner(path, device, dtype, 32, FLAGS_decode_graph, 4);
  // Capture all batch sizes with prefix slots, as service startup does.
  for (int b = 1; b <= 4; ++b) {
    (void)runner.prefill(std::vector<std::vector<int64_t>>(b, {1}));
    (void)runner.decode(std::vector<int64_t>(b, 2), std::vector<int64_t>(b, 1));
  }
  const auto captures = runner.capture_count();
  EXPECT_EQ(captures, FLAGS_decode_graph ? 4 : 0);
  const std::vector<std::vector<int64_t>> prompts{{1, 4, 9}, {2, 5, 8, 11, 14}, {6}, {7, 12, 17, 22}};
  std::vector<std::vector<int64_t>> forced(4);
  std::vector<std::vector<torch::Tensor>> expected(4);
  for (int request = 0; request < 4; ++request) {
    runner.reset();
    expected[request].push_back(runner.prefill(prompts[request]).cpu().clone());
    for (int step = 0; step < 6; ++step) {
      int64_t token = 1 + (request * 13 + step * 7) % 63;
      forced[request].push_back(token);
      expected[request].push_back(runner.decode(token, prompts[request].size() + step).cpu().clone());
    }
  }
  auto check = [&](const torch::Tensor& actual, int slot, int request, int step) {
    auto a = actual.narrow(0, slot, 1).cpu().to(torch::kFloat32);
    auto e = expected[request][step].to(torch::kFloat32);
    EXPECT_TRUE(torch::allclose(a, e, 0.03, kCrossBatchAtol))
      << "slot=" << slot << " request=" << request << " step=" << step
      << " max_error=" << (a - e).abs().max().item<float>();
  };
  runner.reset();
  auto logits = runner.prefill_slots({prompts[0], prompts[2]}, 0);
  check(logits, 0, 0, 0);
  check(logits, 1, 2, 0);
  logits = runner.decode_slots({forced[0][0], forced[2][0]}, {3, 1});
  check(logits, 0, 0, 1);
  check(logits, 1, 2, 1);

  // A late arrival in slot 3 must not overwrite the old requests in slots 0/1.
  logits = runner.prefill_slots({prompts[1]}, 3);
  check(logits, 0, 1, 0);
  logits = runner.decode_slots({forced[0][1], forced[2][1], 0, forced[1][0]}, {4, 2, 0, 5});
  check(logits, 0, 0, 2);
  check(logits, 1, 2, 2);
  check(logits, 3, 1, 1);

  // Reuse slot 1 while slots 0 and 3 remain active; invalid admission is harmless.
  logits = runner.prefill_slots({prompts[3]}, 1);
  check(logits, 0, 3, 0);
  EXPECT_THROW(runner.prefill_slots({{}}, 1), c10::Error);
  EXPECT_THROW(runner.prefill_slots({{999999}}, 1), c10::Error);
  EXPECT_THROW(runner.prefill_slots({prompts[2]}, -1), c10::Error);
  EXPECT_THROW(runner.prefill_slots({prompts[2]}, 4), c10::Error);
  EXPECT_THROW(runner.prefill_slots({prompts[2], prompts[2]}, 3), c10::Error);
  EXPECT_THROW(runner.decode_slots({}, {}), c10::Error);
  logits = runner.decode_slots({forced[0][2], forced[3][0], 0, forced[1][1]}, {5, 4, 0, 6});
  check(logits, 0, 0, 3);
  check(logits, 1, 3, 1);
  check(logits, 3, 1, 2);

  // Fill an interior dummy row, then shrink and grow the decode prefix again.
  logits = runner.prefill_slots({prompts[2]}, 2);
  check(logits, 0, 2, 0);
  logits = runner.decode_slots({forced[0][3], forced[3][1], forced[2][0], forced[1][2]}, {6, 5, 1, 7});
  check(logits, 0, 0, 4);
  check(logits, 1, 3, 2);
  check(logits, 2, 2, 1);
  check(logits, 3, 1, 3);
  logits = runner.decode_slots({forced[0][4], forced[3][2]}, {7, 6});
  check(logits, 0, 0, 5);
  check(logits, 1, 3, 3);
  logits = runner.prefill_slots({prompts[2], prompts[1]}, 2);
  check(logits, 0, 2, 0);
  check(logits, 1, 1, 0);
  logits = runner.decode_slots({forced[0][5], forced[3][3], forced[2][0], forced[1][0]}, {8, 7, 1, 5});
  check(logits, 0, 0, 6);
  check(logits, 1, 3, 4);
  check(logits, 2, 2, 1);
  check(logits, 3, 1, 1);
  EXPECT_EQ(runner.capture_count(), captures);
}

#if USE_HIP
TEST_F(RunnerBatchTest, EightRowsMatchScalarAndReset) {
  torch::NoGradGuard no_grad;
  const char* name = std::getenv("MODEL_NAME");
  const std::string path = std::string("/data/") + (name ? name : "Qwen3-4B");
  std::vector<int> devices;
  std::istringstream input(FLAGS_tp_devices);
  int id;
  while (input >> id) {
    devices.push_back(id);
    if (input.peek() == ',') input.get();
  }
  Runner runner(path, device, torch::kBFloat16, 32, false, 8, devices);
  std::vector<std::vector<int64_t>> prompts;
  std::vector<int64_t> tokens, positions;
  std::vector<std::vector<torch::Tensor>> expected(8);
  for (int row = 0; row < 8; ++row) {
    prompts.push_back(std::vector<int64_t>(1 + row % 5, 1 + row));
    tokens.push_back(20 + row);
    positions.push_back(prompts.back().size());
    runner.reset();
    expected[row].push_back(runner.prefill(prompts.back()).cpu());
    expected[row].push_back(runner.decode(tokens.back(), positions.back()).cpu());
  }
  for (int run = 0; run < 2; ++run) {
    runner.reset();
    auto prefill = runner.prefill(prompts).cpu().to(torch::kFloat32);
    auto decode = runner.decode(tokens, positions).cpu().to(torch::kFloat32);
    for (int row = 0; row < 8; ++row) {
      EXPECT_TRUE(torch::allclose(prefill.narrow(0, row, 1), expected[row][0].to(torch::kFloat32), 0.03, kCrossBatchAtol));
      EXPECT_TRUE(torch::allclose(decode.narrow(0, row, 1), expected[row][1].to(torch::kFloat32), 0.03, kCrossBatchAtol));
    }
  }
  EXPECT_FALSE(runner.graph_enabled());
  EXPECT_EQ(runner.capture_count(), 0);
}

TEST_F(RunnerBatchTest, HuggingFaceBatches) {
  torch::NoGradGuard no_grad;
  const char* name = std::getenv("MODEL_NAME");
  const std::string path = std::string("/data/") + (name ? name : "Qwen3-4B");
  std::vector<int> devices;
  std::istringstream input(FLAGS_tp_devices);
  int id;
  while (input >> id) {
    devices.push_back(id);
    if (input.peek() == ',') input.get();
  }
  for (int batch : {1, 4, 8}) {
    const bool fused = smartllm::hip_ops::enabled();
    const char* packed_reference = fused ? std::getenv("SMARTLLM_PACKED_REFERENCE_DIR") : nullptr;
    const std::string file = (packed_reference ? std::string(packed_reference) + "/" : "") +
        std::string(devices.empty() ? "test_runner_batch_" : "test_runner_tp_batch_") +
        std::to_string(batch) + ".pt";
    ASSERT_TRUE(mycommon::file_exist(file)) << "Generate same-batch HF references first";
    std::string bytes;
    mycommon::file_read(file, bytes);
    const auto data = torch::jit::pickle_load(std::vector<char>(bytes.begin(), bytes.end())).toGenericDict();
    const auto ids = data.at("ids").toTensor().contiguous();
    const auto output = data.at("output").toTensor().contiguous();
    const auto reference = data.at("logits").toTensor();
    ASSERT_EQ(ids.size(0), batch);
    Runner runner(path, device, torch::kBFloat16, 64, false, batch, devices);
    std::vector<std::vector<int64_t>> prompts(batch);
    for (int row = 0; row < batch; ++row) {
      const auto tensor = ids[row].contiguous();
      prompts[row].assign(tensor.data_ptr<int64_t>(), tensor.data_ptr<int64_t>() + tensor.numel());
    }
    auto logits = runner.prefill(prompts);
    float max_error = 0;
    float min_cosine = 1;
    int64_t greedy_matches = 0;
    for (int64_t step = 0; step < reference.size(0); ++step) {
      const auto actual = logits.squeeze(1).cpu().to(torch::kFloat32);
      const auto expected = reference[step].to(torch::kFloat32);
      max_error = std::max(max_error, (actual - expected).abs().max().item<float>());
      if (!fused) {
        EXPECT_TRUE(torch::allclose(actual, expected, 1e-5, 1e-5))
            << "batch=" << batch << " step=" << step << " max_error=" << max_error;
      }
      else {
        // Use the existing BF16 end-to-end error bound, also used by
        // RunnerTest.Correctness. Near-zero logits are unsuitable for relative
        // error tests after changing BF16 reduction/rounding order.
        EXPECT_LE(max_error, kMaxAbsLimit);
        auto cosine = (actual * expected).sum(-1) /
            (actual.square().sum(-1).sqrt() * expected.square().sum(-1).sqrt());
        min_cosine = std::min(min_cosine, cosine.min().item<float>());
        EXPECT_GE(min_cosine, 0.999f);
      }
      greedy_matches += torch::eq(torch::argmax(actual, -1), torch::argmax(expected, -1)).sum().item<int64_t>();
      if (step + 1 < reference.size(0)) {
        std::vector<int64_t> tokens(batch), positions(batch, ids.size(1) + step);
        for (int row = 0; row < batch; ++row) tokens[row] = output[row][ids.size(1) + step].item<int64_t>();
        logits = runner.decode(tokens, positions);
      }
    }
    LOG(INFO) << "HF batch=" << batch << " tp=" << (devices.empty() ? 1 : devices.size())
              << " reference=" << (packed_reference ? "packed" : "original")
              << " max_abs=" << max_error << " min_cosine=" << min_cosine << " greedy_matches=" << greedy_matches
              << "/" << batch * reference.size(0);
    EXPECT_EQ(greedy_matches, batch * reference.size(0));
  }
}
#endif

#endif

#if USE_NPU || USE_HIP
TEST(RunnerTensorParallel, SlotsAndLifecycle) {
  if (FLAGS_tp_devices.empty()) {
    GTEST_SKIP() << "Requires --tp_devices=0,1";
  }
  torch::NoGradGuard no_grad;
  const auto device = prepare_test_device();
  std::istringstream input(FLAGS_tp_devices);
  int first, second;
  char comma;
  ASSERT_TRUE(input >> first >> comma >> second);
  ASSERT_EQ(comma, ',');
  ASSERT_TRUE((input >> std::ws).eof());
  ASSERT_EQ(device.index(), first);
  const std::vector<int> devices{first, second};
  const auto& path = FLAGS_tp_model_path;
  const auto dtype = FLAGS_dtype == "fp32" ? torch::kFloat32 : torch::kBFloat16;
  const double rtol = FLAGS_dtype == "fp32" ? 1e-4 : 0.03;
  const double atol = FLAGS_dtype == "fp32" ? 1e-4 : kCrossBatchAtol;
  EXPECT_THROW(Runner(path, device, dtype, 16, false, 2, std::vector<int>{first, first}), c10::Error);
  // Every worker must join after initialization fails, before the next startup.
  EXPECT_THROW(Runner(path + "/missing", device, dtype, 16, false, 2, devices), c10::Error);
  char directory[] = "/tmp/smartllm-tp-missing-weights-XXXXXX";
  ASSERT_NE(mkdtemp(directory), nullptr);
  std::filesystem::copy_file(path + "/config.json", std::string(directory) + "/config.json");
  EXPECT_ANY_THROW(Runner(directory, device, dtype, 16, false, 2, devices));
  std::filesystem::remove_all(directory);
  Runner single(path, device, dtype, 16, false, 2);
  Runner parallel(path, device, dtype, 16, false, 2, devices);
  auto compare = [&](const std::string& label, const std::function<torch::Tensor(Runner&)>& step) {
    auto expected = step(single).cpu().to(torch::kFloat32);
    auto actual = step(parallel).cpu().to(torch::kFloat32);
    EXPECT_TRUE(check_close("Threaded Runner " + label, actual, expected, rtol, atol));
  };
  compare("scalar prefill", [](Runner& r) { return r.prefill({1, 4, 9}); });
  compare("scalar decode", [](Runner& r) { return r.decode(3, 3); });
  for (int run = 0; run < 2; ++run) {
    single.reset();
    parallel.reset();
    compare("batch prefill", [](Runner& r) {
      return r.prefill(std::vector<std::vector<int64_t>>{{1, 4, 9}, {2, 6, 11, 15, 23}});
    });
    compare("batch decode", [](Runner& r) { return r.decode({3, 16}, {3, 5}); });
    // Reuse slot 0 while the request in slot 1 continues at its own position.
    compare("slot refill", [](Runner& r) { return r.prefill_slots({{7, 12}}, 0); });
    for (int step = 0; step < 3; ++step) {
      compare("slots decode=" + std::to_string(step), [step](Runner& r) {
        return r.decode_slots({10 + 7 * step, 23 + 7 * step}, {2 + step, 6 + step});
      });
    }
    // Shrink the active prefix, then refill a nonzero slot and grow again.
    compare("shrink", [](Runner& r) { return r.decode_slots({31}, {5}); });
    compare("nonzero refill", [](Runner& r) { return r.prefill_slots({{8}}, 1); });
    compare("grow", [](Runner& r) { return r.decode_slots({38, 15}, {6, 1}); });
  }
  EXPECT_FALSE(parallel.graph_enabled());
  EXPECT_EQ(parallel.capture_count(), 0);
  EXPECT_EQ(parallel.replay_count(), 0);
  // A failed command returns to the caller; destruction still joins all ranks.
  EXPECT_THROW(parallel.decode_slots({}, {}), c10::Error);
}

TEST(RunnerTensorParallel, TokenOutputsMatchLogitsAcrossSlots) {
  torch::NoGradGuard no_grad;
  const auto device = prepare_test_device();
  std::vector<std::vector<int>> placements{{}};
  if (!FLAGS_tp_devices.empty()) {
    std::istringstream input(FLAGS_tp_devices);
    int first, second;
    char comma;
    ASSERT_TRUE(input >> first >> comma >> second);
    ASSERT_EQ(comma, ',');
    ASSERT_TRUE((input >> std::ws).eof());
    ASSERT_EQ(device.index(), first);
    placements.push_back({first, second});
  }
  for (const auto& devices : placements) {
    std::vector<torch::Tensor> expected;
    for (bool sample : {false, true}) {
      Runner runner(FLAGS_tp_model_path, device, torch::kBFloat16, 32,
                    FLAGS_decode_graph, 4, devices, 2, sample);
      size_t index = 0;
      auto check = [&](torch::Tensor output) {
        auto ids = sample ? output : torch::argmax(output, -1);
        auto cpu = ids.cpu().clone();
        ASSERT_EQ(cpu.scalar_type(), torch::kInt64);
        ASSERT_EQ(cpu.dim(), 2);
        ASSERT_EQ(cpu.size(1), 1);
        if (!sample) {
          expected.push_back(cpu);
        }
        else {
          ASSERT_LT(index, expected.size());
          EXPECT_TRUE(torch::equal(cpu, expected[index])) << "step=" << index << " tp=" << devices.size();
        }
        ++index;
      };
      for (int run = 0; run < 2; ++run) {
        runner.reset();
        check(runner.prefill({1, 4, 9}));
        check(runner.decode(3, 3));
        check(runner.prefill_slots({{2, 6, 11, 15, 23}}, 3));
        check(runner.decode_slots({10, 0, 0, 16}, {4, 0, 0, 5}));
        check(runner.prefill_slots({{7, 12}}, 0));
        check(runner.decode_slots({17, 0, 0, 23}, {2, 0, 0, 6}));
        check(runner.decode_slots({24}, {3}));
        check(runner.prefill(std::vector<std::vector<int64_t>>{{1}, {2, 6, 11}}));
        check(runner.decode({31, 30}, {1, 3}));
      }
      EXPECT_EQ(index, expected.size());
      EXPECT_EQ(runner.graph_enabled(), FLAGS_decode_graph);
    }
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
#if USE_GPU || USE_HIP
  const char* eager_decode = "eager";
#else
  const char* eager_decode = "static-eager";
#endif
  std::fprintf(stderr, "Qwen3 mode: prefill=eager, decode=%s\n",
               FLAGS_decode_graph ? "graph" : eager_decode);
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
