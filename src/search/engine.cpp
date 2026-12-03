#include "engine.h"
#include "runner.h"
#include "token/qwen_token.h"
#include <timer.h>
#include <stdexcept>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#if USE_NPU
#include <torch_npu/torch_npu.h>
#include <acl/acl.h>
#include <acl/acl_prof.h>
#include <filesystem>
#include <csignal>
#elif USE_GPU
#include <torch/cuda.h>
#endif

#if USE_NPU
// CANN before 9.1.0-beta.2 repeatedly saves its own SIGINT handler in ProfStart;
// SIGINT then recurses into that handler and crashes. Init also installs a
// handler that finalizes profiling in signal context. On old runtimes, preserve
// the service's full sigaction around Init/Start and let Engine clean up.
// Fixed in 9.1.0-beta.2 and the 9.1.0 stable release:
// https://gitcode.com/cann/runtime/blob/v9.1.0-beta.2/src/dfx/msprof/collector/dvvp/profimpl/adapter/src/msprofiler_acl_api.cpp
static bool needs_profile_signal_workaround() {
  char package[] = "runtime";
  int32_t version = 0;
  const auto ret = aclsysGetVersionNum(package, &version);
  TORCH_CHECK(ret == ACL_SUCCESS, "aclsysGetVersionNum(runtime) failed: ", ret);
  // Package version = major * 10000000 + minor * 100000 + patch * 1000.
  // beta.N subtracts 200 and adds N: 9.1.0-beta.2 = 90099802.
  // aclrtGetVersion reports the ACL interface version, not the CANN package.
  return version < 90099802;
}

static aclprofConfig* init_profile(
  const std::string& profile_dir,
  std::string& session_dir,
  bool preserve_sigint
  ) {
  std::filesystem::create_directories(profile_dir);
  // Each collection owns a directory, so export cannot touch earlier sessions.
  auto pattern = (std::filesystem::absolute(profile_dir) / "session-XXXXXX").string();
  TORCH_CHECK(mkdtemp(&pattern[0]) != nullptr, "Cannot create profiling session directory");
  session_dir = pattern;
  int32_t device_id = 0;
  auto ret = aclrtGetDevice(&device_id);
  TORCH_CHECK(ret == ACL_SUCCESS, "aclrtGetDevice failed: ", ret);
  if (preserve_sigint) {
    struct sigaction saved{};
    TORCH_CHECK(sigaction(SIGINT, nullptr, &saved) == 0, "Cannot save SIGINT handler");
    ret = aclprofInit(session_dir.c_str(), session_dir.size());
    // Restore before checking the API result, including failure.
    TORCH_CHECK(sigaction(SIGINT, &saved, nullptr) == 0, "Cannot restore SIGINT handler");
  }
  else {
    ret = aclprofInit(session_dir.c_str(), session_dir.size());
  }
  TORCH_CHECK(ret == ACL_SUCCESS, "aclprofInit failed: ", ret);
  uint32_t devices[] = {static_cast<uint32_t>(device_id)};
  auto* config = aclprofCreateConfig(devices, 1, ACL_AICORE_NONE, nullptr,
    ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_RUNTIME_API |
    ACL_PROF_AICPU | ACL_PROF_TRAINING_TRACE);
  if (!config) {
    aclprofFinalize();
    TORCH_CHECK(false, "aclprofCreateConfig failed");
  }
  return config;
}
#endif

// Token boundaries can split a UTF-8 character. Hold an incomplete suffix;
// replace malformed bytes so both JSON and SSE always contain valid UTF-8.
static std::string take_text(std::string& pending, bool final) {
  std::string text;
  size_t i = 0;
  while (i < pending.size()) {
    const unsigned char c = pending[i];
    size_t n = c < 0x80 ? 1 : c >= 0xC2 && c <= 0xDF ? 2 :
               c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    if (n && i + n > pending.size() && !final) {
      break;
    }
    bool valid = n && i + n <= pending.size();
    for (size_t j = 1; valid && j < n; ++j) {
      valid = (pending[i + j] & 0xC0) == 0x80;
    }
    if (valid && n >= 3) {
      unsigned char second = pending[i + 1];
      valid = !(c == 0xE0 && second < 0xA0) && !(c == 0xED && second >= 0xA0) &&
              !(c == 0xF0 && second < 0x90) && !(c == 0xF4 && second >= 0x90);
    }
    if (valid) {
      text.append(pending, i, n);
      i += n;
    }
    else {
      text += "\xEF\xBF\xBD";
      ++i;
    }
  }
  pending.erase(0, i);
  return text;
}

Engine::Engine(
  const std::string& model_path,
  const std::string& device,
  int max_seq_len,
  bool decode_graph,
  int max_batch_size,
  const std::string& profile_dir,
  int tokenizer_slots
  ) : _max_seq_len(max_seq_len) {
  if (max_batch_size <= 0) {
    throw std::invalid_argument("max_batch_size must be positive");
  }
  _tokenizer = std::make_unique<QwenToken>(model_path, tokenizer_slots);
  std::promise<void> ready;
  auto initialized = ready.get_future();
  _thread = std::thread(
    &Engine::run,
    this,
    model_path,
    device,
    max_seq_len,
    decode_graph,
    max_batch_size,
    profile_dir,
    std::move(ready)
    );
  try {
    initialized.get();
    _stats_thread = std::thread(&Engine::log_stats, this, static_cast<int64_t>(max_seq_len) * max_batch_size);
  }
  catch (...) {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      _stopping = true;
    }
    _condition.notify_one();
    _thread.join();
    throw;
  }
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _stopping = true;
  }
  _condition.notify_one();
  _stats_condition.notify_one();
  _thread.join();
  _stats_thread.join();
}

void Engine::generate(const Request& request, CompletionCallback on_done, TokenCallback on_token) {
  auto job = std::make_shared<Job>();
  job->request = request;
  job->on_token = std::move(on_token);
  job->on_done = std::move(on_done);
  submit(job);
}

void Engine::start_profile(CompletionCallback on_done) {
  auto job = std::make_shared<Job>();
  job->type = Job::Type::StartProfile;
  job->on_done = std::move(on_done);
  submit(job);
}

void Engine::stop_profile(CompletionCallback on_done) {
  auto job = std::make_shared<Job>();
  job->type = Job::Type::StopProfile;
  job->on_done = std::move(on_done);
  submit(job);
}

static std::vector<int64_t> prepare_prompt(
    QwenToken& tokenizer, const Engine::Request& request, int64_t capacity) {
  if (request.max_tokens <= 0) {
    throw std::invalid_argument("max_tokens must be positive");
  }
  if (request.prompt.empty()) {
    throw std::invalid_argument("prompt must not be empty");
  }
  // Qwen3 single-turn chat template, enable_thinking=false.
  const std::string prompt = "<|im_start|>user\n" + request.prompt +
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  auto ids = tokenizer.encode(prompt);
  if (ids.empty() || ids.size() > static_cast<size_t>(capacity) ||
      request.max_tokens - 1 > capacity - static_cast<int64_t>(ids.size())) {
    throw std::invalid_argument("prompt and max_tokens exceed max_seq_len, or prompt is empty");
  }
  return std::vector<int64_t>(ids.begin(), ids.end());
}

void Engine::submit(const std::shared_ptr<Job>& job) {
  if (!job->on_done) {
    throw std::invalid_argument("Completion callback is required");
  }
  if (job->type == Job::Type::Generate) {
    // Prepare IDs before enqueue; never hold the queue lock while encoding.
    job->prompt_ids = prepare_prompt(*_tokenizer, job->request, _max_seq_len);
  }
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_stopping) {
      throw std::runtime_error("Engine is stopping");
    }
    _jobs.push(job);
    if (job->type == Job::Type::Generate) {
      ++_stats.waiting;
      _stats.had_request = true;
    }
  }
  _condition.notify_one();
}

void Engine::log_stats(int64_t kv_capacity) {
  auto previous = mycommon::getMilliTime();
  std::unique_lock<std::mutex> lock(_mutex);
  while (!_stats_condition.wait_for(lock, std::chrono::seconds(5), [this] { return _stopping; })) {
    const auto now = mycommon::getMilliTime();
    // getMilliTime uses wall time; avoid unsigned underflow if the clock moves back.
    const double seconds = now > previous ? (now - previous) / 1000.0 : 5.0;
    previous = now;
    const Stats stats = _stats;
    _stats.prompt_tokens = 0;
    _stats.generation_tokens = 0;
    _stats.had_request = false;
    lock.unlock();
    if (stats.had_request || stats.running || stats.waiting) {
      // This is active-request KV usage, not allocated device memory usage.
      LOG(INFO) << std::fixed << std::setprecision(1)
                << "Engine stats: Avg prompt throughput: " << stats.prompt_tokens / seconds << " tokens/s, "
                << "Avg generation throughput: " << stats.generation_tokens / seconds << " tokens/s, "
                << "Running: " << stats.running << " reqs, Waiting: " << stats.waiting << " reqs, "
                << "Active KV: " << stats.kv_tokens << "/" << kv_capacity << " tokens ("
                << 100.0 * stats.kv_tokens / kv_capacity << "%)";
    }
    lock.lock();
  }
}

void Engine::run(
  std::string model_path,
  std::string device,
  int max_seq_len,
  bool decode_graph,
  int max_batch_size,
  std::string profile_dir,
  std::promise<void> ready
  ) {
  bool initialized = false;
#if USE_NPU
  aclprofConfig* profile_config = nullptr;
  bool profiling = false;
  bool preserve_profile_sigint = false;
  std::string session_dir;
#endif
  try {
#if USE_NPU
    if (decode_graph && setenv("TASK_QUEUE_ENABLE", "1", 1) != 0) {
      throw std::runtime_error("Cannot configure NPU queue mode");
    }
    torch_npu::init_npu(device);
    initialized = true;
    // Profiling must be initialized before model loading and graph capture.
    if (!profile_dir.empty()) {
      preserve_profile_sigint = needs_profile_signal_workaround();
      profile_config = init_profile(profile_dir, session_dir, preserve_profile_sigint);
    }
    const auto dtype = torch::kBFloat16;
#else
    if (!profile_dir.empty()) {
      throw std::invalid_argument("Profiling requires an NPU build");
    }
    const auto dtype = torch::kHalf;
#endif
    // Runner is destroyed on the inference thread before NPU finalization.
    Runner runner(model_path, torch::Device(device), dtype, max_seq_len, decode_graph, max_batch_size);
    auto& tokenizer = *_tokenizer;
    if (decode_graph) {
      // Capture every allowed batch before ready: requests only replay these graphs.
      for (int batch_size = 1; batch_size <= max_batch_size; ++batch_size) {
        (void)runner.prefill(std::vector<std::vector<int64_t>>(batch_size, {1}));
        (void)runner.decode(std::vector<int64_t>(batch_size, 1),
                            std::vector<int64_t>(batch_size, max_seq_len > 1 ? 1 : 0));
        runner.reset();
        LOG(INFO) << "Decode graph ready: batch=" << batch_size
                  << ", context_len=" << max_seq_len
                  << ", captures=" << runner.capture_count();
      }
      TORCH_CHECK(runner.capture_count() == max_batch_size,
                  "Startup must capture every configured decode batch");
    }
    else {
      (void)runner.prefill({1});
      if (max_seq_len > 1) {
        (void)runner.decode(1, 1);
      }
      runner.reset();
    }
#if USE_NPU
    torch::npu::synchronize();
#elif USE_GPU
    torch::cuda::synchronize();
#endif
    ready.set_value();
    while (true) {
      std::vector<std::shared_ptr<Job>> jobs;
      {
        std::unique_lock<std::mutex> lock(_mutex);
        _condition.wait(lock, [this] { return _stopping || !_jobs.empty(); });
        if (_jobs.empty()) {
          break;
        }
        jobs.push_back(_jobs.front());
        _jobs.pop();
        if (jobs.front()->type == Job::Type::Generate) {
          // Take only requests already queued. Profiling commands are FIFO barriers.
          while (jobs.size() < static_cast<size_t>(max_batch_size) &&
                 !_jobs.empty() &&
                 _jobs.front()->type == Job::Type::Generate) {
            jobs.push_back(_jobs.front());
            _jobs.pop();
          }
          _stats.waiting -= jobs.size();
          _stats.running += jobs.size();
          _stats.kv_tokens = 0;
        }
      }
      const auto& job = jobs.front();
      Result result;
      std::exception_ptr error;
      try {
        if (jobs.front()->type == Job::Type::Generate) {
          generate(runner, tokenizer, std::move(jobs));
          continue;
        }
        else {
#if USE_NPU
          if (profile_dir.empty()) {
            throw std::invalid_argument("Profiling is disabled; set --profile_dir");
          }
          const bool start = job->type == Job::Type::StartProfile;
          if (start == profiling) {
            throw std::invalid_argument(start ? "Profiling is already active" : "Profiling is not active");
          }
          torch::npu::synchronize();
          if (start && !profile_config) {
            profile_config = init_profile(profile_dir, session_dir, preserve_profile_sigint);
          }
          aclError ret;
          if (start) {
            if (preserve_profile_sigint) {
              struct sigaction saved{};
              TORCH_CHECK(sigaction(SIGINT, nullptr, &saved) == 0, "Cannot save SIGINT handler");
              ret = aclprofStart(profile_config);
              TORCH_CHECK(sigaction(SIGINT, &saved, nullptr) == 0, "Cannot restore SIGINT handler");
            }
            else {
              ret = aclprofStart(profile_config);
            }
          }
          else {
            ret = aclprofStop(profile_config);
          }
          TORCH_CHECK(ret == ACL_SUCCESS, start ? "aclprofStart failed: " : "aclprofStop failed: ", ret);
          profiling = start;
          if (!start) {
            const auto destroy_ret = aclprofDestroyConfig(profile_config);
            profile_config = nullptr;
            const auto finalize_ret = aclprofFinalize();
            TORCH_CHECK(destroy_ret == ACL_SUCCESS, "aclprofDestroyConfig failed: ", destroy_ret);
            TORCH_CHECK(finalize_ret == ACL_SUCCESS, "aclprofFinalize failed: ", finalize_ret);
          }
          result.profile_dir = start ? profile_dir : session_dir;
#else
          throw std::invalid_argument("Profiling requires an NPU build");
#endif
        }
      }
      catch (...) {
        error = std::current_exception();
      }
      try {
        job->on_done(result, error);
      }
      catch (const std::exception& callback_error) {
        LOG(ERROR) << "Engine completion callback: " << callback_error.what();
      }
      catch (...) {
        LOG(ERROR) << "Engine completion callback: unknown exception";
      }
    }
  }
  catch (...) {
    ready.set_exception(std::current_exception());
  }
#if USE_NPU
  if (profile_config) {
    if (profiling) {
      const auto ret = aclprofStop(profile_config);
      if (ret != ACL_SUCCESS) {
        LOG(ERROR) << "aclprofStop failed: " << ret;
      }
    }
    const auto ret = aclprofDestroyConfig(profile_config);
    if (ret != ACL_SUCCESS) {
      LOG(ERROR) << "aclprofDestroyConfig failed: " << ret;
    }
    const auto finalize_ret = aclprofFinalize();
    if (finalize_ret != ACL_SUCCESS) {
      LOG(ERROR) << "aclprofFinalize failed: " << finalize_ret;
    }
  }
  if (initialized) {
    try {
      torch_npu::finalize_npu();
    }
    catch (const std::exception& error) {
      LOG(ERROR) << "NPU shutdown: " << error.what();
    }
  }
#endif
}

void Engine::generate(
  Runner& runner,
  QwenToken& tokenizer,
  std::vector<std::shared_ptr<Job>> jobs
  ) {
  auto complete_callback = [this](
    const std::shared_ptr<Job>& job,
    const Result& result,
    std::exception_ptr error
    ) {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      --_stats.running;
      if (_stats.running == 0) {
        _stats.kv_tokens = 0;
      }
      _stats.had_request = true;
    }
    try {
      job->on_done(result, error);
    }
    catch (const std::exception& callback_error) {
      LOG(ERROR) << "Engine completion callback: " << callback_error.what();
    }
    catch (...) {
      LOG(ERROR) << "Engine completion callback: unknown exception";
    }
  };

  struct Row {
    std::shared_ptr<Job> job;
    Result result;
    std::string pending;
    bool finished = false;
  };
  std::vector<Row> rows;
  std::vector<std::vector<int64_t>> prompts;
  rows.reserve(jobs.size());
  prompts.reserve(jobs.size());
  for (const auto& job : jobs) {
    try {
      auto ids = std::move(job->prompt_ids);
      Row row;
      row.job = job;
      row.result.prompt_tokens = ids.size();
      row.result.finish_reason = "length";
      prompts.push_back(std::move(ids));
      rows.push_back(std::move(row));
    }
    catch (...) {
      complete_callback(job, Result{}, std::current_exception());
    }
  }
  jobs.clear();
  if (rows.empty()) {
    return;
  }
  try {
    runner.reset();
    auto logits = runner.prefill(prompts);
    bool first_step = true;
    while (true) {
      // One device-to-host synchronization for the whole batch.
      auto sampled = torch::argmax(logits, -1).to(torch::kCPU).contiguous().view({-1});
      const auto* sampled_ids = sampled.data_ptr<int64_t>();
      std::vector<int64_t> tokens(rows.size(), 0);
      std::vector<int64_t> positions(rows.size(), 0);
      size_t active = 0;
      uint64_t generated = 0;
      uint64_t prompt_tokens = 0;
      int64_t kv_tokens = 0;
      for (size_t b = 0; b < rows.size(); ++b) {
        auto& row = rows[b];
        if (row.finished) {
          continue;
        }
        const int64_t token = sampled_ids[b];
        ++row.result.completion_tokens;
        ++generated;
        if (first_step) {
          prompt_tokens += row.result.prompt_tokens;
        }
        std::exception_ptr error;
        try {
          if (!row.job->request.ignore_eos && (token == 151643 || token == 151645)) {
            row.result.finish_reason = "stop";
            row.finished = true;
          }
          else {
            row.pending += tokenizer.decode({static_cast<size_t>(token)});
            auto text = take_text(row.pending, false);
            row.result.text += text;
            if (!text.empty() && row.job->on_token && !row.job->on_token(text)) {
              row.result.finish_reason = "cancelled";
              row.finished = true;
            }
          }
          if (row.result.completion_tokens == row.job->request.max_tokens) {
            row.finished = true;
          }
          if (row.finished) {
            if (row.result.finish_reason != "cancelled") {
              auto text = take_text(row.pending, true);
              row.result.text += text;
              if (!text.empty() && row.job->on_token && !row.job->on_token(text)) {
                row.result.finish_reason = "cancelled";
              }
            }
          }
          else {
            tokens[b] = token;
            // Each row overwrites its padding starting at its true prompt length.
            positions[b] = row.result.prompt_tokens + row.result.completion_tokens - 1;
            kv_tokens += positions[b];
            ++active;
          }
        }
        catch (...) {
          row.finished = true;
          error = std::current_exception();
        }
        if (row.finished) {
          complete_callback(row.job, row.result, error);
          row.job.reset();
        }
      }
      {
        std::lock_guard<std::mutex> lock(_mutex);
        _stats.prompt_tokens += prompt_tokens;
        _stats.generation_tokens += generated;
        _stats.kv_tokens = kv_tokens;
        _stats.had_request = true;
      }
      if (active == 0) {
        break;
      }
      first_step = false;
      // Finished rows stay in this fixed batch as dummy rows; no slot refill.
      logits = runner.decode(tokens, positions);
    }
  }
  catch (...) {
    auto error = std::current_exception();
    for (auto& row : rows) {
      if (!row.finished) {
        row.finished = true;
        complete_callback(row.job, row.result, error);
        row.job.reset();
      }
    }
  }
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
