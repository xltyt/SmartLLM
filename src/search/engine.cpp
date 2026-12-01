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
  const std::string& profile_dir
  ) {
  std::promise<void> ready;
  auto initialized = ready.get_future();
  _thread = std::thread(
    &Engine::run,
    this,
    model_path,
    device,
    max_seq_len,
    decode_graph,
    profile_dir,
    std::move(ready)
    );
  try {
    initialized.get();
    _stats_thread = std::thread(&Engine::log_stats, this, max_seq_len);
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

void Engine::submit(const std::shared_ptr<Job>& job) {
  if (!job->on_done) {
    throw std::invalid_argument("Completion callback is required");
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

void Engine::log_stats(int max_seq_len) {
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
                << "Active KV: " << stats.kv_tokens << "/" << max_seq_len << " tokens ("
                << 100.0 * stats.kv_tokens / max_seq_len << "%)";
    }
    lock.lock();
  }
}

void Engine::run(
  std::string model_path,
  std::string device,
  int max_seq_len,
  bool decode_graph,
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
    // These objects are destroyed on the inference thread before NPU finalization.
    Runner runner(model_path, torch::Device(device), dtype, max_seq_len, decode_graph);
    QwenToken tokenizer(model_path);
    (void)runner.prefill({1});
    if (max_seq_len > 1) {
      (void)runner.decode(1, 1);
    }
    runner.reset();
#if USE_NPU
    torch::npu::synchronize();
#elif USE_GPU
    torch::cuda::synchronize();
#endif
    ready.set_value();
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(_mutex);
        _condition.wait(lock, [this] { return _stopping || !_jobs.empty(); });
        if (_jobs.empty()) {
          break;
        }
        job = _jobs.front();
        _jobs.pop();
        if (job->type == Job::Type::Generate) {
          --_stats.waiting;
          ++_stats.running;
          _stats.kv_tokens = 0;
        }
      }
      Result result;
      std::exception_ptr error;
      try {
        if (job->type == Job::Type::Generate) {
          result = generate(runner, tokenizer, *job);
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
      if (job->type == Job::Type::Generate) {
        std::lock_guard<std::mutex> lock(_mutex);
        --_stats.running;
        _stats.kv_tokens = 0;
        _stats.had_request = true;
      }
      // Response handling must not terminate inference or complete a job twice.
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

Engine::Result Engine::generate(
  Runner& runner,
  QwenToken& tokenizer,
  const Job& job
  ) {
  const auto& request = job.request;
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
  if (ids.empty() || ids.size() > static_cast<size_t>(runner.capacity()) ||
      request.max_tokens - 1 > runner.capacity() - static_cast<int64_t>(ids.size())) {
    throw std::invalid_argument("prompt and max_tokens exceed max_seq_len, or prompt is empty");
  }
  runner.reset();
  Result result;
  result.prompt_tokens = ids.size();
  result.finish_reason = "length";
  std::vector<int64_t> input(ids.begin(), ids.end());
  auto logits = runner.prefill(input);
  std::string pending;
  for (int step = 0; step < request.max_tokens; ++step) {
    int64_t token = torch::argmax(logits.reshape({-1})).item<int64_t>();
    ++result.completion_tokens;
    {
      std::lock_guard<std::mutex> lock(_mutex);
      if (step == 0) {
        _stats.prompt_tokens += ids.size();
      }
      ++_stats.generation_tokens;
      // argmax().item() above has waited for this token's model computation.
      _stats.kv_tokens = ids.size() + step;
    }
    if (!request.ignore_eos && (token == 151643 || token == 151645)) {
      result.finish_reason = "stop";
      break;
    }
    pending += tokenizer.decode({static_cast<size_t>(token)});
    auto text = take_text(pending, false);
    result.text += text;
    if (!text.empty() && job.on_token && !job.on_token(text)) {
      result.finish_reason = "cancelled";
      return result;
    }
    if (step + 1 < request.max_tokens) {
      logits = runner.decode(token, ids.size() + step);
    }
  }
  auto text = take_text(pending, true);
  result.text += text;
  if (!text.empty() && job.on_token && !job.on_token(text)) {
    result.finish_reason = "cancelled";
  }
  return result;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
