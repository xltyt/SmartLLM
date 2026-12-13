#include "engine.h"
#include "runner.h"
#include <timer.h>
#include <algorithm>
#include <stdexcept>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <set>
#if USE_NPU
#include <torch_npu/torch_npu.h>
#include <acl/acl.h>
#include <acl/acl_prof.h>
#include <csignal>
#elif USE_GPU || USE_HIP
#include <torch/cuda.h>
#endif
#if USE_HIP
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/profiler_kineto.h>
#endif
#if USE_NPU || USE_HIP
#include <filesystem>
#endif
#include <string_utils.h>
#include "token/qwen_token.h"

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
  bool preserve_sigint,
  const std::vector<int>& tp_devices
  ) {
  std::filesystem::create_directories(profile_dir);
  // Each collection owns a directory, so export cannot touch earlier sessions.
  auto pattern = (std::filesystem::absolute(profile_dir) / "session-XXXXXX").string();
  TORCH_CHECK(mkdtemp(&pattern[0]) != nullptr, "Cannot create profiling session directory");
  session_dir = pattern;
  std::vector<uint32_t> devices(tp_devices.begin(), tp_devices.end());
  aclError ret;
  if (devices.empty()) {
    int32_t device_id = 0;
    ret = aclrtGetDevice(&device_id);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclrtGetDevice failed: ", ret);
    devices.push_back(static_cast<uint32_t>(device_id));
  }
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
  uint64_t data_types =
    ACL_PROF_ACL_API |
    ACL_PROF_TASK_TIME |
    ACL_PROF_RUNTIME_API |
    ACL_PROF_AICPU |
    ACL_PROF_TRAINING_TRACE;
  if (!tp_devices.empty()) {
    data_types |= ACL_PROF_HCCL_TRACE;
  }
  auto* config = aclprofCreateConfig(
    devices.data(),
    static_cast<uint32_t>(devices.size()),
    ACL_AICORE_NONE,
    nullptr,
    data_types
    );
  if (!config) {
    aclprofFinalize();
    TORCH_CHECK(false, "aclprofCreateConfig failed");
  }
  for (size_t rank = 0; rank < tp_devices.size(); ++rank) {
    LOG(INFO) << "Profiling TP rank=" << rank << " device=" << tp_devices[rank] << " session=" << session_dir;
  }
  return config;
}

#endif

#if USE_HIP
namespace {
// The Engine control queue serializes profiling with all inference work.
// Global CPU callbacks include the persistent TP threads, not just Engine.
class HipProfiler {
public:
  HipProfiler(const std::string& directory, std::vector<int> devices) :
      _directory(directory), _devices(std::move(devices)) {}

  ~HipProfiler() {
    if (_active) {
      try { stop(); }
      catch (const std::exception& error) {
        LOG(ERROR) << "HIP profiling shutdown: " << error.what();
      }
    }
  }

  std::string start() {
    if (_directory.empty()) throw std::invalid_argument("Profiling is disabled; set --profile_dir");
    if (_active) throw std::invalid_argument("Profiling is already active");
    synchronize();
    std::filesystem::create_directories(_directory);
    auto pattern = (std::filesystem::absolute(_directory) / "session-XXXXXX").string();
    TORCH_CHECK(mkdtemp(pattern.data()) != nullptr, "Cannot create profiling session directory");
    _session = pattern;
    using namespace torch::profiler::impl;
    ExperimentalConfig experimental;
    experimental.profile_all_threads = true;
    const ProfilerConfig config(ProfilerState::KINETO, false, false, false, false, false, experimental);
    const std::set<ActivityType> activities{ActivityType::CPU, ActivityType::CUDA};
    torch::autograd::profiler::prepareProfiler(config, activities);
    torch::autograd::profiler::enableProfiler(config, activities);
    _active = true;
    LOG(INFO) << "HIP profiling started: " << _session;
    return _directory;
  }

  std::string stop() {
    if (_directory.empty()) throw std::invalid_argument("Profiling is disabled; set --profile_dir");
    if (!_active) throw std::invalid_argument("Profiling is not active");
    synchronize();
    auto trace = torch::autograd::profiler::disableProfiler();
    _active = false;
    TORCH_CHECK(trace, "HIP profiler returned no trace");
    trace->save(_session + "/trace.json");
    LOG(INFO) << "HIP profiling saved: " << _session << "/trace.json";
    return _session;
  }

private:
  void synchronize() const {
    for (int id : _devices) torch::cuda::synchronize(id);
  }
  std::string _directory;
  std::vector<int> _devices;
  std::string _session;
  bool _active = false;
};
}  // namespace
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
  int tokenizer_slots,
  const std::string& tp_devices,
  int load_threads
  ) : 
  _max_seq_len(max_seq_len) {

  if (max_batch_size <= 0) {
    throw std::invalid_argument("max_batch_size must be positive");
  }
  if (load_threads <= 0) {
    throw std::invalid_argument("load_threads must be positive");
  }
  std::vector<int> devices;
  std::string primary_device = device;
  if (!tp_devices.empty()) {
#if USE_NPU || USE_HIP
    std::set<int> ids;
    mycommon::str_split_int(tp_devices, ",", ids);
    if (ids.size() < 2 || *ids.begin() < 0) {
      throw std::invalid_argument("TP requires at least two nonnegative device IDs");
    }
    devices.assign(ids.begin(), ids.end());
#if USE_NPU
    primary_device = "npu:" + std::to_string(devices.front());
    LOG(INFO) << "Engine::Engine NPU[" << std::to_string(devices.front()) << "]";
#else
    primary_device = "cuda:" + std::to_string(devices.front());
    LOG(INFO) << "Engine::Engine HIP TP devices=" << tp_devices;
#endif
#else
    throw std::invalid_argument("Threaded TP requires an NPU or HIP build");
#endif
  }
  _tokenizer = std::make_unique<QwenToken>(model_path, tokenizer_slots);
  std::promise<void> ready;
  auto initialized = ready.get_future();
  _thread = std::thread(
    &Engine::run,
    this,
    model_path,
    primary_device,
    max_seq_len,
    decode_graph,
    max_batch_size,
    profile_dir,
    std::move(devices),
    load_threads,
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
  if (ids.empty() ||
      ids.size() > static_cast<size_t>(capacity) ||
      request.max_tokens - 1 > capacity - static_cast<int64_t>(ids.size())
      ) {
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
    _prefill.push(job);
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
  const std::string& model_path,
  const std::string& device,
  int max_seq_len,
  bool decode_graph,
  int max_batch_size,
  const std::string& profile_dir,
  const std::vector<int>& tp_devices,
  int load_threads,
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
#if USE_HIP
    // The inference thread owns the HIP device/stream state for Runner's lifetime.
    c10::DeviceGuard device_guard{torch::Device(device)};
#endif
#if USE_NPU
    if (decode_graph && setenv("TASK_QUEUE_ENABLE", "1", 1) != 0) {
      throw std::runtime_error("Cannot configure NPU queue mode");
    }
    torch_npu::init_npu(device);
    initialized = true;
    // Profiling must be initialized before model loading and graph capture.
    if (!profile_dir.empty()) {
      preserve_profile_sigint = needs_profile_signal_workaround();
      profile_config = init_profile(profile_dir, session_dir, preserve_profile_sigint, tp_devices);
    }
    const auto dtype = torch::kBFloat16;
#else
#if !USE_HIP
    if (!profile_dir.empty()) {
      throw std::invalid_argument("Profiling requires an NPU build");
    }
#endif
#if USE_HIP
    const auto dtype = torch::kBFloat16;
    HipProfiler hip_profiler(profile_dir, tp_devices.empty()
        ? std::vector<int>{torch::Device(device).index()} : tp_devices);
#else
    const auto dtype = torch::kHalf;
#endif
#endif
    // Runner is destroyed on the inference thread before NPU finalization.
    Runner runner(model_path, torch::Device(device), dtype, max_seq_len, decode_graph, max_batch_size, tp_devices, load_threads, /*return_token_ids=*/true);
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
#elif USE_GPU || USE_HIP
    torch::cuda::synchronize();
#endif
    ready.set_value();
    while (true) {
      std::vector<std::shared_ptr<Job>> prefill_jobs;
      std::shared_ptr<Job> control_job;
      {
        std::unique_lock<std::mutex> lock(_mutex);
        _condition.wait(lock, [this] {
          return _stopping || !_prefill.empty() || !_decode.empty();
        });
        if (_prefill.empty() && _decode.empty()) {
          break;
        }
        if (!_prefill.empty() && _prefill.front()->type != Job::Type::Generate) {
          // A control command waits for decode to drain and blocks later jobs.
          if (_decode.empty()) {
            control_job = _prefill.front();
            _prefill.pop();
          }
        }
        else {
          while (prefill_jobs.size() + _decode.size() < static_cast<size_t>(max_batch_size) &&
                 !_prefill.empty() && _prefill.front()->type == Job::Type::Generate) {
            prefill_jobs.push_back(_prefill.front());
            _prefill.pop();
          }
          _stats.waiting -= prefill_jobs.size();
          _stats.running += prefill_jobs.size();
        }
      }
      if (!control_job) {
        generate(runner, tokenizer, max_batch_size, std::move(prefill_jobs));
        continue;
      }
      const auto& job = control_job;
      Result result;
      std::exception_ptr error;
      try {
#if USE_NPU
        if (profile_dir.empty()) {
          throw std::invalid_argument("Profiling is disabled; set --profile_dir");
        }
        const bool start = job->type == Job::Type::StartProfile;
        if (start == profiling) {
          throw std::invalid_argument(start ? "Profiling is already active" : "Profiling is not active");
        }
        if (tp_devices.empty()) {
          torch::npu::synchronize();
        }
        else {
          for (int id : tp_devices) {
            torch::npu::synchronize(id);
          }
        }
        if (start && !profile_config) {
          profile_config = init_profile(profile_dir, session_dir, preserve_profile_sigint, tp_devices);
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
#elif USE_HIP
        result.profile_dir = job->type == Job::Type::StartProfile
            ? hip_profiler.start() : hip_profiler.stop();
#else
        throw std::invalid_argument("Profiling requires an NPU build");
#endif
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
  int max_batch_size,
  std::vector<std::shared_ptr<Job>> prefill_jobs
  ) {
  uint64_t generated = 0;
  uint64_t prompt_tokens = 0;
  auto complete = [this](const std::shared_ptr<Job>& job, std::exception_ptr error) {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      --_stats.running;
      if (_stats.running == 0) {
        _stats.kv_tokens = 0;
      }
      _stats.had_request = true;
    }
    try {
      job->on_done(job->result, error);
    }
    catch (const std::exception& callback_error) {
      LOG(ERROR) << "Engine completion callback: " << callback_error.what();
    }
    catch (...) {
      LOG(ERROR) << "Engine completion callback: unknown exception";
    }
  };

  // A surviving request keeps its last token and position for the next decode.
  auto process_token = [&](const std::shared_ptr<Job>& job, int64_t token) {
    ++job->result.completion_tokens;
    ++generated;
    bool finished = false;
    std::exception_ptr error;
    try {
      if (!job->request.ignore_eos && (token == 151643 || token == 151645)) {
        job->result.finish_reason = "stop";
        finished = true;
      }
      else {
        job->pending += tokenizer.decode({static_cast<size_t>(token)});
        auto text = take_text(job->pending, false);
        job->result.text += text;
        if (!text.empty() && job->on_token && !job->on_token(text)) {
          job->result.finish_reason = "cancelled";
          finished = true;
        }
      }
      if (job->result.completion_tokens == job->request.max_tokens) {
        finished = true;
      }
      if (finished) {
        if (job->result.finish_reason != "cancelled") {
          auto text = take_text(job->pending, true);
          job->result.text += text;
          if (!text.empty() && job->on_token && !job->on_token(text)) {
            job->result.finish_reason = "cancelled";
          }
        }
      }
      else {
        job->token = token;
        job->position = job->result.prompt_tokens + job->result.completion_tokens - 1;
      }
    }
    catch (...) {
      finished = true;
      error = std::current_exception();
    }
    if (finished) {
      complete(job, error);
    }
    return !finished;
  };

  try {
    if (!prefill_jobs.empty()) {
      // Assign free KV slots to this prefill batch, preserving every decode slot.
      std::vector<bool> occupied(max_batch_size, false);
      for (const auto& job : _decode) {
        occupied[job->slot_id] = true;
      }
      size_t slot = 0;
      for (const auto& job : prefill_jobs) {
        while (slot < occupied.size() && occupied[slot]) {
          ++slot;
        }
        TORCH_CHECK(slot < occupied.size(), "No free KV slot for admitted request");
        job->slot_id = slot;
        occupied[slot++] = true;
        job->result.prompt_tokens = job->prompt_ids.size();
        job->result.finish_reason = "length";
      }

      // Prefill new jobs. Runner accepts contiguous KV ranges, so split at gaps.
      for (size_t first = 0; first < prefill_jobs.size();) {
        size_t end = first + 1;
        while (end < prefill_jobs.size() &&
               prefill_jobs[end]->slot_id == prefill_jobs[end - 1]->slot_id + 1) {
          ++end;
        }
        try {
          std::vector<std::vector<int64_t>> inputs;
          inputs.reserve(end - first);
          for (size_t i = first; i < end; ++i) {
            inputs.push_back(std::move(prefill_jobs[i]->prompt_ids));
          }
          auto tokens = runner.prefill_slots(inputs, prefill_jobs[first]->slot_id);
          auto sampled = tokens.to(torch::kCPU).contiguous().view({-1});
          const auto* ids = sampled.data_ptr<int64_t>();
          for (size_t i = first; i < end; ++i) {
            const auto& job = prefill_jobs[i];
            prompt_tokens += job->result.prompt_tokens;
            if (process_token(job, ids[i - first])) {
              _decode.push_back(job);
            }
            // Ownership transfers to decode, or the request has already finished.
            prefill_jobs[i].reset();
          }
        }
        catch (...) {
          auto error = std::current_exception();
          for (size_t i = first; i < end; ++i) {
            if (prefill_jobs[i]) {
              complete(prefill_jobs[i], error);
              prefill_jobs[i].reset();
            }
          }
        }
        first = end;
      }
      prefill_jobs.clear();
    }

    // Decode each active job once. Queue order is independent of KV slot order.
    if (!_decode.empty()) {
      size_t batch_size = 0;
      for (const auto& job : _decode) {
        batch_size = std::max(batch_size, static_cast<size_t>(job->slot_id + 1));
      }
      std::vector<int64_t> tokens(batch_size, 0);
      std::vector<int64_t> positions(batch_size, 0);
      for (const auto& job : _decode) {
        tokens[job->slot_id] = job->token;
        positions[job->slot_id] = job->position;
      }
      auto token_ids = runner.decode_slots(tokens, positions);
      auto sampled = token_ids.to(torch::kCPU).contiguous().view({-1});
      const auto* ids = sampled.data_ptr<int64_t>();
      for (auto it = _decode.begin(); it != _decode.end();) {
        if (process_token(*it, ids[(*it)->slot_id])) {
          ++it;
        }
        else {
          it = _decode.erase(it);
        }
      }
    }
  }
  catch (...) {
    auto error = std::current_exception();
    for (const auto& job : prefill_jobs) {
      if (job) {
        complete(job, error);
      }
    }
    for (const auto& job : _decode) {
      complete(job, error);
    }
    _decode.clear();
  }

  int64_t kv_tokens = 0;
  for (const auto& job : _decode) {
    kv_tokens += job->position;
  }
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _stats.prompt_tokens += prompt_tokens;
    _stats.generation_tokens += generated;
    _stats.kv_tokens = kv_tokens;
    _stats.had_request = true;
  }
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
