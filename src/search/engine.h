#ifndef _ENGINE_H
#define _ENGINE_H

#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <functional>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

class Runner;
class QwenToken;

class Engine {
public:
  struct Request {
    std::string prompt;
    int max_tokens = 128;
    bool ignore_eos = false;
  };
  struct Result {
    std::string text;
    std::string finish_reason;
    std::string profile_dir;
    int prompt_tokens = 0;
    int completion_tokens = 0;
  };
  // Return false when the consumer disconnects, to stop generation.
  using TokenCallback = std::function<bool(const std::string&)>;
  // Generation callbacks run on the output thread. Control callbacks run on
  // the inference thread. Each accepted job completes once.
  // Callbacks may run before submission returns and must not block on other jobs.
  using CompletionCallback = std::function<void(const Result&, std::exception_ptr)>;

  Engine(
    const std::string& model_path,
    const std::string& device,
    int max_seq_len,
    bool decode_graph,
    int max_batch_size = 1,
    const std::string& profile_dir = "",
    int tokenizer_slots = 128,
    const std::string& tp_devices = "",
    int load_threads = 1
    );
  ~Engine();
  // Prompt preparation may throw before enqueue; accepted jobs complete via on_done.
  void generate(const Request& request, CompletionCallback on_done, TokenCallback on_token = {});
  void start_profile(CompletionCallback on_done);
  void stop_profile(CompletionCallback on_done);

private:
  struct Job {
    enum class Type {
      Generate,
      StartProfile,
      StopProfile
    };
    Type type = Type::Generate;
    Request request;
    std::vector<int64_t> prompt_ids;
    TokenCallback on_token;
    CompletionCallback on_done;
    // Only the inference thread updates the slot and next model input.
    int slot_id = -1;
    int64_t token = 0;
    int64_t position = 0;
    int generated = 0;
    // After admission, only the output thread updates the response.
    Result result;
    std::string pending;
    std::atomic<bool> finished{false};
  };
  struct Output {
    std::shared_ptr<Job> job;
    int64_t token;
    bool eos;
    std::exception_ptr error;
  };
  void enqueue_output(Output output);
  void run_output();
  void emit_output(Output output);
  void submit(const std::shared_ptr<Job>& job);
  void log_stats(int64_t kv_capacity);
  void generate(
    Runner& runner,
    QwenToken& tokenizer,
    int max_batch_size,
    std::vector<std::shared_ptr<Job>> prefill_jobs
    );
  void run(
    const std::string& model_path,
    const std::string& device,
    int max_seq_len,
    bool decode_graph,
    int max_batch_size,
    const std::string& profile_dir,
    const std::vector<int>& tp_devices,
    int load_threads,
    std::promise<void> ready
    );

  // Guarded by _mutex. Token counters cover the current logging interval.
  struct Stats {
    uint64_t prompt_tokens = 0;
    uint64_t generation_tokens = 0;
    size_t running = 0;
    size_t waiting = 0;
    int64_t kv_tokens = 0;
    bool had_request = false;
  };
  const int _max_seq_len;
  std::unique_ptr<QwenToken> _tokenizer;
  Stats _stats;
  std::mutex _mutex;
  std::condition_variable _condition;
  std::condition_variable _stats_condition;
  // Submitted jobs, guarded by _mutex. Profiling commands are FIFO barriers.
  std::queue<std::shared_ptr<Job>> _prefill;
  // Inference thread only: requests whose prefill has completed.
  std::deque<std::shared_ptr<Job>> _decode;
  // Guarded by _mutex. The front remains queued until its callbacks finish.
  const size_t _output_capacity;
  std::queue<Output> _outputs;
  std::condition_variable _output_condition;
  bool _output_stopping = false;
  std::thread _output_thread;
  bool _stopping = false;
  std::thread _thread;
  std::thread _stats_thread;
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
