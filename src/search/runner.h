#ifndef _RUNNER_H
#define _RUNNER_H

#include <memory>
#include <initializer_list>
#include <string>
#include <vector>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include "model/model.h"
#include "kv_cache.h"
#include "graph.h"

// Fixed KV slots, serialized calls on one execution stream. The caller initializes
// the device runtime before construction and finalizes it after destruction.
// Default calls return logits. Token mode performs greedy sampling on device;
// graph decode includes argmax in capture. The generation loop stays with Engine.
class Runner {
public:
  Runner(
    const std::string& model_path,
    torch::Device device,
    torch::Dtype dtype,
    int max_seq_len = 2048,
    bool decode_graph = false,
    int max_batch_size = 1,
    const std::vector<int>& tp_devices = {},
    int load_threads = 1,
    bool return_token_ids = false
    );
  ~Runner();
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;

  // Outputs: logits [B,1,V] by default, or int64 token IDs [B,1] in token mode.
  // Start a prompt at position zero, keeping only the last token's output.
  torch::Tensor prefill(const std::vector<int64_t>& input_ids);
  torch::Tensor decode(int64_t token_id, int64_t position);
  // Rows may have different prompt lengths.
  torch::Tensor prefill(const std::vector<std::vector<int64_t>>& input_ids);
  torch::Tensor prefill(std::initializer_list<int64_t> input_ids) {
    return prefill(std::vector<int64_t>(input_ids));
  }
  // Each row uses its own KV position. Graphs are captured once per batch size.
  torch::Tensor decode(
    const std::vector<int64_t>& token_ids,
    const std::vector<int64_t>& positions
    );
  // Prefill consecutive free slots; other slots and captured graphs stay intact.
  torch::Tensor prefill_slots(const std::vector<std::vector<int64_t>>& input_ids,
                              int64_t first_slot);
  // Decode the prefix through the highest occupied slot. Holes use dummy inputs.
  torch::Tensor decode_slots(const std::vector<int64_t>& token_ids,
                             const std::vector<int64_t>& positions);
  // Reset all slots only when no requests are active. Keeps captured graphs.
  void reset();

  bool graph_enabled() const;
  int64_t capture_count() const;
  int64_t replay_count() const;

private:
  using WeightLoader = std::function<void(const WeightTarget&)>;
  // Each rank creates its model/KV and runs inference on its persistent thread.
  Runner(
    const std::string& model_path,
    torch::Device device,
    torch::Dtype dtype,
    int max_seq_len,
    bool decode_graph,
    int max_batch_size,
    c10::intrusive_ptr<c10d::Backend> tp,
    const WeightLoader& load_weights,
    int load_threads,
    bool return_token_ids
    );
  void initialize(
    const std::string& model_path,
    torch::Device device,
    torch::Dtype dtype,
    int max_seq_len,
    bool decode_graph,
    int max_batch_size,
    c10::intrusive_ptr<c10d::Backend> tp,
    const WeightLoader& load_weights = {},
    int load_threads = 1,
    bool return_token_ids = false
    );
  void start_tp_workers(
    const std::string& model_path,
    torch::Dtype dtype,
    int max_seq_len,
    int max_batch_size,
    const std::vector<int>& devices,
    int load_threads,
    bool decode_graph,
    bool return_token_ids
    );
  void stop_tp_workers();
  torch::Tensor run_tp(std::function<torch::Tensor(Runner&)> work);
  
  torch::Tensor select_output(torch::Tensor logits) const;
  bool _return_token_ids = false;
  bool _return_output = true;
  bool _eager_decode = false;
  int64_t _vocab_size;
  int _max_seq_len;
  int _max_batch_size;
  int64_t _batch_size = 1;
  // Destruction order: graph first, then model, then KV cache.
  std::unique_ptr<KVCache> _kv_cache;
  std::unique_ptr<LanguageModel> _model;
  torch::Tensor _decode_token;
  torch::Tensor _decode_position;
  // Each graph keeps fixed IO and shares the same preallocated KV storage.
  std::vector<std::unique_ptr<DecodeGraph>> _decode_graphs;
  std::mutex _tp_mutex;
  std::condition_variable _tp_condition;
  std::vector<std::thread> _tp_workers;
  bool _tp_graph_enabled = false;
  // Rank 0 reports logical captures/replays; other ranks run the same commands.
  int64_t _tp_captures = 0;
  int64_t _tp_replays = 0;
  std::function<torch::Tensor(Runner&)> _tp_task;
  torch::Tensor _tp_result;
  std::exception_ptr _tp_error;
  size_t _tp_generation = 0;
  size_t _tp_pending = 0;
  bool _tp_stopping = false;
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
