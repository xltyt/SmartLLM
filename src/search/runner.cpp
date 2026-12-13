#include "runner.h"
#include "utils/model_utils.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <set>
#include <algorithm>
#if USE_NPU
#include <torch_npu/torch_npu.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/distributed/ProcessGroupHCCL.hpp>
#endif
#if USE_HIP
#include <c10/core/DeviceGuard.h>
#include <torch/cuda.h>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#endif
#if USE_NPU || USE_HIP
#include <torch/csrc/distributed/c10d/HashStore.hpp>

namespace {
void synchronize_tp_device(int device) {
#if USE_NPU
  torch::npu::synchronize(device);
#else
  torch::cuda::synchronize(device);
#endif
}
}
#endif

Runner::Runner(
  const std::string& model_path,
  torch::Device device,
  torch::Dtype dtype,
  int max_seq_len,
  bool decode_graph,
  int max_batch_size,
  const std::vector<int>& tp_devices,
  int load_threads,
  bool return_token_ids
  ) {
  TORCH_CHECK(load_threads > 0, "load_threads must be positive");
  if (!tp_devices.empty()) {
    TORCH_CHECK(tp_devices.size() >= 2, "TP requires at least two devices");
#if USE_HIP
    TORCH_CHECK(device.is_cuda() && device.index() == tp_devices.front(),
                "TP Runner device must be the first HIP device in tp_devices");
#else
    TORCH_CHECK(device.is_privateuseone() && device.index() == tp_devices.front(), "TP Runner device must be the first NPU in tp_devices");
#endif
    std::set<int> unique;
    for (int id : tp_devices) {
      TORCH_CHECK(id >= 0 && unique.insert(id).second, "TP devices must be distinct nonnegative IDs");
#if USE_HIP
      TORCH_CHECK(id < torch::cuda::device_count(), "TP device is outside the visible HIP devices");
#endif
    }
    TORCH_CHECK(max_seq_len > 0 && max_batch_size > 0, "Runner capacity must be positive");
    std::ifstream config_file(model_path + "/config.json");
    TORCH_CHECK(config_file.is_open(), "Cannot open model config: ", model_path, "/config.json");
    const auto config = nlohmann::json::parse(config_file);
    _vocab_size = config["vocab_size"].get<int64_t>();
    _max_seq_len = max_seq_len;
    _max_batch_size = max_batch_size;
    start_tp_workers(model_path, dtype, max_seq_len, max_batch_size, tp_devices, load_threads, decode_graph, return_token_ids);
  }
  else {
    initialize(model_path, device, dtype, max_seq_len, decode_graph, max_batch_size, nullptr, {}, load_threads, return_token_ids);
  }
}

Runner::Runner(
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
  ) {
  initialize(model_path, device, dtype, max_seq_len, decode_graph, max_batch_size, tp, load_weights, load_threads, return_token_ids);
}

Runner::~Runner() {
  stop_tp_workers();
}

void Runner::initialize(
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
  ) {
  TORCH_CHECK(max_batch_size > 0, "Runner max batch size must be positive");
#if USE_HIP
  TORCH_CHECK(device.is_cuda(), "HIP Runner requires a cuda:N device in ROCm LibTorch");
#endif
#if USE_GPU
  TORCH_CHECK(max_batch_size == 1, "Batched static decode currently supports CPU and NPU only");
#endif
  _return_token_ids = return_token_ids;
  _return_output = !return_token_ids || !tp || tp->getRank() == 0;
  _max_batch_size = max_batch_size;
  TORCH_CHECK(max_seq_len > 0, "Runner max sequence length must be positive");
  TORCH_CHECK(!decode_graph || DecodeGraph::supported(),
              "Decode graph requires an NPU or HIP build");
#if !USE_HIP
  TORCH_CHECK(!decode_graph || device.is_privateuseone(), "Decode graph requires an NPU device");
#endif
  std::ifstream config_file(model_path + "/config.json");
  TORCH_CHECK(config_file.is_open(), "Cannot open model config: ", model_path, "/config.json");
  auto config = nlohmann::json::parse(config_file);
  const int tp_size = tp ? tp->getSize() : 1;
  const int kv_heads = config["num_key_value_heads"];
  TORCH_CHECK(tp_size > 0 && kv_heads > 0 && kv_heads % tp_size == 0, "KV heads must be divisible by TP size");
  
  _max_seq_len = max_seq_len;
  _vocab_size = config["vocab_size"].get<int64_t>();
  _kv_cache = std::make_unique<KVCache>(
    config["num_hidden_layers"],
    max_batch_size,
    kv_heads / tp_size,
    config["head_dim"],
    max_seq_len,
    dtype,
    device
    );
  _batch_size = 1;
  _kv_cache->set_batch_size(_batch_size);
  auto options = torch::TensorOptions().dtype(dtype).device(device);
  _model = std::make_unique<Qwen3ForCausalLM>(
    config["vocab_size"],
    config["hidden_size"],
    config["num_hidden_layers"],
    config["num_attention_heads"],
    config["num_key_value_heads"],
    config["head_dim"],
    config["intermediate_size"],
    config["rms_norm_eps"],
    _kv_cache.get(),
    options,
    tp,
    tp
    );
  WeightFilter weight_filter;
  if (tp_size > 1) {
    auto attention_filter = Qwen3Attention::weight_filter(tp->getRank(), tp_size);
    auto mlp_filter = Qwen3ForCausalLM::weight_filter(tp->getRank(), tp_size);
    weight_filter = [attention_filter, mlp_filter](const std::string& name, torch::Tensor& weight) {
      return attention_filter(name, weight) && mlp_filter(name, weight);
    };
  }
  const WeightTarget target{*_model, weight_filter};
  if (load_weights) {
    load_weights(target);
  }
  else {
    load_module_from_safetensors_dir({target}, model_path, true, load_threads);
  }
  {
    torch::NoGradGuard no_grad;
    if (config["tie_word_embeddings"]) {
      _model->lm_head->weight.copy_(_model->model->embed_tokens->weight);
    }
    for (auto& param : _model->parameters()) {
      if (!param.is_contiguous()) {
        param.data() = param.data().contiguous();
      }
    }
  }
  _model->eval();
  _model->to(device);
  _model->to(dtype);
  _model->prepare_fused_weights();
  auto input_options = torch::TensorOptions().dtype(torch::kInt64).device(device);
  _decode_token = torch::zeros({1, 1}, input_options);
  _decode_position = torch::zeros({1}, input_options);
  if (decode_graph) {
    _decode_graphs.resize(_max_batch_size);
    for (int batch_size = 1; batch_size <= _max_batch_size; ++batch_size) {
      _decode_graphs[batch_size - 1] = std::make_unique<DecodeGraph>(
        *_model,
        _max_seq_len,
        batch_size,
        !_return_token_ids ? DecodeGraph::Output::Logits : (_return_output ? DecodeGraph::Output::TokenIds : DecodeGraph::Output::Discard)
        );
    }
  }
}

// One synchronous command at a time, issued by Engine's inference thread.
// All ranks see the same inputs and collective order; only rank 0 returns output.
void Runner::start_tp_workers(
  const std::string& path,
  torch::Dtype dtype,
  int capacity,
  int batch,
  const std::vector<int>& devices,
  int load_threads,
  bool decode_graph,
  bool return_token_ids
  ) {
#if USE_NPU || USE_HIP
  _tp_graph_enabled = decode_graph;
  auto store = c10::make_intrusive<c10d::HashStore>();
  store->setTimeout(std::chrono::seconds(120));
  struct SharedWeights {
    std::vector<WeightTarget> targets;
    bool loaded = false;
  };
  auto weights = std::make_shared<SharedWeights>();
  const WeightLoader load_weights = [this, weights, path, devices, load_threads](const WeightTarget& target) {
    std::unique_lock<std::mutex> lock(_tp_mutex);
    if (_tp_error) {
      std::rethrow_exception(_tp_error);
    }
    TORCH_CHECK(!_tp_stopping, "TP weight loading interrupted");
    weights->targets.push_back(target);
    if (weights->targets.size() == devices.size()) {
      // All models exist. Read each weight once and copy it to every rank.
      load_module_from_safetensors_dir(weights->targets, path, true, load_threads);
      for (int id : devices) {
        synchronize_tp_device(id);
      }
      weights->targets.clear();
      weights->loaded = true;
      _tp_condition.notify_all();
    }
    else {
      _tp_condition.wait(lock, [&] {
        return weights->loaded || _tp_error || _tp_stopping;
      });
      if (_tp_error) {
        std::rethrow_exception(_tp_error);
      }
      TORCH_CHECK(!_tp_stopping, "TP weight loading interrupted");
    }
  };
  _tp_pending = devices.size();
  try {
    for (size_t rank = 0; rank < devices.size(); ++rank) {
      _tp_workers.emplace_back([this, rank, store, path, dtype, capacity, batch, devices, load_weights, load_threads, decode_graph, return_token_ids] {
        bool ready = false;
#if USE_HIP
        c10::intrusive_ptr<c10d::ProcessGroupNCCL> group;
#endif
        try {
#if USE_NPU
          c10_npu::NPUGuard guard(devices[rank]);
#else
          c10::DeviceGuard guard(torch::Device(torch::kCUDA, devices[rank]));
#endif
          torch::NoGradGuard no_grad;
#if USE_NPU
          auto options = c10d_npu::ProcessGroupHCCL::Options::create();
          options->timeout = std::chrono::seconds(120);
          options->opTimeout = std::chrono::seconds(120);
          for (size_t i = 0; i < devices.size(); ++i) {
            options->global_ranks_in_group.push_back(i);
          }
          options->group_id = "runner_tp_threads";
          auto group = c10::make_intrusive<c10d_npu::ProcessGroupHCCL>(
            store,
            rank,
            devices.size(),
            options
            );
          const auto rank_device = torch::Device("npu:" + std::to_string(devices[rank]));
#else
          auto options = c10d::ProcessGroupNCCL::Options::create();
          options->timeout = std::chrono::seconds(120);
          group = c10::make_intrusive<c10d::ProcessGroupNCCL>(
            store, rank, devices.size(), options);
          const auto rank_device = torch::Device(torch::kCUDA, devices[rank]);
#endif
          Runner runner(
            path,
            rank_device,
            dtype,
            capacity,
            decode_graph,
            batch,
            group,
            load_weights,
            load_threads,
            return_token_ids
            );
          synchronize_tp_device(devices[rank]);
          LOG(INFO) << "TP worker ready: rank=" << rank << " device=" << devices[rank] << " thread=" << std::this_thread::get_id();
          std::unique_lock<std::mutex> lock(_tp_mutex);
          ready = true;
          --_tp_pending;
          _tp_condition.notify_all();
          size_t seen = 0;
          while (true) {
            _tp_condition.wait(lock, [&] {
              return _tp_stopping || _tp_generation != seen;
            });
            if (_tp_stopping) {
              break;
            }
            seen = _tp_generation;
            auto work = _tp_task;
            lock.unlock();
            torch::Tensor output;
            std::exception_ptr failure;
            try {
              output = work(runner);
              // Engine consumes rank 0's tensor from a different host thread.
              synchronize_tp_device(devices[rank]);
            }
            catch (...) {
              failure = std::current_exception();
            }
            lock.lock();
            if (failure && !_tp_error) {
              _tp_error = failure;
            }
            if (rank == 0) {
              _tp_result = std::move(output);
              _tp_captures = runner.capture_count();
              _tp_replays = runner.replay_count();
            }
            --_tp_pending;
            _tp_condition.notify_all();
          }
#if USE_HIP
          const bool failed = static_cast<bool>(_tp_error);
#endif
          lock.unlock();
#if USE_HIP
          if (failed) group->abort();
          // Captured RCCL work may retain communicator resources. Release the
          // graphs while the group is still alive, after all replay work ends.
          runner._decode_graphs.clear();
          if (!failed) group->shutdown();
#endif
        }
        catch (...) {
#if USE_HIP
          if (group) {
            try { group->abort(); } catch (...) {}
          }
#endif
          std::lock_guard<std::mutex> lock(_tp_mutex);
          if (!_tp_error) {
            _tp_error = std::current_exception();
          }
          if (!ready) {
            --_tp_pending;
          }
          _tp_condition.notify_all();
        }
      });
    }
    std::unique_lock<std::mutex> lock(_tp_mutex);
    _tp_condition.wait(lock, [&] { return _tp_pending == 0; });
    if (_tp_error) {
      std::rethrow_exception(_tp_error);
    }
  }
  catch (...) {
    stop_tp_workers();
    throw;
  }
#else
  TORCH_CHECK(false, "Tensor parallel Runner requires an NPU or HIP build");
#endif
}

void Runner::stop_tp_workers() {
  {
    std::lock_guard<std::mutex> lock(_tp_mutex);
    _tp_stopping = true;
  }
  _tp_condition.notify_all();
  for (auto& worker : _tp_workers) {
    worker.join();
  }
}

torch::Tensor Runner::run_tp(std::function<torch::Tensor(Runner&)> work) {
  std::unique_lock<std::mutex> lock(_tp_mutex);
  // Do not reuse a communicator after a rank failed partway through a step.
  if (_tp_error) {
    std::rethrow_exception(_tp_error);
  }
  _tp_task = std::move(work);
  _tp_pending = _tp_workers.size();
  ++_tp_generation;
  _tp_condition.notify_all();
  _tp_condition.wait(lock, [&] {
    return _tp_pending == 0;
  });
  _tp_task = {};
  if (_tp_error) {
    std::rethrow_exception(_tp_error);
  }
  return _tp_result;
}

torch::Tensor Runner::select_output(torch::Tensor logits) const {
  if (!_return_output) {
    return {};
  }
  return _return_token_ids ? torch::argmax(logits, -1) : logits;
}

torch::Tensor Runner::prefill(const std::vector<int64_t>& input_ids) {
  TORCH_CHECK(!input_ids.empty() && input_ids.size() <= static_cast<size_t>(_max_seq_len),
              "Prompt must be nonempty and fit in the KV cache");
  for (int64_t token : input_ids) {
    TORCH_CHECK(token >= 0 && token < _vocab_size, "Prompt token is outside the vocabulary");
  }
  if (!_tp_workers.empty()) {
    auto output = run_tp([&](Runner& runner) { return runner.prefill(input_ids); });
    _batch_size = 1;
    return output;
  }
  _batch_size = 1;
  _kv_cache->set_batch_size(_batch_size);
  return select_output(_model->forward(input_ids, 1, 0));
}

torch::Tensor Runner::decode(int64_t token_id, int64_t position) {
  TORCH_CHECK(_batch_size == 1, "Scalar decode requires a single-row prefill");
  TORCH_CHECK(position >= 0 && position < _max_seq_len, "Decode position exceeds KV capacity");
  TORCH_CHECK(token_id >= 0 && token_id < _vocab_size, "Decode token is outside the vocabulary");
  if (!_tp_workers.empty()) {
    return run_tp([&](Runner& runner) { return runner.decode(token_id, position); });
  }
  if (graph_enabled()) {
    return _decode_graphs[0]->forward(token_id, position);
  }
#if USE_GPU || USE_HIP
  return select_output(_model->forward({token_id}, 1, position));
#else
  _decode_token.fill_(token_id);
  _decode_position.fill_(position);
  DecodeContext context{_decode_position, _max_seq_len};
  return select_output(_model->forward_static_decode(_decode_token, context));
#endif
}

torch::Tensor Runner::prefill(const std::vector<std::vector<int64_t>>& input_ids) {
  TORCH_CHECK(!input_ids.empty() && input_ids.size() <= static_cast<size_t>(_max_batch_size),
              "Prompt batch exceeds Runner max batch size");
  if (input_ids.size() == 1) {
    return prefill(input_ids.front());
  }
  for (const auto& row : input_ids) {
    TORCH_CHECK(!row.empty() && row.size() <= static_cast<size_t>(_max_seq_len),
                "Prompt must be nonempty and fit in the KV cache");
    for (int64_t token : row) {
      TORCH_CHECK(token >= 0 && token < _vocab_size, "Prompt token is outside the vocabulary");
    }
  }
  if (!_tp_workers.empty()) {
    auto output = run_tp([&](Runner& runner) { return runner.prefill(input_ids); });
    _batch_size = input_ids.size();
    return output;
  }
  _batch_size = input_ids.size();
  _kv_cache->set_batch_size(_batch_size);
  return select_output(_model->forward(input_ids, 1, 0));
}

torch::Tensor Runner::decode(
  const std::vector<int64_t>& token_ids,
  const std::vector<int64_t>& positions
  ) {
  TORCH_CHECK(token_ids.size() == static_cast<size_t>(_batch_size) &&
              positions.size() == token_ids.size(), "Decode rows must match the active KV batch");
  if (token_ids.size() == 1) {
    return decode(token_ids.front(), positions.front());
  }
  for (size_t b = 0; b < token_ids.size(); ++b) {
    TORCH_CHECK(token_ids[b] >= 0 && token_ids[b] < _vocab_size, "Decode token is outside the vocabulary");
    TORCH_CHECK(positions[b] >= 0 && positions[b] < _max_seq_len, "Decode position exceeds KV capacity");
  }
  if (!_tp_workers.empty()) {
    return run_tp([&](Runner& runner) { return runner.decode(token_ids, positions); });
  }
  if (graph_enabled()) {
    return _decode_graphs[_batch_size - 1]->forward(token_ids, positions);
  }
  auto options = torch::TensorOptions().dtype(torch::kInt64);
  auto ids = torch::tensor(token_ids, options).view({static_cast<int64_t>(token_ids.size()), 1})
    .to(_decode_token.device());
  auto pos = torch::tensor(positions, options).to(_decode_position.device());
#if USE_HIP
  // Eager decode can attend only to the valid prefix, without a device readback.
  const int64_t context_len = *std::max_element(positions.begin(), positions.end()) + 1;
#else
  const int64_t context_len = _max_seq_len;
#endif
  return select_output(_model->forward_static_decode(ids, DecodeContext{pos, context_len}));
}


torch::Tensor Runner::prefill_slots(
  const std::vector<std::vector<int64_t>>& input_ids,
  int64_t first_slot
  ) {
  TORCH_CHECK(first_slot >= 0 && first_slot < _max_batch_size &&
              !input_ids.empty() && input_ids.size() <= static_cast<size_t>(_max_batch_size - first_slot),
              "Prefill slots exceed Runner max batch size");
  for (const auto& row : input_ids) {
    TORCH_CHECK(!row.empty() && row.size() <= static_cast<size_t>(_max_seq_len),
                "Prompt must be nonempty and fit in the KV cache");
    for (int64_t token : row) {
      TORCH_CHECK(token >= 0 && token < _vocab_size, "Prompt token is outside the vocabulary");
    }
  }
  if (!_tp_workers.empty()) {
    return run_tp([&](Runner& runner) { return runner.prefill_slots(input_ids, first_slot); });
  }
  _kv_cache->reset_slots(first_slot, input_ids.size());
  _kv_cache->set_batch_range(first_slot, input_ids.size());
  try {
    auto logits = _model->forward(input_ids, 1, 0);
    _kv_cache->set_batch_size(_batch_size);
    return select_output(logits);
  }
  catch (...) {
    _kv_cache->set_batch_size(_batch_size);
    throw;
  }
}

torch::Tensor Runner::decode_slots(
  const std::vector<int64_t>& token_ids,
  const std::vector<int64_t>& positions
  ) {
  TORCH_CHECK(!token_ids.empty() && token_ids.size() <= static_cast<size_t>(_max_batch_size) &&
              positions.size() == token_ids.size(), "Invalid decode slot count");
  for (size_t b = 0; b < token_ids.size(); ++b) {
    TORCH_CHECK(token_ids[b] >= 0 && token_ids[b] < _vocab_size, "Decode token is outside the vocabulary");
    TORCH_CHECK(positions[b] >= 0 && positions[b] < _max_seq_len, "Decode position exceeds KV capacity");
  }
  if (!_tp_workers.empty()) {
    auto output = run_tp([&](Runner& runner) { return runner.decode_slots(token_ids, positions); });
    _batch_size = token_ids.size();
    return output;
  }
  _batch_size = token_ids.size();
  _kv_cache->set_batch_size(_batch_size);
  return decode(token_ids, positions);
}

void Runner::reset() {
  if (!_tp_workers.empty()) {
    run_tp([](Runner& runner) {
      runner.reset();
      return torch::Tensor();
    });
    return;
  }
  _kv_cache->reset();
}
  
bool Runner::graph_enabled() const {
  return _tp_graph_enabled || !_decode_graphs.empty();
}

int64_t Runner::capture_count() const {
  if (!_tp_workers.empty()) {
    return _tp_captures;
  }
  int64_t count = 0;
  for (const auto& graph : _decode_graphs) {
    count += graph->capture_count();
  }
  return count;
}

int64_t Runner::replay_count() const {
  if (!_tp_workers.empty()) {
    return _tp_replays;
  }
  int64_t count = 0;
  for (const auto& graph : _decode_graphs) {
    count += graph->replay_count();
  }
  return count;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
