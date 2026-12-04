#include "runner.h"
#include "utils/model_utils.h"
#include <nlohmann/json.hpp>
#include <fstream>

Runner::Runner(
  const std::string& model_path,
  torch::Device device,
  torch::Dtype dtype,
  int max_seq_len,
  bool decode_graph,
  int max_batch_size
  ) {
  TORCH_CHECK(max_batch_size > 0, "Runner max batch size must be positive");
#if USE_GPU
  TORCH_CHECK(max_batch_size == 1, "Batched static decode currently supports CPU and NPU only");
#endif
  _max_batch_size = max_batch_size;
  TORCH_CHECK(max_seq_len > 0, "Runner max sequence length must be positive");
  TORCH_CHECK(!decode_graph || (DecodeGraph::supported() && device.is_privateuseone()),
              "Decode graph requires an NPU build and device");
  std::ifstream config_file(model_path + "/config.json");
  TORCH_CHECK(config_file.is_open(), "Cannot open model config: ", model_path, "/config.json");
  auto config = nlohmann::json::parse(config_file);
  _max_seq_len = max_seq_len;
  _vocab_size = config["vocab_size"].get<int64_t>();
  _kv_cache = std::make_unique<KVCache>(
    config["num_hidden_layers"],
    max_batch_size,
    config["num_key_value_heads"],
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
    options
    );
  load_module_from_safetensors_dir(*_model, model_path);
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
        batch_size
        );
    }
  }
}

torch::Tensor Runner::prefill(const std::vector<int64_t>& input_ids) {
  TORCH_CHECK(!input_ids.empty() && input_ids.size() <= static_cast<size_t>(_max_seq_len),
              "Prompt must be nonempty and fit in the KV cache");
  for (int64_t token : input_ids) {
    TORCH_CHECK(token >= 0 && token < _vocab_size, "Prompt token is outside the vocabulary");
  }
  _batch_size = 1;
  _kv_cache->set_batch_size(_batch_size);
  return _model->forward(input_ids, 1, 0);
}

torch::Tensor Runner::decode(int64_t token_id, int64_t position) {
  TORCH_CHECK(_batch_size == 1, "Scalar decode requires a single-row prefill");
  TORCH_CHECK(position >= 0 && position < _max_seq_len, "Decode position exceeds KV capacity");
  TORCH_CHECK(token_id >= 0 && token_id < _vocab_size, "Decode token is outside the vocabulary");
  if (graph_enabled()) {
    return _decode_graphs[0]->forward(token_id, position);
  }
#if USE_GPU
  return _model->forward({token_id}, 1, position);
#else
  _decode_token.fill_(token_id);
  _decode_position.fill_(position);
  DecodeContext context{_decode_position, _max_seq_len};
  return _model->forward_static_decode(_decode_token, context);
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
  _batch_size = input_ids.size();
  _kv_cache->set_batch_size(_batch_size);
  return _model->forward(input_ids, 1, 0);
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
  if (graph_enabled()) {
    return _decode_graphs[_batch_size - 1]->forward(token_ids, positions);
  }
  auto options = torch::TensorOptions().dtype(torch::kInt64);
  auto ids = torch::tensor(token_ids, options).view({static_cast<int64_t>(token_ids.size()), 1})
    .to(_decode_token.device());
  auto pos = torch::tensor(positions, options).to(_decode_position.device());
  return _model->forward_static_decode(ids, DecodeContext{pos, _max_seq_len});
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
  _kv_cache->reset_slots(first_slot, input_ids.size());
  _kv_cache->set_batch_range(first_slot, input_ids.size());
  try {
    auto logits = _model->forward(input_ids, 1, 0);
    _kv_cache->set_batch_size(_batch_size);
    return logits;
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
  _batch_size = token_ids.size();
  _kv_cache->set_batch_size(_batch_size);
  return decode(token_ids, positions);
}

void Runner::reset() {
  _kv_cache->reset();
}
  
bool Runner::graph_enabled() const {
  return !_decode_graphs.empty();
}

int64_t Runner::capture_count() const {
  int64_t count = 0;
  for (const auto& graph : _decode_graphs) {
    count += graph->capture_count();
  }
  return count;
}

int64_t Runner::replay_count() const {
  int64_t count = 0;
  for (const auto& graph : _decode_graphs) {
    count += graph->replay_count();
  }
  return count;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
