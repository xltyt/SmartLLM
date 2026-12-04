#ifndef SMARTLLM_RUNNER_H
#define SMARTLLM_RUNNER_H

#include <memory>
#include <initializer_list>
#include <string>
#include <vector>
#include "model/qwen3/qwen3.h"
#include "graph.h"

// Fixed KV slots, serialized calls on one execution stream. The caller initializes
// the device runtime before construction and finalizes it after destruction.
// Sampling and the generation loop remain with the caller.
class Runner {
public:
  Runner(
    const std::string& model_path,
    torch::Device device,
    torch::Dtype dtype,
    int max_seq_len = 2048,
    bool decode_graph = false,
    int max_batch_size = 1
    );
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;

  // Start a prompt at position zero, returning only the last token's logits.
  torch::Tensor prefill(const std::vector<int64_t>& input_ids);
  torch::Tensor decode(int64_t token_id, int64_t position);
  // Rows may have different prompt lengths; logits have shape [B,1,vocab].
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
  int64_t _vocab_size;
  int _max_seq_len;
  int _max_batch_size;
  int64_t _batch_size = 1;
  // Destruction order: graph first, then model, then KV cache.
  std::unique_ptr<KVCache> _kv_cache;
  std::unique_ptr<Qwen3ForCausalLM> _model;
  torch::Tensor _decode_token;
  torch::Tensor _decode_position;
  // Each graph keeps fixed IO and shares the same preallocated KV storage.
  std::vector<std::unique_ptr<DecodeGraph>> _decode_graphs;
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
