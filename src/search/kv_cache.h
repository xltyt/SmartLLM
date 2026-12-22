/****************************************************\
 *
 * Copyright (C) 2020 All Rights Reserved
 * Last modified: 2026.12.02 11:43:53
 *
\****************************************************/

#ifndef _KV_CACHE_H__
#define _KV_CACHE_H__

#define C10_USE_GLOG
#include <torch/torch.h>
#include "model/model.h"

class KVCache {
public:
  KVCache(
    int num_layers,
    int batch_size,
    int num_kv_heads,  // Local KV heads when used with Attention TP.
    int head_dim,
    int max_seq_len,
    torch::Dtype dtype = torch::kFloat32,
    torch::Device device = torch::kCPU
    );
  virtual ~KVCache();
  
public:
  // Write Layer Index's KV, Return All KV Before Current Layer(Contain)
  // k, v shape: [batch_size, num_kv_heads, seq_len, head_dim]
  // Ret pair<Tensor, Tensor> Shape: [batch_size, num_kv_heads, start_pos + seq_len, head_dim]
  std::pair<torch::Tensor, torch::Tensor> update(
    int layer_idx,
    const torch::Tensor& k_states,
    const torch::Tensor& v_states,
    int64_t start_pos
  );

  // Reset Cache For Next Request
  void reset();

  // Change active rows between requests without reallocating captured storage.
  void set_batch_size(int64_t batch_size);
  // Eager prefill can select free slots without changing other requests.
  void set_batch_range(int64_t first_slot, int64_t batch_size);
  void reset_slots(int64_t first_slot, int64_t batch_size);

  // 供融合算子直接写入当前槽位。截取有效长度后，头间距仍为预分配容量。
  std::pair<torch::Tensor, torch::Tensor> layer_view(int layer_idx, int64_t length) {
    TORCH_CHECK(layer_idx >= 0 && layer_idx < _num_layers, "Invalid KV layer index");
    TORCH_CHECK(length > 0 && length <= _max_seq_len, "Invalid KV view length");
    return {_k_cache[layer_idx].narrow(0, _first_slot, _batch_size).narrow(2, 0, length),
            _v_cache[layer_idx].narrow(0, _first_slot, _batch_size).narrow(2, 0, length)};
  }

  // Single-token decode with a fixed-size read view. Keep context_len fixed
  // across replays and update the contents of the same device position tensor.
  // The caller validates 0 <= position < context_len before capture/replay;
  // do not read the position value back to the host here.
  std::pair<torch::Tensor, torch::Tensor> update_static(
    int layer_idx,
    const torch::Tensor& k_states,
    const torch::Tensor& v_states,
    const DecodeContext& context);

  
private:
  int64_t _batch_size = 0;
  int64_t _first_slot = 0;
  int _num_layers = 0;
  int _max_seq_len = 0;
  // All Layer pre-allocated tensor buffer: [batch, num_kv_heads, max_seq_len, head_dim]
  std::vector<torch::Tensor> _k_cache;
  std::vector<torch::Tensor> _v_cache;
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
