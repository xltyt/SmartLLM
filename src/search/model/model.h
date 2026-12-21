#ifndef _MODEL_H
#define _MODEL_H

#define C10_USE_GLOG
#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <nlohmann/json_fwd.hpp>
#include <memory>
#include <vector>
#include "utils/model_utils.h"

// Host metadata is fixed during capture; positions remain on the device.
struct DecodeContext {
  torch::Tensor positions;
  int64_t context_len;
};

class KVCache;

class LanguageModel : public torch::nn::Module {
public:
  virtual ~LanguageModel() = default;
  virtual torch::Tensor forward(const std::vector<int64_t>& input_ids,
                                int logits_to_keep = 1, int start_pos = 0) = 0;
  virtual torch::Tensor forward(const std::vector<std::vector<int64_t>>& input_ids,
                                int logits_to_keep = 1, int start_pos = 0) = 0;
  virtual torch::Tensor forward_static_decode(const torch::Tensor& input_ids,
                                              const DecodeContext& context) = 0;
  virtual torch::Device device() const = 0;
  virtual void tie_weights() = 0;
  virtual void prepare_fused_weights() = 0;
};

// Runner owns the cache and loads the weights after model construction.
std::unique_ptr<LanguageModel> create_model(
  const nlohmann::json& config,
  KVCache* kv_cache,
  torch::TensorOptions options,
  c10::intrusive_ptr<c10d::Backend> tp,
  WeightFilter& weight_filter,
  int max_batch_size = 1
  );

#endif
