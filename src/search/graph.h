#ifndef _GRAPH_H
#define _GRAPH_H

#define C10_USE_GLOG
#include <torch/torch.h>
#include <vector>

#include <memory>
#include <optional>
#if USE_NPU
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#elif USE_HIP
#include <ATen/hip/HIPGraph.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#elif USE_SAIL
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#endif

class LanguageModel;

// One fixed batch size and context length, serialized calls. Prefill remains eager.
// Prepare weights/RoPE before first forward. Model/cache must outlive this object;
// do not reload/move weights or reallocate cache until this object is destroyed.
// Returned logits/token IDs are independent of later replays. Same-stream cache reset is safe.
class DecodeGraph {
public:
  enum Output {
    Logits,
    TokenIds,
    Discard
  };
  static bool supported();
  static bool supports_device(torch::Device device);
  DecodeGraph(
    LanguageModel& model,
    int64_t context_len,
    int64_t vocab_size,
    int64_t batch_size = 1,
    Output output = Output::Logits
    );
  ~DecodeGraph();
  DecodeGraph(const DecodeGraph&) = delete;
  DecodeGraph& operator=(const DecodeGraph&) = delete;

  torch::Tensor forward(int64_t token_id, int64_t start_pos);
  torch::Tensor forward(
    const std::vector<int64_t>& token_ids,
    const std::vector<int64_t>& positions
    );
  int64_t capture_count() const;
  int64_t replay_count() const;

private:
  LanguageModel& _model;
  torch::Device _device;
  int64_t _context_len;
  int64_t _vocab_size;
  int64_t _batch_size;
  Output _output_mode;
  torch::Tensor select_output(torch::Tensor logits) const;
  int64_t _captures = 0;
  int64_t _replays = 0;
  bool _capture_failed = false;

#if USE_NPU
  using Stream = c10_npu::NPUStream;
  using Graph = c10_npu::NPUGraph;
#elif USE_HIP
  using Stream = decltype(c10::hip::getCurrentHIPStreamMasqueradingAsCUDA(0));
  // LibTorch ROCm retains the CUDAGraph class name in HIPGraph.h.
  using Graph = at::cuda::CUDAGraph;
#elif USE_SAIL
  using Stream = c10::cuda::CUDAStream;
  using Graph = at::cuda::CUDAGraph;
#endif
#if USE_NPU || USE_HIP || USE_SAIL
  void update_inputs(
    const std::vector<int64_t>& token_ids,
    const std::vector<int64_t>& positions
    );
  void order_stream(Stream current);
  void capture(
    const std::vector<int64_t>& token_ids,
    const std::vector<int64_t>& positions,
    Stream caller_stream
    );

  torch::Tensor _host_input;
  torch::Tensor _device_input;
  torch::Tensor _token;
  torch::Tensor _position;
  torch::Tensor _output;
  std::optional<Stream> _previous_stream;
  std::optional<Stream> _capture_stream;
  // Allocate lazily under the device guard; destroy before its IO references.
  std::unique_ptr<Graph> _graph;
#endif
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
