#include "graph.h"
#include "model/model.h"

#if USE_NPU
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#elif USE_HIP || USE_SAIL
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#endif

bool DecodeGraph::supported() {
#if USE_NPU || USE_HIP || USE_SAIL
  return true;
#else
  return false;
#endif
}

bool DecodeGraph::supports_device(torch::Device device) {
#if USE_NPU
  return device.is_privateuseone();
#elif USE_HIP || USE_SAIL
  return device.is_cuda();
#else
  return false;
#endif
}

DecodeGraph::DecodeGraph(LanguageModel& model, int64_t context_len, int64_t vocab_size,
                         int64_t batch_size, Output output) :
  _model(model),
  _device(model.device()),
  _context_len(context_len),
  _vocab_size(vocab_size),
  _batch_size(batch_size),
  _output_mode(output) {

  TORCH_CHECK(supports_device(_device), "Decode graph requires an NPU, ROCm or SAIL model");
  TORCH_CHECK(vocab_size > 0, "Decode graph requires a positive vocabulary size");
  // KVCache validates batch and capacity during the warmup before capture.
  TORCH_CHECK(context_len > 0 && batch_size > 0,
              "Decode graph requires a positive batch size and fixed context length");
}

DecodeGraph::~DecodeGraph() {
#if USE_NPU || USE_HIP || USE_SAIL
  try {
    if (_previous_stream) {
      _previous_stream->synchronize();
    }
    if (_capture_stream) {
      _capture_stream->synchronize();
    }
  }
  catch (const std::exception& error) {
    TORCH_WARN("Decode graph teardown synchronization failed: ", error.what());
  }
#endif
}

torch::Tensor DecodeGraph::select_output(torch::Tensor logits) const {
  if (_output_mode == Output::Discard) {
    return {};
  }
  return _output_mode == Output::TokenIds ? torch::argmax(logits, -1) : logits;
}

#if USE_NPU || USE_HIP || USE_SAIL
void DecodeGraph::update_inputs(
  const std::vector<int64_t>& token_ids,
  const std::vector<int64_t>& positions
  ) {
  auto* values = _host_input.data_ptr<int64_t>();
  for (int64_t b = 0; b < _batch_size; ++b) {
    values[b] = token_ids[b];
    values[_batch_size + b] = positions[b];
  }
  // Deliberately outside capture. Blocking copy preserves host buffer life.
  _device_input.copy_(_host_input, /*non_blocking=*/false);
}

void DecodeGraph::order_stream(Stream current) {
  // Static IO and the KV cache cannot be used concurrently on two streams.
  if (_previous_stream && *_previous_stream != current) {
    _previous_stream->synchronize();
  }
  _previous_stream = current;
}

void DecodeGraph::capture(
  const std::vector<int64_t>& token_ids,
  const std::vector<int64_t>& positions,
  Stream caller_stream
  ) {
#if USE_HIP
  _capture_stream = c10::hip::getStreamFromPoolMasqueradingAsCUDA(false, _device.index());
#elif USE_SAIL
  _capture_stream = c10::cuda::getStreamFromPool(false, _device.index());
#else
  _capture_stream = c10_npu::getNPUStreamFromPool(_device.index());
#endif
  _graph = std::make_unique<Graph>();
  _host_input = torch::empty({2 * _batch_size}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  _device_input = torch::empty({2 * _batch_size}, torch::TensorOptions().dtype(torch::kInt64).device(_device));
  _token = _device_input.narrow(0, 0, _batch_size).view({_batch_size, 1});
  _position = _device_input.narrow(0, _batch_size, _batch_size);
  update_inputs(token_ids, positions);
  caller_stream.synchronize();  // Includes the preceding eager prefill.
#if USE_HIP || USE_SAIL
  c10::StreamGuard stream_guard(*_capture_stream);
#else
  c10_npu::NPUStreamGuard stream_guard(*_capture_stream);
#endif
  DecodeContext context{_position, _context_len};
  // Engine captures with dummy requests before serving. GDN warmups advance state.
  // Lazy initialization/compilation must finish before capture begins.
  for (int i = 0; i < 3; ++i) {
    (void)select_output(_model.forward_static_decode(_token, context));
  }
  _capture_stream->synchronize();
  bool begun = false;
  bool ending = false;
  try {
    LOG(INFO) << "DecodeGraph Capture[" << _batch_size << "] Output[" << (_output_mode == Output::Logits ? "logits" : (_output_mode == Output::TokenIds ? "token_ids" : "discard")) << "]";
    _graph->capture_begin();
    begun = true;
    _output = select_output(_model.forward_static_decode(_token, context));
    ending = true;
    _graph->capture_end();
    begun = false;
  }
  catch (...) {
    _capture_failed = true;
    if (begun && !ending) {
      try {
        _graph->capture_end();
      }
      catch (...) {
        TORCH_WARN("Failed to close graph capture; runtime recovery is required");
      }
    }
    // Do not silently execute eager work on a potentially invalid capture stream.
    throw;
  }
  _capture_stream->synchronize();
  ++_captures;
}
#endif

torch::Tensor DecodeGraph::forward(int64_t token_id, int64_t start_pos) {
  return forward(std::vector<int64_t>{token_id}, std::vector<int64_t>{start_pos});
}

torch::Tensor DecodeGraph::forward(
  const std::vector<int64_t>& token_ids,
  const std::vector<int64_t>& positions
  ) {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(!_capture_failed, "Previous graph capture failed; recover the runtime before continuing");
  TORCH_CHECK(!_model.is_training(), "Decode graph requires eval mode");
  TORCH_CHECK(token_ids.size() == static_cast<size_t>(_batch_size) &&
              positions.size() == token_ids.size(), "Decode rows must match the captured batch size");
  for (int64_t b = 0; b < _batch_size; ++b) {
    TORCH_CHECK(positions[b] >= 0 && positions[b] < _context_len,
                "Decode position exceeds graph context");
    TORCH_CHECK(token_ids[b] >= 0 && token_ids[b] < _vocab_size,
                "Decode token is outside the vocabulary");
  }
#if USE_NPU || USE_HIP || USE_SAIL
#if USE_HIP
  c10::DeviceGuard device_guard(_device);
  auto stream = c10::hip::getCurrentHIPStreamMasqueradingAsCUDA(_device.index());
#elif USE_SAIL
  c10::DeviceGuard device_guard(_device);
  auto stream = c10::cuda::getCurrentCUDAStream(_device.index());
#else
  c10_npu::NPUGuard device_guard(_device);
  auto stream = c10_npu::getCurrentNPUStream(_device.index());
#endif
  order_stream(stream);
  try {
    if (_captures == 0) {
      capture(token_ids, positions, stream);
    }
    else {
      update_inputs(token_ids, positions);
    }
    _graph->replay();
    ++_replays;
    // Preserve returned values across subsequent replays; service clones only IDs.
    return _output.defined() ? _output.clone() : torch::Tensor();
  }
  catch (...) {
    _capture_failed = true;
    throw;
  }
#else
  TORCH_CHECK(false, "Decode graph requires an NPU, ROCm or SAIL build");
#endif
}

int64_t DecodeGraph::capture_count() const {
  return _captures;
}

int64_t DecodeGraph::replay_count() const {
  return _replays;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
