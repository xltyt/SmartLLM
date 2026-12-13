#include "graph.h"
#include "model/qwen3/qwen3.h"

#if USE_NPU
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#elif USE_HIP
#include <c10/hip/HIPGuard.h>
#endif

bool DecodeGraph::supported() {
#if USE_NPU || USE_HIP
  return true;
#else
  return false;
#endif
}

DecodeGraph::DecodeGraph(Qwen3ForCausalLM& model, int64_t context_len, int64_t batch_size, Output output) :
  _model(model),
  _device(model.model->embed_tokens->weight.device()),
  _context_len(context_len),
  _batch_size(batch_size),
  _output_mode(output) {

  TORCH_CHECK(supported(), "Decode graph requires an NPU or HIP build");
#if USE_HIP
  TORCH_CHECK(_device.is_cuda(), "HIP decode graph requires a ROCm CUDA device");
#else
  TORCH_CHECK(_device.is_privateuseone(), "Decode graph requires an NPU model");
#endif
  // KVCache validates batch and capacity during the warmup before capture.
  TORCH_CHECK(context_len > 0 && batch_size > 0,
              "Decode graph requires a positive batch size and fixed context length");
}

DecodeGraph::~DecodeGraph() {
#if USE_NPU || USE_HIP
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

#if USE_NPU || USE_HIP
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
#if USE_NPU
  _capture_stream = c10_npu::getNPUStreamFromPool(_device.index());
#else
  _capture_stream = c10::cuda::getStreamFromPool(false, _device.index());
#endif
  _graph = std::make_unique<DeviceGraph>();
  _host_input = torch::empty({2 * _batch_size}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  _device_input = torch::empty({2 * _batch_size}, torch::TensorOptions().dtype(torch::kInt64).device(_device));
  _token = _device_input.narrow(0, 0, _batch_size).view({_batch_size, 1});
  _position = _device_input.narrow(0, _batch_size, _batch_size);
  update_inputs(token_ids, positions);
  caller_stream.synchronize();  // Includes the preceding eager prefill.
#if USE_NPU
  c10_npu::NPUStreamGuard stream_guard(*_capture_stream);
#else
  c10::cuda::CUDAStreamGuard stream_guard(*_capture_stream);
#endif
  DecodeContext context{_position, _context_len};
  // Repeatedly overwrite the same current KV slot, never advance the cache.
  // Lazy initialization/compilation must finish before capture begins.
  for (int i = 0; i < 3; ++i) {
    (void)select_output(_model.forward_static_decode(_token, context));
  }
  _capture_stream->synchronize();
  bool begun = false;
  bool ending = false;
  try {
    LOG(INFO) << "DecodeGraph Capture[" << _batch_size << "] Output[" << (_output_mode == Output::Logits ? "logits" : (_output_mode == Output::TokenIds ? "token_ids" : "discard")) << "]";
#if USE_HIP
    // TP ranks capture on different host threads/devices. Their warmup and
    // stream synchronization must not invalidate another rank's capture.
    _graph->capture_begin({0, 0}, hipStreamCaptureModeThreadLocal);
#else
    _graph->capture_begin();
#endif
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
        TORCH_WARN("Failed to close device capture; runtime recovery is required");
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
  TORCH_CHECK(!_capture_failed, "Previous device graph capture failed; recover the runtime before continuing");
  TORCH_CHECK(!_model.is_training(), "Decode graph requires eval mode");
  TORCH_CHECK(token_ids.size() == static_cast<size_t>(_batch_size) &&
              positions.size() == token_ids.size(), "Decode rows must match the captured batch size");
  for (int64_t b = 0; b < _batch_size; ++b) {
    TORCH_CHECK(positions[b] >= 0 && positions[b] < _context_len,
                "Decode position exceeds graph context");
    TORCH_CHECK(token_ids[b] >= 0 && token_ids[b] < _model.model->embed_tokens->weight.size(0),
                "Decode token is outside the vocabulary");
  }
#if USE_NPU
  c10_npu::NPUGuard device_guard(_device);
  auto stream = c10_npu::getCurrentNPUStream(_device.index());
#elif USE_HIP
  c10::cuda::CUDAGuard device_guard(_device);
  auto stream = c10::cuda::getCurrentCUDAStream(_device.index());
#endif
#if USE_NPU || USE_HIP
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
  TORCH_CHECK(false, "Decode graph requires an NPU or HIP build");
#endif
}

int64_t DecodeGraph::capture_count() const {
  return _captures;
}

int64_t DecodeGraph::replay_count() const {
  return _replays;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
