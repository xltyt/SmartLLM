/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.11.18 17:25:20
 *
\****************************************************/

#include "layer_norm.h"
#if USE_NPU
#include <torch_npu/csrc/aten/CustomFunctions.h>
#elif USE_HIP
#include "hip/ops.h"
#endif
  
RMSNorm::RMSNorm(int hidden_size, float eps /*= 1e-6*/) {
	_weight = register_parameter("weight", torch::ones({hidden_size}));
	_eps = eps;
}

RMSNorm::~RMSNorm() {
}

torch::Tensor RMSNorm::forward(torch::Tensor x) {
#if USE_NPU
  {
    return std::get<0>(at_npu::native::custom_ops::npu_rms_norm(
      x,
      _weight,
      _eps
      ));
  }
#else
#if USE_HIP
  if (smartllm::hip_ops::enabled() && x.is_cuda())
    return smartllm::hip_ops::rms_norm(x, _weight, _eps);
#endif
	auto input_dtype = x.dtype();
	auto x_f32 = x.to(torch::kFloat32);
	auto variance = x_f32.pow(2).mean(-1, true);
  auto x_normed = x_f32 * torch::rsqrt(variance + _eps);
  return _weight * x_normed.to(input_dtype);
#endif
}

#if 0
std::tuple<torch::Tensor, torch::Tensor> RMSNorm::forward(torch::Tensor x, torch::Tensor residual) {
	return add_rms_forward(x, residual);
}

torch::Tensor RMSNorm::rms_forward(torch::Tensor x) {
	auto orig_dtype = x.dtype();
	x = x.to(torch::kFloat32);
	auto var = x.pow(2).mean(-1, true);
	x.mul_(var.add(_eps).rsqrt());
	x = x.to(orig_dtype).mul_(_weight);
	return x;
}

std::tuple<torch::Tensor, torch::Tensor> RMSNorm::add_rms_forward(torch::Tensor x, torch::Tensor residual) {
	auto orig_dtype = x.dtype();
	x = x.to(torch::kFloat32).add_(residual.to(torch::kFloat32));
	auto new_residual = x.to(orig_dtype);
	auto var = x.pow(2).mean(-1, true);
	x.mul_(var.add(_eps).rsqrt());
	x = x.to(orig_dtype).mul_(_weight);
	return std::make_tuple(x, new_residual);
}
#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
