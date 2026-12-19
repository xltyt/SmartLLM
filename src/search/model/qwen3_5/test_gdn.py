#!/usr/bin/python
# -*- coding: utf-8 -*-

import sys
# Use the PyTorch CPU reference even when GPU-only kernels are installed.
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM, DynamicCache
import os

name = os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"])
LAYER_IDX = int(sys.argv[1])
assert LAYER_IDX == 0

if os.getenv("FULL", "1") == "1":
  model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
  model.eval()
  config = model.config
  gdn = model.model.layers[LAYER_IDX].linear_attn
  weights = dict(gdn.state_dict())
else:
  from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
  from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
  from safetensors import safe_open
  import json
  with open(name + "/config.json") as f:
    config = Qwen3_5TextConfig.from_dict(json.load(f)["text_config"])

  gdn = Qwen3_5GatedDeltaNet(config, layer_idx=LAYER_IDX)
  with safe_open(
    name + "/model-00001-of-00018.safetensors",
    framework="pt",
    device="cpu"
  ) as f:
    prefix = "model.language_model.layers.0.linear_attn."
    weights = {key: f.get_tensor(prefix + key) for key in gdn.state_dict()}
  gdn.load_state_dict(weights, assign=True)
  gdn.eval()

norm = torch.load("test_input_layernorm_0.pt", weights_only=True)
with torch.no_grad():
  ref = gdn(norm["ref"])

torch.save({
  "input": norm["ref"],
  "ref": ref,
  "weights": weights,
  "num_k_heads": config.linear_num_key_heads,
  "num_v_heads": config.linear_num_value_heads,
  "head_k_dim": config.linear_key_head_dim,
  "head_v_dim": config.linear_value_head_dim,
  "conv_kernel_size": config.linear_conv_kernel_dim,
  "eps": config.rms_norm_eps,
}, "test_gdn_%d.pt" % LAYER_IDX)

# 单独生成多 token 的全量卷积参考，供 C++ 验证 Prefill 和连续 Decode。
with torch.no_grad():
  torch.manual_seed(42)
  seq_len = config.linear_conv_kernel_dim + 3
  hidden_states = torch.randn(1, seq_len, config.hidden_size, dtype=gdn.in_proj_qkv.weight.dtype)
  conv_input = gdn.in_proj_qkv(hidden_states).transpose(1, 2)
  conv_ref = torch.nn.functional.silu(gdn.conv1d(conv_input)[:, :, :seq_len])

  # 用 Transformers 一次处理完整序列，作为 C++ 分块推理的独立参考。
  cache = DynamicCache(config=config)
  output = gdn(hidden_states, cache_params=cache)
  layer_cache = cache.layers[LAYER_IDX]

torch.save({
  "input": hidden_states,
  "output": output,
  "conv_state": layer_cache.conv_states[0].detach().clone(),
  "recurrent_state": layer_cache.recurrent_states[0].detach().clone(),
}, "test_gdn_recurrent_state_%d.pt" % LAYER_IDX)

torch.save({
  "input": conv_input,
  "ref": conv_ref,
  "weight": gdn.conv1d.weight.detach(),
  "hidden_size": config.hidden_size,
  "num_k_heads": config.linear_num_key_heads,
  "num_v_heads": config.linear_num_value_heads,
  "head_k_dim": config.linear_key_head_dim,
  "head_v_dim": config.linear_value_head_dim,
  "eps": config.rms_norm_eps,
}, "test_gdn_conv_state_%d.pt" % LAYER_IDX)

# vim: set expandtab ts=4 sw=4 sts=4:
