#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"])
LAYER_IDX = int(sys.argv[1])
assert LAYER_IDX in (0, 3)
full = os.getenv("FULL", "1") == "1"

if full:
  tok = AutoTokenizer.from_pretrained(name)
  model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="eager")
  model.eval()
  config = model.config
  layer = model.model.layers[LAYER_IDX]
  ids = tok("中国的首都是哪里，和美国的首都对比一下", return_tensors="pt").input_ids
else:
  import json
  from safetensors import safe_open
  from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
  from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

  with open(name + "/config.json") as f:
    config = Qwen3_5TextConfig.from_dict(json.load(f)["text_config"])
  config._attn_implementation = "eager"
  with torch.device("meta"):
    layer = Qwen3_5DecoderLayer(config, layer_idx=LAYER_IDX)
  with safe_open(name + "/model-00001-of-00018.safetensors", framework="pt", device="cpu") as f:
    prefix = "model.language_model.layers.%d." % LAYER_IDX
    weights = {key: f.get_tensor(prefix + key) for key in layer.state_dict()}
  layer.load_state_dict(weights, assign=True)
  layer.eval()

captured = {}

def mlp_hook(module, args, output):
  captured["mlp_input"] = args[0]
  captured["mlp_output"] = output

def layer_hook(module, args, kwargs, output):
  captured["norm_input"] = args[0]
  captured["position_embeddings_cos"], captured["position_embeddings_sin"] = kwargs["position_embeddings"]
  captured["attention_mask"] = kwargs["attention_mask"]
  captured["layer_output"] = output

layer.mlp.register_forward_hook(mlp_hook)
layer.register_forward_hook(layer_hook, with_kwargs=True)
with torch.inference_mode():
  if full:
    model(input_ids=ids, use_cache=False)
  else:
    torch.manual_seed(42)
    seq_len = 8
    x = torch.randn(1, seq_len, config.hidden_size, dtype=layer.input_layernorm.weight.dtype)
    position_embeddings = Qwen3_5TextRotaryEmbedding(config)(x, torch.arange(seq_len).unsqueeze(0))
    mask = None
    if config.layer_types[LAYER_IDX] == "full_attention":
      mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=x.dtype).triu(1)
    layer(x, position_embeddings=position_embeddings, attention_mask=mask)

torch.save({
  **captured,
  "weights": dict(layer.state_dict()),
  "layer_type": config.layer_types[LAYER_IDX],
  "intermediate_size": config.intermediate_size,
  "eps": config.rms_norm_eps,
  "num_heads": config.num_attention_heads,
  "num_kv_heads": config.num_key_value_heads,
  "head_dim": config.head_dim,
  "num_k_heads": config.linear_num_key_heads,
  "num_v_heads": config.linear_num_value_heads,
  "head_k_dim": config.linear_key_head_dim,
  "head_v_dim": config.linear_value_head_dim,
  "conv_kernel_size": config.linear_conv_kernel_dim,
}, "test_layer_%d.pt" % LAYER_IDX)

# vim: set expandtab ts=4 sw=4 sts=4:
