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
assert LAYER_IDX == 3

if os.getenv("FULL", "1") == "1":
  tok = AutoTokenizer.from_pretrained(name)
  model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="eager")
  model.eval()
  config = model.config
  attn = model.model.layers[LAYER_IDX].self_attn
  ids = tok("中国的首都是哪里，和美国的首都对比一下", return_tensors="pt").input_ids
  captured = {}

  def attn_hook(module, args, kwargs, output):
    captured["hidden_states"] = kwargs["hidden_states"]
    captured["position_embeddings"] = kwargs["position_embeddings"]
    captured["attention_mask"] = kwargs["attention_mask"]
    captured["output"] = output

  attn.register_forward_hook(attn_hook, with_kwargs=True)
  with torch.inference_mode():
    model(input_ids=ids, use_cache=False)
  hidden_states = captured["hidden_states"]
  cos, sin = captured["position_embeddings"]
  attention_mask = captured["attention_mask"]
  attn_output, attn_weights = captured["output"]
else:
  import json
  from safetensors import safe_open
  from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
  from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5TextRotaryEmbedding

  with open(name + "/config.json") as f:
    config = Qwen3_5TextConfig.from_dict(json.load(f)["text_config"])
  config._attn_implementation = "eager"
  with torch.device("meta"):
    attn = Qwen3_5Attention(config, layer_idx=LAYER_IDX)
  with safe_open(name + "/model-00001-of-00018.safetensors", framework="pt", device="cpu") as f:
    prefix = "model.language_model.layers.3.self_attn."
    weights = {key: f.get_tensor(prefix + key) for key in attn.state_dict()}
  attn.load_state_dict(weights, assign=True)
  attn.eval()

  # Exercise multiple positions without running the preceding decoder layers.
  torch.manual_seed(42)
  seq_len = 8
  hidden_states = torch.randn(1, seq_len, config.hidden_size, dtype=attn.q_proj.weight.dtype)
  cos, sin = Qwen3_5TextRotaryEmbedding(config)(hidden_states, torch.arange(seq_len).unsqueeze(0))
  attention_mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=hidden_states.dtype).triu(1)
  with torch.no_grad():
    attn_output, attn_weights = attn(hidden_states, (cos, sin), attention_mask)

torch.save({
  "hidden_states": hidden_states,
  "position_embeddings_cos": cos,
  "position_embeddings_sin": sin,
  "attention_mask": attention_mask,
  "output_attn_output": attn_output,
  "output_attn_weights": attn_weights,
  "weights": dict(attn.state_dict()),
  "num_heads": config.num_attention_heads,
  "num_kv_heads": config.num_key_value_heads,
  "head_dim": config.head_dim,
  "eps": config.rms_norm_eps,
}, "test_self_attn_%d.pt" % LAYER_IDX)

# vim: set expandtab ts=4 sw=4 sts=4:
