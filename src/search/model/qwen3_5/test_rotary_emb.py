#!/usr/bin/python
# -*- coding: utf-8 -*-

import json
import os
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

name = os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"])
with open(name + "/config.json") as f:
  config = Qwen3_5TextConfig.from_dict(json.load(f)["text_config"])

rotary_emb = Qwen3_5TextRotaryEmbedding(config)
rotary_emb.eval()
torch.manual_seed(42)
weight = torch.randn(16, config.hidden_size, dtype=torch.bfloat16)
ids = torch.randperm(16).unsqueeze(0)
hidden_states = torch.nn.functional.embedding(ids, weight)
position_ids = torch.arange(ids.size(1)).unsqueeze(0)
mrope_ids = torch.stack([position_ids, position_ids + 128, position_ids + 4096])

def reference(ids):
  with torch.inference_mode():
    cos, sin = rotary_emb(hidden_states, ids)
  return {"position_ids": ids, "output_cos": cos, "output_sin": sin}

torch.save({
  "head_dim": config.head_dim,
  "rope_theta": float(config.rope_parameters["rope_theta"]),
  "partial_rotary_factor": config.rope_parameters["partial_rotary_factor"],
  "mrope_section": config.rope_parameters["mrope_section"],
  "ids": ids,
  "weight": weight,
  "position_ids": position_ids,
  "hidden_states": hidden_states,
  "text": reference(position_ids),
  "mrope": reference(mrope_ids),
}, "test_rotary_emb.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
