#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"]))
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
  name, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
)
model.eval()

messages = [{"role": "user", "content": "中国的首都是哪里，和美国的首都对比一下"}]
prompt_text = tok.apply_chat_template(
  messages,
  tokenize=False,
  add_generation_prompt=True,
  enable_thinking=False,
)
ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids

# 每层的 gate 都接收本层 post_attention_layernorm 的输出。
routers = {}
def router_hook(layer_idx):
  def capture(module, args, output):
    logits, weights, indices = output
    routers[str(layer_idx)] = {
      "input": args[0].detach().clone(),
      "logits": logits.detach().clone(),
      "weights": weights.detach().clone(),
      "indices": indices.detach().clone(),
    }
  return capture

layers = model.model.layers
handles = [layer.mlp.gate.register_forward_hook(router_hook(i)) for i, layer in enumerate(layers)]
with torch.inference_mode():
  model(input_ids=ids, use_cache=False)
for handle in handles:
  handle.remove()
assert len(routers) == len(layers) == model.config.num_hidden_layers

torch.save({
  "model_dir": name,
  "ids": ids,
  "num_layers": len(layers),
  "routers": routers,
}, "test_router.pt")

# vim: set expandtab ts=2 sw=2 sts=2:
