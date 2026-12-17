#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
from unittest.mock import patch
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5

name = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"]))
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="eager")
model.eval()

messages = [{"role": "user", "content": "世界最高峰是哪里，简单介绍一下"}]
prompt_text = tok.apply_chat_template(
  messages,
  tokenize=False,
  add_generation_prompt=True,
  enable_thinking=False,
)
ids = tok(prompt_text, return_tensors="pt").input_ids

captured = {}
def lm_hook(module, args, output):
  captured["logits"] = output["logits"].detach()
model.register_forward_hook(lm_hook)

# C++ 统一使用递归 GDN，参考端也选用 Transformers 的递归实现，避免 BF16 分块舍入误差逐层累积。
with torch.inference_mode(), patch.object(
  modeling_qwen3_5, "torch_chunk_gated_delta_rule", modeling_qwen3_5.torch_recurrent_gated_delta_rule
):
  _ = model(input_ids=ids, use_cache=False)

torch.save({
  "model_dir": name,
  "ids": ids,
  "logits": captured["logits"],
  }, "test_lm.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
