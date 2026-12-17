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

ids = tok("中国的首都是哪里，和美国的首都对比一下", return_tensors="pt").input_ids

captured = {}
def model_hook(module, args, output):
  captured["last_hidden_state"] = output["last_hidden_state"].detach()
model.model.register_forward_hook(model_hook)

# C++ 统一使用递归 GDN，参考端也选用 Transformers 的递归实现，避免 BF16 分块舍入误差逐层累积。
with torch.inference_mode(), patch.object(
  modeling_qwen3_5, "torch_chunk_gated_delta_rule", modeling_qwen3_5.torch_recurrent_gated_delta_rule
):
  _ = model(input_ids=ids, use_cache=False)

torch.save({
  "model_dir": name,
  "ids": ids,
  "last_hidden_state": captured["last_hidden_state"],
  }, "test_model.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
