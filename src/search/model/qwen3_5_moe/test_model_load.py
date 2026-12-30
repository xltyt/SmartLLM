#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM

name = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"]))
model = AutoModelForCausalLM.from_pretrained(
  name, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
)
model.eval()

# C++ 从原始分片加载整模。每个参数只导出三个采样值，避免在 pt 中重复保存专家权重。
samples = {}
for key, param in model.named_parameters():
  if key.startswith("model."):
    key = "model.language_model." + key[len("model."):]
  flat = param.detach().view(-1)
  samples[key] = flat[[0, flat.numel() // 2, -1]]

torch.save({
  "model_dir": name,
  "samples": samples,
}, "test_model_load.pt")

# vim: set expandtab ts=2 sw=2 sts=2:
