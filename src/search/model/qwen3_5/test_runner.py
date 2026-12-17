#!/usr/bin/python
# -*- coding: utf-8 -*-

import os
import sys
import time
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

max_new_tokens = 200
time_start = time.time()
# 与 C++ 一致，每步使用递归 GDN 重新计算完整序列。
with torch.inference_mode(), patch.object(
  modeling_qwen3_5, "torch_chunk_gated_delta_rule", modeling_qwen3_5.torch_recurrent_gated_delta_rule
):
  generate_ids = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, use_cache=False, logits_to_keep=0)
print(f"Time[{time.time() - time_start}]")
print(tok.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])

torch.save({
  "model_dir": name,
  "ids": ids,
  "output": generate_ids,
  "max_length": max_new_tokens,
  }, "test_runner.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
