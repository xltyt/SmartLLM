#!/usr/bin/python
# -*- coding: utf-8 -*-

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

torch.manual_seed(42)


def generate(batch, length, heads, dk, dv, dtype=torch.float32, initial_state=None,
             output_final_state=True, use_qk_l2norm_in_kernel=True, zero_qk=False):
  shape = (batch, length, heads)
  query = torch.randn(*shape, dk, dtype=dtype)
  key = torch.randn(*shape, dk, dtype=dtype)
  value = torch.randn(*shape, dv, dtype=dtype)
  g = -torch.rand(*shape)
  beta = torch.rand(*shape, dtype=dtype)
  if zero_qk:
    query[:, 0].zero_()
    key[:, 1].zero_()

  with torch.inference_mode():
    output, state = torch_recurrent_gated_delta_rule(
      query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel
    )

  return {
    "query": query, "key": key, "value": value, "g": g, "beta": beta,
    "initial_state": initial_state,
    "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
    "output": output,
    "state": state,
  }


torch.save({
  "no_cache": generate(2, 5, 3, 4, 7, output_final_state=False, use_qk_l2norm_in_kernel=False),
  "zero_qk": generate(1, 3, 2, 4, 5, zero_qk=True),
  "prefill_fp32": generate(1, 10, 48, 128, 128),
  "prefill_bf16": generate(1, 10, 48, 128, 128, torch.bfloat16),
  "decode": generate(2, 1, 3, 8, 5, torch.float16, torch.randn(2, 3, 8, 5)),
  "prefill_then_decode": generate(2, 65, 3, 8, 5),
}, "test_recurrent_gated_delta_rule.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
