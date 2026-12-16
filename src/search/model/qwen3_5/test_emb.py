#!/usr/bin/python
# -*- coding: utf-8 -*-

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

name = os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"])
print(name)
tok = AutoTokenizer.from_pretrained(name)

if os.getenv("FULL", "1") == "1":
  model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
  model.eval()
  emb = model.model.embed_tokens
else:
  from safetensors import safe_open
  with safe_open(
    name + "/model-00003-of-00018.safetensors",
    framework="pt",
    device="cpu"
  ) as f:
    weight = f.get_tensor("model.language_model.embed_tokens.weight")
  emb = torch.nn.Embedding.from_pretrained(weight)
  emb.eval()

print(emb.weight.shape)                            # [248320, 5120]

ids = tok("Hello", return_tensors="pt").input_ids
with torch.no_grad():
  ref = emb(ids)

torch.save({"ids": ids, "ref": ref, "weight": emb.weight.detach()}, "test_embed.pt")

# vim: set expandtab ts=4 sw=4 sts=4:
