#!/usr/bin/python
# -*- coding: utf-8 -*-

import sys
# Use the PyTorch CPU reference even when GPU-only kernels are installed.
sys.modules["causal_conv1d"] = None
sys.modules["fla"] = None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

name = os.path.join(os.path.dirname(__file__), "../../../../../models", os.environ["MODEL_NAME"])
LAYER_IDX = int(sys.argv[1])

if os.getenv("FULL", "1") == "1":
  tok = AutoTokenizer.from_pretrained(name)
  model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
  model.eval()

  target_layer = model.model.layers[LAYER_IDX]
  ids = tok("Hello", return_tensors="pt").input_ids

  captured = {}

  def norm_hook(module, args, output):
    captured["norm_input"] = args[0].detach()
    captured["norm_output"] = output.detach()
  handle = target_layer.input_layernorm.register_forward_hook(norm_hook)
  with torch.inference_mode():
    _ = model(input_ids=ids, use_cache=False)

  torch.save({
    "ids": ids, "input": captured["norm_input"], "ref": captured["norm_output"],
    "weight": target_layer.input_layernorm.weight.detach(),
    "eps": model.config.rms_norm_eps, "vocab_size": model.config.vocab_size,
  }, "test_input_layernorm_%d.pt" % LAYER_IDX)
else:
  from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
  from safetensors import safe_open
  import json
  assert LAYER_IDX == 0
  with open(name + "/config.json") as f:
    config = json.load(f)["text_config"]
  with safe_open(
    name + "/model-00001-of-00018.safetensors",
    framework="pt",
    device="cpu"
  ) as f:
    weight = f.get_tensor("model.language_model.layers.0.input_layernorm.weight")

  emb = torch.load("test_embed.pt", mmap=True, weights_only=True)
  norm = Qwen3_5RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])
  norm.eval()
  with torch.no_grad():
    norm.weight.copy_(weight)
    ref = norm(emb["ref"])

  torch.save({
    "ids": emb["ids"],
    "input": emb["ref"],
    "ref": ref,
    "weight": weight,
    "eps": config["rms_norm_eps"],
    "vocab_size": config["vocab_size"],
  }, "test_input_layernorm_%d.pt" % LAYER_IDX)

# vim: set expandtab ts=4 sw=4 sts=4:
