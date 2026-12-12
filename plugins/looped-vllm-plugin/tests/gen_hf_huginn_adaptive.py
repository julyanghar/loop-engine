"""Reference for Huginn's per-token early exit, from the official HF code (lmcache env).

Uses the model's own `generate_with_adaptive_compute`:
  criterion "latent-diff": a token stops looping once the relative change of its state between
      two rounds, ||x_d - x_(d-1)|| / ||x_d||, is below the threshold (the rule Loop-SGLang uses);
  cache_lookup_strategy "latest-m4": a round a token skipped is read with the K/V of the last
      round it ran, per core layer (the "last_exited" layout);
  do_not_exit_in_prefill: the prompt runs all rounds, so the first output token comes from full depth;
  init_scale 0: all-zero initial state, deterministic.
One prompt at a time, greedy, 64 new tokens (fewer if the model emits a stop token).

usage: python gen_hf_huginn_adaptive.py <prompts.json> <out.json> <dtype> <exit_threshold>
Output: token ids and the number of rounds of every generated token.
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

MODEL = "/data/yilin/huggingface/local-models/huginn-0125"
prompts_json, out_path, dtype, threshold = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, dtype), trust_remote_code=True).to("cuda").eval()
config = GenerationConfig(max_new_tokens=64, do_sample=False, return_dict_in_generate=True)

res = []
with torch.no_grad():
    for p in json.load(open(prompts_json))["prompt_token_ids"]:
        out = model.generate_with_adaptive_compute(
            torch.tensor([p], device="cuda"),
            config,
            criterion="latent-diff",
            exit_threshold=threshold,
            init_scale=0.0,
            cache_lookup_strategy="latest-m4",
            do_not_exit_in_prefill=True,
            min_steps=0,
            max_new_tokens=64,
        )
        tokens = out.sequences[0, len(p) :].tolist()
        depths = [int(step[0][0]) for step in out.scores]
        res.append({"token_ids": tokens, "exit_depths": depths[: len(tokens)]})
        print(len(p), tokens[:8], depths[:16], flush=True)
json.dump({"impl": "hf-huginn-adaptive", "dtype": dtype, "options": {"exit_threshold": threshold}, "results": res}, open(out_path, "w"))
