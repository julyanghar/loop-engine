"""Reference for Huginn's per-token early exit, from the official HF code (lmcache env).

Uses the model's own `generate_with_adaptive_compute`:
  criterion "latent-diff": a token stops looping once the relative change of its state between
      two rounds, ||x_d - x_(d-1)|| / ||x_d||, is below the threshold (the rule Loop-SGLang uses);
  cache_lookup_strategy "latest-m4": a round a token skipped is read with the K/V of the last
      round it ran, per core layer (the "last_exited" layout);
  do_not_exit_in_prefill: the prompt runs all rounds, so the first output token comes from full depth;
  init_scale 0: all-zero initial state, deterministic.
One prompt at a time, greedy, 64 new tokens (fewer if the model emits a stop token).

usage: python gen_hf_huginn_adaptive.py <prompts.json> <out.json> <dtype> <exit_threshold> [min_steps]
min_steps (default 0): HF does not call the criterion in its first min_steps rounds. The criterion keeps its
own copy of "the state of the previous round" and updates it only when it is called, so at its first call
(round min_steps + 1) that copy is still the initial state and the relative change is 1: the earliest round
a token can exit at is min_steps + 2. The plugin's per-request "min_loops" is the earliest round itself,
so the matching setting is min_loops = min_steps + 2 (measured 2026-12-14, ../README.md; with
min_loops = min_steps + 1 the plugin exits one round earlier on the tokens the minimum binds).
Output: token ids and the number of rounds of every generated token.
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

MODEL = "/data/yilin/huggingface/local-models/huginn-0125"
prompts_json, out_path, dtype, threshold = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
min_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 0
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
            min_steps=min_steps,
            max_new_tokens=64,
        )
        tokens = out.sequences[0, len(p) :].tolist()
        depths = [int(step[0][0]) for step in out.scores]
        res.append({"token_ids": tokens, "exit_depths": depths[: len(tokens)]})
        print(len(p), tokens[:8], depths[:16], flush=True)
options = {"exit_threshold": threshold, "min_steps": min_steps}
json.dump({"impl": "hf-huginn-adaptive", "dtype": dtype, "options": options, "results": res}, open(out_path, "w"))
