"""Prefix caching across two turns of a conversation: does the second turn's output depend on whether
the first turn's generated tokens come from the cache?

vLLM puts every full KV block into the prefix cache, the blocks a request filled while decoding included.
A second request whose prompt is "first prompt + first output" (what a chat client sends in the next turn)
reuses them. With early exit, a token generated in turn 1 left the loops at its exit depth, while the same
token computed as part of a prompt runs all loops, so the cached K/V and the computed K/V are not the same.

usage: python check_prefix_cache_decode.py <model_dir> <prompts.json> <out.json> <dtype> <max_model_len>
           <hf_overrides_json> <llm_kwargs_json> <extra_args_json> [turn1_tokens] [turn2_tokens]

Engine A (enable_prefix_caching=True), one request at a time, greedy:
    turn 1: every prompt, turn1_tokens tokens (default 128)
    turn 2: "prompt + its turn-1 output", turn2_tokens tokens (default 64): the prompt's blocks and the
            full blocks of the turn-1 output come from the cache
Engine B (enable_prefix_caching=False): the same two turns, nothing cached.
The output file holds both engines' results of both turns (tokens, five best log-probabilities) and, per
request, how many prompt tokens vLLM reported as cached.
Run it in vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1) to compare bit for bit.
"""
import gc
import json
import sys

import torch
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    max_model_len = int(sys.argv[5])
    hf_overrides, llm_kwargs, extra = (json.loads(a) for a in sys.argv[6:9])
    turn1_tokens = int(sys.argv[9]) if len(sys.argv) > 9 else 128
    turn2_tokens = int(sys.argv[10]) if len(sys.argv) > 10 else 64
    prompts = json.load(open(prompts_json))["prompt_token_ids"]

    def params(n):
        return SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=5, extra_args=extra or None)

    def run(llm, batch, n):
        outs = [llm.generate([{"prompt_token_ids": p}], params(n), use_tqdm=False)[0] for p in batch]
        results = []
        for o in outs:
            c = o.outputs[0]
            top = [sorted(((int(t), float(lp.logprob)) for t, lp in step.items()), key=lambda x: -x[1]) for step in c.logprobs]
            results.append({"token_ids": list(c.token_ids), "top_logprobs": top, "num_cached_tokens": o.num_cached_tokens or 0})
        return results

    base = dict(model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=max_model_len,
                gpu_memory_utilization=0.45, seed=0, hf_overrides=hf_overrides)
    base.update(llm_kwargs)
    report = {"prompt_lens": [len(p) for p in prompts], "turn1_tokens": turn1_tokens, "turn2_tokens": turn2_tokens,
              "extra_args": extra, "hf_overrides": hf_overrides, "llm_kwargs": llm_kwargs, "dtype": dtype}
    for name, caching in (("cached", True), ("fresh", False)):
        llm = LLM(enable_prefix_caching=caching, **base)
        turn1 = run(llm, prompts, turn1_tokens)
        turn2 = run(llm, [p + r["token_ids"] for p, r in zip(prompts, turn1)], turn2_tokens)
        report[name] = {"turn1": turn1, "turn2": turn2}
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    a, b = report["cached"], report["fresh"]
    summary = {
        "turn1_identical_prompts": sum(x["token_ids"] == y["token_ids"] and x["top_logprobs"] == y["top_logprobs"] for x, y in zip(a["turn1"], b["turn1"])),
        "turn2_same_tokens_prompts": sum(x["token_ids"] == y["token_ids"] for x, y in zip(a["turn2"], b["turn2"])),
        "turn2_identical_prompts": sum(x["token_ids"] == y["token_ids"] and x["top_logprobs"] == y["top_logprobs"] for x, y in zip(a["turn2"], b["turn2"])),
        "turn2_cached_tokens": [x["num_cached_tokens"] for x in a["turn2"]],
        "prompts": len(prompts),
    }
    report["summary"] = summary
    print(summary, flush=True)
    json.dump(report, open(out, "w"))
