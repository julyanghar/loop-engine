"""Decode step time of the plugin under vLLM's offline LLM class.

usage: python time_decode_steps.py <model_dir> <prompts.json> <out.json> <dtype> <hf_overrides_json> <llm_kwargs_json> <extra_args_json> [batch_sizes] [max_tokens]

For every batch size b (default "1,8,32") it submits b short prompts together (the prompt file's
prompts, cycled), generates max_tokens (default 256) greedy tokens for each with ignore_eos, and
reports the wall time of the second run (the first one warms up) divided by max_tokens: the b
requests advance in lockstep, so that is the time of one decode step with b rows. The prompt is
short, so its one prefill step is a small part of the total.
"""
import json
import sys
import time

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    hf_overrides, llm_kwargs, extra_args = (json.loads(a) for a in sys.argv[5:8])
    batch_sizes = [int(b) for b in (sys.argv[8] if len(sys.argv) > 8 else "1,8,32").split(",")]
    max_tokens = int(sys.argv[9]) if len(sys.argv) > 9 else 256
    prompt_ids = [p for p in json.load(open(prompts_json))["prompt_token_ids"] if len(p) < 100]
    llm = LLM(
        model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=1024,
        gpu_memory_utilization=0.9, seed=0, hf_overrides=hf_overrides, **llm_kwargs,
    )
    sp = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False, extra_args=extra_args or None
    )
    rows = []
    for b in batch_sizes:
        prompts = [{"prompt_token_ids": prompt_ids[i % len(prompt_ids)]} for i in range(b)]
        for _ in range(2):
            start = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            seconds = time.perf_counter() - start
        assert all(len(o.outputs[0].token_ids) == max_tokens for o in outs)
        rows.append({"batch": b, "seconds": seconds, "ms_per_step": 1000 * seconds / max_tokens})
        print(rows[-1], flush=True)
    json.dump({"hf_overrides": hf_overrides, "llm_kwargs": llm_kwargs, "extra_args": extra_args,
               "dtype": dtype, "max_tokens": max_tokens, "rows": rows}, open(out, "w"))
