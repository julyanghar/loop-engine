"""Prefill time of the plugin with small prompt chunks, under vLLM's offline LLM class.

usage: python time_prefill.py <model_dir> <prompts.json> <out.json> <dtype> <hf_overrides_json> <llm_kwargs_json> [chunk_sizes] [num_prompts] [prompt_tokens] [decode_requests] [decode_extra_args_json]

Takes the longest prompt of the file, cuts num_prompts (default "1,4") different pieces of
prompt_tokens (default 2048) tokens out of it, and for every chunk size c (default "16,64,128")
starts an engine in which a request gets at most c prompt tokens per step
(max_num_batched_tokens = c x number of prompts, long_prefill_token_threshold = c), submits the
prompts together asking for one token four times, and reports the median wall time of the
last three runs ("seconds"; all three are in "seconds_runs"). Prefix caching is off, so every
run computes the prompts again.

decode_requests (default 0): that many more requests are submitted first, each with a prompt
of 16 tokens and generating as many tokens as the long prompts have chunks, so that nearly
every step of the run holds one chunk per long prompt and one decode row per short request.
The reported time is then the wall time until all of them have finished.
decode_extra_args_json goes into SamplingParams.extra_args of these requests, e.g.
'{"exit_threshold": 0.5, "min_loops": 2}' (default: none, every token runs all loops).
"""
import json
import math
import sys
import time

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    hf_overrides, llm_kwargs = (json.loads(a) for a in sys.argv[5:7])
    chunks = [int(c) for c in (sys.argv[7] if len(sys.argv) > 7 else "16,64,128").split(",")]
    counts = [int(c) for c in (sys.argv[8] if len(sys.argv) > 8 else "1,4").split(",")]
    length = int(sys.argv[9]) if len(sys.argv) > 9 else 2048
    decode_requests = int(sys.argv[10]) if len(sys.argv) > 10 else 0
    decode_extra_args = json.loads(sys.argv[11]) if len(sys.argv) > 11 else None
    longest = max(json.load(open(prompts_json))["prompt_token_ids"], key=len)
    # One engine per (chunk size, number of prompts): the token budget is fixed at start.
    chunk, count = chunks[0], counts[0]
    assert len(chunks) == len(counts) == 1, "run one chunk size and one prompt count per process"
    prompts = [{"prompt_token_ids": longest[i * 500 : i * 500 + length]} for i in range(count)]
    short = [{"prompt_token_ids": longest[3000 + i * 16 : 3016 + i * 16]} for i in range(decode_requests)]
    llm = LLM(
        model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=4096, gpu_memory_utilization=0.9, seed=0,
        hf_overrides=hf_overrides, enable_prefix_caching=False,
        max_num_batched_tokens=chunk * count + 16 * decode_requests, long_prefill_token_threshold=chunk, **llm_kwargs,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False)
    short_sp = SamplingParams(
        temperature=0.0, max_tokens=math.ceil(length / chunk), ignore_eos=True, detokenize=False,
        extra_args=decode_extra_args or None,
    )
    runs = []
    for _ in range(4):
        start = time.perf_counter()
        outs = llm.generate(short + prompts, [short_sp] * decode_requests + [sp] * count, use_tqdm=False)
        runs.append(time.perf_counter() - start)
    outs = outs[decode_requests:]
    row = {"chunk": chunk, "prompts": count, "prompt_tokens": length, "decode_requests": decode_requests,
           "decode_extra_args": decode_extra_args,
           "seconds": sorted(runs[1:])[1], "seconds_runs": runs[1:],
           "first_tokens": [o.outputs[0].token_ids[0] for o in outs]}
    print(row, flush=True)
    json.dump({"hf_overrides": hf_overrides, "llm_kwargs": llm_kwargs, "dtype": dtype, "rows": [row]}, open(out, "w"))
