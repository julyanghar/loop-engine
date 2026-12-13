"""Draw many samples of a few tokens after one prompt, to compare output distributions of two
engine settings (e.g. with and without probabilistic self-speculation).

usage: python sample_dist.py <model_dir> <prompts.json> <prompt_index> <out.json> <dtype> <hf_overrides_json> <llm_kwargs_json>
                             <num_samples> <first_seed> [max_tokens] [temperature]

Request i has seed first_seed + i, so two runs with different first seeds give independent
samples of the same distribution when the engine is a correct sampler. Writes the token tuples.
"""
import json
import sys

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, index, out, dtype = sys.argv[1:6]
    hf_overrides, llm_kwargs = json.loads(sys.argv[6]), json.loads(sys.argv[7])
    num, first_seed = int(sys.argv[8]), int(sys.argv[9])
    max_tokens = int(sys.argv[10]) if len(sys.argv) > 10 else 3
    temperature = float(sys.argv[11]) if len(sys.argv) > 11 else 1.0
    prompt = json.load(open(prompts_json))["prompt_token_ids"][int(index)]
    llm = LLM(model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=2048, gpu_memory_utilization=0.8,
              seed=0, hf_overrides=hf_overrides, **llm_kwargs)
    params = [SamplingParams(temperature=temperature, max_tokens=max_tokens, ignore_eos=True, seed=first_seed + i, detokenize=False)
              for i in range(num)]
    outs = llm.generate([{"prompt_token_ids": prompt}] * num, params, use_tqdm=False)
    samples = [list(o.outputs[0].token_ids) for o in outs]
    json.dump({"hf_overrides": hf_overrides, "llm_kwargs": llm_kwargs, "first_seed": first_seed, "temperature": temperature,
               "samples": samples}, open(out, "w"))
    print("done", len(samples), flush=True)
