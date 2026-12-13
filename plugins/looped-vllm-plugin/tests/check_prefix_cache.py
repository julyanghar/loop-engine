"""Prefix caching on a looped model: the outputs must not change when the prompt's KV comes from
the cache instead of being computed.

usage: python check_prefix_cache.py <model_dir> <prompts.json> <out.json> <dtype> [hf_overrides_json] [llm_kwargs_json] [extra_args_json]

One engine with enable_prefix_caching=True. Pass 1 generates every prompt once (one at a time),
pass 2 generates them again (their full blocks now come from the cache), and pass 3 generates
for every prompt a copy that shares its first half and has a different second half (only the
shared full blocks come from the cache). A second engine without prefix caching generates the
pass-3 prompts as the reference. Greedy, 64 tokens. Reports, per pass, the prompts whose tokens
equal the reference and the number of cached prompt tokens vLLM reports.
"""
import json
import sys

from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    hf_overrides = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    llm_kwargs = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    extra = json.loads(sys.argv[7]) if len(sys.argv) > 7 else None
    prompts = json.load(open(prompts_json))["prompt_token_ids"]
    # A different second half: the first half of the prompt, then the prompt's first half again.
    variants = [p[: len(p) // 2] + p[: len(p) - len(p) // 2] for p in prompts]
    sp = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True, extra_args=extra)

    def run(llm, batch):
        outs = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0] for p in batch]
        return [list(o.outputs[0].token_ids) for o in outs], [o.num_cached_tokens or 0 for o in outs]

    base = dict(model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=8192, gpu_memory_utilization=0.45,
                seed=0, hf_overrides=hf_overrides)
    base.update(llm_kwargs)
    cached = LLM(enable_prefix_caching=True, **base)
    first, hit1 = run(cached, prompts)
    second, hit2 = run(cached, prompts)
    third, hit3 = run(cached, variants)
    del cached
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    plain = LLM(enable_prefix_caching=False, **base)
    ref_prompts, _ = run(plain, prompts)
    ref_variants, _ = run(plain, variants)
    result = {
        "pass1_same": sum(a == b for a, b in zip(first, ref_prompts)), "pass1_cached_tokens": sum(hit1),
        "pass2_same": sum(a == b for a, b in zip(second, ref_prompts)), "pass2_cached_tokens": sum(hit2),
        "pass3_same": sum(a == b for a, b in zip(third, ref_variants)), "pass3_cached_tokens": sum(hit3),
        "prompts": len(prompts), "prompt_tokens": sum(len(p) for p in prompts),
        "variant_prompt_tokens": sum(len(p) for p in variants),
    }
    print(result, flush=True)
    json.dump(result, open(out, "w"))
