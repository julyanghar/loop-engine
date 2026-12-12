"""Greedy generation with vLLM's offline LLM class, from saved prompt token ids.
Written for vLLM 0.18.0 / 0.34.0, also runs on 0.35.0.
usage: python gen_vllm.py <model_dir> <prompts.json> <out.json> <dtype> [max_model_len] [hf_overrides_json] [llm_kwargs_json]
llm_kwargs_json is passed to LLM(...) as extra keyword arguments, e.g. '{"enforce_eager": true}'."""
import json
import sys

import vllm
from vllm import LLM, SamplingParams

# The guard matters with several GPUs: vLLM may start its workers with "spawn", which imports this file again.
if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    max_model_len = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
    hf_overrides = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    llm_kwargs = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}

    prompt_ids = json.load(open(prompts_json))["prompt_token_ids"]
    llm = LLM(
        model=model_dir,
        trust_remote_code=True,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.9,
        seed=0,
        hf_overrides=hf_overrides,
        **llm_kwargs,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp)

    res = []
    for o in outs:
        c = o.outputs[0]
        top = [
            sorted(((int(t), float(lp.logprob)) for t, lp in step.items()), key=lambda x: -x[1])
            for step in c.logprobs
        ]
        res.append({"token_ids": list(c.token_ids), "top_logprobs": top, "text": c.text})
    json.dump({"impl": f"vllm-{vllm.__version__}", "dtype": dtype, "results": res}, open(out, "w"))
    for r in res:
        print(repr(r["text"][:80]))
