"""Same as gen_vllm.py, but submits one prompt at a time and waits for it to
finish before the next. Every step then holds exactly one request, so two runs
have the same batch composition. Use it (with `eager`) when two runs must be
compared bit for bit: on vLLM 0.35.0 batch composition and torch.compile both
change bfloat16 rounding.
usage: python gen_vllm_one_by_one.py <model_dir> <prompts.json> <out.json> <dtype> <hf_overrides_json> [eager]"""
import json
import sys

import vllm
from vllm import LLM, SamplingParams

model_dir, prompts_json, out, dtype, hf_overrides = sys.argv[1:6]
eager = len(sys.argv) > 6 and sys.argv[6] == "eager"

prompt_ids = json.load(open(prompts_json))["prompt_token_ids"]
llm = LLM(
    model=model_dir,
    trust_remote_code=True,
    dtype=dtype,
    max_model_len=4096,
    gpu_memory_utilization=0.9,
    seed=0,
    hf_overrides=json.loads(hf_overrides),
    enforce_eager=eager,
)
sp = SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True)

res = []
for p in prompt_ids:
    c = llm.generate([{"prompt_token_ids": p}], sp)[0].outputs[0]
    top = [
        sorted(((int(t), float(lp.logprob)) for t, lp in step.items()), key=lambda x: -x[1])
        for step in c.logprobs
    ]
    res.append({"token_ids": list(c.token_ids), "top_logprobs": top, "text": c.text})
json.dump(
    {"impl": f"vllm-{vllm.__version__}-one-by-one", "dtype": dtype, "results": res},
    open(out, "w"),
)
for r in res:
    print(repr(r["text"][:80]))
