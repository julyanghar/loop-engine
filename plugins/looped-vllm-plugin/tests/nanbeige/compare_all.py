"""Nanbeige4.2-3B on vLLM 0.35.0, recomputed from the stored outputs. Needs no GPU.

vLLM 0.35.0 serves this model itself through its Transformers backend (the model's own HF code with
vLLM's attention); the plugin is not involved. ../prompts_nanbeige.json: 8 prompts, 64 greedy tokens
each. References: the HF implementation (transformers 4.57, tests/gen_hf.py nanbeige) and vllm-rlt
(tests/gen_rlt.py, token ids only).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    if not (HERE / ref).exists() or not (HERE / out).exists():
        print(f"{label:58s} (not run)")
        return
    x, y = json.load(open(HERE / ref)), json.load(open(HERE / out))
    same = total = 0
    worst = 0.0
    has_lp = "top_logprobs" in x["results"][0] and "top_logprobs" in y["results"][0]
    for p, q in zip(x["results"], y["results"]):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        if has_lp:
            worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"{label:58s} tokens {same}/{total}" + (f"  max |dlogprob| {worst:.1e}" if has_lp else ""))


print("float32 (Triton dot product in IEEE float32), against HF float32")
compare("  single card, eager, one prompt at a time", "out_hf_fp32.json", "out_vllm035_fp32_eager_seq.json")
compare("  single card, eager, 8 prompts together", "out_hf_fp32.json", "out_vllm035_fp32_eager.json")
compare("  single card, compiled, 8 prompts together", "out_hf_fp32.json", "out_vllm035_fp32_comp.json")
compare("  TP=2, eager, 8 prompts together", "out_hf_fp32.json", "out_vllm035_fp32_tp2.json")
compare("  PP=2, eager, 8 prompts together", "out_hf_fp32.json", "out_vllm035_fp32_pp2.json")
print("float32, against vllm-rlt float32 (tokens only)")
compare("  HF", "out_rlt_fp32.json", "out_hf_fp32.json")
compare("  vLLM 0.35.0, single card, eager, one prompt at a time", "out_rlt_fp32.json", "out_vllm035_fp32_eager_seq.json")
print("bfloat16 (rounding moves the greedy choice where two candidates are nearly tied)")
compare("  HF bfloat16 against HF float32", "out_hf_fp32.json", "out_hf_bf16.json")
compare("  vLLM 0.35.0 bfloat16 against HF float32", "out_hf_fp32.json", "out_vllm035_bf16_comp.json")
compare("  vLLM 0.35.0 bfloat16 against HF bfloat16", "out_hf_bf16.json", "out_vllm035_bf16_comp.json")
