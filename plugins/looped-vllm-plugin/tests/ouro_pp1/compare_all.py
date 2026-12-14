"""OuroPPForCausalLM with a single stage against OuroForCausalLM (2026-12-11), from the stored outputs. Needs no GPU.

Ouro-1.4B, ../prompts_ouro.json (8 prompts, 64 greedy tokens each). With one stage the PP class
computes the same function as the normal class. Eager and one prompt at a time, the two are
bit-identical; compiled on vLLM 0.35.0 they are not (torch.compile produces slightly different
code for the two classes), and neither is one class with 8 prompts together against one at a time.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    x = json.load(open(HERE / ref))
    y = json.load(open(HERE / out))
    same = total = 0
    worst = 0.0
    for p, q in zip(x["results"], y["results"]):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"{label:66s} tokens {same}/{total}  max |dlogprob| {worst:.2g}")


print("bfloat16, vLLM 0.35.0: normal class against the PP class with one stage")
compare("  eager, one prompt at a time", "one_ouro_bf16_eager.json", "one_ouropp_bf16_eager.json")
compare("  compiled, one prompt at a time", "one_ouro_bf16.json", "one_ouropp_bf16.json")
compare("  compiled, 8 prompts together", "../out_ouro_vllm035_bf16.json", "out_ouropp_pp1_vllm035_bf16.json")
compare("  eager, 8 prompts together", "out_ouro_vllm035_bf16_eager.json", "out_ouropp_pp1_vllm035_bf16_eager.json")
print("bfloat16, vLLM 0.34.0, compiled, 8 prompts together")
compare("  normal class against the PP class with one stage", "../out_ouro_vllm034_bf16.json", "out_ouropp_pp1_vllm034_bf16.json")
print("bfloat16, vLLM 0.35.0, the normal class against itself")
compare("  compiled: 8 prompts together against one at a time", "../out_ouro_vllm035_bf16.json", "one_ouro_bf16.json")
print("float32: HF against the PP class with one stage on vLLM 0.35.0")
compare("  compiled, 8 prompts together", "../out_ouro_hf_fp32.json", "out_ouropp_pp1_vllm035_fp32.json")
