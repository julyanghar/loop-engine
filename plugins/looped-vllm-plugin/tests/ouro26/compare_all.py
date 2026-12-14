"""Ouro-2.6B (48 layers) on vLLM 0.35.0: TP=2, PP=2 and the looped features. Needs no GPU.

float32, Triton dot product in IEEE float32, no compilation, async scheduling on, ../prompts_ouro.json
(8 short prompts together, 64 greedy tokens each). Run on 2026-12-13.
  out_single / out_tp2 / out_pp2   the stock model on one card, with TP=2, with PP=2 (OuroPPForCausalLM),
                                   against HF float32 (../out_ouro26_hf_fp32.json)
  out_ctl_thr05                    loop control only (every token still computes all loops), exit threshold 0.5
  out_graph_thr05, out_folded_thr05, out_refill_thr05
                                   per-loop CUDA graphs, the folded KV layout, refill: against out_ctl_thr05
  out_folded_plain, out_spec_k4_d2 folded layout without exit, block self-speculation K=4 d=2: against out_single
There is no reference from another looped engine for this model (vllm-rlt was not run on it): the looped
features are compared with this plugin's own output without per-loop execution.

Each line: tokens that agree before the first disagreement / all tokens; exit depths that agree on those
tokens; tokens whose chosen log-probability is bit-identical; the largest difference of that log-probability.
During out_pp2 another user's process appeared on one of the two cards for one 10 s sample; that changes
speed, not outputs.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    a = json.load(open(HERE / ref))["results"]
    b = json.load(open(HERE / out))["results"]
    tokens = total = depths = bit = 0
    worst = 0.0
    has_depths = "exit_depths" in a[0] and "exit_depths" in b[0]
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        for j in range(first):
            d = abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1])
            worst = max(worst, d)
            bit += d == 0.0
        if has_depths:
            depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    line = f"{label:52s} tokens {tokens}/{total}"
    line += f"  depths {depths}/{tokens}" if has_depths else "  depths -"
    print(line + f"  bit-identical log-probs {bit}/{tokens}  max |dlogprob| {worst:.2g}")


print("== against HF float32")
compare("one card", "../out_ouro26_hf_fp32.json", "out_single.json")
compare("TP=2 (two cards)", "../out_ouro26_hf_fp32.json", "out_tp2.json")
compare("PP=2 (two cards)", "../out_ouro26_hf_fp32.json", "out_pp2.json")
print("== against the one-card run")
compare("TP=2", "out_single.json", "out_tp2.json")
compare("PP=2", "out_single.json", "out_pp2.json")
print("== looped features, against the run without per-loop execution")
compare("per-loop CUDA graphs, thr 0.5", "out_ctl_thr05.json", "out_graph_thr05.json")
compare("folded KV layout, graphs, thr 0.5", "out_ctl_thr05.json", "out_folded_thr05.json")
compare("refill, thr 0.5", "out_ctl_thr05.json", "out_refill_thr05.json")
compare("folded KV layout, graphs, no exit", "out_single.json", "out_folded_plain.json")
compare("block self-speculation K=4 d=2", "out_single.json", "out_spec_k4_d2.json")
