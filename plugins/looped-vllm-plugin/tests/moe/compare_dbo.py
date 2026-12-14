"""MoE-Ouro and Loopie on TP=2 with vLLM's dual batch overlap (enable_dbo), float32. Needs no GPU.

Same setting as compare_f32.py (Triton dot product in IEEE float32, tuned_f32/ kernel configs), but the
4 prompts are submitted together, so that decode steps have several rows and can be split.
  f32/dbo/<model>-tp2-all.json           TP=2 without DBO
  f32/dbo/<model>-tp2-dbo-all.json       TP=2, DBO with both thresholds at 2 (every step with 2 or more
                                         tokens is split into two microbatches)
  f32/dbo/probe_*.txt                    the sizes of the two microbatches of split steps number 1, 2, 4, ...
                                         (LOOPED_DBO_PROBE=1; two workers, so every line twice)
  f32/dbo/ep2_dbo_error.txt              what vLLM 0.35.0 says when DBO is combined with expert parallelism
                                         on this machine: it needs an all2all backend that is not installed
Each line: prompts whose 32 tokens are all equal, and per prompt the largest gap of the best log-probability.

usage: python compare_dbo.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    return json.load(open(HERE / "f32" / name))["results"]


def compare(label, a, b):
    cells, whole = [], 0
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        gap = max([0.0] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
        whole += first == len(x["token_ids"]) == len(y["token_ids"])
        cells.append(f"{gap:.1e}")
    print(f"  {label:32s} prompts with all tokens equal {whole}/{len(a)}   largest log-prob gap per prompt: {' '.join(cells)}")


for model in ("moeouro", "loopie"):
    print("==", model)
    single = load(f"{model}-single.json")
    tp2, dbo = load(f"dbo/{model}-tp2-all.json"), load(f"dbo/{model}-tp2-dbo-all.json")
    compare("TP=2 + DBO against TP=2", tp2, dbo)
    compare("TP=2 + DBO against one card", single, dbo)
    compare("TP=2 (together) against one card", single, tp2)
    splits = sorted({line.split("microbatch tokens ")[1].strip() for line in open(HERE / f"f32/dbo/probe_{model}-tp2-dbo-all.txt")})
    print("  microbatch sizes seen:", ", ".join(splits))
print("== expert parallelism with DBO")
print(" ", open(HERE / "f32/dbo/ep2_dbo_error.txt").read().strip())
