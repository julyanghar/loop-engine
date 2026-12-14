"""bfloat16 outputs of the stock Ouro-1.4B under vLLM 0.35.0's own deployments and features, from the
stored outputs. Needs no GPU. ../prompts_ouro_long.json (10 prompts, 64 greedy tokens each).

  out_long_bf16-*.json   2026-12-11, FlashInfer: single card, TP=2, TP=2 with DBO (default thresholds and
                         both thresholds forced to 2), PP=2. Rounding moves the greedy choice where two
                         candidates are (nearly) tied, so only the size of the divergence is meaningful.
  dep_bf16_async/sync    2026-12-12, single card, async scheduling on against off: must be bit-identical.
  dep_fp8kv              2026-12-12, kv_cache_dtype="fp8" against the bfloat16 KV: lossy.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    x = json.load(open(HERE / ref))
    y = json.load(open(HERE / out))
    same = total = whole = 0
    worst = 0.0
    gaps = []
    for p, q in zip(x["results"], y["results"]):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        whole += first == n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
        if first < n:
            gaps.append(p["top_logprobs"][first][0][1] - p["top_logprobs"][first][1][1])
    gap_text = "" if not gaps else "  top-2 gap of the first file at the first disagreements: " + " ".join(f"{g:.3f}" for g in sorted(gaps))
    print(f"{label:44s} tokens {same}/{total}  prompts all equal {whole}/{len(x['results'])}  max |dlogprob| {worst:.2g}{gap_text}")


print("FlashInfer, against the single card (2026-12-11)")
for name, label in (("tp2", "TP=2"), ("tp2dbo", "TP=2 with DBO, default thresholds"), ("tp2dbo-force", "TP=2 with DBO, every step split"), ("pp2", "PP=2")):
    compare("  " + label, "out_long_bf16-single.json", f"out_long_bf16-{name}.json")
print("single card (2026-12-12)")
compare("  async scheduling on against off", "dep_bf16_sync.json", "dep_bf16_async.json")
compare("  FP8 KV against bfloat16 KV", "dep_bf16_sync.json", "dep_fp8kv.json")
