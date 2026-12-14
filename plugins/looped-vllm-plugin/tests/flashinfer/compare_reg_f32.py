"""float32 regression of the changes of 2026-12-13 (FoldedAttention declares num_head_slots, graph_attn plans
for FlashInfer, wavefront_call passes each chunk's own end). Needs no GPU.

reg_f32/: the 12 settings of ../async_on run again on the changed code (float32, Triton dot product in IEEE
float32, the 10 prompts together, async scheduling on), against the outputs stored in ../async_on, which
were made before the change. Tokens, exit depths and the tokens committed per step must be the same.
Log-probabilities are not expected to be bit-identical: with the 10 prompts together the composition of
the steps is not reproducible (requests reach the engine one after the other), and with the folded layout
Triton now picks its decode kernel for 3 to 8 rows by the real number of heads (16) instead of 64.

usage: python compare_reg_f32.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
NAMES = ["ctl_thr05_min2", "ctl_mixed", "graph_thr05_min2", "folded_graph_mixed", "folded_graph_trace_replay", "refill_thr05_min2",
         "refill_mixed", "spec_k4_d2", "pipeline_k4_d1", "pipeline_one_k4_d1", "wave_b256_thr05_min2", "wave_b256_mixed"]
for name in NAMES:
    old = json.load(open(HERE.parent / "async_on" / f"out_{name}.json"))
    new = json.load(open(HERE / "reg_f32" / f"out_{name}.json"))
    tokens = total = depths = steps = bit = 0
    worst = 0.0
    has_steps = "tokens_per_step" in old["results"][0]
    for x, y in zip(old["results"], new["results"]):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
        steps += has_steps and x["tokens_per_step"] == y.get("tokens_per_step")
        for j in range(first):
            d = abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1])
            worst = max(worst, d)
            bit += d == 0.0
    line = f"{name:28s} tokens {tokens}/{total}  depths {depths}/{tokens}"
    if has_steps:
        line += f"  same tokens per step {steps}/{len(old['results'])} prompts"
    print(line + f"  bit-identical log-probs {bit}/{tokens}  max |dlogprob| {worst:.2g}")
