"""Recompute the PD (prefill/decode disaggregation) KV round-trip checks from the result files. Needs no GPU.

What was run (vLLM 0.35.0, Ouro-1.4B, float32 with the Triton dot in IEEE float32, one GPU):
vLLM's own ExampleConnector, kv_role "kv_both". The first run (P) computes every prompt and, in the
step where a request is first scheduled, saves the KV of its prompt (aligned down to the KV block
size, 64 here) as one file per Attention module; it also generates 64 tokens, which is the output
without disaggregation (saving does not change the computation). The second run (D) uses the same
settings and storage: for each prompt it reads the KV of the first len(prompt) - 1 tokens, aligned
down to 64, writes it into its paged KV, computes only the rest of the prompt and generates 64 tokens.
D must give the same tokens (and, with loop control, the same exit depths) as P.

Negative control: the same D run on a copy of P's storage with every saved tensor set to zero
(zero_store.py). Its output must change, which shows that D used the KV it read rather than
recomputing the prompt.

Prompts: ../prompts_ouro_repeat.json (4 prompts, 750 / 500 / 625 / 300 tokens; D reads 704 / 448 /
576 / 256 of them) and ../prompts_ouro_long.json (10 prompts, two of them 5,000 and 3,300 tokens,
submitted one at a time so that every prompt is computed in one step).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    if not (HERE / ref).exists() or not (HERE / out).exists():
        print(f"{label:58s} (result file missing: run failed, see README)")
        return
    x, y = json.load(open(HERE / ref)), json.load(open(HERE / out))
    same = total = 0
    worst = 0.0
    depths = []
    for p, q in zip(x["results"], y["results"]):
        n = len(p["token_ids"])
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
        if "exit_depths" in p:
            depths.append(p["exit_depths"] == q["exit_depths"])
    line = f"{label:58s} tokens {same}/{total}  max |dlogprob| {worst:.1e}"
    if depths:
        line += f"  prompts with identical depths {sum(depths)}/{len(depths)}"
    print(line)


print("== stock model (no loop control): D against P")
compare("4 prompts, eager", "out_a1_P.json", "out_a1_D.json")
compare("4 prompts, compiled + CUDA graphs", "out_a3_P.json", "out_a3_D.json")
compare("10 long prompts, one at a time, eager", "out_a2s_P.json", "out_a2s_D.json")
print("== negative control: D on a storage with every saved tensor set to zero")
compare("4 prompts, eager", "out_a1_P.json", "out_a1_Dzero.json")
print("== loop control, threshold 0.5, min 2 loops: D against P")
compare("every loop computed, per_loop layout", "out_b_P.json", "out_b_D.json")
compare("per-loop execution, per_loop layout", "out_c_P.json", "out_c_D.json")
compare("per-loop execution, folded layout, per-loop graphs", "out_d_P.json", "out_d_D.json")
