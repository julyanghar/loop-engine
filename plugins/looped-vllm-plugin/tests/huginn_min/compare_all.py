"""Huginn with a minimum number of rounds other than the default, against HF. Needs no GPU.

Huginn-0125, float32, Triton dot product in IEEE float32, all-zero initial state, ../prompts_huginn.json
(8 prompts, one at a time, 64 greedy tokens; HF stops at a stop token, so only its length is compared).
  ref_hf_thr<T>_minsteps<m>.json   HF's generate_with_adaptive_compute(criterion="latent-diff",
                                   exit_threshold=T, min_steps=m), ../gen_hf_huginn_adaptive.py
  out_ctl_thr<T>_min<L>.json       the plugin, loop control only, per-request {"exit_threshold": T, "min_loops": L}
  out_graph_...                    the same with per-loop execution on CUDA graphs

What "min_steps" means in HF: the criterion is not called in the first m rounds. It keeps its own copy of
the previous round's state and updates it only when called, so at its first call (round m + 1) the copy is
still the initial state, the relative change is 1, and no token exits: the earliest exit is round m + 2.
The plugin's min_loops is the earliest exit round itself, so HF's min_steps = m is min_loops = m + 2.
The run that discriminates is threshold 0.03 with m = 15: 138 of HF's 475 tokens exit at round 17, the
earliest possible; min_loops = 16 lets 103 of the plugin's tokens exit at round 16 and no longer matches.
At threshold 0.03 with m = 7 the minimum never binds (HF's smallest exit round is 13), and at threshold 0.1
with m = 7 it binds for 2 tokens only, so those runs do not tell m + 1 from m + 2.

usage: python compare_all.py
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out, earliest=None, min_loops=None):
    a, b = json.load(open(HERE / ref))["results"], json.load(open(HERE / out))["results"]
    tokens = total = depths = at_ref = at_out = low = 0
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        depths += sum(int(x["exit_depths"][j]) == int(y["exit_depths"][j]) for j in range(first))
        if earliest:
            at_ref += sum(int(d) == earliest for d in x["exit_depths"][:n])
            at_out += sum(int(d) == earliest for d in y["exit_depths"][:n])
        if min_loops:
            low += sum(int(d) < min_loops for d in y["exit_depths"])
    line = f"{label:58s} tokens {tokens}/{total}  depths {depths}/{tokens}"
    if earliest:
        line += f"  exits at round {earliest}: HF {at_ref}, plugin {at_out}"
    if min_loops:
        line += f"  plugin exits below min_loops: {low}"
    print(line)


print("== threshold 0.03")
compare("HF min_steps 15 against min_loops 17", "ref_hf_thr003_minsteps15.json", "out_ctl_thr003_min17.json", 17, 17)
compare("HF min_steps 15 against min_loops 16 (one too few)", "ref_hf_thr003_minsteps15.json", "out_ctl_thr003_min16.json", 17, 16)
compare("min_loops 17: per-loop graphs against loop control", "out_ctl_thr003_min17.json", "out_graph_thr003_min17.json", None, 17)
compare("HF min_steps 7 against min_loops 8 (minimum never binds)", "ref_hf_thr003_minsteps7.json", "out_ctl_thr003_min8.json", 9, 8)
print("== threshold 0.1")
compare("HF min_steps 7 against min_loops 9", "ref_hf_thr010_minsteps7.json", "out_ctl_thr010_min9.json", 9, 9)
compare("HF min_steps 7 against min_loops 8 (binds for 2 tokens)", "ref_hf_thr010_minsteps7.json", "out_ctl_thr010_min8.json", 9, 8)
compare("min_loops 9: per-loop graphs against loop control", "out_ctl_thr010_min9.json", "out_graph_thr010_min9.json", None, 9)
print("== HF's smallest exit rounds (round, tokens), first token of every prompt left out (it runs all 32 rounds)")
for name in ("ref_hf_thr003_minsteps7.json", "ref_hf_thr003_minsteps15.json", "ref_hf_thr010_minsteps7.json"):
    rounds = collections.Counter(int(d) for r in json.load(open(HERE / name))["results"] for d in r["exit_depths"][1:])
    print(f"{name:34s} {sorted(rounds.items())[:5]}")
