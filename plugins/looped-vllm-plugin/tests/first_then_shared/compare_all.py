"""Recompute the first_then_shared comparisons from the result files. Needs no GPU.

hf_overrides {"loop_kv_layout": "first_then_shared", "loop_kv_slots": S} is the CDB paper engine's
layout: loop d (from 0) writes KV slot min(d, S - 1), so the first S - 1 loops keep their own
K/V and the later loops read and overwrite one shared slot. Reference: the official HF Ouro code
with only the cache object replaced (../gen_hf_first_then_shared.py), prompts fed one at a time
in chunks of 2,048 like the engine. Prompts ../prompts_ouro_long.json, 64 tokens each, float32
(the plugin with the Triton dot in IEEE float32), every request submitted alone.

out_<S>_full_*: every loop computed for every token; out_<S>_compact_*: per-loop execution;
out_<S>_graph_*: per-loop execution on CUDA graphs. With early exit (thr*) the reference is the
full path (HF has no early exit), and the run must compute exactly the rows x loops needed.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PROMPTS = json.load(open(HERE.parent / "prompts_ouro_long.json"))["prompt_token_ids"]


def compare(label, ref, out):
    x, y = json.load(open(HERE / ref))["results"], json.load(open(HERE / out))
    tokens = depths = worst = 0
    for p, q in zip(x, y["results"]):
        first = next((j for j in range(len(p["token_ids"])) if p["token_ids"][j] != q["token_ids"][j]), len(p["token_ids"]))
        tokens += first
        if "exit_depths" in p and "exit_depths" in q and not ref.startswith("ref_hf"):
            depths += sum(p["exit_depths"][j] == q["exit_depths"][j] for j in range(first))
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    line = f"{label:52s} tokens {tokens}/640  max |dlogprob| {worst:.1e}"
    if not ref.startswith("ref_hf"):
        line += f"  depths {depths}/{tokens}"
    if "token_loops" in y:
        needed = sum(len(p) for p in PROMPTS) * 4 + sum(sum(r["exit_depths"][1:]) for r in y["results"])
        line += f"  token-loops {y['token_loops']} (needed {needed})"
    print(line)


print("== all loops, against HF with a first_then_shared cache")
compare("2 slots, every loop computed", "ref_hf_slots2.json", "out_2_full_fixed4.json")
compare("3 slots, every loop computed", "ref_hf_slots3.json", "out_3_full_fixed4.json")
compare("2 slots, per-loop execution", "ref_hf_slots2.json", "out_2_compact_fixed4.json")
compare("2 slots, per-loop execution on graphs", "ref_hf_slots2.json", "out_2_graph_fixed4.json")
print("== early exit, per-loop execution against every loop computed")
compare("2 slots, thr0.5 min2, per-loop execution", "out_2_full_thr05_min2.json", "out_2_compact_thr05_min2.json")
compare("2 slots, thr0.5 min2, per-loop graphs", "out_2_full_thr05_min2.json", "out_2_graph_thr05_min2.json")
compare("3 slots, thr0.2 min2, per-loop graphs", "out_3_full_thr02_min2.json", "out_3_graph_thr02_min2.json")
