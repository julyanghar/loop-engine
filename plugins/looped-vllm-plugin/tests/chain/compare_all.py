"""Recompute the chain-mode (CopyLoop) comparisons from the result files. Needs no GPU.

Chain mode (speculative_config method "loop_self", speculator_options {"mode": "chain",
"draft_loops": d, "chain_k": k}) is CopyLoop: the units in flight are a token plus up to k
tokens copied from the context; a unit is screened after d loops and verified at full depth.
It must not change the output. Prompts: ../prompts_ouro_long.json (10 prompts, 64 tokens each)
and ../prompts_ouro_repeat.json (4 prompts in which a passage repeats, so copying pays off).
float32 with the Triton dot in IEEE float32, every token at full depth (4 loops).

Each line: one run of this plugin (out_*.json) against its reference
  tokens           generated tokens that agree with the reference before the first disagreement
  ticks            loop calls of the run (one loop for every token in flight); CopyLoop calls
                   them pipeline cycles
  steps            engine steps (with the prompt steps)
  verifications    full-depth verifications (one per decode step, plus the step that ends a
                   prompt), how many kept the next unit in flight, and how many copied tokens
                   vLLM accepted per verification
  screening        units screened, units cut by screening, units started, tokens in them
References: ../loop_control/ref_vllmrlt_fixed4.json (vllm-rlt, 4 loops), ref_plugin_*.json (this
plugin without speculation: repeat prompts; temperature 0.8 with seed 0).

The timeline check recomputes, per prompt, the ticks CopyLoop's schedule gives for the decisions
the run made: after a verification that keeps the next unit, d ticks to the next verification
(that unit has d loops left), otherwise 4 (a new unit starts from loop 0). It must equal the
ticks the run spent (one-at-a-time runs only).

CopyLoop's own code was not run (see the plugin README): its counters are not compared here.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def results(name):
    for folder in (HERE, HERE.parent / "loop_control"):
        if (folder / name).exists():
            return json.load(open(folder / name))["results"]
    raise FileNotFoundError(name)


def compare(label, ref, out, draft_loops=1, timeline=False):
    run = json.load(open(HERE / out))
    refs = results(ref)
    tokens = total = 0
    for x, y in zip(refs, run["results"]):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        tokens += next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        total += n
    decisions = run.get("chain_decisions", [])
    histogram = {}
    for accepted, _ in decisions:
        histogram[accepted] = histogram.get(accepted, 0) + 1
    counts = run.get("chain_counts", {})
    line = (
        f"{label:44s} tokens {tokens}/{total}  ticks {sum(run.get('ticks', []))}  steps {run['steps']}"
        f"  verifications {len(decisions)} (kept next unit {sum(c for _, c in decisions)})"
        f"  accepted per verification {dict(sorted(histogram.items()))}"
    )
    if counts:
        line += (f"  screened {counts['screened']} cut {counts['cut']}"
                 f"  units started {counts['new_groups']} ({counts['new_group_tokens']} tokens)")
    if timeline:
        at = ticks_at = 0
        same = 0
        for y in run["results"]:
            k = len(y["tokens_per_step"])
            mine = decisions[at : at + k]
            want = sum(draft_loops if kept else 4 for _, kept in mine[:-1])
            got = sum(run["ticks"][ticks_at : ticks_at + k - 1])
            same += want == got
            at += k
            ticks_at += k - 1
        line += f"  | timeline as CopyLoop's for {same}/{len(run['results'])} prompts"
    print(line)


print("== long prompts (10), against vllm-rlt at 4 loops")
compare("one at a time, chain_k 6, draft_loops 1", "ref_vllmrlt_fixed4.json", "out_one_k6_d1.json", 1, True)
compare("one at a time, chain_k 2, draft_loops 1", "ref_vllmrlt_fixed4.json", "out_one_k2_d1.json", 1, True)
compare("one at a time, chain_k 6, draft_loops 2", "ref_vllmrlt_fixed4.json", "out_one_k6_d2.json", 2, True)
compare("10 together, chain_k 6, draft_loops 1", "ref_vllmrlt_fixed4.json", "out_all_k6_d1.json")
compare("10 together, no screening", "ref_vllmrlt_fixed4.json", "out_all_k6_d1_noscreen.json")
compare("10 together, temperature 0.8 (no proposals)", "ref_plugin_fixed4_temperature08.json", "out_all_k6_d1_temperature08.json")
for tp in ("out_tp2_all_k6_d1.json",):
    if (HERE / tp).exists():
        compare("TP=2, 10 together, chain_k 6, draft_loops 1", "ref_vllmrlt_fixed4.json", tp)
print("== repeat prompts (4), against this plugin without speculation")
compare("one at a time, chain_k 6, draft_loops 1", "ref_plugin_repeat_fixed4.json", "out_repeat_one_k6_d1.json", 1, True)
compare("one at a time, no screening", "ref_plugin_repeat_fixed4.json", "out_repeat_one_k6_d1_noscreen.json", 1, True)
compare("one at a time, chain_k 6, draft_loops 2", "ref_plugin_repeat_fixed4.json", "out_repeat_one_k6_d2.json", 2, True)
compare("4 together, chain_k 6, draft_loops 1", "ref_plugin_repeat_fixed4.json", "out_repeat_all_k6_d1.json")
for tp in ("out_repeat_tp2_all_k6_d1.json",):
    if (HERE / tp).exists():
        compare("TP=2, 4 together", "ref_plugin_repeat_fixed4.json", tp)
