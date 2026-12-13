"""Recompute the comparisons of LoopCache's dynamic pipeline (its method 1): the pipeline mode with
re-drafting. Needs no GPU.

speculator_options {"mode": "pipeline", "draft_loops": 1, "redraft_margin": m}, with
num_speculative_tokens 4 (LoopCache's W = 5 tokens in flight for Ouro): every token in flight
that has done at least draft_loops loops reads out in every tick; the first token whose read-out
differs from the token after it by at least m (logit of the read-out minus logit of that token),
or that has no token after it, drops the tokens after it and starts its read-out after it.
LoopCache's default for Ouro is m = 0.125; m = 0 re-drafts on any difference. It must not change
the output: tokens (and exit depths) against the same settings without speculation.
Prompts ../prompts_ouro_long.json (10, 64 tokens each) and ../prompts_ouro_repeat.json (4),
float32 with the Triton dot in IEEE float32.

Each line: tokens and exit depths that agree with the reference before the first disagreement,
the ticks of the run (one loop for every token in flight) and the engine steps. For comparison,
the pipeline mode without re-drafting spends 1,050 ticks on the long prompts one at a time
(../pipeline_exit/out_one_k4_d1_fixed4.json).

LoopCache's own code was not run (see the plugin README): its counters are not compared here.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def results(name):
    for folder in (HERE, HERE.parent / "loop_control", HERE.parent / "chain"):
        if (folder / name).exists():
            return json.load(open(folder / name))["results"]
    raise FileNotFoundError(name)


def compare(label, refs, out):
    if not (HERE / out).exists():
        return
    run = json.load(open(HERE / out))
    refs = [results(r) for r in ([refs] if isinstance(refs, str) else refs)]
    tokens = total = depths = 0
    for i, y in enumerate(run["results"]):
        x = refs[i % len(refs)][i]
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        if "exit_depths" in x:
            depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    print(f"{label:46s} tokens {tokens}/{total}  depths {depths}/{tokens}  ticks {sum(run['ticks'])}  steps {run['steps']}  token-loops {run['token_loops']}")


MIXED = [f"ref_vllmrlt_{s}.json" for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
print("== long prompts, against vllm-rlt without speculation")
compare("one at a time, margin 0.125", "ref_vllmrlt_fixed4.json", "out_one_m0125.json")
compare("one at a time, margin 0", "ref_vllmrlt_fixed4.json", "out_one_m0.json")
compare("10 together, margin 0.125", "ref_vllmrlt_fixed4.json", "out_all_m0125.json")
compare("one at a time, margin 0.125, thr0.5 min1", "ref_vllmrlt_thr05_min1.json", "out_one_m0125_thr05_min1.json")
compare("10 together, margin 0.125, four settings mixed", MIXED, "out_all_m0125_mixed.json")
compare("TP=2, 10 together, margin 0.125", "ref_vllmrlt_fixed4.json", "out_tp2_all_m0125.json")
print("== repeat prompts, against this plugin without speculation")
compare("one at a time, margin 0.125", "ref_plugin_repeat_fixed4.json", "out_repeat_one_m0125.json")
