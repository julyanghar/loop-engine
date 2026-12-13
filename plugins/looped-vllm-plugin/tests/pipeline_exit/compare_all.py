"""Recompute the comparisons of the pipeline mode with early exit (WaveFront's adaptive depth) and
with one loop per tick. Needs no GPU.

Pipeline mode (speculative_config method "loop_self", speculator_options {"mode": "pipeline",
"draft_loops": d}, num_speculative_tokens K) is WaveFront's wavefront decoding with K = loops / d.
Two things were added on 2026-12-12:
  - one tick runs one loop on every token in flight (WaveFront's schedule); before, one sub-step
    ran d loops. At full depth the two are the same: d ticks are one sub-step of vllm-rlt.
  - a token in flight may exit early by its request's exit settings (WaveFront's adaptive depth).
It must not change the output: tokens and exit depths against the same settings without
speculation (../loop_control/ref_vllmrlt_*.json; the lookahead gate against this plugin without
per-loop execution, ../per_loop/ref_plugin_lookahead_thr05_min1_ieee.json).
Prompts ../prompts_ouro_long.json, 64 tokens each, float32 with the Triton dot in IEEE float32.

Each line: tokens and exit depths that agree with the reference before the first disagreement,
the ticks of the run, and for the full-depth runs the ticks of every token divided by d against
the sub-steps vllm-rlt's pipeline mode spent on it (../self_spec/ref_vllmrlt_pipeline_*.json).
out_one_*: one prompt at a time; out_all_*: 10 together; out_tp2_*: two GPUs, tensor parallel.

WaveFront's own code was not run (see the plugin README).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def results(name):
    for folder in (HERE, HERE.parent / "loop_control", HERE.parent / "per_loop", HERE.parent / "self_spec"):
        if (folder / name).exists():
            return json.load(open(folder / name))["results"]
    raise FileNotFoundError(name)


def compare(label, refs, out, pipeline_ref=None, draft_loops=1):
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
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    ticks = run.get("ticks") or run.get("substeps")
    line = f"{label:46s} tokens {tokens}/{total}  depths {depths}/{tokens}  ticks {sum(ticks)}  steps {run['steps']}"
    if pipeline_ref:
        want = [s for x in results(pipeline_ref) for s in x["steps_per_commit"][1:]]
        mine = [t / draft_loops for t in ticks]
        line += f"  | ticks / d {sum(mine):.0f}, vllm-rlt sub-steps {sum(want)}, token by token {'identical' if mine == want else 'DIFFERENT'}"
    print(line)


MIXED = [f"ref_vllmrlt_{s}.json" for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
print("== full depth, one at a time, against vllm-rlt (tokens) and its pipeline mode (sub-steps)")
compare("K4 d1", "ref_vllmrlt_fixed4.json", "out_one_k4_d1_fixed4.json", "ref_vllmrlt_pipeline_k4_d1.json", 1)
compare("K4 d2", "ref_vllmrlt_fixed4.json", "out_one_k4_d2_fixed4.json", "ref_vllmrlt_pipeline_k4_d2.json", 2)
print("== early exit, against vllm-rlt without speculation")
compare("one at a time, K4 d1, thr0.5 min1", "ref_vllmrlt_thr05_min1.json", "out_one_k4_d1_thr05_min1.json")
compare("one at a time, K4 d1, thr0.2 min1", "ref_vllmrlt_thr02_min1.json", "out_one_k4_d1_thr02_min1.json")
compare("one at a time, K2 d2, thr0.5 min1", "ref_vllmrlt_thr05_min1.json", "out_one_k2_d2_thr05_min1.json")
compare("one at a time, K2 d2, thr0.2 min1", "ref_vllmrlt_thr02_min1.json", "out_one_k2_d2_thr02_min1.json")
compare("10 together, K4 d1, four settings mixed", MIXED, "out_all_k4_d1_mixed.json")
compare("10 together, K4 d1, thr0.5 min2", "ref_vllmrlt_thr05_min2.json", "out_all_k4_d1_thr05_min2.json")
compare("10 together, K2 d2, four settings mixed", MIXED, "out_all_k2_d2_mixed.json")
compare("10 together, K4 d1, max 3 loops", "ref_vllmrlt_max3.json", "out_all_k4_d1_max3.json")
compare("10 together, K4 d1, delayed exit thr0.5", "ref_vllmrlt_delayed_thr05_min2.json", "out_all_k4_d1_delay_thr05_min2.json")
compare("10 together, K4 d1, lookahead gate (vs plugin)", "ref_plugin_lookahead_thr05_min1_ieee.json", "out_all_k4_d1_la2_thr05_min1.json")
compare("TP=2, 10 together, K4 d1, four settings mixed", MIXED, "out_tp2_k4_d1_mixed.json")
