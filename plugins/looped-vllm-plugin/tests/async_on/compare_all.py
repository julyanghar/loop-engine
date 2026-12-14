"""Looped features with vLLM's async scheduling ON (the default of vLLM 0.35.0). Needs no GPU.

Most acceptance runs in ../loop_control, ../per_loop, ../refill, ../self_spec and ../wavefront were
made with async_scheduling=False. Here one or two settings of every feature are run again with
async_scheduling=True and compared with the stored result of the same setting:
  tokens     generated tokens that agree before the first disagreement (10 prompts x 64 tokens)
  depths     exit depths that agree on those tokens (where the stored result has them)
  steps      prompts for which every step committed the same number of tokens (speculative modes)
  computed   token-loops actually computed, async on / async off. They may differ a little:
             with async scheduling a step is scheduled before the previous one has returned,
             so around the end of a request a row can be computed that is then not needed.
             For the four settings where the two numbers differed, async off was run again on the
             same code (ref_off_*.json): the stored pipeline result (38,095 token-loops) predates
             a change of the pipeline mode made later on 2026-12-12 and is 37,538 on the current code.
float32, Triton dot product in IEEE float32, same prompts (../prompts_ouro_long.json).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CASES = [
    ("loop control, thr 0.5 min 2", "ctl_thr05_min2", "loop_control/out_thr05_min2_ieee.json"),
    ("loop control, four settings mixed", "ctl_mixed", "loop_control/out_mixed.json"),
    ("per-loop graphs, thr 0.5 min 2", "graph_thr05_min2", "per_loop/out_graph_thr05_min2.json"),
    ("folded, graphs, four settings mixed", "folded_graph_mixed", "per_loop/out_folded_graph_mixed.json"),
    ("folded, graphs, replay of recorded depths", "folded_graph_trace_replay", "per_loop/out_folded_graph_trace_replay.json"),
    ("refill, thr 0.5 min 2", "refill_thr05_min2", "refill/out_thr05_min2.json"),
    ("refill, four settings mixed", "refill_mixed", "refill/out_mixed.json"),
    ("block self-speculation, K=4 d=2", "spec_k4_d2", "self_spec/out_folded_k4_d2.json"),
    ("pipeline self-speculation, K=4 d=1", "pipeline_k4_d1", "self_spec/out_pipeline_k4_d1.json"),
    ("pipeline, one prompt at a time", "pipeline_one_k4_d1", "self_spec/out_pipeline_one_by_one_k4_d1.json"),
    ("wavefront prefill, 256 per step, thr 0.5", "wave_b256_thr05_min2", "wavefront/out_all_b256_thr05_min2.json"),
    ("wavefront prefill, 256 per step, mixed", "wave_b256_mixed", "wavefront/out_all_b256_mixed.json"),
]
for label, name, ref in CASES:
    # ref_off_<name>.json: the same setting run again with async scheduling off on the code of
    # 2026-12-13, where the stored result is older than a later change of that feature.
    again = HERE / f"ref_off_{name}.json"
    off = json.load(open(again if again.exists() else HERE.parent / ref))
    on = json.load(open(HERE / f"out_{name}.json"))
    tokens = total = depths = same_steps = 0
    has_depths = "exit_depths" in off["results"][0]
    has_steps = "tokens_per_step" in off["results"][0]
    for a, b in zip(off["results"], on["results"]):
        ta, tb = a["token_ids"], b["token_ids"]
        n = min(len(ta), len(tb))
        first = next((j for j in range(n) if ta[j] != tb[j]), n)
        tokens += first
        total += max(len(ta), len(tb))
        if has_depths:
            depths += sum(a["exit_depths"][j] == b["exit_depths"][j] for j in range(first))
        if has_steps:
            same_steps += a["tokens_per_step"] == b.get("tokens_per_step")
    line = f"{label:42s} tokens {tokens}/{total}"
    line += f"  depths {depths}/{tokens}" if has_depths else "  depths (all 4: no exit setting)"
    if has_steps:
        line += f"  steps {same_steps}/{len(off['results'])}"
    if "token_loops" in off and "token_loops" in on:
        line += f"  computed {on['token_loops']}/{off['token_loops']}"
    print(line)
