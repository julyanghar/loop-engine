"""Recompute the refill comparisons from the result files. Needs no GPU.

Refill (speculative_config method "loop_self" with speculator_options {"mode": "refill"}) is
per-loop execution in which a request whose token has exited starts its next token at once.
It must not change any output. Each line checks one run of this plugin (out_*.json; 10 prompts
submitted together, 64 tokens each, float32 with the Triton dot in IEEE float32, 1 + K rows
per request with K = 4 unless the name says otherwise) against its reference:
  tokens, depths  generated tokens that agree with the reference before the first
                  disagreement, and how many of those have the same exit depth
  token-loops     rows x loops computed, and what the tokens that were fed back need (every
                  prompt token for 4 loops plus every fed-back token for its exit depth). The
                  difference is the work on tokens that were started but never used: the
                  token in flight when a request ends, or a token started after a sample that
                  vLLM then did not take
  steps           engine steps of the run (63 decode steps + 6 with prompt chunks without
                  refill), and how many decode steps committed 1, 2, ... tokens of a request
References: ../loop_control (vllm-rlt), ../per_loop/ref_plugin_lookahead_* (the plugin without
per-loop execution), ref_plugin_temperature08_no_refill.json (the plugin with per-loop
execution but no refill, same sampling seed).

timing/: decode time per token (see ../time_decode_steps.py).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PROMPTS = json.load(open(HERE.parent / "prompts_ouro_long.json"))["prompt_token_ids"]


def results(name):
    for folder in (HERE, HERE.parent / "loop_control", HERE.parent / "per_loop"):
        if (folder / name).exists():
            return json.load(open(folder / name))["results"]
    raise FileNotFoundError(name)


def compare(label, refs, out):
    refs = [results(r) for r in ([refs] if isinstance(refs, str) else refs)]
    run = json.load(open(HERE / out))
    tokens = total = depths = 0
    for i, y in enumerate(run["results"]):
        x = refs[i % len(refs)][i]
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    needed = sum(len(p) for p in PROMPTS) * 4 + sum(sum(y["exit_depths"][1:]) for y in run["results"])
    per_step = [c for y in run["results"] for c in y["tokens_per_step"][1:]]
    histogram = ", ".join(f"{c}: {per_step.count(c)}" for c in sorted(set(per_step)))
    print(
        f"{label:44s} tokens {tokens}/{total}  depths {depths}/{tokens}  token-loops {run['token_loops']} "
        f"(needed {needed}, +{run['token_loops'] - needed})  steps {run['steps']}  tokens per decode step {{{histogram}}}"
    )


MIXED = [f"ref_vllmrlt_{s}.json" for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
print("== Ouro, float32, refill against the references")
for s in ("thr05_min2", "thr02_min1", "thr035_min2", "max3", "max2", "fixed4"):
    compare(f"gate, {s}, vs vllm-rlt", f"ref_vllmrlt_{s}.json", f"out_{s}.json")
compare("four settings mixed in one batch, vs vllm-rlt", MIXED, "out_mixed.json")
compare("replay of recorded depths, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", "out_trace_replay.json")
compare("delayed exit, thr05_min2, vs vllm-rlt", "ref_vllmrlt_delayed_thr05_min2.json", "out_delayed_thr05_min2.json")
compare("lookahead gate, thr05_min1, vs plugin", "ref_plugin_lookahead_thr05_min1_ieee.json", "out_lookahead_thr05_min1.json")
compare("K=1, thr02_min1, vs vllm-rlt", "ref_vllmrlt_thr02_min1.json", "out_k1_thr02_min1.json")
compare("K=8, thr02_min1, vs vllm-rlt", "ref_vllmrlt_thr02_min1.json", "out_k8_thr02_min1.json")
compare("at least 4 tokens per step, thr02_min1", "ref_vllmrlt_thr02_min1.json", "out_min4_thr02_min1.json")
compare("at least 4 per step, one prompt at a time", "ref_vllmrlt_thr05_min2.json", "out_min4_one_by_one_thr05_min2.json")
compare("TP=2, thr05_min2, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", "out_tp2_thr05_min2.json")
compare("TP=2, four settings mixed, vs vllm-rlt", MIXED, "out_tp2_mixed.json")
compare("temperature 0.8, vs plugin without refill", "ref_plugin_temperature08_no_refill.json", "out_temperature08_thr05_min2.json")
