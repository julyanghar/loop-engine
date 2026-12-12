"""Recompute the self-speculation comparisons from the result files. Needs no GPU.

Self-speculation must not change the output, and it must take the same decisions as the
engine it is ported from (vllm-rlt, block mode, same number of proposals K and draft loops d).
Each line compares one run of this plugin (out_*.json) with vllm-rlt's run of the same setting
(ref_vllmrlt_k<K>_d<d>.json), on the 10 prompts of ../prompts_ouro_long.json, 64 tokens each:
  tokens        generated tokens that agree with vllm-rlt (with speculation) before the first
                disagreement, and the same against vllm-rlt without speculation
  steps         prompts for which every step committed the same number of tokens as in
                vllm-rlt (1 for the step that ends the prompt, then accepted proposals + 1)
  accepted      proposals accepted, plugin / vllm-rlt (summed over the rounds of all prompts)
  kept          verification rows that continued from the state the draft passes had reached
                (folded KV layout only), and a check that every row of every step reached all
                4 loops: computed token-loops + d x kept rows = 4 x rows
bfloat16: against this plugin without speculation; rounding depends on the rows of a kernel
call, so the two part where the two best tokens are (nearly) tied ("gap a/b").

Pipeline mode (out_pipeline_*.json, against ref_vllmrlt_pipeline_k<K>_d<d>.json): one token is
committed per step, after a number of sub-steps (each runs d loops on all tokens in flight).
  sub-steps     the sub-steps of every decode step of the plugin against the engine steps
                vllm-rlt took from one commit to the next ("steps_per_commit"). They can only
                agree when the prompts are run one at a time: with several requests in a
                step, the plugin's step lasts until the slowest request has its token.

timing/: decode time per token (see ../time_decode_steps.py and ../time_decode_steps_rlt.py).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PLAIN = json.load(open(HERE.parent / "loop_control" / "ref_vllmrlt_fixed4.json"))["results"]


def first_difference(a, b):
    n = min(len(a), len(b))
    return next((j for j in range(n) if a[j] != b[j]), n), n


def compare(label, setting, out, draft_loops):
    ref = json.load(open(HERE / f"ref_vllmrlt_{setting}.json"))["results"]
    run = json.load(open(HERE / out))
    tokens = plain = total = same_steps = accepted = accepted_ref = 0
    for x, y, z in zip(ref, run["results"], PLAIN):
        first, n = first_difference(x["token_ids"], y["token_ids"])
        tokens += first
        total += n
        plain += first_difference(z["token_ids"], y["token_ids"])[0]
        same_steps += x["tokens_per_step"] == y["tokens_per_step"]
        accepted += sum(c - 1 for c in y["tokens_per_step"][1:])
        accepted_ref += sum(c - 1 for c in x["tokens_per_step"][1:])
    all_loops = run["token_loops"] + draft_loops * run["kept_rows"] == 4 * run["step_rows"]
    print(
        f"{label:36s} tokens {tokens}/{total} (no speculation: {plain}/{total})  steps {same_steps}/{len(ref)}  "
        f"accepted {accepted}/{accepted_ref}  kept {run['kept_rows']} ({'all rows reach 4 loops' if all_loops else 'MISMATCH'})"
    )


print("== Ouro, float32 (Triton dot in IEEE float32), against vllm-rlt's self-speculation")
for k, d in ((4, 2), (2, 2), (8, 2), (4, 1), (4, 3)):
    compare(f"folded KV, K={k}, {d} draft loops", f"k{k}_d{d}", f"out_folded_k{k}_d{d}.json", d)
compare("folded KV, K=4, 2, one prompt at a time", "k4_d2", "out_folded_one_by_one_k4_d2.json", 2)
compare("per_loop KV (nothing kept), K=4, 2", "k4_d2", "out_per_loop_k4_d2.json", 2)
compare("TP=2, folded KV, K=4, 2", "k4_d2", "out_tp2_folded_k4_d2.json", 2)
compare("TP=2, folded KV, K=8, 2", "k8_d2", "out_tp2_folded_k8_d2.json", 2)



def compare_pipeline(label, setting, out, one_by_one):
    ref = json.load(open(HERE / f"ref_vllmrlt_pipeline_{setting}.json"))["results"]
    run = json.load(open(HERE / out))
    tokens = plain = total = 0
    for x, y, z in zip(ref, run["results"], PLAIN):
        first, n = first_difference(x["token_ids"], y["token_ids"])
        tokens += first
        total += n
        plain += first_difference(z["token_ids"], y["token_ids"])[0]
    want = [s for x in ref for s in x["steps_per_commit"][1:]]
    line = f"{label:36s} tokens {tokens}/{total} (no speculation: {plain}/{total})  "
    line += f"sub-steps {sum(run['substeps'])} in {len(run['substeps'])} decode steps"
    if one_by_one:
        line += f", vllm-rlt {sum(want)} for {len(want)} commits, step by step {'identical' if run['substeps'] == want else 'DIFFERENT'}"
    print(line)


def compare_bf16(label, out):
    ref = json.load(open(HERE / "ref_plugin_bf16_no_speculation.json"))["results"]
    run = json.load(open(HERE / out))["results"]
    tokens = total = 0
    notes = []
    for i, (x, y) in enumerate(zip(ref, run)):
        first, n = first_difference(x["token_ids"], y["token_ids"])
        tokens += first
        total += n
        if first < n:
            a, b = x["top_logprobs"][first], y["top_logprobs"][first]
            notes.append(f"p{i}@{first} gap {a[0][1] - a[1][1]:.3f}/{b[0][1] - b[1][1]:.3f}")
    print(f"{label:36s} tokens {tokens}/{total}  parts at: {', '.join(notes)}")


print("== Ouro, float32, pipeline mode against vllm-rlt's pipeline mode")
for k, d in ((4, 1), (4, 2), (2, 1), (8, 1)):
    compare_pipeline(f"one prompt at a time, K={k}, d={d}", f"k{k}_d{d}", f"out_pipeline_one_by_one_k{k}_d{d}.json", True)
compare_pipeline("10 prompts together, K=4, d=1", "k4_d1", "out_pipeline_k4_d1.json", False)
compare_pipeline("10 prompts together, K=4, d=2", "k4_d2", "out_pipeline_k4_d2.json", False)
compare_pipeline("TP=2, 10 together, K=4, d=1", "k4_d1", "out_pipeline_tp2_k4_d1.json", False)

print("== Ouro, bfloat16, against this plugin without speculation")
compare_bf16("block mode, folded KV, K=4, d=2", "out_bf16_folded_k4_d2.json")
compare_bf16("pipeline, one at a time, K=4, d=1", "out_pipeline_bf16_one_by_one_k4_d1.json")
