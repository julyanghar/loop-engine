"""Huginn with a whole-request loop count: every token of the request, prompt included, runs n rounds
(per-request {"loops": n}). Needs no GPU.

The reference is HF with num_steps=n in every forward call (../gen_hf.py huginn ... '{"mean_recurrence": n}').
Huginn-0125, float32, Triton dot product in IEEE float32, all-zero initial state, ../prompts_huginn.json
(8 prompts, 64 greedy tokens), the 8 prompts submitted together, prefix caching off (a request with fewer
loops than the model has is refused when prefix caching is on).
  ref_hf_steps8 / ref_hf_steps16   HF, 8 / 16 rounds (32 rounds: ../out_huginn_hf_fp32.json)
  out_ctl_loops8 / out_ctl_loops16 the plugin, loop control only, every request {"loops": 8} / {"loops": 16}
  out_graph_loops8                 the same on per-loop CUDA graphs
  out_ctl_mixed / out_graph_mixed  the requests carry {"loops": 8}, {"loops": 16}, {} in turn: requests with
                                   different loop counts in one batch, each compared with its own reference
  out_ovr_steps8                   the engine loaded as an 8-round model (hf_overrides mean_recurrence=8),
                                   no loop control
Each line: tokens equal to the reference, the largest gap of the best log-probability, and how many of the
recorded exit depths equal the request's loop count.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
FULL = HERE.parent / "out_huginn_hf_fp32.json"


def results(name):
    return json.load(open(name if isinstance(name, Path) else HERE / name))["results"]


def compare(label, refs, out, loops):
    refs, b = [results(r) for r in refs], results(out)
    tokens = total = right = depths = 0
    worst = 0.0
    for i, y in enumerate(b):
        x = refs[i % len(refs)][i]
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
        if "exit_depths" in y:
            right += sum(int(d) == loops[i % len(loops)] for d in y["exit_depths"])
            depths += len(y["exit_depths"])
    line = f"{label:46s} tokens {tokens}/{total}  max |dlogprob| {worst:.1e}"
    print(line + (f"  depths equal to the request's loops {right}/{depths}" if depths else "  (depths not recorded)"))


compare("loops 8, loop control", ["ref_hf_steps8.json"], "out_ctl_loops8.json", [8])
compare("loops 16, loop control", ["ref_hf_steps16.json"], "out_ctl_loops16.json", [16])
compare("loops 8, per-loop graphs", ["ref_hf_steps8.json"], "out_graph_loops8.json", [8])
compare("loops 8 / 16 / 32 in turn, loop control", ["ref_hf_steps8.json", "ref_hf_steps16.json", FULL], "out_ctl_mixed.json", [8, 16, 32])
compare("loops 8 / 16 / 32 in turn, per-loop graphs", ["ref_hf_steps8.json", "ref_hf_steps16.json", FULL], "out_graph_mixed.json", [8, 16, 32])
compare("engine loaded with 8 rounds, no loop control", ["ref_hf_steps8.json"], "out_ovr_steps8.json", [8])
print("how far the references are apart (prompts with identical tokens, of 8):")
a, b, c = results("ref_hf_steps8.json"), results("ref_hf_steps16.json"), results(FULL)
print("  HF 8 rounds against 16 rounds:", sum(x["token_ids"] == y["token_ids"] for x, y in zip(a, b)))
print("  HF 16 rounds against 32 rounds:", sum(x["token_ids"] == y["token_ids"] for x, y in zip(b, c)))
