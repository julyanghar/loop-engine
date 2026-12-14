"""Loop control with vLLM's dual batch overlap (enable_dbo) on TP=2. Needs no GPU.

DBO runs a step as two microbatches, each a call of the model on its half of the step's tokens. vLLM
splits the per-token inputs it knows; the plugin's loop_ctl (one row of exit settings per token) is not
one of them, so before the change of 2026-12-13 the first split step failed (before_fix_error.txt).
Now the models take their own rows (dbo_current_ubatch_token_offset), and per-loop execution
(loop_compact) refuses to start with DBO.

Ouro-1.4B, TP=2 on two cards, float32, Triton dot product in IEEE float32, async scheduling on,
../prompts_ouro_long.json (10 prompts together, 64 greedy tokens each). Exit settings "mixed": four
settings, one per prompt in turn; a microbatch that took the wrong rows would apply another request's
setting, which changes the exit depths (and, for 7 of the 10 prompts, the tokens).
  out_tp2_*                TP=2 without DBO (the reference), eager
  out_dbo_force_*          DBO with both thresholds at 2: every step with 2 or more tokens is split
  out_dbo_default_mixed    DBO with vLLM's default thresholds: only the prompt steps are split
  out_comp_*               the same two (no DBO / every step split) compiled with CUDA graphs, vLLM's
                           default mode, which cannot record exit depths
  probe_*.txt              lines of LOOPED_DBO_PROBE=1 from the worker logs: sizes of the two microbatches
                           of the split steps number 1, 2, 4, 8, ... (two workers, so every line twice)

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    if not ((HERE / ref).exists() and (HERE / out).exists()):
        print(f"{label:44s} (not run)")
        return
    a, b = json.load(open(HERE / ref))["results"], json.load(open(HERE / out))["results"]
    tokens = total = depths = 0
    worst = 0.0
    has_depths = "exit_depths" in a[0] and "exit_depths" in b[0]
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
        if has_depths:
            depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    line = f"{label:44s} tokens {tokens}/{total}"
    line += f"  depths {depths}/{tokens}" if has_depths else "  depths (not recorded)"
    print(line + f"  max |dlogprob| {worst:.2g}")


print("== eager, against TP=2 without DBO")
compare("DBO, every step split, thr 0.5", "out_tp2_thr05.json", "out_dbo_force_thr05.json")
compare("DBO, every step split, mixed", "out_tp2_mixed.json", "out_dbo_force_mixed.json")
compare("DBO, default thresholds, mixed", "out_tp2_mixed.json", "out_dbo_default_mixed.json")
print("== compiled with CUDA graphs, against compiled TP=2 without DBO")
compare("DBO, every step split, mixed", "out_comp_tp2_mixed.json", "out_comp_dbo_force_mixed.json")
print("== how much the test can see: the mixed run against the thr 0.5 run (both without DBO)")
a = json.load(open(HERE / "out_tp2_mixed.json"))["results"]
b = json.load(open(HERE / "out_tp2_thr05.json"))["results"]
print(f"prompts whose tokens differ between the two settings: {sum(x['token_ids'] != y['token_ids'] for x, y in zip(a, b))}/{len(a)}")
for name in ("probe_dbo_force_thr05.txt", "probe_dbo_force_mixed.txt", "probe_dbo_default_mixed.txt", "probe_comp_dbo_force_mixed.txt"):
    print(f"== {name}")
    print("".join(sorted({line.split("LOOPED_DBO_PROBE", 1)[1] for line in open(HERE / name) if "split step" in line})), end="")
