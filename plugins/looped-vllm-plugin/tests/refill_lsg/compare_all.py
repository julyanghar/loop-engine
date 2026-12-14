"""Refill against Loop-SGLang. Needs no GPU.

Refill had only been compared with vllm-rlt (../refill). Loop-SGLang refills by default too, and only
runs in bfloat16, where two engines round differently and part ways where the two best tokens are
(nearly) tied. So this is not a token-for-token check; three things are looked at:
  - refill against this plugin without refill, same batch: the output should not change;
  - refill against Loop-SGLang, compared with how far this plugin without refill agrees with it;
  - where they part, the gap between the two best log-probabilities (a tie means rounding).
The Loop-SGLang references are the ones of 2026-12-12 in ../loop_control (ref_loopsgl_bf16_*), made one
prompt at a time; the plugin's outputs without refill of that day are there too (out_bf16_*).

Ouro-1.4B (the lookahead gate: the Loop-SGLang authors' weights), bfloat16, FlashAttention 2, folded KV
layout with per-loop CUDA graphs, async scheduling off as on 2026-12-12, ../prompts_ouro_long.json
(10 prompts, 64 greedy tokens each), exit threshold 0.5, min 1 loop. Run on 2026-12-13.
  out_one_refill_*     refill on, one prompt at a time. A lone request never starts a token early (the
                       step ends once it has its token), so this only shows that turning refill on
                       changes nothing for a single request.
  out_all_norefill_*   10 prompts together, refill off
  out_all_refill_*     10 prompts together, refill on: here requests do start tokens early

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
LC = HERE.parent / "loop_control"


def compare(label, ref_path, out_path):
    if not (ref_path.exists() and out_path.exists()):
        print(f"{label:62s} (not run)")
        return
    a, b = json.load(open(ref_path)), json.load(open(out_path))
    tokens = total = depths = depth_total = 0
    gaps = []
    for x, y in zip(a["results"], b["results"]):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        if "exit_depths" in x and "exit_depths" in y:
            for j in range(first):
                if x["exit_depths"][j] is not None:
                    depth_total += 1
                    depths += x["exit_depths"][j] == y["exit_depths"][j]
        if first < n:
            top = (x if "top_logprobs" in x else y)["top_logprobs"][first]
            gaps.append(top[0][1] - top[1][1])
    line = f"{label:62s} tokens {tokens}/{total}  depths {depths}/{depth_total}"
    if gaps:
        line += "  gaps where they part: " + " ".join(f"{g:.3f}" for g in sorted(gaps))
    print(line)


SETTINGS = [
    ("gate, thr 0.5", "thr05", "thr05_min1"),
    ("exit takes effect one loop later, thr 0.5", "delayed_thr05", "delay_thr05_min1"),
    ("lookahead gate, thr 0.5", "lookahead_thr05", "lookahead_thr05_min1"),
]
OLD = {"thr05_min1": "out_bf16_thr05_min1.json", "delay_thr05_min1": "out_bf16_delayed_thr05_min1.json", "lookahead_thr05_min1": "out_bf16_lookahead_thr05_min1.json"}
for label, ref, name in SETTINGS:
    sgl = LC / f"ref_loopsgl_bf16_{ref}.json"
    print(f"== {label}")
    compare("one at a time: no refill (12/12) vs refill", LC / OLD[name], HERE / f"out_one_refill_{name}.json")
    compare("one at a time: Loop-SGLang vs no refill (12/12)", sgl, LC / OLD[name])
    compare("one at a time: Loop-SGLang vs refill", sgl, HERE / f"out_one_refill_{name}.json")
    compare("10 together: no refill vs refill", HERE / f"out_all_norefill_{name}.json", HERE / f"out_all_refill_{name}.json")
    compare("10 together: Loop-SGLang vs no refill", sgl, HERE / f"out_all_norefill_{name}.json")
    compare("10 together: Loop-SGLang vs refill", sgl, HERE / f"out_all_refill_{name}.json")
