"""Prefix caching on looped models (2026-12-12): prints the stored results of ../check_prefix_cache.py. Needs no GPU.

One engine with prefix caching runs 10 prompts three times: pass 1 fresh, pass 2 the same prompts again
(whole blocks come from the cache), pass 3 prompts with the same first half and another second half.
"same" counts prompts whose 64 tokens all equal those of an engine without prefix caching.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CASES = (
    ("stock model, float32 (IEEE dot product)", "pc_stock_fp32.json"),
    ("stock model, bfloat16", "pc_stock_bf16.json"),
    ("per-loop execution, folded, graphs, thr 0.5 min 2", "pc_fold_thr05.json"),
    ("per-loop execution, per_loop, graphs, thr 0.5 min 2", "pc_perloop_thr05.json"),
    ("shared KV layout, thr 0.5 min 2", "pc_shared_thr05.json"),
)
for label, name in CASES:
    r = json.load(open(HERE / name))
    n = r["prompts"]
    print(
        f"{label:52s} pass 1 {r['pass1_same']}/{n}   pass 2 {r['pass2_same']}/{n} ({r['pass2_cached_tokens']} tokens from the cache)"
        f"   pass 3 {r['pass3_same']}/{n} ({r['pass3_cached_tokens']} from the cache)"
    )

# ---- 2026-12-13: cached blocks whose KV was not computed at full depth
# prompts_pc_loops.json holds four requests, run one at a time in one engine (loop_control, per_loop layout,
# float32): [0] prompt A with {"loops": 2}; [1] prompt A again with all 4 loops; [2] prompt B with early exit
# (threshold 0.5, at least 2 loops); [3] prompt B plus the 64 tokens [2] generated, as a new prompt, 4 loops.
# out_pc_loops_on.json / _off.json: prefix caching on / off. Request [1] reuses blocks that [0] filled for
# 2 loops only; request [3] reuses a block that holds tokens [2] generated with early exit.
print("\n2026-12-13: blocks in the cache that were not computed at full depth (prefix caching on against off)")
on = json.load(open(HERE / "out_pc_loops_on.json"))["results"]
off = json.load(open(HERE / "out_pc_loops_off.json"))["results"]
hf = json.load(open(HERE.parent / "out_ouro_long_hf_fp32.json"))["results"]
LABELS = (
    "[0] prompt A, loops=2 (cold cache)",
    "[1] prompt A, 4 loops, after [0]",
    "[2] prompt B, early exit",
    "[3] prompt B + the 64 tokens of [2], 4 loops",
)
for i, label in enumerate(LABELS):
    p, q = off[i], on[i]
    first = next((j for j in range(64) if p["token_ids"][j] != q["token_ids"][j]), 64)
    worst = max([0.0] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"{label:46s} tokens {first}/64  max |dlogprob| on those {worst:.1e}")
for name, res in (("off", off), ("on", on)):
    same = next((j for j in range(64) if res[1]["token_ids"][j] != hf[9]["token_ids"][j]), 64)
    print(f"[1] against HF float32 (4 loops), prefix caching {name}: tokens {same}/64")
