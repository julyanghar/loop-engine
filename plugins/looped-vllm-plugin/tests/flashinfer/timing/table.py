"""Decode step time under FlashAttention 2 and under FlashInfer, 2026-12-14. Needs no GPU.

Same measurement as the table "decode 每步时间" of ../../../README.md (../../time_decode_steps.py): Ouro-1.4B,
bfloat16, one card (GPU 7), clocks not locked; b short prompts (5 to 39 tokens) together, 256 tokens each, the
wall time of the second run divided by 256, in milliseconds. One measurement per cell; the row measured twice
(graphs_thr05 and graphs_thr05_run2) shows how far one measurement moves (up to 9%).
  fa2_* / fi_*    the attention backend
  stock           stock vLLM (compiled, one CUDA graph per step, no loop control), all 4 loops
  graphs_fixed4   per-loop execution on per-loop CUDA graphs, all 4 loops
  graphs_thr05    the same with exit threshold 0.5, at least 2 loops
  folded_thr05    folded KV layout with per-loop graphs, threshold 0.5
  refill_thr05    refill (folded layout, K = 1), threshold 0.5

usage: python table.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROWS = ["stock", "graphs_fixed4", "graphs_thr05", "graphs_thr05_run2", "folded_thr05", "refill_thr05"]
SIZES = (1, 8, 32, 128)


def ms(name):
    return {r["batch"]: r["ms_per_step"] for r in json.load(open(HERE / f"{name}.json"))["rows"]}


print(f"{'':20s} {'FlashAttention 2':>27s}   {'FlashInfer':>27s}   FlashInfer / FlashAttention 2")
print(f"{'rows b =':20s} " + " ".join(f"{b:6d}" for b in SIZES) + "   " + " ".join(f"{b:6d}" for b in SIZES))
for row in ROWS:
    a, b = ms("fa2_" + row), ms("fi_" + row)
    print(f"{row:20s} " + " ".join(f"{a[k]:6.1f}" for k in SIZES) + "   " + " ".join(f"{b[k]:6.1f}" for k in SIZES)
          + "   " + " ".join(f"{b[k] / a[k]:.2f}" for k in SIZES))
