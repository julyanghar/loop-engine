"""Recompute the preloop-gate comparisons from the result files. Needs no GPU.

hf_overrides {"exit_gate_type": "preloop"} on the Loop-SGLang fork of Ouro-1.4B
(KristianS7-Ouro-1.4B, which carries model.preloop_exit_gate): every generated token runs a depth
chosen from its input token's embedding before any loop (see OuroForCausalLM.preloop_ctl).
Prompts ../prompts_ouro_long.json, 64 tokens each, float32 with the Triton dot in IEEE float32.

Two checks:
  - the depths each run recorded equal the depths recomputed from the checkpoint's weights in
    float64 (check_depths.py; needs the checkpoint and torch to read its bfloat16 tensors, so it
    is run separately: python check_depths.py <model_dir> out_full_thr05.json 0.5 2);
  - per-loop execution (eager, per-loop graphs, folded graphs, TP=2) gives the same tokens and
    depths as computing every loop for every token (out_full_*), and computes exactly the
    rows x loops the depths need.
No other engine was run with this gate (the CDB paper's engine has it; not run here).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PROMPTS = json.load(open(HERE.parent / "prompts_ouro_long.json"))["prompt_token_ids"]


def compare(label, ref, out):
    x, y = json.load(open(HERE / ref)), json.load(open(HERE / out))
    tokens = sum(
        next((j for j in range(len(p["token_ids"])) if p["token_ids"][j] != q["token_ids"][j]), len(p["token_ids"]))
        for p, q in zip(x["results"], y["results"])
    )
    depths = sum(p["exit_depths"] == q["exit_depths"] for p, q in zip(x["results"], y["results"]))
    needed = sum(len(p) for p in PROMPTS) * 4 + sum(sum(r["exit_depths"][1:]) for r in y["results"])
    line = f"{label:44s} tokens {tokens}/640  prompts with identical depths {depths}/10"
    if "token_loops" in y:
        line += f"  token-loops {y['token_loops']} (needed {needed})"
    print(line)


compare("threshold 0.5: per-loop execution, eager", "out_full_thr05.json", "out_compact_thr05.json")
compare("threshold 0.5: folded, per-loop graphs", "out_full_thr05.json", "out_fold_graph_thr05.json")
compare("threshold 0.5: TP=2, folded, per-loop graphs", "out_full_thr05.json", "out_tp2_fold_graph_thr05.json")
compare("threshold 0.3, min 1: per_loop, per-loop graphs", "out_full_thr03_min1.json", "out_graph_thr03_min1.json")
