"""MoE-Ouro and Loopie on vLLM 0.35.0, recomputed from the stored outputs. Needs no GPU.

4 prompts, 32 greedy tokens each, bfloat16. v035/ holds the outputs of vLLM 0.35.0 (2026-12-12),
v034/ the outputs of the same script on vLLM 0.34 (2026-11-29) and the two references:
ref-moeouro.json (the authors' xLLM) and ref-loopie.json (HF transformers).
Variants: single, single-eager, pp2, pp2-eager, tp2, ep2 (compiled unless "eager").

For every pair it prints, per prompt, how many of the 32 tokens agree before the first
disagreement, and the gap between the two best log-probabilities of the first file at that
position: a gap of 0 or of one bfloat16 step (0.125) means the two candidates were tied and
rounding picked one.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
VARIANTS = ("single", "single-eager", "pp2", "pp2-eager", "tp2", "ep2")


def load(path):
    return {r["name"]: r for r in json.load(open(HERE / path))["rows"]}


def compare(a, b):
    """Per prompt: tokens equal before the first disagreement, top-2 gap of `a` there (None if all equal),
    and whether the best log-probability is bit-identical on the agreeing tokens."""
    out = []
    for name, ra in a.items():
        rb = b[name]
        ta, tb = ra["token_ids"], rb["token_ids"]
        n = min(len(ta), len(tb))
        first = next((k for k in range(n) if ta[k] != tb[k]), n)
        gap = None if first == n else ra["top2"][first][0][1] - ra["top2"][first][1][1]
        bitwise = all(ra["top2"][k][0][1] == rb["top2"][k][0][1] for k in range(first))
        out.append((name, first, n, gap, bitwise))
    return out


def line(label, rows):
    same = sum(first == n for _, first, n, _, _ in rows)
    detail = "  ".join(f"{name} {first}/{n}" + ("" if gap is None else f" (gap {gap:.3f})") for name, first, n, gap, _ in rows)
    bit = "  log-probabilities bit-identical" if all(b for *_, b in rows) and same == len(rows) else ""
    print(f"  {label:34s} {same}/{len(rows)} prompts all equal{bit}   {detail}")


for model in ("moeouro", "loopie"):
    print(f"== {model}: vLLM 0.35.0 against the reference (first file: reference)")
    ref = load(f"v034/ref-{model}.json")
    for v in VARIANTS:
        line(v, compare(ref, load(f"v035/{model}-{v}.json")))
    print(f"== {model}: vLLM 0.34 against vLLM 0.35.0, same variant (first file: 0.34)")
    for v in VARIANTS:
        line(v, compare(load(f"v034/{model}-{v}.json"), load(f"v035/{model}-{v}.json")))
    print(f"== {model}: two cards against one card on vLLM 0.35.0 (first file: one card)")
    line("pp2-eager vs single-eager", compare(load(f"v035/{model}-single-eager.json"), load(f"v035/{model}-pp2-eager.json")))
    for v in ("pp2", "tp2", "ep2"):
        line(f"{v} vs single", compare(load(f"v035/{model}-single.json"), load(f"v035/{model}-{v}.json")))
