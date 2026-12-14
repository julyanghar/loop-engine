"""Prefix caching across two turns of a conversation, with early exit. Needs no GPU.

vLLM (prefix caching is on by default) caches every full KV block, the blocks a request filled while
decoding included. A second request whose prompt is "first prompt + first output" reuses them. A token
generated with early exit left the loops at its exit depth; the same token computed as part of a prompt runs
all loops. So with early exit the second turn's result depends on whether those blocks come from the cache.

../../check_prefix_cache_decode.py: an engine with prefix caching runs every prompt (turn 1, 128 tokens) and
then "prompt + its turn-1 output" (turn 2, 64 tokens); an engine without prefix caching does the same.
Ouro-1.4B, bfloat16, FlashAttention 2, vLLM's batch-invariant mode (so a difference is not rounding),
../../prompts_ouro_long.json, one request at a time. Run on 2026-12-14.
  out_plain        loop control on, no exit (all 4 loops): the control
  out_ctl_thr05    exit threshold 0.5, at least 2 loops
  out_ctl_thr02    exit threshold 0.2, at least 1 loop
  out_graph_thr05  threshold 0.5 with per-loop execution on CUDA graphs
Each line: prompts whose turn-1 result is bit-identical in the two engines; for turn 2: prompts with the same
tokens, prompts with bit-identical results (tokens and five best log-probabilities), tokens before the first
difference, the largest gap of the best log-probability before it; then how many prompt tokens of turn 2 came
from the cache and how many of those were generated in turn 1.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
for name in ("plain", "ctl_thr05", "ctl_thr02", "graph_thr05"):
    r = json.load(open(HERE / f"out_{name}.json"))
    a, b = r["cached"], r["fresh"]
    turn1 = sum(x["token_ids"] == y["token_ids"] and x["top_logprobs"] == y["top_logprobs"] for x, y in zip(a["turn1"], b["turn1"]))
    same = sum(x["token_ids"] == y["token_ids"] for x, y in zip(a["turn2"], b["turn2"]))
    identical = sum(x["token_ids"] == y["token_ids"] and x["top_logprobs"] == y["top_logprobs"] for x, y in zip(a["turn2"], b["turn2"]))
    tokens = total = 0
    worst = 0.0
    for x, y in zip(a["turn2"], b["turn2"]):
        n = len(x["token_ids"])
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
    cached = [x["num_cached_tokens"] for x in a["turn2"]]
    generated = sum(max(0, c - n) for c, n in zip(cached, r["prompt_lens"]))
    prompts = len(cached)
    print(f"{name:12s} turn 1 identical {turn1}/{prompts}   turn 2: same tokens {same}/{prompts}, bit-identical {identical}/{prompts},"
          f" tokens before the first difference {tokens}/{total}, largest log-prob gap {worst:.2g}")
    print(f"{'':12s} turn-2 prompt tokens from the cache: {sum(cached)} of {sum(r['prompt_lens']) + prompts * r['turn1_tokens']},"
          f" of them generated in turn 1: {generated} of {prompts * r['turn1_tokens']}")
