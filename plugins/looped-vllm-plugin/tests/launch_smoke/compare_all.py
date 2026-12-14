"""Smoke test of the launch scripts in ../../launch (2026-12-13), from the stored outputs. Needs no GPU.

Every script started a server for the stock Ouro-1.4B (float32, Triton dot product in IEEE float32,
2,048 tokens per step, 16 GiB of KV per engine); ../serve_client.py sent the 10 prompts of
../prompts_ouro_long.json at once. Reference: HF float32 (../out_ouro_long_hf_fp32.json).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
ref = json.load(open(HERE.parent / "out_ouro_long_hf_fp32.json"))["results"]
for name, label in (
    ("single", "serve_single.sh, one GPU"),
    ("tp2", "serve_tp.sh, TP=2"),
    ("tp2dbo", "serve_tp_dbo.sh, TP=2 with DBO"),
    ("pp2", "serve_pp.sh, PP=2"),
    ("dp2", "serve_dp.sh, two replicas"),
):
    out = json.load(open(HERE / f"serve_{name}.json"))["results"]
    same = total = 0
    worst = 0.0
    for p, q in zip(ref, out):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"{label:32s} tokens {same}/{total}  max |dlogprob| {worst:.1e}")

# Two replicas: do both really serve? The 10 prompts were sent to replica 0 only, then to replica 1 only
# (../serve_client.py --dp-rank, header X-data-parallel-rank). dp2_request_counts.txt holds the server's
# vllm:request_success_total per engine after each pass: 10 / 0, then 10 / 10.
print("serve_dp.sh, all 10 requests sent to one replica")
for rank in (0, 1):
    out = json.load(open(HERE / f"serve_dp2_rank{rank}.json"))["results"]
    same = total = 0
    worst = 0.0
    for p, q in zip(ref, out):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"  replica {rank:<22d} tokens {same}/{total}  max |dlogprob| {worst:.1e}")
