"""Compare two generation result files token by token.
For each prompt: how many of the 64 greedy tokens agree before the first
disagreement, and the largest absolute difference of the chosen token's
log-probability over the agreeing steps. At the first disagreement, print the
reference's top-1/top-2 log-prob gap (a near-tie means rounding, not a bug).
usage: python compare.py <ref.json> <test.json>"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(f"ref={a['impl']} {a['dtype']}   test={b['impl']} {b['dtype']}")
total_same, total = 0, 0
worst = 0.0
for i, (ra, rb) in enumerate(zip(a["results"], b["results"])):
    ta, tb = ra["token_ids"], rb["token_ids"]
    n = min(len(ta), len(tb))
    first = next((j for j in range(n) if ta[j] != tb[j]), n)
    d = max(
        (abs(ra["top_logprobs"][j][0][1] - rb["top_logprobs"][j][0][1]) for j in range(first)),
        default=0.0,
    )
    worst = max(worst, d)
    total_same += first
    total += n
    msg = f"prompt {i}: {first}/{n} tokens identical, max |dlogprob| on them = {d:.2e}"
    if first < n:
        top = ra["top_logprobs"][first]
        msg += f" | at step {first}: ref top1-top2 gap = {top[0][1] - top[1][1]:.4f}"
    print(msg)
print(f"TOTAL identical-before-first-divergence: {total_same}/{total}, worst |dlogprob| = {worst:.2e}")
