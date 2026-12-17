"""Bit-exact comparison of runs of tests/gen_vllm.py. usage: check.py <dir> <reference name> <names...>"""
import json
import sys

d, ref, names = sys.argv[1], sys.argv[2], sys.argv[3:]
load = lambda n: json.load(open(f"{d}/{n}.json"))["results"]
R = load(ref)
for name in names:
    try:
        X = load(name)
    except FileNotFoundError:
        print(f"{name:26s} NO RESULT")
        continue
    total = same = depth_same = depths = 0
    worst, first, gaps = 0.0, [], []
    for i, (a, b) in enumerate(zip(R, X)):
        ta, tb = a["token_ids"], b["token_ids"]
        agree = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        total += len(ta)
        same += sum(x == y for x, y in zip(ta, tb))
        if agree < len(ta):
            first.append((i, agree))
            # How close was it? log-prob of the reference's token minus that of the other run's, both in the reference.
            at = {t: p for t, p in a["top_logprobs"][agree]}
            gaps.append(round(at[ta[agree]] - at.get(tb[agree], -99.0), 2))
        for la, lb in zip(a["top_logprobs"][:agree], b["top_logprobs"][:agree]):
            da, db = {t: p for t, p in la}, {t: p for t, p in lb}
            worst = max([worst] + [abs(da[k] - db[k]) for k in da if k in db] + ([9.9] if set(da) != set(db) else []))
        if a.get("exit_depths") and b.get("exit_depths"):
            depths += min(len(a["exit_depths"]), len(b["exit_depths"]))
            depth_same += sum(x == y for x, y in zip(a["exit_depths"], b["exit_depths"]))
    print(f"{name:26s} tokens {same}/{total}  exit rounds {depth_same}/{depths}  largest log-prob difference {worst:.2e}" + (f"  first differences (prompt, token) {first[:8]}, how far ahead the reference's token was there: {gaps[:8]}" if first else "  IDENTICAL" if worst == 0 and depth_same == depths else ""))
