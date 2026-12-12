"""Compare token ids and per-token exit depths of two generation result files
(e.g. vllm-rlt as the reference and this plugin as the test).
For each prompt: how many of the generated tokens agree before the first
disagreement, and on those tokens how many exit depths agree.
Then the exit-depth histogram of each side over all generated tokens.
usage: python compare_exit.py <ref.json> <test.json>"""
import json
import sys
from collections import Counter

a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(f"ref={a['impl']} {a['dtype']} {a.get('options', '')}   test={b['impl']} {b['dtype']}")
same_tok = total = same_depth = 0
hist_a, hist_b = Counter(), Counter()
for i, (ra, rb) in enumerate(zip(a["results"], b["results"])):
    ta, tb = ra["token_ids"], rb["token_ids"]
    da, db = ra["exit_depths"], rb["exit_depths"]
    n = min(len(ta), len(tb))
    first = next((j for j in range(n) if ta[j] != tb[j]), n)
    depth_ok = sum(da[j] == db[j] for j in range(first))
    same_tok += first
    same_depth += depth_ok
    total += n
    hist_a.update(da)
    hist_b.update(db)
    print(f"prompt {i}: {first}/{n} tokens identical, exit depths identical on {depth_ok}/{first} of them")
print(f"TOTAL tokens identical before first divergence: {same_tok}/{total}; exit depths identical on {same_depth}/{same_tok} of them")
print("exit depth histogram  ref:", dict(sorted(hist_a.items())), " test:", dict(sorted(hist_b.items())))
