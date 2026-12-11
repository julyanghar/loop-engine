"""Fit the engine step time of every (model, rounds) in results/*.jsonl to
    step_ms = fixed + B * (per_row + per_row_per_1k_history * H / 1000)
B = concurrent requests, H = mean history length during the measured window
(prompt tokens + half of the generated tokens, because the history grows while
we measure). Three parameters, 7 measured points per (model, rounds).
Also prints, for H = 300 and H = 3000, the batch size at which the fixed part
equals the part that grows with B.
usage: python fit.py results/ouro_R4.jsonl [more.jsonl ...]"""
import json
import sys
from collections import defaultdict

import numpy as np

groups = defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        groups[(r["model"], r["rounds"])].append((r["B"], r["T"] + r["n_out"] / 2, r["step_ms"]))

for (model, rounds), pts in sorted(groups.items()):
    B, H, y = (np.array(c, dtype=float) for c in zip(*pts))
    A = np.stack([np.ones_like(B), B, B * H / 1000], axis=1)
    (fixed, row, row_h), *_ = np.linalg.lstsq(A, y, rcond=None)
    err = np.abs(A @ np.array([fixed, row, row_h]) - y) / y
    print(f"{model} R={rounds}: fixed={fixed:.2f} ms  per_row={row:.3f} ms  "
          f"per_row_per_1k_history={row_h:.3f} ms  | fixed per round={fixed / rounds:.2f} ms | "
          f"B where fixed = B-part: H=300 -> {fixed / (row + 0.3 * row_h):.0f}, "
          f"H=3000 -> {fixed / (row + 3 * row_h):.0f} | fit error mean {100 * err.mean():.1f}% max {100 * err.max():.1f}%")
