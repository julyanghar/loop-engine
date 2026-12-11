"""Arithmetic only: how much engine step time Ouro could save at most if the
engine supported per-token early exit, using
  - the measured step times at 1..4 rounds (results/ouro_R{1..4}.jsonl), and
  - the exit-round histograms of generated tokens from the trajectory replay
    (../../第五猜想-多卡并行策略与KV放置/pilot/logs/replay_missing_kv.log; 150 questions,
    43,294 generated tokens).
Model of an engine with early exit and NO refilling of freed rows:
  round r of a step is executed iff at least one of the B rows needs it
  (rows are treated as independent draws from the histogram); a row that has
  exited costs nothing in later rounds; handling of missing KV costs nothing.
So this is an upper bound on the saving.
step(B, R) is taken from the fit  fixed0 + R * (fixed_r + B * row_r)  at the
mean history of the measured (B, T=300) point.
usage: python exit_upper_bound.py"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = {  # exit round 1..4 -> number of generated tokens
    0.3: [1, 28502, 14563, 228],
    0.5: [0, 8437, 31111, 3746],
    0.7: [0, 0, 23374, 19920],
}

pts = []  # (R, B, H, step_ms)
for R in (1, 2, 3, 4):
    for line in open(os.path.join(HERE, "..", "results", f"ouro_R{R}.jsonl")):
        r = json.loads(line)
        pts.append((R, r["B"], r["T"] + r["n_out"] / 2, r["step_ms"]))
R, B, H, y = (np.array(c, dtype=float) for c in zip(*pts))
# step = c0 + R*c1 + R*B*c2 + R*B*H/1000*c3
A = np.stack([np.ones_like(R), R, R * B, R * B * H / 1000], axis=1)
c, *_ = np.linalg.lstsq(A, y, rcond=None)
err = np.abs(A @ c - y) / y
print(f"fit over {len(y)} points: step_ms = {c[0]:.2f} + R*({c[1]:.3f} + B*({c[2]:.4f} + {c[3]:.3f}*H/1000)); "
      f"error mean {100 * err.mean():.1f}% max {100 * err.max():.1f}%")

for q, hist in HIST.items():
    p = np.array(hist) / sum(hist)
    need = p[::-1].cumsum()[::-1]          # need[r-1] = P(a row needs round r)
    print(f"q={q}: mean exit round {sum((i + 1) * x for i, x in enumerate(p)):.3f}, "
          f"row-rounds needed / full = {need.sum() / 4:.3f}")
    for b, h in ((1, 655), (8, 595), (32, 505), (64, 446)):
        per_round_fixed, per_round_row = c[1], b * (c[2] + c[3] * h / 1000)
        full = c[0] + 4 * (per_round_fixed + per_round_row)
        run = 1 - (1 - need) ** b           # P(round r is executed at all)
        early = c[0] + (run * per_round_fixed).sum() + (need * per_round_row).sum()
        print(f"   B={b:2d} H={h}: full {full:6.2f} ms -> with exit {early:6.2f} ms, saving {100 * (1 - early / full):4.1f}% "
              f"(P(round 3 / round 4 executed) = {run[2]:.3f} / {run[3]:.3f})")
