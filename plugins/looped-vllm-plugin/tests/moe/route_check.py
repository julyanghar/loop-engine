"""Why Loopie's TP=2 differs from one card by 0.036 in a log-probability in float32: expert choices.

Reads the logs written by route_shim/sitecustomize.py (one .npy per process: for every select_experts
call the chosen expert ids of every token, sorted, and the margin = router score of the k-th expert minus
the (k+1)-th) and the outputs of the four runs in f32/route/. Needs no GPU, but the .npy logs are not in
the repository (8.5 MB each): they are rewritten by the commands in ../../README.md.

usage: python route_check.py <dir with route_single.*.npy route_tp2.*.npy replay_single.* replay_tp2.*>
The output of 2026-12-14 is in f32/route/summary.txt.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LOGS = Path(sys.argv[1])


def load(path):
    calls = []
    with open(path, "rb") as f:
        while True:
            try:
                ids = np.load(f)
                margin = np.load(f)
            except (EOFError, ValueError):
                break
            calls.append((ids, margin))
    return calls


def one(pattern):
    return sorted(glob.glob(str(LOGS / pattern)))[0]


prompt_len = len(json.load(open(HERE / "f32/route/prompts_loopie_cnn3k.json"))["prompt_token_ids"][0])
single, tp2 = load(one("route_single.*.npy")), load(one("route_tp2.*.npy"))
start = next(i for i, call in enumerate(single) if call[0].shape[0] == prompt_len)  # calls before it: warm-up runs
moe_calls = sum(call[0].shape[0] == prompt_len for call in single)  # MoE calls of one forward pass
print(f"calls per run: {len(single)} (TP=2 rank 0: {len(tp2)}); the first {start} are vLLM's warm-up runs on dummy input")
print(f"the request: prompt of {prompt_len} tokens = {moe_calls} MoE calls, then {(len(single) - start - moe_calls) // moe_calls} decode steps of {moe_calls} calls; {single[start][0].shape[1]} experts per token")
real_a, real_b = single[start:], tp2[start:]
decisions = sum(x[0].shape[0] for x in real_a)
differ = [int((x[0] != y[0]).any(axis=1).sum()) for x, y in zip(real_a, real_b)]
margins = np.concatenate([x[1] for x in real_a])
print("\n== one card against TP=2, nothing forced")
print(f"decisions (call x token): {decisions}; with a different expert set: {sum(differ)} ({100 * sum(differ) / decisions:.1f}%)")
print(f"margin on one card: median {np.median(margins):.3g}, 1st percentile {np.percentile(margins, 1):.3g}, smallest {margins.min():.3g}; below 1e-5: {int((margins < 1e-5).sum())}")
print("tokens with a different expert set, per MoE call of the prompt:", differ[:moe_calls])
print(f"decode: {sum(differ[moe_calls:])} of {len(differ) - moe_calls} decisions differ")
first = next(i for i, n in enumerate(differ) if n)
rows = np.flatnonzero((real_a[first][0] != real_b[first][0]).any(axis=1))
print(f"first call with a difference: MoE call {first + 1} of the prompt; decisions before it, all identical: {sum(x[0].shape[0] for x in real_a[:first])}")
for row in rows:
    print(f"  token {row}: margin {real_a[first][1][row]:.3g} on one card, {real_b[first][1][row]:.3g} on TP=2")
    print(f"    one card chose {real_a[first][0][row].tolist()}\n    TP=2 chose     {real_b[first][0][row].tolist()}")
shift = np.concatenate([np.abs(x[1] - y[1]) for x, y in zip(real_a[:first], real_b[:first])])
print(f"how far the two runs' margins are apart before that call: median {np.median(shift):.3g}, largest {shift.max():.3g}")

print("\n== expert sets forced to the one-card record (weights from the run's own router scores)")
for label, pattern in (("one card replaying itself", "replay_single.*"), ("TP=2 replaying one card", "replay_tp2.*")):
    notes = [line.split() for line in open(one(pattern + ".forced.txt"))]
    forced = [(int(c) - start + 1, int(n)) for c, _, n, _ in notes if int(c) >= start and int(n)]
    error = max(float(e) for c, _, _, e in notes if int(c) >= start)
    after = load(one(pattern + ".npy"))[start:]
    left = sum(int((x[0] != y[0]).any(axis=1).sum()) for x, y in zip(real_a, after))
    print(f"{label}: forced rows {sum(n for _, n in forced)} (MoE call, rows): {forced}; decisions still different afterwards: {left}; recomputed weights against vLLM's on the request's calls: largest difference {error:.2g}")

print("\n== outputs against the one-card run (32 tokens)")
ref = json.load(open(HERE / "f32/route/out_loopie-single.json"))["results"][0]
for label, name in (("one card replaying itself", "loopie-single-replay"), ("TP=2", "loopie-tp2"), ("TP=2 replaying one card", "loopie-tp2-replay")):
    out = json.load(open(HERE / f"f32/route/out_{name}.json"))["results"][0]
    gaps = [abs(x[0][1] - y[0][1]) for x, y in zip(ref["top_logprobs"], out["top_logprobs"])]
    identical = sum(x == y for x, y in zip(ref["top_logprobs"], out["top_logprobs"]))
    print(f"{label:28s} same tokens: {ref['token_ids'] == out['token_ids']}; positions with bit-identical top-5 log-probs: {identical}/{len(gaps)}; top-1 log-prob gap: largest {max(gaps):.2g}, median {np.median(gaps):.2g}")
