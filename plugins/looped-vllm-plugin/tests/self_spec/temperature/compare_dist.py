"""Compare the output distributions of sample_dist.py runs. Needs no GPU.

For each position k (and for the first two tokens jointly) it prints the total variation
distance between the empirical distributions of two runs, TV = 1/2 sum_x |P(x) - Q(x)|, where
P and Q are frequencies over the same number of samples. Two runs of one correct sampler with
different seeds show the size of the sampling noise; a run whose TV to them is clearly larger
samples a different distribution. Also a chi-square test on the first two tokens jointly
(categories with at least 5 expected samples; the rest pooled).

usage: python compare_dist.py <reference_a.json> <reference_b.json> <test.json> [...]
"""
import json
import math
import sys
from collections import Counter


def tv(p, q, n):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys) / n


def chi_square(p, q):
    # Two-sample test on counts p, q (same total): statistic and degrees of freedom.
    keys = sorted(set(p) | set(q), key=lambda k: -(p.get(k, 0) + q.get(k, 0)))
    big = [k for k in keys if (p.get(k, 0) + q.get(k, 0)) / 2 >= 5]
    rest_p = sum(p.get(k, 0) for k in keys if k not in big)
    rest_q = sum(q.get(k, 0) for k in keys if k not in big)
    cells = [(p.get(k, 0), q.get(k, 0)) for k in big] + ([(rest_p, rest_q)] if rest_p + rest_q else [])
    stat = sum((a - b) ** 2 / (a + b) for a, b in cells if a + b)
    return stat, len(cells) - 1


def p_value(stat, dof):
    # Wilson-Hilferty approximation of the chi-square upper tail.
    if dof <= 0:
        return float("nan")
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


runs = [(path, json.load(open(path))["samples"]) for path in sys.argv[1:]]
n = min(len(s) for _, s in runs)
ref_path, ref = runs[0]
print(f"{n} samples per run; reference {ref_path}")
for path, samples in runs[1:]:
    line = f"{path}: "
    for k in range(len(ref[0])):
        line += f"TV token {k + 1} = {tv(Counter(s[k] for s in ref[:n]), Counter(s[k] for s in samples[:n]), n):.4f}; "
    a = Counter(tuple(s[:2]) for s in ref[:n])
    b = Counter(tuple(s[:2]) for s in samples[:n])
    stat, dof = chi_square(a, b)
    line += f"TV first two tokens = {tv(a, b, n):.4f}; chi-square {stat:.1f} on {dof} dof, p = {p_value(stat, dof):.3f}"
    print(line)
