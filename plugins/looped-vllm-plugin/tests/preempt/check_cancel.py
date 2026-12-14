"""Check a run of gen_cancel.py against a run of the same prompts in which nothing was aborted. Needs no GPU.

usage: python check_cancel.py <label> <plain.json> <cancel_run.json>

  survivors   requests that were not aborted: tokens / exit depths equal the plain run
  aborted     what an aborted request had returned equals the start of the plain run's output
  again       the request resubmitted with the same prompt (it takes a slot an aborted request
              left): tokens / exit depths equal the plain run
For survivors and resubmitted requests it also counts the requests with at least one logged exit
depth per returned token (with speculation the last step may commit tokens past max_tokens:
their depths are logged, the tokens are not returned).
"""
import json
import sys


def agree(a, b):
    n = min(len(a), len(b))
    return next((j for j in range(n) if a[j] != b[j]), n)


def check(plain, run):
    """plain: the "results" list of the plain run; run: the whole gen_cancel.py result."""
    has_depths = "exit_depths" in plain[0]
    # tokens same, tokens expected, depths same, requests, requests with a depth for every token
    stats = {k: [0, 0, 0, 0, 0] for k in ("survivors", "aborted", "again")}
    for p, entry in zip(plain, run["results"]):
        for kind in ("first", "again"):
            r = entry.get(kind)
            if r is None:
                continue
            key = "again" if kind == "again" else ("aborted" if r["aborted"] else "survivors")
            s = stats[key]
            want = p["token_ids"][: len(r["token_ids"])] if key == "aborted" else p["token_ids"]
            first = agree(want, r["token_ids"])
            s[0] += first
            s[1] += len(want)
            if has_depths and "exit_depths" in r:
                s[2] += sum(p["exit_depths"][j] == r["exit_depths"][j] for j in range(min(first, len(r["exit_depths"]))))
            s[3] += 1
            s[4] += r.get("exit_depths_logged", len(r["token_ids"])) >= len(r["token_ids"])
    return stats, has_depths


if __name__ == "__main__":
    label, plain_json, run_json = sys.argv[1:4]
    run = json.load(open(run_json))
    stats, has_depths = check(json.load(open(plain_json))["results"], run)
    print(f"== {label}  (aborted after {run['cancel']} tokens)")
    for key, (tok, total, dep, n, logged) in stats.items():
        line = f"  {key:10s} {n} requests  tokens {tok}/{total}"
        if has_depths:
            line += f"  depths {dep}/{tok}"
            if key != "aborted":
                line += f"  a depth for every token {logged}/{n}"
        print(line)
