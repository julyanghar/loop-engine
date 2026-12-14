"""Check a run in which vLLM preempted requests. Needs no GPU.

usage: python check_preempt.py <label> <plain.json> <preempted.json> [<continuations.json> <continuation_run.json>]

  plain.json          the same requests and settings in an engine with enough KV (nobody is preempted)
  preempted.json      the run with a small KV pool
  continuations.json  written by make_continuations.py from preempted.json
  continuation_run    gen_vllm.py on continuations.json, in an engine with enough KV

What is checked, per request and summed:
  complete      every request returned all its tokens, and (when exit depths are logged) one exit
                depth per token (with speculation: at least one; the last step may commit tokens
                past max_tokens, which are logged but not returned)
  before        tokens / exit depths up to a request's first restart equal the plain run (requests
                that were never preempted: all of them)
  whole         tokens / exit depths of the whole output equal the plain run. Expected when every
                token runs all loops (stock model, fixed loops, block self-speculation, chain mode).
                With early exit it is not expected: the tokens a request generated before it was
                preempted are recomputed as prompt tokens, at full depth, so their K/V differ from
                what the early-exited tokens had written.
  after         what the request produced after every restart equals the continuation run: a new
                request with prompt "prompt + tokens so far" and the same settings.
Exit depths are compared on the tokens before the first token disagreement, as in ../compare_exit.py.

"restarts" are the restarts the plugin saw with output so far (logged by LoopedModelState.add_request);
"preemptions" is vLLM's own count per request (needs disable_log_stats=False). vLLM's count is larger
when a request was preempted before its first output token, i.e. in the middle of its prompt.
"""
import json
import sys


def agree(a, b):
    """Leading tokens that agree, and compared length."""
    n = min(len(a), len(b))
    return next((j for j in range(n) if a[j] != b[j]), n), n


def check(plain, run, cont=None, cont_run=None):
    """Counts of the checks above, as a dict. plain / run / cont_run: the "results" lists."""
    has_depths = "exit_depths" in run[0] and "exit_depths" in plain[0]
    speculative = "tokens_per_step" in run[0]
    out = {"requests": len(run), "has_depths": has_depths}
    out["complete"] = sum(len(r["token_ids"]) == len(p["token_ids"]) for r, p in zip(run, plain))
    out["depth_count_ok"] = sum(
        (r.get("exit_depths_logged", len(r["token_ids"])) >= len(r["token_ids"]))
        if speculative
        else (r.get("exit_depths_logged", len(r["token_ids"])) == len(r["token_ids"]))
        for r in run
    )
    out["preempted"] = sum(bool(r.get("resumed_at") or r.get("num_preemptions")) for r in run)
    out["restarts"] = sum(len(r.get("resumed_at", [])) for r in run)
    out["preemptions"] = sum(r.get("num_preemptions", 0) for r in run)
    for key in ("before_tok", "before_total", "before_dep", "whole_tok", "whole_total", "whole_dep"):
        out[key] = 0
    for r, p in zip(run, plain):
        first, n = agree(p["token_ids"], r["token_ids"])
        out["whole_tok"] += first
        out["whole_total"] += n
        limit = min(r["resumed_at"]) if r.get("resumed_at") else n
        out["before_tok"] += min(first, limit)
        out["before_total"] += limit
        if has_depths:
            same = [p["exit_depths"][j] == r["exit_depths"][j] for j in range(min(first, len(r["exit_depths"])))]
            out["whole_dep"] += sum(same)
            out["before_dep"] += sum(same[:limit])
    if cont is not None:
        out["after_tok"] = out["after_total"] = out["after_dep"] = 0
        out["continuations"] = len(cont["origin"])
        out["after_bad"] = []
        for o, c in zip(cont["origin"], cont_run):
            r = run[o["prompt"]]
            seg = r["token_ids"][o["from"]:o["to"]]
            first, n = agree(seg, c["token_ids"])
            out["after_tok"] += first
            out["after_total"] += len(seg)
            if has_depths and "exit_depths" in c:
                seg_depths = r["exit_depths"][o["from"]:o["to"]]
                out["after_dep"] += sum(seg_depths[j] == c["exit_depths"][j] for j in range(min(first, len(seg_depths))))
            if first < len(seg):
                note = f"prompt {o['prompt']} restart at {o['from']}: differs at +{first}"
                if "top_logprobs" in c:
                    top = c["top_logprobs"][first]
                    note += f", top1-top2 gap there {top[0][1] - top[1][1]:.4f}"
                out["after_bad"].append(note)
    return out


def report(label, s):
    d = s["has_depths"]
    print(f"== {label}")
    print(
        f"  preempted requests {s['preempted']}/{s['requests']}, restarts with output so far {s['restarts']}, "
        f"preemptions counted by vLLM {s['preemptions']}"
    )
    print(f"  complete      {s['complete']}/{s['requests']} requests" + (f", one exit depth per token {s['depth_count_ok']}/{s['requests']}" if d else ""))
    print(f"  before        tokens {s['before_tok']}/{s['before_total']}" + (f"  depths {s['before_dep']}/{s['before_tok']}" if d else ""))
    print(f"  whole         tokens {s['whole_tok']}/{s['whole_total']}" + (f"  depths {s['whole_dep']}/{s['whole_tok']}" if d else ""))
    if "after_tok" in s:
        print(
            f"  after         tokens {s['after_tok']}/{s['after_total']}"
            + (f"  depths {s['after_dep']}/{s['after_tok']}" if d else "")
            + f"  ({s['continuations']} continuations)"
        )
        for line in s["after_bad"]:
            print("    " + line)


if __name__ == "__main__":
    label, plain_json, run_json = sys.argv[1:4]
    plain = json.load(open(plain_json))["results"]
    run = json.load(open(run_json))["results"]
    if len(sys.argv) > 5:
        stats = check(plain, run, json.load(open(sys.argv[4])), json.load(open(sys.argv[5]))["results"])
    else:
        stats = check(plain, run)
    report(label, stats)
