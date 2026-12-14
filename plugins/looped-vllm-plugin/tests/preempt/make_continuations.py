"""Build the prompts of the continuation run from a run in which vLLM preempted requests.

vLLM 0.35.0 preempts a request when the KV pool runs out: it frees the request's KV, and later
starts it over, computing the prompt and the tokens it had generated so far as one prefill. So
from the restart on, the request is the same as a new request whose prompt is "prompt + tokens
generated so far", with the same loop settings. This script writes those new requests to a prompts
file (with their own max_tokens and extra_args, read by ../gen_vllm.py); check_preempt.py then
compares what the preempted run produced after every restart with what these requests produce
in an engine that does not preempt.

A request that replays recorded exit depths ("exit_trace") continues its trace where it was:
output number G + j of the request is output number j of the continuation, so the continuation
replays trace[G:].

usage: python make_continuations.py <prompts.json> <preempted_run.json> <extra_args_json> <out_prompts.json>
<extra_args_json> is what the preempted run was given: one object, or a list cycled over the prompts.
"""
import json
import sys

prompts_json, run_json, extra_json, out_json = sys.argv[1:5]
prompts = json.load(open(prompts_json))["prompt_token_ids"]
run = json.load(open(run_json))["results"]
extra = json.loads(extra_json)
per_prompt = extra if isinstance(extra, list) else [extra]

new_prompts, max_tokens, extra_args, origin = [], [], [], []
for i, (prompt, r) in enumerate(zip(prompts, run)):
    args = per_prompt[i % len(per_prompt)] or {}
    if "exit_trace_from" in args:
        args = {"exit_trace": json.load(open(args["exit_trace_from"]))["results"][i]["exit_depths"]}
    tokens = r["token_ids"]
    points = sorted(set(r.get("resumed_at", [])))
    for k, g in enumerate(points):
        end = points[k + 1] if k + 1 < len(points) else len(tokens)
        if end <= g:
            continue
        a = dict(args)
        if "exit_trace" in a:
            a["exit_trace"] = a["exit_trace"][g:]
        new_prompts.append(prompt + tokens[:g])
        max_tokens.append(end - g)
        extra_args.append(a or None)
        origin.append({"prompt": i, "from": g, "to": end})
json.dump(
    {"prompt_token_ids": new_prompts, "max_tokens": max_tokens, "extra_args": extra_args, "origin": origin},
    open(out_json, "w"),
)
print(f"{len(new_prompts)} continuations from {sum(bool(r.get('resumed_at')) for r in run)} preempted requests")
