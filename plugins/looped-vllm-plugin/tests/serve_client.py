"""Send token-id prompts to a running vLLM OpenAI-compatible server, greedy, and save the
generated token ids and top log-probabilities in the format of gen_vllm.py (for compare.py).

usage: python serve_client.py <base_url> <model_name> <prompts.json> <out.json> [max_tokens]
           [--xargs JSON] [--sequential] [--trace FILE] [--speculative] [--dp-rank N]

By default all prompts are sent at once (concurrently), so a server with several data-parallel
ranks spreads them over its ranks. --sequential sends one request at a time: every request then
runs alone, as with "one_by_one" in gen_vllm.py, and the result does not depend on the order in
which concurrent requests happen to reach the engine.

--xargs gives the per-request settings of the looped features (exit_threshold, min_loops,
max_loops, loops, exit_trace). They travel in the request's "vllm_xargs" field, which vLLM puts
into SamplingParams.extra_args. Either one dict for every request or a list cycled over the
prompts. An entry {"exit_trace_from": "<result file>"} replays the exit depths recorded for the
same prompt in that file (same convention as gen_vllm.py).

--trace is the file the server writes with LOOPED_EXIT_TRACE=<file> in its environment (needs
--enforce-eager on the server). After the run the exit depth of every generated token is read
back from it and saved as "exit_depths"; with --speculative also "tokens_per_step" (the last
step of a speculative mode may log tokens past max_tokens, they are not returned).

--dp-rank N sends every request with the header "X-data-parallel-rank: N": a server started with
--data-parallel-size gives the request to that replica instead of choosing one itself.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def complete(base_url, model, ids, max_tokens, xargs, dp_rank=None):
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": 5,
            "ignore_eos": True, "return_tokens_as_token_ids": True}
    if xargs:
        body["vllm_xargs"] = xargs
    headers = {"Content-Type": "application/json"}
    if dp_rank is not None:
        headers["X-data-parallel-rank"] = str(dp_rank)
    request = urllib.request.Request(base_url + "/v1/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = json.loads(response.read())
    logprobs = answer["choices"][0]["logprobs"]
    token_ids = [int(t.split(":", 1)[1]) for t in logprobs["tokens"]]
    tops = [
        sorted(((int(t.split(":", 1)[1]), float(lp)) for t, lp in step.items()), key=lambda x: -x[1])
        for step in logprobs["top_logprobs"]
    ]
    return {"token_ids": token_ids, "top_logprobs": tops, "request_id": answer["id"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("prompts_json")
    parser.add_argument("out")
    parser.add_argument("max_tokens", nargs="?", type=int, default=64)
    parser.add_argument("--xargs", default="{}")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--trace")
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--dp-rank", type=int)
    args = parser.parse_args()

    prompts = json.load(open(args.prompts_json))["prompt_token_ids"]
    xargs = json.loads(args.xargs)
    per_prompt = xargs if isinstance(xargs, list) else [xargs]
    settings = []
    for i in range(len(prompts)):
        one = per_prompt[i % len(per_prompt)]
        if "exit_trace_from" in one:
            one = {"exit_trace": json.load(open(one["exit_trace_from"]))["results"][i]["exit_depths"]}
        settings.append(one)

    def run(i):
        return complete(args.base_url, args.model, prompts[i], args.max_tokens, settings[i], args.dp_rank)

    if args.sequential:
        results = [run(i) for i in range(len(prompts))]
    else:
        with ThreadPoolExecutor(len(prompts)) as pool:
            results = list(pool.map(run, range(len(prompts))))

    if args.trace:
        time.sleep(1.0)  # the server appends to the file as it goes
        # The engine knows the request of a completion as "<response id>-0", the worker as
        # "<that>-<random suffix>". Rows of other requests (warm-up, earlier runs) are skipped.
        mine = {r["request_id"] + "-0": r for r in results}
        depths, steps = {}, {}
        for line in open(args.trace):
            row = json.loads(line)
            if "req_id" not in row or "depth" not in row:
                continue
            req_id = row["req_id"].rsplit("-", 1)[0]
            if req_id in mine:
                depths.setdefault(req_id, []).append(row["depth"])
                steps.setdefault(req_id, []).append(row.get("step"))
        for req_id, r in mine.items():
            n = len(r["token_ids"])
            logged = depths.get(req_id, [])
            assert len(logged) >= n if args.speculative else len(logged) == n, (req_id, len(logged), n)
            r["exit_depths"] = logged[:n]
            if args.speculative:
                step_of = steps[req_id][:n]
                r["tokens_per_step"] = [step_of.count(step) for step in dict.fromkeys(step_of)]

    json.dump({"impl": "vllm-serve", "dtype": "float32", "results": results}, open(args.out, "w"))
    print("done", len(results))
