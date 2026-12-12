"""Greedy generation with vLLM's offline LLM class, from saved prompt token ids.
Written for vLLM 0.18.0 / 0.34.0, also runs on 0.35.0.
usage: python gen_vllm.py <model_dir> <prompts.json> <out.json> <dtype> [max_model_len] [hf_overrides_json] [llm_kwargs_json] [extra_args_json]
llm_kwargs_json is passed to LLM(...) as extra keyword arguments, e.g. '{"enforce_eager": true}'.
The extra key "one_by_one": true is not passed on: it submits one prompt at a time instead of all together
(prefill chunk boundaries then depend only on the prompt itself).
extra_args_json goes into SamplingParams.extra_args of every request, e.g. '{"exit_threshold": 0.5}'
(per-request loop control, needs hf_overrides '{"loop_control": true}'). A JSON list gives one entry per
prompt (cycled if shorter). An entry {"exit_trace_from": "<result file>"} replays the exit depths
recorded for the same prompt in that file.
With LOOPED_EXIT_TRACE=<file> in the environment, the exit depth of every generated token is read
back from that file and saved as "exit_depths"."""
import json
import os
import sys
import time

import vllm
from vllm import LLM, SamplingParams

# The guard matters with several GPUs: vLLM may start its workers with "spawn", which imports this file again.
if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    max_model_len = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
    hf_overrides = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    llm_kwargs = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
    extra_args = json.loads(sys.argv[8]) if len(sys.argv) > 8 else None
    trace = os.environ.get("LOOPED_EXIT_TRACE")
    if trace and os.path.exists(trace):
        os.remove(trace)

    prompt_ids = json.load(open(prompts_json))["prompt_token_ids"]
    kwargs = dict(
        model=model_dir,
        trust_remote_code=True,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.9,
        seed=0,
        hf_overrides=hf_overrides,
    )
    one_by_one = llm_kwargs.pop("one_by_one", False)
    kwargs.update(llm_kwargs)  # llm_kwargs may override the defaults above
    llm = LLM(**kwargs)
    per_prompt = extra_args if isinstance(extra_args, list) else [extra_args]
    sp = []
    for i in range(len(prompt_ids)):
        args = per_prompt[i % len(per_prompt)]
        if args and "exit_trace_from" in args:
            args = {"exit_trace": json.load(open(args["exit_trace_from"]))["results"][i]["exit_depths"]}
        sp.append(SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True, extra_args=args))
    start = time.perf_counter()
    if one_by_one:
        outs = [llm.generate([{"prompt_token_ids": p}], [s])[0] for p, s in zip(prompt_ids, sp)]
    else:
        outs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp)
    generate_seconds = time.perf_counter() - start

    res = []
    for o in outs:
        c = o.outputs[0]
        top = [
            sorted(((int(t), float(lp.logprob)) for t, lp in step.items()), key=lambda x: -x[1])
            for step in c.logprobs
        ]
        res.append({"token_ids": list(c.token_ids), "top_logprobs": top, "text": c.text, "request_id": o.request_id})
    if trace:
        # The worker knows a request as "<request_id>-<random suffix>".
        depths = {}
        token_loops = None  # per-loop execution only: token-loops actually computed, summed over the steps
        steps = graph_steps = 0  # per-loop execution only: steps of our requests, and how many ran on CUDA graphs
        for line in open(trace):
            row = json.loads(line)
            if "loop_rows" in row:
                # warmup steps run on made-up requests: count only steps of our own requests
                if row["first_req_id"].rsplit("-", 1)[0] in {r["request_id"] for r in res}:
                    token_loops = (token_loops or 0) + sum(row["loop_rows"])
                    steps += 1
                    graph_steps += bool(row.get("on_graphs"))
                continue
            depths.setdefault(row["req_id"].rsplit("-", 1)[0], []).append(row["depth"])
        for r in res:
            r["exit_depths"] = depths[r["request_id"]]
            assert len(r["exit_depths"]) == len(r["token_ids"]), (len(r["exit_depths"]), len(r["token_ids"]))
    result = {"impl": f"vllm-{vllm.__version__}", "dtype": dtype, "generate_seconds": generate_seconds, "results": res}
    if trace and token_loops is not None:
        result["token_loops"] = token_loops
        result["steps"] = steps
        result["graph_steps"] = graph_steps
    json.dump(result, open(out, "w"))
    for r in res:
        print(repr(r["text"][:80]))
