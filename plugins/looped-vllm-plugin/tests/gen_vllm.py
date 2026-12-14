"""Greedy generation with vLLM's offline LLM class, from saved prompt token ids.
Written for vLLM 0.18.0 / 0.34.0, also runs on 0.35.0.
usage: python gen_vllm.py <model_dir> <prompts.json> <out.json> <dtype> [max_model_len] [hf_overrides_json] [llm_kwargs_json] [extra_args_json]
llm_kwargs_json is passed to LLM(...) as extra keyword arguments, e.g. '{"enforce_eager": true}'.
The extra key "one_by_one": true is not passed on: it submits one prompt at a time instead of all together
(prefill chunk boundaries then depend only on the prompt itself). Nor is "temperature": it replaces
greedy decoding by sampling at that temperature, with seed 0 for every request.
extra_args_json goes into SamplingParams.extra_args of every request, e.g. '{"exit_threshold": 0.5}'
(per-request loop control, needs hf_overrides '{"loop_control": true}'). A JSON list gives one entry per
prompt (cycled if shorter). An entry {"exit_trace_from": "<result file>"} replays the exit depths
recorded for the same prompt in that file.
With LOOPED_EXIT_TRACE=<file> in the environment, the exit depth of every generated token is read
back from that file and saved as "exit_depths".
For the preemption tests (tests/preempt): the extra key "priorities" in llm_kwargs_json gives one
priority per prompt (cycled; needs "scheduling_policy": "priority"); a prompts file may carry its own
per-prompt "extra_args" and "max_tokens" lists; with "disable_log_stats": false every result gets
"num_preemptions" (vLLM's count), and a request the plugin saw restarted with output so far gets
"resumed_at" (the number of output tokens it had at every restart).
The extra key "sampling" in llm_kwargs_json is merged into every request's SamplingParams, e.g.
{"repetition_penalty": 1.3} or {"structured_outputs": {"regex": "[a-z ]+"}} (the dict becomes a
StructuredOutputsParams); with "ignore_eos": false in it a request may stop before max_tokens."""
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
    temperature = llm_kwargs.pop("temperature", 0.0)
    # "priorities": one priority per prompt (cycled if shorter), for scheduling_policy="priority".
    priorities = llm_kwargs.pop("priorities", None)
    # "sampling": more SamplingParams fields for every request (penalties, structured outputs).
    sampling = llm_kwargs.pop("sampling", {})
    # A request may end before max_tokens (the trace then holds at least as many depths as tokens returned).
    stops_early = "stop_token_ids" in sampling or "stop" in sampling or not sampling.get("ignore_eos", True)
    if "structured_outputs" in sampling:
        from vllm.sampling_params import StructuredOutputsParams

        sampling["structured_outputs"] = StructuredOutputsParams(**sampling["structured_outputs"])
    kwargs.update(llm_kwargs)  # llm_kwargs may override the defaults above
    llm = LLM(**kwargs)
    per_prompt = extra_args if isinstance(extra_args, list) else [extra_args]
    # The prompts file may carry its own per-prompt "extra_args" and "max_tokens" lists
    # (used by tests/preempt: every prompt there continues a request from where it was preempted).
    prompts_file = json.load(open(prompts_json))
    if "extra_args" in prompts_file:
        per_prompt = prompts_file["extra_args"]
    max_tokens = prompts_file.get("max_tokens", [64])
    sp = []
    for i in range(len(prompt_ids)):
        args = per_prompt[i % len(per_prompt)]
        if args and "exit_trace_from" in args:
            args = {"exit_trace": json.load(open(args["exit_trace_from"]))["results"][i]["exit_depths"]}
        fields = dict(
            temperature=temperature, seed=0 if temperature else None, max_tokens=max_tokens[i % len(max_tokens)],
            logprobs=5, ignore_eos=True, extra_args=args,
        )
        fields.update(sampling)
        sp.append(SamplingParams(**fields))
    start = time.perf_counter()
    if one_by_one:
        outs = [llm.generate([{"prompt_token_ids": p}], [s])[0] for p, s in zip(prompt_ids, sp)]
    elif priorities:
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompt_ids], sp,
            priority=[priorities[i % len(priorities)] for i in range(len(prompt_ids))],
        )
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
        # How often vLLM preempted the request; only known when the engine collects stats (disable_log_stats=False).
        if getattr(o, "metrics", None) is not None and hasattr(o.metrics, "num_preemptions"):
            res[-1]["num_preemptions"] = o.metrics.num_preemptions
    if trace:
        # The worker knows a request as "<request_id>-<random suffix>".
        depths = {}
        token_loops = None  # per-loop execution only: token-loops actually computed, summed over the steps
        steps = graph_steps = 0  # per-loop execution only: steps of our requests, and how many ran on CUDA graphs
        calls = 0  # per-loop execution only: eager model calls (one loop over some rows), i.e. not counting graph replays
        draft_token_loops = 0  # self-speculation only: token-loops computed by the draft passes
        kept_rows = step_rows = 0  # rows that continued from a kept draft state; rows of all steps
        substeps = []
        chain_counts = {}  # chain mode: screenings, cuts, groups started, ... summed over the steps
        chain_decisions = []  # chain mode: (tokens vLLM accepted from the proposals, chain continued) per verification
        commits = {}  # request -> step number of every committed token (several per step with speculation)
        resumed = {}  # request -> output tokens it had each time vLLM restarted it after a preemption
        ours = {r["request_id"] for r in res}
        for line in open(trace):
            row = json.loads(line)
            if "resumed" in row:
                resumed.setdefault(row["resumed"].rsplit("-", 1)[0], []).append(row["generated"])
                continue
            if "chain_decisions" in row:
                if row["first_req_id"].rsplit("-", 1)[0] in ours:
                    chain_decisions.extend((d["accepted"], d["continue"]) for d in row["chain_decisions"])
                continue
            if "loop_rows" in row or "draft_rows" in row:
                # warmup steps run on made-up requests: count only steps of our own requests
                if row["first_req_id"].rsplit("-", 1)[0] in ours:
                    if "draft_rows" in row:
                        draft_token_loops += sum(row["draft_rows"])
                        continue
                    token_loops = (token_loops or 0) + sum(row["loop_rows"])
                    kept_rows += row.get("kept_rows", 0)
                    if "ticks" in row:  # pipeline self-speculation: ticks (one loop for every token in flight) of every step
                        substeps.append(row["ticks"])
                    for key, value in row.get("chain", {}).items():
                        chain_counts[key] = chain_counts.get(key, 0) + value
                    step_rows += row["loop_rows"][0] if row["loop_rows"] else 0
                    steps += 1
                    graph_steps += bool(row.get("on_graphs"))
                    calls += 0 if row.get("on_graphs") else len(row["loop_rows"]) - row.get("graph_calls", 0)
                continue
            req_id = row["req_id"].rsplit("-", 1)[0]
            depths.setdefault(req_id, []).append(row["depth"])
            commits.setdefault(req_id, []).append(row.get("step"))
        speculative = "speculative_config" in kwargs
        for r in res:
            n = len(r["token_ids"])
            if r["request_id"] in resumed:
                # A preempted request: keep what was logged, for tests/preempt to check.
                r["resumed_at"] = resumed[r["request_id"]]
                r["exit_depths_logged"] = len(depths.get(r["request_id"], []))
            else:
                # With speculation the last step may commit tokens past max_tokens (or past a stop token); they are not returned.
                assert len(depths[r["request_id"]]) >= n if speculative or stops_early else len(depths[r["request_id"]]) == n
            r["exit_depths"] = depths.get(r["request_id"], [])[:n]
            if speculative:
                # tokens committed by each step, in order: 1 for the step that ends the prompt,
                # then accepted proposals + 1 for every verification step
                step_of = commits[r["request_id"]][:n]
                r["tokens_per_step"] = [step_of.count(step) for step in dict.fromkeys(step_of)]
    result = {"impl": f"vllm-{vllm.__version__}", "dtype": dtype, "generate_seconds": generate_seconds, "results": res}
    if trace and token_loops is not None:
        result["token_loops"] = token_loops
        result["steps"] = steps
        result["graph_steps"] = graph_steps
        result["eager_step_calls"] = calls
        if speculative:
            result["draft_token_loops"] = draft_token_loops
            result["kept_rows"] = kept_rows
            result["step_rows"] = step_rows
            if substeps:
                result["ticks"] = substeps
            if chain_decisions:
                result["chain_counts"] = chain_counts
                result["chain_decisions"] = chain_decisions
    json.dump(result, open(out, "w"))
    for r in res:
        print(repr(r["text"][:80]))
