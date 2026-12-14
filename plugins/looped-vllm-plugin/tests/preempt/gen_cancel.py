"""Cancel requests in the middle of generation, and reuse their slots, with vLLM's AsyncLLM.

usage: python gen_cancel.py <model_dir> <prompts.json> <out.json> <dtype> <max_model_len> <hf_overrides_json> <llm_kwargs_json> <extra_args_json> <cancel_json>

All prompts are submitted together (greedy, 64 tokens, as in ../gen_vllm.py). <cancel_json> maps a
prompt number to a token count, e.g. '{"1": 5, "4": 20}': that request is aborted as soon as it has
returned that many tokens (0: as soon as any other request has returned its first token, which for
a long prompt is in the middle of its prefill). The moment a request is aborted, the same prompt is
submitted again as a new request, so it takes over a slot some aborted request has just left.

Saved per prompt: "first" (the request submitted at the start: all its tokens, or what it had
returned when it was aborted) and, for aborted prompts, "again" (the resubmitted request). With
LOOPED_EXIT_TRACE in the environment the exit depth of every token is saved too.
check_cancel.py compares them with a run in which nothing was aborted.
"""
import asyncio
import json
import os
import sys

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM


async def main():
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    max_model_len = int(sys.argv[5])
    hf_overrides = json.loads(sys.argv[6])
    llm_kwargs = json.loads(sys.argv[7])
    extra_args = json.loads(sys.argv[8])
    cancel = {int(k): int(v) for k, v in json.loads(sys.argv[9]).items()}
    trace = os.environ.get("LOOPED_EXIT_TRACE")
    if trace and os.path.exists(trace):
        os.remove(trace)

    prompts = json.load(open(prompts_json))["prompt_token_ids"]
    per_prompt = extra_args if isinstance(extra_args, list) else [extra_args]
    kwargs = dict(
        model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=max_model_len,
        gpu_memory_utilization=0.9, seed=0, hf_overrides=hf_overrides,
    )
    kwargs.update(llm_kwargs)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))

    def params(i):
        args = per_prompt[i % len(per_prompt)]
        if args and "exit_trace_from" in args:
            args = {"exit_trace": json.load(open(args["exit_trace_from"]))["results"][i]["exit_depths"]}
        return SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True, extra_args=args)

    any_token = asyncio.Event()  # some request has returned a token
    results = {}

    async def run(req_id, i, stop_after):
        """Generate prompt i as request req_id; abort once it has stop_after tokens (None: never)."""
        tokens = []
        aborted = False
        gen = engine.generate(prompt={"prompt_token_ids": prompts[i]}, sampling_params=params(i), request_id=req_id)
        if stop_after == 0:
            # Abort before this request returns anything: wait for another request's first token.
            first = asyncio.ensure_future(gen.__anext__())
            waiter = asyncio.ensure_future(any_token.wait())
            await asyncio.wait({first, waiter}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if not first.done():
                first.cancel()
                try:
                    await first
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass
                aborted = True
            else:
                tokens = list(first.result().outputs[0].token_ids)
                any_token.set()
                aborted = True  # it was faster than everybody else: abort it anyway
        else:
            async for output in gen:
                tokens = list(output.outputs[0].token_ids)
                any_token.set()
                if stop_after is not None and len(tokens) >= stop_after:
                    aborted = True
                    break
        if aborted:
            await engine.abort(req_id)
            await gen.aclose()
        results[req_id] = {"prompt": i, "token_ids": tokens, "aborted": aborted}
        if aborted:
            await run(f"again{i}", i, None)

    await asyncio.gather(*(run(f"first{i}", i, cancel.get(i)) for i in range(len(prompts))))
    engine.shutdown()

    depths = {}
    if trace:
        for line in open(trace):
            row = json.loads(line)
            if "req_id" in row and "depth" in row:
                depths.setdefault(row["req_id"].rsplit("-", 1)[0], []).append(row["depth"])
    res = []
    for i in range(len(prompts)):
        entry = {}
        for kind in ("first", "again"):
            r = results.get(f"{kind}{i}")
            if r is not None:
                if trace:
                    r["exit_depths_logged"] = len(depths.get(f"{kind}{i}", []))
                    r["exit_depths"] = depths.get(f"{kind}{i}", [])[: len(r["token_ids"])]
                entry[kind] = r
        res.append(entry)
    json.dump({"impl": "vllm-async", "dtype": dtype, "cancel": cancel, "results": res}, open(out, "w"))
    print("aborted:", sorted(cancel), " done")


if __name__ == "__main__":
    asyncio.run(main())
