"""Reference greedy generation with Loop-SGLang (the existing looped engine), from saved prompt token ids.

Used to check features ported into this plugin against the engine they come from:
the lookahead exit gate, the "shared" KV policy with loop-major prefill, CDB exit.
Run it in Loop-SGLang's own environment, one prompt at a time.

usage: python gen_loopsgl.py <model_dir> <prompts.json> <out.json> <dtype> [options_json]
options_json keys (all optional):
  exit_threshold          not given: full-depth scheduler ("cb"), every token runs all loops.
                          given: CDB scheduler with per-token early exit at this threshold.
  loop_cache_policy       "depth_indexed" / "last_exited" / "shared"; default is the engine's
                          (depth_indexed for cb, last_exited for cdb)
  disable_lookahead_exit  default false, the engine's default: an exit decision takes effect
                          one loop later. true: it takes effect in the same loop.
  max_extend_tokens       prefill chunk size, default 2048
  loop_steps              number of loops, default 4 (Ouro); Huginn-0125 uses 32
Which gate is used (the original one or the trained lookahead gate) is set by
"exit_gate_type" in the model directory's config.json.
Output: token ids and, for every generated token, the number of loops the engine reports.
"""
import json
import sys

import torch
from loopsgl import Engine
from loopsgl.core import LoopParams, SamplingParams
from loopsgl.managers.io_struct import GenerateReqInput
from loopsgl.managers.scheduler_components.config import CDBConfig

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    opt = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}

    prompt_ids = json.load(open(prompts_json))["prompt_token_ids"]
    kw = dict(
        attention_backend="fa",
        disable_radix_cache=True,
        memory_ratio=0.4,
        silent_output=True,
        max_running_req=8,
        max_extend_tokens=opt.get("max_extend_tokens", 2048),
    )
    if "loop_cache_policy" in opt:
        kw["loop_cache_policy"] = opt["loop_cache_policy"]
    if "exit_threshold" in opt:
        kw.update(
            scheduler="cdb",
            loop_params=LoopParams(loop_steps=opt.get("loop_steps", 4), exit_threshold=opt["exit_threshold"]),
            cdb_config=CDBConfig(
                refill=True,
                disable_lookahead_exit=opt.get("disable_lookahead_exit", False),
                min_coda_batch_size=1,
            ),
        )
    else:
        kw.update(scheduler="cb", loop_params=LoopParams(loop_steps=opt.get("loop_steps", 4)))
    engine = Engine(model_dir, getattr(torch, dtype), tp_size=1, **kw)
    manager = engine.tokenizer_manager
    # return_loop_steps makes the engine report the number of loops of every generated token.
    sp = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=64, return_loop_steps=True)

    async def generate(ids):
        uid = manager.new_request()
        await manager.send_request(GenerateReqInput(uid=uid, text=None, input_ids=ids, sampling_params=sp))
        loops = []
        async for reply in manager._wait_one_response(uid):
            # One reply per generated token; the loop count is repeated for each character of its text.
            steps = reply.incremental_loop_steps
            loops.append(steps[0] if steps else None)
            if reply.finished:
                return list(reply.token_ids), loops

    res = []
    try:
        for p in prompt_ids:
            token_ids, loops = engine._run(generate(list(p)))
            res.append({"token_ids": token_ids, "exit_depths": loops})
            print(len(p), token_ids[:8], loops[:16], flush=True)
    finally:
        engine.shutdown()
    json.dump({"impl": "loop-sglang", "dtype": dtype, "options": opt, "results": res}, open(out, "w"))
