"""Reference greedy generation with vllm-rlt (the existing looped engine), from saved prompt token ids.

Used to check features ported into this plugin against the engine they come from:
per-token early exit (Ouro gate), per-request loop limits, KV layouts.
Run it in vllm-rlt's own environment, one prompt at a time.

usage: python gen_rlt.py <model_dir> <prompts.json> <out.json> <dtype> [options_json]
options_json keys (all optional):
  layout          "last_exited" (default) or "shared"
  exit_threshold  default 1.0 (no early exit); the Ouro gate exits a token once the
                  cumulative exit probability reaches this value
  min_loops       default 2
  max_loops       default: the model's total_ut_steps
  backend         attention backend, default "torch"
  gpu_memory_utilization
                  default 0.5; a larger model needs more (Nanbeige4.2-3B in float32: 0.9)
  exit_mode       "ouro" (default) or "ouro_delayed": the gate's decision takes effect one loop later
  trace_from      a result file: replay the exit depths recorded there for each prompt
                  (vllm-rlt's "trace" exit mode) instead of using the gate
  prefill_chunk_size, wavefront
                  prompt chunk size (default 2048), and true for vllm-rlt's wavefront chunked
                  prefill (WCPB): chunks at different loops share a call
  logprobs        true: also save the top-5 log-probabilities of every generated token.
                  vllm-rlt does not return them, so this runs its engine in this process
                  and records the output of the model's LM head.
  speculative     {"num_speculative_tokens": 4, "draft_loops": 2}: self-speculation
                  (vllm-rlt's SpeculativeConfig, block mode; add "mode": "pipeline" for its
                  pipeline mode). Also saves "tokens_per_step": how many tokens every engine
                  step committed for the prompt (1 for the step that ends the prompt, then
                  accepted proposals + 1 per round), "steps_per_commit": how many engine steps
                  it took to get from one commit to the next, and the engine's own counters
                  (rounds, drafted, accepted, committed, verified rows).
Output: token ids and the exit depth (number of loops) of every generated token.
"""
import json
import sys

import torch
from vllm_rlt.config import CacheConfig, ExitConfig, SchedulerConfig, SpeculativeConfig
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.entrypoints.llm import LLM
from vllm_rlt.models import AutoModelForCausalLM, prepare_model
from vllm_rlt.sampling_params import SamplingParams

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    opt = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}

    prompt_ids = json.load(open(prompts_json))["prompt_token_ids"]
    exit_config = ExitConfig(mode=opt.get("exit_mode", "ouro"))
    if "trace_from" in opt:
        # LLM.generate numbers its requests "0", "1", ... in the order they are submitted.
        recorded = json.load(open(opt["trace_from"]))["results"]
        exit_config = ExitConfig(
            mode="trace", depths_by_request={str(i): r["exit_depths"] for i, r in enumerate(recorded)}
        )
    engine_options = dict(
        attention_backend=opt.get("backend", "torch"),
        cache_config=CacheConfig(
            layout=opt.get("layout", "last_exited"), gpu_memory_utilization=opt.get("gpu_memory_utilization", 0.5)
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            prefill_chunk_size=opt.get("prefill_chunk_size", 2048),
            wavefront_chunked_prefill=opt.get("wavefront", False),
        ),
        exit_config=exit_config,
    )
    sp = SamplingParams(
        max_tokens=64,
        temperature=0.0,
        ignore_eos=True,
        exit_threshold=opt.get("exit_threshold", 1.0),
        min_loops=opt.get("min_loops", 2),
        max_loops=opt.get("max_loops"),
    )
    res = []
    if "speculative" in opt:
        spec = opt["speculative"]
        source, revision, model_config = prepare_model(model_dir, revision=None)
        model = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, device="cuda", dtype=getattr(torch, dtype), model_config=model_config
        )
        engine = StageEngine(
            model,
            **engine_options,
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=spec["num_speculative_tokens"],
                draft_loops=spec.get("draft_loops", 2),
                target_loops=model.config.total_ut_steps,
                mode=spec.get("mode", "block"),
            ),
        )
        stats = engine.speculative_runner.stats
        for i, p in enumerate(prompt_ids):
            before = dict(vars(stats))
            engine.add_request(str(i), list(p), sp)
            o, committed, tokens_per_step, steps_per_commit, waited = None, 0, [], [], 0
            while engine.has_unfinished_requests():
                waited += 1
                for step_output in engine.step():
                    if len(step_output.token_ids) > committed:
                        tokens_per_step.append(len(step_output.token_ids) - committed)
                        steps_per_commit.append(waited)
                        committed, waited = len(step_output.token_ids), 0
                    if step_output.finished:
                        o = step_output
            res.append(
                {
                    "token_ids": list(o.token_ids),
                    "exit_depths": list(o.exit_depths),
                    "tokens_per_step": tokens_per_step,
                    "steps_per_commit": steps_per_commit,
                    "engine_counters": {k: v - before[k] for k, v in vars(stats).items()},
                }
            )
            print(len(p), o.token_ids[:8], tokens_per_step[:16], res[-1]["engine_counters"], flush=True)
        engine.close()
    elif opt.get("logprobs"):
        source, revision, model_config = prepare_model(model_dir, revision=None)
        model = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, device="cuda", dtype=getattr(torch, dtype), model_config=model_config
        )
        engine = StageEngine(model, **engine_options)
        recorded = []
        lm_head = model.coda

        def coda(hidden):
            logits = lm_head(hidden)
            assert logits.shape[0] == 1, logits.shape  # one request at a time: one row per call
            values, ids = torch.log_softmax(logits[0].float(), dim=-1).topk(5)
            recorded.append([(int(t), float(v)) for t, v in zip(ids, values)])
            return logits

        model.coda = coda
        for i, p in enumerate(prompt_ids):
            recorded.clear()
            engine.add_request(str(i), list(p), sp)
            o = None
            while engine.has_unfinished_requests():
                for step_output in engine.step():
                    if step_output.finished:
                        o = step_output
            assert len(recorded) == len(o.token_ids), (len(recorded), len(o.token_ids))
            res.append({"token_ids": list(o.token_ids), "exit_depths": list(o.exit_depths), "top_logprobs": list(recorded)})
            print(len(p), o.token_ids[:8], o.exit_depths[:16], flush=True)
        engine.close()
    else:
        llm = LLM(model_dir, device="cuda", dtype=dtype, **engine_options)
        for p in prompt_ids:
            o = llm.generate([p], sp)[0]
            res.append({"token_ids": list(o.token_ids), "exit_depths": list(o.exit_depths)})
            print(len(p), o.token_ids[:8], o.exit_depths[:16], flush=True)
        llm.close()
    json.dump({"impl": "vllm-rlt", "dtype": dtype, "options": opt, "results": res}, open(out, "w"))
