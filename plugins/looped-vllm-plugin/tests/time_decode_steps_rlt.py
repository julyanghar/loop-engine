"""Decode step time of vllm-rlt (the reference engine), measured the same way as time_decode_steps.py.
Run it in vllm-rlt's own environment.

usage: python time_decode_steps_rlt.py <model_dir> <prompts.json> <out.json> <dtype> <options_json> [batch_sizes] [max_tokens]
options_json keys (all optional):
  mode            "no_refill" (default) or "refill": vllm-rlt's two ways of batching by loop
  exit_threshold, min_loops, max_loops   as in gen_rlt.py
  cuda_graphs     default true: static buffers, rows padded to a power of two, CUDA graphs
  speculative     {"num_speculative_tokens": 4, "draft_loops": 2}: self-speculation (block mode,
                  or "mode": "pipeline"; vllm-rlt requires refill scheduling and fixed loops for it)
  max_graphs      how many batch shapes vllm-rlt may keep a CUDA graph for. Default: its own
                  default (16); shapes that arrive after the cache is full run without a graph
Engine settings otherwise follow what we used for vllm-rlt before (problem-check/rlt_scan.py):
Triton attention with packed prefill, last_exited KV, synchronous scheduling, exit mode "ouro".
"""
import json
import sys
import time

from vllm_rlt import CacheConfig, ExecutionConfig, ExitConfig, LLM, SamplingParams, SchedulerConfig, SpeculativeConfig

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    opt = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    batch_sizes = [int(b) for b in (sys.argv[6] if len(sys.argv) > 6 else "1,8,32").split(",")]
    max_tokens = int(sys.argv[7]) if len(sys.argv) > 7 else 256
    prompt_ids = [p for p in json.load(open(prompts_json))["prompt_token_ids"] if len(p) < 100]
    graphs = opt.get("cuda_graphs", True)
    llm = LLM(
        model_dir,
        device="cuda",
        dtype=dtype,
        attention_backend="triton",
        cache_config=CacheConfig(layout="last_exited", gpu_memory_utilization=0.9, block_size=16),
        scheduler_config=SchedulerConfig(
            mode=opt.get("mode", "no_refill"), max_num_seqs=256, max_num_batched_tokens=2048, prefill_chunk_size=2048
        ),
        execution_config=ExecutionConfig(
            async_scheduling=False, static_buffers=graphs, pad_to_power_of_two=graphs, cuda_graphs=graphs, prefill_uva=True,
            **({"cuda_graph_max_graphs": opt["max_graphs"]} if "max_graphs" in opt else {}),
        ),
        exit_config=ExitConfig(mode="ouro"),
        speculative_config=SpeculativeConfig(
            num_speculative_tokens=opt["speculative"]["num_speculative_tokens"],
            draft_loops=opt["speculative"].get("draft_loops", 2),
            target_loops=4,
            mode=opt["speculative"].get("mode", "block"),
        )
        if "speculative" in opt
        else None,
    )
    sp = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        ignore_eos=True,
        exit_threshold=opt.get("exit_threshold", 1.0),
        min_loops=opt.get("min_loops", 2),
        max_loops=opt.get("max_loops"),
    )
    rows = []
    for b in batch_sizes:
        prompts = [list(prompt_ids[i % len(prompt_ids)]) for i in range(b)]
        for _ in range(2):
            start = time.perf_counter()
            outs = llm.generate(prompts, sp)
            seconds = time.perf_counter() - start
        assert all(len(o.token_ids) == max_tokens for o in outs)
        depths = [d for o in outs for d in o.exit_depths]
        rows.append({"batch": b, "seconds": seconds, "ms_per_step": 1000 * seconds / max_tokens,
                     "mean_exit_depth": sum(depths) / len(depths)})
        print(rows[-1], flush=True)
    json.dump({"impl": "vllm-rlt", "options": opt, "dtype": dtype, "max_tokens": max_tokens, "rows": rows}, open(out, "w"))
    llm.close()  # after saving: its worker sometimes fails to exit in time and close() raises
