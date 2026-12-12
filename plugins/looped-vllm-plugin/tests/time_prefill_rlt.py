"""Prefill time of vllm-rlt with small prompt chunks, measured the same way as time_prefill.py.
Run it in vllm-rlt's own environment.

usage: python time_prefill_rlt.py <model_dir> <prompts.json> <out.json> <dtype> <chunk> <num_prompts> <wavefront 0|1> [prompt_tokens]
wavefront 1 is vllm-rlt's wavefront chunked prefill (WCPB); 0 is its ordinary chunked prefill,
where a chunk runs all loops before the next one starts. Engine settings otherwise as in
time_decode_steps_rlt.py (Triton attention, static buffers, CUDA graphs, refill scheduling).
"""
import json
import sys
import time

from vllm_rlt import CacheConfig, ExecutionConfig, ExitConfig, LLM, SamplingParams, SchedulerConfig

if __name__ == "__main__":
    model_dir, prompts_json, out, dtype = sys.argv[1:5]
    chunk, count, wavefront = int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] == "1"
    length = int(sys.argv[8]) if len(sys.argv) > 8 else 2048
    longest = max(json.load(open(prompts_json))["prompt_token_ids"], key=len)
    prompts = [list(longest[i * 500 : i * 500 + length]) for i in range(count)]
    llm = LLM(
        model_dir,
        device="cuda",
        dtype=dtype,
        attention_backend="triton",
        cache_config=CacheConfig(layout="last_exited", gpu_memory_utilization=0.9, block_size=16),
        scheduler_config=SchedulerConfig(
            mode="refill", max_num_seqs=256, max_num_batched_tokens=2048, prefill_chunk_size=chunk,
            wavefront_chunked_prefill=wavefront,
        ),
        execution_config=ExecutionConfig(
            async_scheduling=False, static_buffers=True, pad_to_power_of_two=True, cuda_graphs=True, prefill_uva=True,
            cuda_graph_max_graphs=256,
        ),
        exit_config=ExitConfig(mode="ouro"),
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    runs = []
    for _ in range(4):
        start = time.perf_counter()
        outs = llm.generate(prompts, sp)
        runs.append(time.perf_counter() - start)
    row = {"chunk": chunk, "prompts": count, "prompt_tokens": length, "wavefront": wavefront,
           "seconds": sorted(runs[1:])[1], "seconds_runs": runs[1:],
           "first_tokens": [o.token_ids[0] for o in outs]}
    print(row, flush=True)
    json.dump({"impl": "vllm-rlt", "dtype": dtype, "rows": [row]}, open(out, "w"))
    llm.close()
