"""Decode-step time and GPU-busy fraction of a looped model on vLLM 0.34.

For every (B concurrent requests, T prompt tokens) config it starts B requests
at once (greedy, ignore_eos, fixed number of output tokens), records the arrival
time of every output token in this (front-end) process, and samples NVML in a
background thread. Only the window in which all B requests are decoding is used:
    window = [latest first-token time, earliest last-token time]
Reported per config:
    step_ms    wall time between two consecutive tokens of one request (= one
               engine step for the whole batch), mean over the window
    util       mean of NVML utilization.gpu over the window, i.e. the share of
               time in which at least one kernel was executing on the GPU
    power_w    mean board power over the window (to spot power-cap throttling)

usage: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<i> ./run034.sh \
           bench/bench_decode.py <ouro|huginn> <rounds> <out.jsonl>
"""
import asyncio
import json
import math
import os
import statistics
import sys
import threading
import time

import pynvml
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

HERE = os.path.dirname(os.path.abspath(__file__))
name, rounds, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]

MODEL = {
    "ouro": "/data/yilin/huggingface/local-models/Ouro-1.4B",
    "huginn": "/data/yilin/huggingface/local-models/huginn-0125",
}[name]
# (B, T). Limited by KV capacity at bf16 on one 48 GB card (from the engine log):
# Ouro 51,968 tokens, Huginn 12,160 tokens at their default number of rounds.
CONFIGS = {
    "ouro": [(1, 300), (8, 300), (32, 300), (64, 300), (1, 3000), (4, 3000), (12, 3000)],
    "huginn": [(1, 300), (4, 300), (8, 300), (16, 300), (1, 3000), (2, 3000), (3, 3000)],
}[name]
KV_TOKENS = {"ouro": 51968, "huginn": 12160}[name]
MAX_LEN = 4096
TARGET_WINDOW_S = 10.0

# the number of rounds goes through the HF config so that it is part of vLLM's compile-cache key
hf_overrides = {"total_ut_steps": rounds} if name == "ouro" else {"mean_recurrence": rounds}

nvml_index = int(os.environ["CUDA_VISIBLE_DEVICES"])
pynvml.nvmlInit()
nvml_h = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)

# prompt material: the test prompts' token ids, tiled; request i starts at offset 7*i
base = sum(json.load(open(os.path.join(HERE, "..", "tests", f"prompts_{name}.json")))["prompt_token_ids"], [])
base = base * (1 + (MAX_LEN + 7 * 64) // len(base))


async def one_request(engine, rid, ids, n_out, stamps):
    sp = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True,
                        output_kind=RequestOutputKind.DELTA)
    async for out in engine.generate({"prompt_token_ids": ids}, sp, rid):
        n = len(out.outputs[0].token_ids)
        if n:
            stamps.append((time.perf_counter(), n))


async def run_batch(engine, tag, B, T, n_out):
    """Returns (step_s, n_steps, t_a, t_b)."""
    stamps = [[] for _ in range(B)]
    await asyncio.gather(*[
        one_request(engine, f"{tag}-{i}", base[7 * i: 7 * i + T], n_out, stamps[i])
        for i in range(B)
    ])
    assert all(sum(n for _, n in s) == n_out for s in stamps), "a request lost tokens"
    t_a = max(s[0][0] for s in stamps)
    t_b = min(s[-1][0] for s in stamps)
    inside = [(t, n) for t, n in stamps[0] if t_a <= t <= t_b]
    n_steps = sum(n for _, n in inside[1:])
    step_s = (inside[-1][0] - inside[0][0]) / n_steps
    return step_s, n_steps, t_a, t_b


async def main():
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=MODEL, trust_remote_code=True, dtype="bfloat16", max_model_len=MAX_LEN,
        gpu_memory_utilization=0.9, enable_prefix_caching=False, max_num_seqs=64,
        hf_overrides=hf_overrides, seed=0,
    ))
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            u = pynvml.nvmlDeviceGetUtilizationRates(nvml_h).gpu
            p = pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0
            samples.append((time.perf_counter(), u, p))
            time.sleep(0.02)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    with open(out_path, "a") as f:
        for B, T in CONFIGS:
            n_max = min(MAX_LEN - T - 8, int(KV_TOKENS * 0.95) // B - T)
            # short run: warm-up and a first estimate of the step time
            step_s, _, _, _ = await run_batch(engine, f"warm-{B}-{T}", B, T, min(24, n_max))
            n_out = max(64, min(n_max, math.ceil(TARGET_WINDOW_S / step_s)))
            step_s, n_steps, t_a, t_b = await run_batch(engine, f"main-{B}-{T}", B, T, n_out)
            # NVML's reading covers its own past sample period, so skip the first second
            keep = [(u, p) for t, u, p in samples if t_a + 1.0 <= t <= t_b]
            rec = dict(
                model=name, rounds=rounds, B=B, T=T, n_out=n_out, window_s=round(t_b - t_a, 2),
                n_steps=n_steps, step_ms=round(step_s * 1e3, 3),
                tok_per_s=round(B / step_s, 1),
                util=round(statistics.mean(u for u, _ in keep), 1) if keep else None,
                power_w=round(statistics.mean(p for _, p in keep), 1) if keep else None,
                nvml_samples=len(keep),
            )
            print("RES", json.dumps(rec), flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    stop.set()
    engine.shutdown()


asyncio.run(main())
