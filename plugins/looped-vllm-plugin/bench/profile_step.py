"""Kernel-level cross-check of the NVML utilization figure.

Starts B requests, waits until all of them are decoding, then turns on vLLM's
built-in torch profiler (CUDA activity only) for about 1.5 s and turns it off.
From the worker's Chrome trace it takes every GPU kernel / memcpy / memset
interval and reports, over the middle of the profiled window:
    busy      share of wall time covered by at least one GPU interval
    gaps      the uncovered stretches, split by length
It also reports the engine step time while profiling and outside it, so the
profiler's own slowdown is visible.

usage: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<i> ./run034.sh \
           bench/profile_step.py <ouro|huginn> <rounds> <B> <T> <trace_dir>
"""
import asyncio
import glob
import gzip
import json
import os
import sys
import time

from vllm import SamplingParams
from vllm.config import ProfilerConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

HERE = os.path.dirname(os.path.abspath(__file__))
name, rounds, B, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
trace_dir = os.path.abspath(sys.argv[5])
os.makedirs(trace_dir, exist_ok=True)
MODEL = {
    "ouro": "/data/yilin/huggingface/local-models/Ouro-1.4B",
    "huginn": "/data/yilin/huggingface/local-models/huginn-0125",
}[name]
hf_overrides = {"total_ut_steps": rounds} if name == "ouro" else {"mean_recurrence": rounds}
N_OUT = {"ouro": 700, "huginn": 80}[name]
PROFILE_S = 1.5

base = sum(json.load(open(os.path.join(HERE, "..", "tests", f"prompts_{name}.json")))["prompt_token_ids"], [])
base = base * (1 + (4096 + 7 * 64) // len(base))


async def one_request(engine, rid, ids, stamps):
    sp = SamplingParams(temperature=0.0, max_tokens=N_OUT, ignore_eos=True,
                        output_kind=RequestOutputKind.DELTA)
    async for out in engine.generate({"prompt_token_ids": ids}, sp, rid):
        n = len(out.outputs[0].token_ids)
        if n:
            stamps.append((time.perf_counter(), n))


def step_ms(stamps, t0, t1):
    inside = [(t, n) for t, n in stamps if t0 <= t <= t1]
    if len(inside) < 3:
        return float("nan")
    return (inside[-1][0] - inside[0][0]) / sum(n for _, n in inside[1:]) * 1e3


def analyse(path, tag):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    gpu = sorted(
        (e["ts"], e["ts"] + e["dur"]) for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    )
    if not gpu:
        print(tag, "no GPU events in", path)
        return
    lo, hi = gpu[0][0] + 100_000, max(e for _, e in gpu) - 100_000  # drop 0.1 s at each end
    busy, gaps, cur_end, n_in = 0.0, [], None, 0
    for s, e in gpu:
        s, e = max(s, lo), min(e, hi)
        if e <= s:
            continue
        n_in += 1
        if cur_end is None:
            cur_end = s
        if s > cur_end:
            gaps.append(s - cur_end)
            cur_end = s
        if e > cur_end:
            busy += e - cur_end
            cur_end = e
    window = hi - lo
    big = [g for g in gaps if g >= 100]      # >= 0.1 ms
    mid = [g for g in gaps if 10 <= g < 100]
    small = [g for g in gaps if g < 10]
    print(tag, json.dumps(dict(
        window_ms=round(window / 1e3, 1), gpu_intervals=n_in,
        busy_pct=round(100 * busy / window, 2),
        idle_pct_gaps_ge_100us=round(100 * sum(big) / window, 2), n_gaps_ge_100us=len(big),
        idle_pct_gaps_10_100us=round(100 * sum(mid) / window, 2), n_gaps_10_100us=len(mid),
        idle_pct_gaps_lt_10us=round(100 * sum(small) / window, 2), n_gaps_lt_10us=len(small),
    )))


async def main():
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=MODEL, trust_remote_code=True, dtype="bfloat16", max_model_len=4096,
        gpu_memory_utilization=0.9, enable_prefix_caching=False, max_num_seqs=64,
        hf_overrides=hf_overrides, seed=0,
        profiler_config=ProfilerConfig(
            profiler="torch", torch_profiler_dir=trace_dir, torch_profiler_with_stack=False,
            torch_profiler_activities=["CUDA"],
        ),
    ))
    stamps = [[] for _ in range(B)]
    tasks = [asyncio.create_task(one_request(engine, f"r{i}", base[7 * i: 7 * i + T], stamps[i]))
             for i in range(B)]
    while not all(stamps):
        await asyncio.sleep(0.01)
    t_dec = time.perf_counter()
    await asyncio.sleep(1.5)
    t_p0 = time.perf_counter()
    await engine.start_profile(f"{name}-R{rounds}-B{B}-T{T}")
    t_p1 = time.perf_counter()
    await asyncio.sleep(PROFILE_S)
    t_p2 = time.perf_counter()
    await engine.stop_profile()
    await asyncio.gather(*tasks)
    tag = f"PROF model={name} R={rounds} B={B} T={T}"
    print(tag, f"step_ms_before_profile={step_ms(stamps[0], t_dec + 0.2, t_p0):.3f} "
               f"step_ms_while_profiling={step_ms(stamps[0], t_p1, t_p2):.3f}", flush=True)
    engine.shutdown()
    for path in sorted(glob.glob(os.path.join(trace_dir, f"{name}-R{rounds}-B{B}-T{T}*"))):
        if os.path.isfile(path) and ("json" in path):
            analyse(path, tag + f" file={os.path.basename(path)}")


asyncio.run(main())
