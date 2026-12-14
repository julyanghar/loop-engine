"""Recompute the preemption and cancellation checks from the stored results. Needs no GPU.

Preemption (results/async_off, results/async_on, results/extra): every case has three runs of
../gen_vllm.py (see check_preempt.py for what is compared):
  <case>_plain.json   enough KV, nobody is preempted
  <case>_pre.json     same requests and settings, KV pool cut down (num_gpu_blocks_override) so
                      that vLLM preempts requests
  <case>_cont.json    the requests of <case>_cont_prompts.json (made by make_continuations.py):
                      every preempted request from the point where vLLM restarted it, as a new
                      request, in an engine with enough KV
Columns: preempted requests / all; restarts with output so far (vLLM's own preemption count);
"before": tokens, depths up to the first restart against plain; "whole": the whole output against
plain; "after": the output after every restart against the continuation run.

  async_off   async_scheduling=False, FCFS (prio_*: scheduling_policy="priority"), prefix caching off
  async_on    the same with async_scheduling=True (vLLM 0.35.0's default); chain mode needs it off
  extra       pc_*: prefix caching on. huginn_*: Huginn. mid_*: 8 short prompts and a 3,300-token
              one, 64 prompt tokens per step, so the long prompt is preempted in the middle of
              its prefill (vLLM counts more preemptions than restarts with output)
  before_fix  folded_replay before the fix of the trace index (replayed depths after a restart)

Cancellation (results/cancel, ../gen_cancel.py through AsyncLLM): requests aborted after some
tokens, the same prompt resubmitted at once; against the plain run of the same case.

float32, Triton dot product in IEEE float32. Prompts: prompts_short16.json (16 short prompts),
../prompts_ouro_long.json, ../prompts_ouro_repeat.json (chain), prompts_short8_long1.json (mid_*).

usage: python compare_all.py
"""
import json
from pathlib import Path

from check_cancel import check as check_cancel
from check_preempt import check

HERE = Path(__file__).parent / "results"


def load(path):
    return json.load(open(path))


def line(folder, case):
    plain = load(folder / f"{case}_plain.json")["results"]
    run = load(folder / f"{case}_pre.json")["results"]
    cont_file = folder / f"{case}_cont_prompts.json"
    if cont_file.exists() and (folder / f"{case}_cont.json").exists():
        s = check(plain, run, load(cont_file), load(folder / f"{case}_cont.json")["results"])
    else:
        s = check(plain, run)
    d = s["has_depths"]
    text = (
        f"{case:16s} preempted {s['preempted']:2d}/{s['requests']:2d}  restarts {s['restarts']:2d} ({s['preemptions']:2d})  "
        f"complete {s['complete']}/{s['requests']}"
        + (f" depths-per-token {s['depth_count_ok']}/{s['requests']}" if d else "")
        + f"  before {s['before_tok']}/{s['before_total']}"
        + (f" {s['before_dep']}/{s['before_tok']}" if d else "")
        + f"  whole {s['whole_tok']}/{s['whole_total']}"
        + (f" {s['whole_dep']}/{s['whole_tok']}" if d else "")
    )
    if "after_tok" in s:
        text += f"  after {s['after_tok']}/{s['after_total']}" + (f" {s['after_dep']}/{s['after_tok']}" if d else "")
    print(text)


def huginn_note():
    """Huginn: one exit depth before the first restart differs from the plain run by one loop (same token). With the small pool only the first 6 requests run together at the start, in the plain run all 8 do. huginn_first6_plain.json is the plain engine given only those 6 requests: up to the first preemption (28 tokens per request) its depths equal the small-pool run. So the difference comes from which requests share a step (float32 rounding at a borderline exit), not from preemption."""
    six = HERE / "extra" / "huginn_first6_plain.json"
    if six.exists():
        first6 = load(six)["results"]
        pre = load(HERE / "extra" / "huginn_thr003_pre.json")["results"]
        plain = load(HERE / "extra" / "huginn_thr003_plain.json")["results"]
        n = 28
        same6 = sum(a["exit_depths"][j] == b["exit_depths"][j] for a, b in zip(first6, pre) for j in range(n))
        same8 = sum(a["exit_depths"][j] == b["exit_depths"][j] for a, b in zip(plain[:6], pre[:6]) for j in range(n))
        print(f"huginn_thr003    depths of the first {n} tokens of requests 0-5, small pool against: the 6 alone {same6}/{6 * n}, all 8 together {same8}/{6 * n}")


CASES = [
    "stock", "ctl_thr05", "ctl_mixed", "ctl_loops2", "graph_thr05", "folded_mixed", "folded_fixed4", "folded_replay",
    "refill_thr05", "refill_mixed", "spec_k4_d2", "pipe_k4_d1", "pipe_exit", "chain",
    "long_stock", "long_folded", "wave_thr05", "wave_mixed", "prio_stock", "prio_folded",
    "pc_stock", "pc_folded_mixed", "huginn_thr003", "mid_stock", "mid_folded", "mid_wave", "mid_wave_mixed",
]
for name in ("async_off", "async_on", "extra", "before_fix"):
    folder = HERE / name
    if not folder.exists():
        continue
    print(f"== {name}")
    for case in CASES:
        if (folder / f"{case}_pre.json").exists():
            line(folder, case)
    if name == "extra":
        huginn_note()

cancel = HERE / "cancel"
if cancel.exists():
    print("== cancel (requests: tokens, depths against the plain run)")
    for case in ("stock", "folded_mixed", "refill_thr05", "spec_k4_d2", "pipe_exit", "chain", "wave_thr05", "long_folded"):
        path = cancel / f"{case}.json"
        if not path.exists():
            continue
        run = load(path)
        stats, has_depths = check_cancel(load(HERE / "async_off" / f"{run['plain_case']}_plain.json")["results"], run)
        parts = []
        for key, (tok, total, dep, n, logged) in stats.items():
            parts.append(f"{key} {n}: {tok}/{total}" + (f" {dep}/{tok}" if has_depths else ""))
        print(f"{case:16s} " + "  ".join(parts))
