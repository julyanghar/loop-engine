"""Looped features through `vllm serve` against the offline LLM class, from the stored outputs. Needs no GPU.

Ouro-1.4B, float32 (Triton dot product in IEEE float32), eager, async scheduling on (vLLM's default),
../prompts_ouro_long.json (10 prompts, 64 greedy tokens each). The per-request settings travel in the
request's "vllm_xargs" (../serve_client.py --xargs); the exit depths are read from the server's
LOOPED_EXIT_TRACE file.

For every setting there are four files:
  ref1_<name>.json        offline, one prompt at a time (gen_vllm.py with "one_by_one")
  serve_<name>_seq.json   the server, one request at a time: every request runs alone, as in ref1
  serve_<name>_conc.json  the server, all 10 requests sent at once: which requests share the first steps
                          depends on the order in which they reach the engine
  ../async_on/out_*.json  offline, the 10 prompts submitted together (stored on 2026-12-13)

Printed per comparison: tokens that agree before the first disagreement, exit depths that agree on
those tokens, steps whose top-5 log-probabilities are bit-identical, and for the speculative modes the
number of prompts for which every step committed the same number of tokens.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CASES = [  # name, the 10-together offline result in ../async_on (None: there is none)
    ("ctl_thr05", "out_ctl_thr05_min2.json"),
    ("ctl_mixed", "out_ctl_mixed.json"),
    ("ctl_loops2", None),
    ("folded_mixed", "out_folded_graph_mixed.json"),
    ("folded_replay", "out_folded_graph_trace_replay.json"),
    ("refill_thr05", "out_refill_thr05_min2.json"),
    ("refill_mixed", "out_refill_mixed.json"),
    ("spec_k4_d2", "out_spec_k4_d2.json"),
    ("pipeline_k4_d1", "out_pipeline_k4_d1.json"),
    ("wave_thr05", "out_wave_b256_thr05_min2.json"),
    ("wave_mixed", "out_wave_b256_mixed.json"),
]


def compare(label, ref_path, out_path):
    if not ref_path.exists() or not out_path.exists():
        print(f"  {label:46s} (not run)")
        return
    x, y = json.load(open(ref_path))["results"], json.load(open(out_path))["results"]
    tokens = total = depths = bit = same_steps = 0
    has_depths = "exit_depths" in x[0] and "exit_depths" in y[0]
    has_steps = "tokens_per_step" in x[0] and "tokens_per_step" in y[0]
    for p, q in zip(x, y):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        tokens += first
        total += max(len(p["token_ids"]), len(q["token_ids"]))
        if has_depths:
            depths += sum(p["exit_depths"][j] == q["exit_depths"][j] for j in range(first))
        # gen_vllm.py and serve_client.py both store [token id, log-probability] pairs, best first
        bit += sum([list(a) for a in p["top_logprobs"][j]] == [list(a) for a in q["top_logprobs"][j]] for j in range(first))
        if has_steps:
            same_steps += p["tokens_per_step"] == q["tokens_per_step"]
    line = f"  {label:46s} tokens {tokens}/{total}"
    if has_depths:
        line += f"  depths {depths}/{tokens}"
    line += f"  top-5 bit-identical {bit}/{tokens}"
    if has_steps:
        line += f"  tokens per step {same_steps}/{len(x)}"
    print(line)


for name, together in CASES:
    print(name)
    ref1 = HERE / f"ref1_{name}.json"
    compare("server, one at a time vs offline one at a time", ref1, HERE / f"serve_{name}_seq.json")
    compare("server, 10 at once vs offline one at a time", ref1, HERE / f"serve_{name}_conc.json")
    if together:
        compare("server, 10 at once vs offline 10 together", HERE.parent / "async_on" / together, HERE / f"serve_{name}_conc.json")
        compare("offline one at a time vs offline 10 together", HERE.parent / "async_on" / together, ref1)
