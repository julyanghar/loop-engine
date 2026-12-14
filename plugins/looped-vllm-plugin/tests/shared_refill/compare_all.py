"""Refill with the shared KV layout. Needs no GPU.

Refill needed the folded layout until 2026-12-13: a call has rows at different loops, and with one KV per loop
(per_loop) a call can read and write the KV of one loop only. The shared layout keeps a single KV for all
loops, so it serves such a call as it is; the start-up check now accepts it, and one bug was fixed on the
way (steps with prompt rows, see ../../README.md).

Ouro-1.4B, ../prompts_ouro.json (8 short prompts: each is computed in one step; with the shared layout the
result depends on how a prompt is split into chunks, so long prompts cannot be compared across settings),
64 greedy tokens. The reference of every line is the stock path: one request at a time, loop control only,
shared layout, same exit setting.
  out_<suite>_one_ctl_*            the references (thr05: threshold 0.5 min 2 loops; thr02: threshold 0.2 min 1;
                                   mixed: four settings, one per prompt in turn; _stop: stop_token_ids=[198])
  out_<suite>_all_graph_mixed      8 prompts together, per-loop execution on CUDA graphs, no refill
  out_<suite>_all_refill_*         8 prompts together, refill (K = 4)
  out_<suite>_slots_*_mixed_stop   max_num_seqs=4 and stop_token_ids=[198]: requests end early and the waiting
                                   ones take their slots while others are decoding (steps with prompt rows and
                                   decode rows)
Suites:
  bi     bfloat16, FlashAttention 2, vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1), engine and front
         end in one process: runs can be compared bit for bit
  bif32  float32, Triton attention, batch-invariant mode as well
  f32    float32, Triton attention (dot product in IEEE float32), stock arithmetic: together and one at a
         time take different kernel paths, so results differ by rounding, and the shared layout amplifies
         that for some prompts (last block of the output: the same stock path, one request at a time,
         differs between the f32 and bif32 arithmetic by up to 0.3 in a log-probability on prompt 3)
Each line: requests whose length, tokens and exit depths equal the reference; tokens equal up to the first
difference / positions of the reference; equal exit depths; positions whose five best log-probabilities are
bit-identical; largest gap of the best log-probability; request-steps of the tested run that completed
more than one token.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PAIRS = [
    ("graphs, mixed", "one_ctl_mixed", "all_graph_mixed"),
    ("refill, thr 0.5", "one_ctl_thr05", "all_refill_thr05"),
    ("refill, thr 0.2", "one_ctl_thr02", "all_refill_thr02"),
    ("refill, mixed", "one_ctl_mixed", "all_refill_mixed"),
    ("4 slots + stop, graphs, mixed", "one_ctl_mixed_stop", "slots_graph_mixed_stop"),
    ("4 slots + stop, refill, mixed", "one_ctl_mixed_stop", "slots_refill_mixed_stop"),
]


def load(suite, name):
    return json.load(open(HERE / f"out_{suite}_{name}.json"))["results"]


for suite in ("bi", "bif32", "f32"):
    print("==", suite)
    for label, ref, out in PAIRS:
        a, b = load(suite, ref), load(suite, out)
        whole = tokens = total = depths = bit = multi = 0
        worst = 0.0
        for x, y in zip(a, b):
            n = min(len(x["token_ids"]), len(y["token_ids"]))
            first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
            tokens += first
            total += len(x["token_ids"])
            depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
            bit += sum(x["top_logprobs"][j] == y["top_logprobs"][j] for j in range(first))
            worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
            whole += x["token_ids"] == y["token_ids"] and x["exit_depths"] == y["exit_depths"]
            multi += sum(t > 1 for t in y.get("tokens_per_step", []))
        print(f"{label:30s} requests {whole}/{len(a)}  tokens {tokens}/{total}  depths {depths}/{tokens}  bit-identical {bit}/{tokens}  max |dlogprob| {worst:.1e}  multi-token steps {multi}")

print("== the same stock path (one request at a time), f32 arithmetic against bif32 arithmetic: per prompt, largest gap of the best log-probability / exit depths that differ")
for name in ("one_ctl_thr05", "one_ctl_thr02", "one_ctl_mixed"):
    cells = []
    for x, y in zip(load("f32", name), load("bif32", name)):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        gap = max(abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first))
        cells.append(f"{gap:.0e}/{sum(x['exit_depths'][j] != y['exit_depths'][j] for j in range(first))}")
    print(f"{name:14s}", " ".join(cells))
