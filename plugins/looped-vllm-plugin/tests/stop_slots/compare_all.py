"""Requests that stop early, and slots that the next waiting request takes over. Needs no GPU.

Every earlier acceptance run used ignore_eos with a fixed 64 tokens and no more requests than max_num_seqs,
so two things were never exercised: a request ending in the middle of a run, and its slot (with whatever
per-slot state a looped feature keeps) being handed to a request that was waiting.

Ouro-1.4B, bfloat16, FlashAttention 2, vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1: the result of a
token does not depend on what else is in the batch, so runs can be compared bit for bit), engine and front
end in one process (VLLM_ENABLE_V1_MULTIPROCESSING=0), ../prompts_ouro_long.json. Run on 2026-12-13.
  every request has stop_token_ids=[198] (newline): without early exit the 10 requests stop after
      3, 8, 11, 36, 52, 18, 36, 45 tokens and two run the full 64
  out_all_*   max_num_seqs=4: the 10 requests share 4 slots, submitted together
  out_one_*   the references: one request at a time, loop control only (the stock path), same stop setting
              plain = no exit setting, ctl_thr05 = threshold 0.5 min 2 loops, ctl_mixed = four settings in turn
Each line: prompts for which the length, every token, its five best log-probabilities and its exit depth
are identical to the reference, and the same counted by position.

out_str_*: the same with a stop string instead of stop token ids (SamplingParams stop=["\n"], run on
2026-12-14). A stop string is found by the front end in the detokenized text, which then aborts the request
in the engine: another path than stop_token_ids, which the scheduler checks. The last lines also compare the
output text.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CASES = [
    ("loop control only, mixed", "ctl_mixed", "all_ctl_mixed"),
    ("per-loop CUDA graphs, mixed", "ctl_mixed", "all_graph_mixed"),
    ("folded layout with graphs, mixed", "ctl_mixed", "all_folded_mixed"),
    ("wavefront prefill (256 per step), thr 0.5", "ctl_thr05", "all_wave_thr05"),
    ("refill, thr 0.5", "ctl_thr05", "all_refill_thr05"),
    ("refill, mixed", "ctl_mixed", "all_refill_mixed"),
    ("block self-speculation K=4 d=2", "plain", "all_spec_k4_d2"),
    ("pipeline self-speculation K=4 d=1", "plain", "all_pipeline_k4_d1"),
    ("pipeline self-speculation, mixed exits", "ctl_mixed", "all_pipeline_mixed"),
    ("chain K=27, chain_k 6", "plain", "all_chain_k6_d1"),
]
for label, ref, out in CASES:
    if not (HERE / f"out_{out}.json").exists():
        print(f"{label:44s} (not run)")
        continue
    a = json.load(open(HERE / f"out_one_{ref}.json"))["results"]
    b = json.load(open(HERE / f"out_{out}.json"))["results"]
    whole = same = total = 0
    for x, y in zip(a, b):
        n = max(len(x["token_ids"]), len(y["token_ids"]))
        ok = 0
        for j in range(min(len(x["token_ids"]), len(y["token_ids"]))):
            identical = x["token_ids"][j] == y["token_ids"][j] and x["top_logprobs"][j] == y["top_logprobs"][j]
            if "exit_depths" in x and "exit_depths" in y:
                identical = identical and x["exit_depths"][j] == y["exit_depths"][j]
            ok += identical
        same += ok
        total += n
        whole += ok == n
    lengths = [len(r["token_ids"]) for r in b]
    print(f"{label:44s} prompts identical {whole}/{len(a)}  positions {same}/{total}  lengths {lengths}")

print("== stop string (stop=[\"\\n\"]) instead of stop token ids")
for label, ref, out in (
    ("per-loop CUDA graphs, thr 0.5", "one_ctl_thr05", "all_graph_thr05"),
    ("refill, thr 0.5", "one_ctl_thr05", "all_refill_thr05"),
    ("block self-speculation K=4 d=2", "one_plain", "all_spec_k4_d2"),
    ("pipeline self-speculation K=4 d=1", "one_plain", "all_pipeline_k4_d1"),
    ("chain K=27, chain_k 6", "one_plain", "all_chain_k6_d1"),
):
    a = json.load(open(HERE / f"out_str_{ref}.json"))["results"]
    b = json.load(open(HERE / f"out_str_{out}.json"))["results"]
    whole = same = total = text = 0
    for x, y in zip(a, b):
        n = max(len(x["token_ids"]), len(y["token_ids"]))
        ok = sum(
            x["token_ids"][j] == y["token_ids"][j] and x["top_logprobs"][j] == y["top_logprobs"][j] and x["exit_depths"][j] == y["exit_depths"][j]
            for j in range(min(len(x["token_ids"]), len(y["token_ids"])))
        )
        same += ok
        total += n
        whole += ok == n
        text += x["text"] == y["text"]
    multi = sum(t > 1 for r in b for t in r.get("tokens_per_step", []))
    print(f"{label:44s} prompts identical {whole}/{len(a)}  positions {same}/{total}  same text {text}/{len(a)}  multi-token steps {multi}")
