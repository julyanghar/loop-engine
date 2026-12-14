"""Regression of 2026-12-14 with the code as it is in the repository after the night's changes. Needs no GPU.

Every looped feature against the stock path, bit for bit, in vLLM's batch-invariant mode
(VLLM_BATCH_INVARIANT=1: the result of a token does not depend on what else is in the batch).
Ouro-1.4B, ../prompts_ouro_long.json (10 prompts, 64 greedy tokens each), eager mode.
  out_t32_*   Triton attention, float32 (dot product in IEEE float32)
  out_fa2_*   FlashAttention 2, bfloat16
  out_fi_*    FlashInfer, bfloat16; vLLM refuses FlashInfer in this mode, so these runs use the test-only shim
              ../flashinfer/bi_shim and VLLM_ENABLE_V1_MULTIPROCESSING=0. FlashInfer's prefill depends on which
              prompts share a step and on the chunking, so the reference is the run of the 10 prompts together
              with loop control only, and two settings whose prefill is composed differently are expected to
              differ on a few prompts (wavefront prefill: 3 prompts; max_num_seqs=2: 1 prompt), see the README.
  out_sr_*    refill with the shared KV layout, FlashAttention 2, ../prompts_ouro.json (8 short prompts),
              VLLM_ENABLE_V1_MULTIPROCESSING=0; references: one request at a time, loop control only, shared layout
  out_hg_*    Huginn-0125, FlashAttention 2, bfloat16, ../prompts_huginn.json, threshold 0.03, all-zero initial state
*_one_*: one request at a time, loop control only (the stock path). *_all_*: the prompts together.
Each line: requests whose length, tokens, five best log-probabilities and exit depths are all identical to the
reference; the same counted by position; request-steps of the tested run that completed more than one token.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    a = json.load(open(HERE / f"out_{ref}.json"))["results"]
    b = json.load(open(HERE / f"out_{out}.json"))["results"]
    whole = same = total = 0
    bad = []
    for i, (x, y) in enumerate(zip(a, b)):
        n = max(len(x["token_ids"]), len(y["token_ids"]))
        total += n
        ok = 0
        for j in range(min(len(x["token_ids"]), len(y["token_ids"]))):
            identical = x["token_ids"][j] == y["token_ids"][j] and x["top_logprobs"][j] == y["top_logprobs"][j]
            if "exit_depths" in x and "exit_depths" in y:
                identical = identical and x["exit_depths"][j] == y["exit_depths"][j]
            ok += identical
        same += ok
        whole += ok == n
        if ok != n:
            bad.append(f"prompt {i}: {ok}/{n}")
    multi = sum(t > 1 for r in b for t in r.get("tokens_per_step", []))
    print(f"  {label:44s} requests {whole}/{len(a)}  positions {same}/{total}  multi-token steps {multi}  {'; '.join(bad)}")


FEATURES = [
    ("stock path, together", "plain", "all_plain"),
    ("loop control thr 0.5, together", "ctl_thr05", "all_ctl_thr05"),
    ("loop control mixed, together", "ctl_mixed", "all_ctl_mixed"),
    ("per-loop graphs, thr 0.5", "ctl_thr05", "all_graph_thr05"),
    ("folded + graphs, mixed", "ctl_mixed", "all_folded_mixed"),
    ("refill, thr 0.5", "ctl_thr05", "all_refill_thr05"),
    ("block self-speculation K=4 d=2", "plain", "all_spec_k4_d2"),
    ("pipeline self-speculation K=4 d=1", "plain", "all_pipeline_k4_d1"),
    ("wavefront prefill (256 per step), thr 0.5", "ctl_thr05", "all_wave_thr05"),
    ("block self-speculation, max_num_seqs 2", "plain", "all_spec_k4_d2_seqs2"),
    ("chain K=27 chain_k 6", "plain", "all_chain_k6_d1"),
]
for prefix, title in (("t32", "Triton, float32"), ("fa2", "FlashAttention 2, bfloat16")):
    print(f"== {title}: against one request at a time, loop control only")
    for label, ref, out in FEATURES:
        compare(label, f"{prefix}_one_{ref}", f"{prefix}_{out}")
print("== FlashInfer, bfloat16: against the 10 prompts together, loop control only")
for label, ref, out in FEATURES[3:]:
    compare(label, f"fi_all_{ref}", f"fi_{out}")
print("== refill with the shared layout: against one request at a time, loop control only, shared layout")
for label, ref, out in (
    ("graphs, mixed", "one_ctl_mixed", "all_graph_mixed"),
    ("refill, thr 0.5", "one_ctl_thr05", "all_refill_thr05"),
    ("refill, mixed", "one_ctl_mixed", "all_refill_mixed"),
    ("4 slots + stop, graphs, mixed", "one_ctl_mixed_stop", "slots_graph_mixed_stop"),
    ("4 slots + stop, refill, mixed", "one_ctl_mixed_stop", "slots_refill_mixed_stop"),
):
    compare(label, f"sr_{ref}", f"sr_{out}")
print("== Huginn, threshold 0.03: against one request at a time, loop control only")
compare("loop control, together", "hg_one_ctl_thr003", "hg_all_ctl_thr003")
compare("per-loop graphs, together", "hg_one_ctl_thr003", "hg_all_graph_thr003")
