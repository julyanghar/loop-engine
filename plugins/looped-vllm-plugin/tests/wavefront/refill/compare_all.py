"""Wavefront chunked prefill together with refill (allowed since 2026-12-14). Needs no GPU.

Until then loop_wavefront refused every loop_self mode. With refill, vLLM gives a decode request 1 + K rows;
in a step that holds a prompt chunk only its first row is computed (on the per-loop graphs, from loop 0), and
steps without a prompt chunk are refill steps as before. Ouro-1.4B, ../../prompts_ouro_long.json (10 prompts,
64 greedy tokens), the 10 prompts together unless noted, prefix caching off, folded KV layout.
  out_bi_*      bfloat16, FlashAttention 2, vLLM's batch-invariant mode, engine and front end in one process
  out_bit32_*   float32, Triton attention, batch-invariant mode
  out_fi_*      bfloat16, FlashInfer, batch-invariant mode with the test-only shim ../../flashinfer/bi_shim
  out_f32_*     float32, Triton (dot product in IEEE float32), stock arithmetic
  out_tp2_*     the same on two cards with tensor parallelism
  out_serve_*   float32, through `vllm serve` (../../serve_client.py; budget 256, refill K = 4): the requests
                sent one at a time (seq) or all at once (conc), the per-request settings as vllm_xargs
  b<n>: token budget of a step. refill: K = 4 (k1: K = 1). thr05 / mixed: exit settings. slots: max_num_seqs=4
  with stop_token_ids=[198]. wave: wavefront alone (the regression for the code this change touched).
References, all in the repository:
  batch-invariant runs   the stock path, one request at a time, loop control only (../../final_reg/,
                         ../../stop_slots/): must be bit-identical (tokens, five best log-probabilities, depths)
  FlashInfer             its prefill depends on the chunking, so wavefront alone is compared with the same
                         setting of the final regression (bit-identical), and wavefront + refill with the
                         10 prompts together on the stock path: the prompts that differ are the ones that
                         differ for wavefront alone (see the README section on FlashInfer)
  out_f32_*              vllm-rlt, one prompt at a time, WCPB off (../../loop_control/ref_vllmrlt_*): tokens
                         and exit depths
Each line also gives the request-steps that completed more than one token (refill at work) and the eager
model calls (the wavefront calls).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
TESTS = HERE.parent.parent


def load(path):
    return json.load(open(path))


def counters(run):
    multi = sum(t > 1 for r in run["results"] for t in r.get("tokens_per_step", []))
    return f"multi-token steps {multi}  eager calls {run.get('eager_step_calls')}"


def exact(label, ref, out):
    a, b = load(TESTS / ref), load(HERE / f"out_{out}.json")
    whole = same = total = 0
    notes = []
    for i, (x, y) in enumerate(zip(a["results"], b["results"])):
        n = max(len(x["token_ids"]), len(y["token_ids"]))
        m = min(len(x["token_ids"]), len(y["token_ids"]))
        ok = sum(
            x["token_ids"][j] == y["token_ids"][j] and x["top_logprobs"][j] == y["top_logprobs"][j] and x["exit_depths"][j] == y["exit_depths"][j]
            for j in range(m)
        )
        total += n
        same += ok
        whole += ok == n
        if ok != n:
            first = next((j for j in range(m) if x["token_ids"][j] != y["token_ids"][j]), m)
            gap = "tokens equal" if first == m else f"tokens part at {first}, gap of the two best there {x['top_logprobs'][first][0][1] - x['top_logprobs'][first][1][1]:.3f}"
            notes.append(f"prompt {i}: {ok}/{n} ({gap})")
    print(f"  {label:46s} requests {whole}/{len(a['results'])}  positions {same}/{total}  {counters(b)}  {'; '.join(notes)}")


def against_rlt(label, refs, out):
    refs, b = [load(TESTS / "loop_control" / f"ref_vllmrlt_{r}.json")["results"] for r in refs], load(HERE / f"out_{out}.json")
    tokens = total = depths = 0
    for i, y in enumerate(b["results"]):
        x = refs[i % len(refs)][i]
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += len(x["token_ids"])
        depths += sum(int(x["exit_depths"][j]) == int(y["exit_depths"][j]) for j in range(first))
    print(f"  {label:46s} tokens {tokens}/{total}  depths {depths}/{tokens}  {counters(b)}")


print("== batch-invariant, FlashAttention 2, bfloat16: against one request at a time, loop control only")
exact("wavefront 256, no refill (regression)", "final_reg/out_fa2_one_ctl_thr05.json", "bi_all_b256_wave_thr05")
exact("wavefront 256 + refill, thr 0.5", "final_reg/out_fa2_one_ctl_thr05.json", "bi_all_b256_refill_thr05")
exact("wavefront 256 + refill, mixed", "final_reg/out_fa2_one_ctl_mixed.json", "bi_all_b256_refill_mixed")
exact("wavefront 2048 + refill, mixed", "final_reg/out_fa2_one_ctl_mixed.json", "bi_all_b2048_refill_mixed")
exact("wavefront 128 + refill K=1, mixed", "final_reg/out_fa2_one_ctl_mixed.json", "bi_all_b128_refill_k1_mixed")
exact("4 slots + stop, wavefront 256 + refill, mixed", "stop_slots/out_one_ctl_mixed.json", "bi_slots_b256_refill_mixed_stop")
print("== batch-invariant, Triton, float32")
exact("wavefront 256 + refill, thr 0.5", "final_reg/out_t32_one_ctl_thr05.json", "bit32_all_b256_refill_thr05")
print("== FlashInfer: wavefront alone against the same setting of the final regression; with refill against the stock path, 10 together")
exact("wavefront 256, no refill (regression)", "final_reg/out_fi_all_wave_thr05.json", "fi_all_b256_wave_thr05")
exact("wavefront 256 + refill, thr 0.5", "final_reg/out_fi_all_ctl_thr05.json", "fi_all_b256_refill_thr05")
print("== float32, stock arithmetic: against vllm-rlt")
against_rlt("wavefront 256 + refill, thr 0.5", ["thr05_min2"], "f32_all_b256_refill_thr05")
against_rlt("wavefront 256 + refill, mixed", ["thr02_min1", "max3", "fixed4", "thr05_min2"], "f32_all_b256_refill_mixed")
against_rlt("one at a time, wavefront 64 + refill, thr 0.5", ["thr05_min2"], "f32_one_b64_refill_thr05")
print("== float32, TP=2 on two cards: against vllm-rlt")
against_rlt("wavefront 256 + refill, thr 0.5", ["thr05_min2"], "tp2_all_b256_refill_thr05")
against_rlt("wavefront 256 + refill, mixed", ["thr02_min1", "max3", "fixed4", "thr05_min2"], "tp2_all_b256_refill_mixed")
print("== float32, through vllm serve (one card): against vllm-rlt")
against_rlt("one request at a time, thr 0.5", ["thr05_min2"], "serve_thr05_seq")
against_rlt("10 requests at once, thr 0.5", ["thr05_min2"], "serve_thr05_conc")
against_rlt("one request at a time, mixed", ["thr02_min1", "max3", "fixed4", "thr05_min2"], "serve_mixed_seq")
against_rlt("10 requests at once, mixed", ["thr02_min1", "max3", "fixed4", "thr05_min2"], "serve_mixed_conc")
