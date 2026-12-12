"""Recompute every loop-control comparison from the result files in this directory. Needs no GPU.

Each line compares one reference (ref_*.json: vllm-rlt, Loop-SGLang or HF) with one output of
this plugin (out_*.json) on the same prompts:
  tokens  generated tokens that agree before the first disagreement, summed over the prompts
  depths  of those tokens, how many have the same exit depth (tokens for which the reference
          reports no depth are left out)
  dlogp   largest difference of the chosen token's log-probability on those tokens
          (only when both files have log-probabilities)
float32 references must match token for token. bfloat16 references (Loop-SGLang does not
support float32) can only be expected to match up to rounding: the two engines then diverge
where the two best tokens are (nearly) tied, and the line lists those ties.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    return json.load(open(HERE / name))["results"]


def compare(label, ref, out, ties=False):
    a, b = load(ref), load(out)
    tokens = total = depths = depth_total = 0
    dlogp, notes = 0.0, []
    for i, (x, y) in enumerate(zip(a, b)):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        if "exit_depths" in x and "exit_depths" in y:
            for j in range(first):
                if x["exit_depths"][j] is not None:
                    depth_total += 1
                    depths += x["exit_depths"][j] == y["exit_depths"][j]
        if "top_logprobs" in x and "top_logprobs" in y:
            for j in range(first):
                dlogp = max(dlogp, abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]))
        if ties and first < n and "top_logprobs" in y:
            top = y["top_logprobs"][first]
            notes.append(f"p{i}@{first} gap {top[0][1] - top[1][1]:.3f}")
    line = f"{label:58s} tokens {tokens}/{total}"
    if depth_total:
        line += f"  depths {depths}/{depth_total}"
    if dlogp:
        line += f"  dlogp {dlogp:.4f}"
    if notes:
        line += "  ties: " + ", ".join(notes)
    print(line)


def compare_mixed():
    """One batch in which prompt i uses setting i % 4; each prompt is compared with the
    reference run of its own setting."""
    refs = [load(f"ref_vllmrlt_{s}.json") for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
    out = load("out_mixed.json")
    tokens = depths = 0
    for i, y in enumerate(out):
        x = refs[i % 4][i]
        first = next((j for j in range(64) if x["token_ids"][j] != y["token_ids"][j]), 64)
        tokens += first
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    print(f"{'four settings mixed in one batch':58s} tokens {tokens}/640  depths {depths}/{tokens}")


print("== Ouro, float32, against vllm-rlt (last_exited KV)")
for s in ("thr05_min2", "thr02_min1", "thr035_min2", "thr09_min2", "max3", "max2", "fixed4"):
    compare(f"gate, {s}", f"ref_vllmrlt_{s}.json", f"out_{s}.json")
compare("gate, thr05_min2, Triton dot in IEEE float32", "ref_vllmrlt_thr05_min2.json", "out_thr05_min2_ieee.json")
compare("gate, thr05_min2, compiled + CUDA graphs", "ref_vllmrlt_thr05_min2.json", "out_thr05_min2_compiled.json")
compare("delayed exit, thr05_min2 (ouro_delayed)", "ref_vllmrlt_delayed_thr05_min2.json", "out_delayed_thr05_min2.json")
compare("replay of recorded depths (trace)", "ref_vllmrlt_thr05_min2.json", "out_trace_replay.json")
compare_mixed()
compare("TP=2, thr05_min2", "ref_vllmrlt_thr05_min2.json", "out_tp2_thr05_min2_ieee.json")
compare("TP=2, thr02_min1", "ref_vllmrlt_thr02_min1.json", "out_tp2_thr02_min1_ieee.json")
compare("TP=2, thr05_min2, compiled + CUDA graphs", "ref_vllmrlt_thr05_min2.json", "out_tp2_thr05_min2_compiled.json")

print("== Ouro, float32, whole-request loop count against HF loaded with that many loops")
compare("loops=2", "ref_hf_loops2.json", "out_loops2.json")
compare("loops=3", "ref_hf_loops3.json", "out_loops3.json")

print("== Ouro, float32, shared KV (Triton dot in IEEE float32)")
compare("one token per step, fixed 4, vs vllm-rlt", "ref_vllmrlt_shared_fixed4.json", "out_shared_seq_fixed4_ieee.json")
compare("one token per step, fixed 4, vs HF + shared cache", "ref_hf_shared_chunk1.json", "out_shared_seq_fixed4_ieee.json")
compare("one token per step, thr05_min2, vs vllm-rlt", "ref_vllmrlt_shared_thr05_min2.json", "out_shared_seq_thr05_min2_ieee.json")
compare("one token per step, thr02_min1, vs vllm-rlt", "ref_vllmrlt_shared_thr02_min1.json", "out_shared_seq_thr02_min1_ieee.json")
compare("chunks of 2048, fixed 4, vs HF + shared cache", "ref_hf_shared_chunk2048.json", "out_shared_chunk2048_ieee.json")
compare("chunks of 16 (short prompts), vs HF + shared cache", "ref_hf_shared_chunk16_short.json", "out_shared_chunk16_short_ieee.json")

print("== Ouro, bfloat16, against Loop-SGLang (rounding differs between the engines)")
compare("fixed 4 loops (noise floor)", "ref_loopsgl_bf16_fixed4.json", "out_bf16_fixed4.json", ties=True)
compare("gate thr 0.5, own decisions", "ref_loopsgl_bf16_thr05.json", "out_bf16_thr05_min1.json", ties=True)
compare("gate thr 0.5, Loop-SGLang's depths replayed", "ref_loopsgl_bf16_thr05.json", "out_bf16_replay_thr05.json", ties=True)
compare("lookahead gate thr 0.5, own decisions", "ref_loopsgl_bf16_lookahead_thr05.json", "out_bf16_lookahead_thr05_min1.json", ties=True)
compare("lookahead gate, depths replayed", "ref_loopsgl_bf16_lookahead_thr05.json", "out_bf16_replay_lookahead_thr05.json", ties=True)
compare("delayed exit thr 0.5, own decisions", "ref_loopsgl_bf16_delayed_thr05.json", "out_bf16_delayed_thr05_min1.json", ties=True)
compare("delayed exit, depths replayed", "ref_loopsgl_bf16_delayed_thr05.json", "out_bf16_replay_delayed_thr05.json", ties=True)

print("== Huginn, float32, against HF's own generate_with_adaptive_compute (Triton dot in IEEE float32)")
compare("thr 0.03 (HF stops at its stop token on one prompt)", "ref_hf_huginn_adaptive_thr003.json", "out_huginn_thr003_ieee.json")
compare("thr 0.10 (HF stops at its stop token on two prompts)", "ref_hf_huginn_adaptive_thr010.json", "out_huginn_thr010_ieee.json")

print("== Huginn, bfloat16, Loop-SGLang's depths replayed")
compare("thr 0.03", "ref_loopsgl_bf16_huginn_thr003.json", "out_bf16_huginn_replay_thr003.json", ties=True)
compare("thr 0.10", "ref_loopsgl_bf16_huginn_thr010.json", "out_bf16_huginn_replay_thr010.json", ties=True)
compare("thr 0.03, delayed", "ref_loopsgl_bf16_huginn_thr003_delayed.json", "out_bf16_huginn_replay_thr003_delayed.json", ties=True)
