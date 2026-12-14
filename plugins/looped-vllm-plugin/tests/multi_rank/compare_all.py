"""PP with three and four stages, and TP=4 (2026-12-13), recomputed from the stored outputs. Needs no GPU.

Two GPUs were available, so several ranks shared a GPU (OURO_PP_DEVICE_MAP, see devmap.py): whether the
model is cut correctly depends only on the model code, not on where the ranks run.
float32 with the Triton dot product in IEEE float32 unless the name says bf16. "seq" = one prompt at a time.

Ouro-1.4B   ../prompts_ouro.json (8 prompts) for TP=4 and the bfloat16 PP=3 runs,
            ../prompts_ouro_long.json (10 prompts) for PP=4 and PP=3 on two GPUs
Huginn      ../prompts_huginn.json (8 prompts), init_scale 0; single-stage references in ../huginn_pp/

PP with more than two stages needs async scheduling (vLLM's default). With async_scheduling=False a
request that runs alone gets stale input tokens (the *_asyncoff files, kept as evidence; the plugin now
refuses that configuration when the engine starts).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    ref_path, out_path = HERE / ref, HERE / out
    if not ref_path.exists() or not out_path.exists():
        print(f"  {label:58s} (not run)")
        return
    x, y = json.load(open(ref_path)), json.load(open(out_path))
    same = total = bit = 0
    worst = 0.0
    for p, q in zip(x["results"], y["results"]):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        bit += sum([list(a) for a in p["top_logprobs"][j]] == [list(a) for a in q["top_logprobs"][j]] for j in range(first))
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"  {label:58s} tokens {same}/{total}  top-5 bit-identical {bit}/{same}  max |dlogprob| {worst:.1e}")


print("Ouro-1.4B, TP=4 (four ranks on one GPU), 8 prompts together")
compare("against HF float32", "../out_ouro_hf_fp32.json", "out_ouro_tp4_short.json")
compare("against the single card (same code)", "out_ouro_single_short.json", "out_ouro_tp4_short.json")
print("Ouro-1.4B, PP=4 (two stages per GPU, two GPUs), async scheduling on")
compare("one prompt at a time, against the single card", "out_ouro_single_seq.json", "out_ouro_pp4_seq.json")
compare("10 prompts together, against the single card", "out_ouro_single.json", "out_ouro_pp4.json")
compare("10 together, compiled, against the single card (eager)", "out_ouro_single.json", "out_ouro_pp4_comp.json")
compare("10 prompts together, against HF float32", "../out_ouro_long_hf_fp32.json", "out_ouro_pp4.json")
print("Ouro-1.4B, PP=3 (two stages on one GPU, one on the other), async scheduling on")
compare("one prompt at a time, against the single card", "out_ouro_single_seq.json", "out_ouro_pp3_seq.json")
compare("10 prompts together, against the single card", "out_ouro_single.json", "out_ouro_pp3.json")
compare("10 prompts together, against HF float32", "../out_ouro_long_hf_fp32.json", "out_ouro_pp3.json")
print("Ouro-1.4B, PP=3 (three stages on one GPU), bfloat16, one prompt at a time, against the single card")
compare("async scheduling on", "out_ouro_single_bf16_seq.json", "out_ouro_pp3_bf16_seq.json")
compare("async scheduling OFF (wrong: stale input tokens)", "out_ouro_single_bf16_seq.json", "out_ouro_pp3_bf16_seq_asyncoff.json")
print("Huginn, PP=3 (three stages on one GPU), against the single-stage class")
compare("async on, one prompt at a time", "../huginn_pp/out_1213_single_eager_seq.json", "out_huginn_pp3_seq.json")
compare("async on, one prompt at a time, against HF float32", "../out_huginn_hf_fp32.json", "out_huginn_pp3_seq.json")
compare("async OFF, one prompt at a time (wrong)", "../huginn_pp/out_1213_single_eager_seq.json", "out_huginn_pp3_seq_asyncoff.json")
compare("async OFF, 8 prompts together", "../huginn_pp/out_1213_single_eager.json", "out_huginn_pp3_asyncoff.json")
print("Huginn, PP=4 (two stages per GPU, two GPUs), async scheduling on, against the single-stage class")
compare("one prompt at a time", "../huginn_pp/out_1213_single_eager_seq.json", "out_huginn_pp4_seq.json")
compare("8 prompts together", "../huginn_pp/out_1213_single_eager.json", "out_huginn_pp4.json")
compare("8 prompts together, against HF float32", "../out_huginn_hf_fp32.json", "out_huginn_pp4.json")
