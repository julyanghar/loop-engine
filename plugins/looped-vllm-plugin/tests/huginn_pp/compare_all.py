"""Recompute the Huginn pipeline-parallel (HuginnPPForCausalLM) checks from the result files. Needs no GPU.

Huginn-0125, ../prompts_huginn.json (8 prompts, 64 greedy tokens each), float32 with the Triton
dot in IEEE float32, init_scale 0 (all-zero initial state, so the result is deterministic).
PP=2 ran with both stages on one GPU (OURO_PP_DEVICE_MAP=0,0, see devmap.py): whether the cut
is right depends only on the model code, not on where the stages run.

Checks:
  - HuginnPPForCausalLM with PP=1 and PP=2 against the single-stage HuginnForCausalLM with the
    same settings. PP does not change how any block is computed. One prompt at a time
    ("_seq"), PP=2 must give bit-identical log-probabilities. With the 8 prompts submitted
    together it need not: vLLM 0.35.0's PP scheduler splits a light prefill load into pp_size
    micro-batches (PPMicrobatchCap in vllm/v1/core/sched/pp_utils.py), so the requests run in
    smaller groups than on one stage, the kernels see other row counts and round differently.
  - everything against HF float32 (../out_huginn_hf_fp32.json).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def compare(label, ref, out):
    ref_path = HERE / ref
    if not ref_path.exists():
        ref_path = HERE.parent / ref
    x, y = json.load(open(ref_path)), json.load(open(HERE / out))
    same = total = 0
    worst = 0.0
    for p, q in zip(x["results"], y["results"]):
        n = min(len(p["token_ids"]), len(q["token_ids"]))
        first = next((j for j in range(n) if p["token_ids"][j] != q["token_ids"][j]), n)
        same += first
        total += n
        worst = max([worst] + [abs(p["top_logprobs"][j][0][1] - q["top_logprobs"][j][0][1]) for j in range(first)])
    print(f"{label:60s} tokens {same}/{total}  max |dlogprob| {worst:.1e}")


print("== against the single-stage class, same settings")
compare("PP=1, eager, 8 prompts together", "out_single_eager.json", "out_pp1_eager.json")
compare("PP=2 (both stages on one GPU), eager, one prompt at a time", "out_single_eager_seq.json", "out_pp2_eager_seq.json")
compare("PP=2 (both stages on one GPU), eager, 8 prompts together", "out_single_eager.json", "out_pp2_eager.json")
compare("PP=2 (both stages on one GPU), compiled + graphs, together", "out_single_comp.json", "out_pp2_comp.json")
print("== against HF float32")
for name in ["single_eager", "pp1_eager", "pp2_eager", "single_comp", "pp2_comp", "single_eager_seq", "pp2_eager_seq"]:
    compare(name, "out_huginn_hf_fp32.json", f"out_{name}.json")
