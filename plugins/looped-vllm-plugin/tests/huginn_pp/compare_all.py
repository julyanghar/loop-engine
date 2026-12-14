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

# ---- 2026-12-13: PP=2 with the two stages on two GPUs (GPU 6 and 7); single-stage references rerun with the same code
print("\n2026-12-13, the two stages on two GPUs")
compare("PP=2 on two GPUs vs single stage, eager, one at a time", "out_1213_single_eager_seq.json", "out_1213_pp2_2cards_eager_seq.json")
compare("PP=2 on two GPUs vs PP=2 on one GPU (12/12), one at a time", "out_pp2_eager_seq.json", "out_1213_pp2_2cards_eager_seq.json")
compare("PP=2 on two GPUs vs single stage, eager, 8 together", "out_1213_single_eager.json", "out_1213_pp2_2cards_eager.json")
compare("PP=2 on two GPUs vs single stage, compiled, 8 together", "out_1213_single_comp.json", "out_1213_pp2_2cards_comp.json")
for out in ("out_1213_pp2_2cards_eager_seq.json", "out_1213_pp2_2cards_eager.json", "out_1213_pp2_2cards_comp.json"):
    compare(f"HF float32 vs {out[9:-5]}", "out_huginn_hf_fp32.json", out)
# "8 together" is not reproducible to the last bit with vLLM's default front end: the requests reach an
# engine that is already stepping, so which of them share the first steps varies from run to run.
# With the engine core in the caller's process (VLLM_ENABLE_V1_MULTIPROCESSING=0) all requests are added
# before the first step, and two runs are bit-identical.
print("8 prompts together, run to run")
compare("single stage: 12/12 vs 12/13, default front end", "out_single_eager.json", "out_1213_single_eager.json")
compare("PP=2 on two GPUs, engine core in-process: run a vs run b", "out_1213_pp2_2cards_eager_mp0_a.json", "out_1213_pp2_2cards_eager_mp0_b.json")
for name in ("out_1213_single_eager_mp0_a.json", "out_1213_single_eager_mp0_b.json"):
    if not (HERE / name).exists():
        break
else:
    compare("single stage, engine core in-process: run a vs run b", "out_1213_single_eager_mp0_a.json", "out_1213_single_eager_mp0_b.json")
    compare("engine core in-process: single stage vs PP=2 on two GPUs", "out_1213_single_eager_mp0_a.json", "out_1213_pp2_2cards_eager_mp0_a.json")
