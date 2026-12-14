"""MoE-Ouro and Loopie in float32: TP=2, EP=2 (TP=2 with enable_expert_parallel) and PP=2 against one card.
Needs no GPU.

In bfloat16 (compare_all.py) the multi-card runs part ways with the one-card run on some prompts, with
gaps of up to 1.125 between the two best log-probabilities; the guess was that a different order of
summation makes a layer pick another expert. float32 rounds far more finely (24 mantissa bits against 8),
so there the multi-card runs must equal the one-card run token for token if they are implemented right.

f32/: outputs of tests/gen_vllm.py on vLLM 0.35.0, 2026-12-13. The same 4 prompts as in compare_all.py
(f32/prompts_*.json hold their token ids), 32 greedy tokens each, one prompt at a time, no compilation,
Triton attention with the dot product in IEEE float32, async scheduling off.
tuned_f32/: kernel configurations for vLLM's fused-MoE Triton kernel, passed with VLLM_TUNED_CONFIG_FOLDER.
vLLM's default configuration needs 131,072 bytes of shared memory in float32, above the 101,376 of an
RTX 6000 Ada, and the engine fails at start-up without them.

For every variant and prompt: tokens that agree with the one-card run before the first disagreement,
and the gap between the one-card run's two best log-probabilities where they part.

usage: python compare_f32.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent / "f32"

for model in ("moeouro", "loopie"):
    ref_path = HERE / f"{model}-single.json"
    if not ref_path.exists():
        print(f"{model}: (not run)")
        continue
    ref = json.load(open(ref_path))["results"]
    names = json.load(open(HERE / f"prompts_{model}.json"))["names"]
    print(f"== {model}")
    for variant in ("tp2", "ep2", "pp2"):
        path = HERE / f"{model}-{variant}.json"
        if not path.exists():
            print(f"  {variant}: (not run)")
            continue
        out = json.load(open(path))["results"]
        parts, whole, worst, bit, total = [], 0, 0.0, 0, 0
        for name, x, y in zip(names, ref, out):
            n = min(len(x["token_ids"]), len(y["token_ids"]))
            first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
            diffs = [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)]
            worst = max([worst] + diffs)
            bit += sum(d == 0 for d in diffs)
            total += first
            whole += first == n
            text = f"{name} {first}/{n}"
            if first < n:
                top = x["top_logprobs"][first]
                text += f" (gap {top[0][1] - top[1][1]:.4f})"
            parts.append(text)
        print(f"  {variant}: prompts all equal {whole}/{len(names)}  max |dlogprob| {worst:.2g}  bit-identical log-probs {bit}/{total}   " + "  ".join(parts))
