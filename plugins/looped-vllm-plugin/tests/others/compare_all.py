"""vLLM's own features on Huginn, MoE-Ouro and Loopie: prefix caching, the P/D KV round trip, two
independent replicas. Needs no GPU. (On Ouro-1.4B these were checked on 2026-12-12, see ../../README.md.)

float32, Triton dot product in IEEE float32, eager mode, no looped feature. MoE-Ouro and Loopie need the
tuned MoE kernel configs of ../moe/tuned_f32/ in float32. Huginn: all-zero initial state.
  pc_<model>.json          ../check_prefix_cache.py: one engine with prefix caching runs every prompt
                           (pass 1), the same prompts again (pass 2: their full blocks come from the cache),
                           then prompts that share the first half (pass 3); passN_same counts the prompts whose
                           tokens equal those of an engine without prefix caching
  pc_huginn_small_kv.json  the first run on Huginn, with 8 GiB of KV: nothing was served from the cache
                           (Huginn's KV is 5.6 MB per token in float32, so the pool held about 1,500 tokens and
                           the blocks of one prompt were evicted by the next); pc_huginn.json has 16 GiB
  pd_<model>_P / _D        vLLM's ExampleConnector on one card: P computes the prompts and stores their KV,
                           D loads it; pd_<model>_Dzero: D with every stored KV replaced by zeros (the control)
  dp_<model>_rank0/1       two replicas on two cards (../../launch/serve_dp.sh), the requests sent to replica
                           0, then to replica 1, with the request header that picks the replica
  dp_<model>_finished_after_rank<r>.txt   the engines' own counters after each of the two rounds
Prompts: Huginn prompts_huginn_repeat.json (4 prompts of 300 to 750 tokens) for caching and P/D and
../prompts_huginn.json for the replicas; the MoE models ../moe/f32/prompts_<model>.json.

usage: python compare_all.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
TESTS = HERE.parent
REFERENCE = {  # what the replicas' outputs are compared with
    "huginn": TESTS / "out_huginn_hf_fp32.json",  # HF
    "moeouro": TESTS / "moe/f32/moeouro-single.json",  # one card, offline
    "loopie": TESTS / "moe/f32/loopie-single.json",
}


def results(path):
    return json.load(open(path))["results"]


def compare(a, b):
    tokens = total = 0
    worst = 0.0
    firsts = []
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        firsts.append(first)
        worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
    return f"tokens {tokens}/{total}, largest log-prob gap {worst:.1e}", firsts


for model in ("huginn", "moeouro", "loopie"):
    print("==", model)
    for name in (f"pc_{model}_small_kv.json", f"pc_{model}.json"):
        if (HERE / name).exists():
            r = json.load(open(HERE / name))
            print(f"  {name}: prompts with the same tokens in passes 1/2/3: {r['pass1_same']}/{r['pass2_same']}/{r['pass3_same']} of {r['prompts']};"
                  f" prompt tokens from the cache in passes 2 and 3: {r['pass2_cached_tokens']} and {r['pass3_cached_tokens']} of {r['prompt_tokens']}")
    p = results(HERE / f"pd_{model}_P.json")
    line, _ = compare(p, results(HERE / f"pd_{model}_D.json"))
    zero, firsts = compare(p, results(HERE / f"pd_{model}_Dzero.json"))
    print(f"  P/D round trip, D against P: {line}; stored: {open(HERE / f'store_size_{model}.txt').read().strip()}")
    print(f"  control, zeroed store against P: {zero}; tokens before the first difference per prompt: {firsts}")
    for rank in (0, 1):
        line, _ = compare(results(REFERENCE[model]), results(HERE / f"dp_{model}_rank{rank}.json"))
        counts = re.findall(r'engine="(\d)",finished_reason="length"[^}]*\} ([\d.]+)', open(HERE / f"dp_{model}_finished_after_rank{rank}.txt").read())
        print(f"  replica {rank} against the reference: {line}; requests finished per engine so far: " + ", ".join(f"engine {e}: {int(float(c))}" for e, c in counts))
