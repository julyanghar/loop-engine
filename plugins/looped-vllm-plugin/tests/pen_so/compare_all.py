"""Refill and self-speculation on requests with penalties or structured outputs. Needs no GPU.

vLLM changes the logits of such requests before it samples (penalties depend on the tokens generated so
far, a structured output masks tokens), and it does so after the model has run. Refill and the two
self-speculation modes start tokens before vLLM has sampled, from the most likely token. The question is
whether the output still equals the one without them.

Ouro-1.4B, float32, Triton dot product in IEEE float32, folded KV layout with per-loop CUDA graphs, async
scheduling on, ../prompts_ouro_long.json (10 prompts, 64 greedy tokens each). Run on 2026-12-13.
  pen   repetition_penalty 1.3 and frequency_penalty 0.5
  so    structured output, regex ([A-Z][a-z]+ ){80,160}
  out_one_*  one prompt at a time      out_all_*  the 10 prompts together
  *_plain          no speculation, every token at full depth       reference of *_spec and *_pipe
  *_spec           block self-speculation, K=4, 2 draft loops
  *_pipe           pipeline self-speculation, K=4, 1 draft loop
  *_plain_thr05    no speculation, exit threshold 0.5 min 2 loops  reference of *_refill_thr05
  *_refill_thr05   refill
  out_all_*_chain  chain mode (CopyLoop), K=27, chain_k 6, 1 draft loop, async scheduling off; reference *_plain
With one prompt at a time a request never starts a token early under refill (the step ends as soon as the
only request has its token), so for refill the runs that matter are out_all_*.

out_all_so_refill_thr05_before_fix.json is the run that found a bug: with a structured output, refill and
several requests together, the output changed (527 of 640 tokens). vLLM masks every row's logits with a
grammar state computed before the step, which does not cover tokens started inside the step. Since the fix
a request with a structured output does not start tokens early (out_all_so_refill_thr05.json).

Each line: tokens that agree before the first disagreement / all tokens; exit depths that agree on them;
the largest difference of the chosen token's log-probability; token-loops computed (test / reference).
The first lines check that the penalties and the structured output did change the output.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    path = HERE / name
    return json.load(open(path)) if path.exists() else None


def compare(label, ref_name, out_name):
    ref, out = load(ref_name), load(out_name)
    if ref is None or out is None:
        print(f"{label:46s} (not run)")
        return
    tokens = total = depths = 0
    worst = 0.0
    for x, y in zip(ref["results"], out["results"]):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += max(len(x["token_ids"]), len(y["token_ids"]))
        worst = max([worst] + [abs(x["top_logprobs"][j][0][1] - y["top_logprobs"][j][0][1]) for j in range(first)])
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
    print(
        f"{label:46s} tokens {tokens}/{total}  depths {depths}/{tokens}  max |dlogprob| {worst:.2g}"
        f"  token-loops {out['token_loops']}/{ref['token_loops']}"
    )


plain = json.load(open(HERE.parent / "out_ouro_long_vllm035_fp32_single.json"))["results"]
for kind in ("pen", "so"):
    changed = sum(a["token_ids"] != b["token_ids"] for a, b in zip(plain, load(f"out_one_{kind}_plain.json")["results"]))
    print(f"{kind}: prompts whose output differs from the request without it: {changed}/{len(plain)}")
for how, text in (("one", "one prompt at a time"), ("all", "10 prompts together")):
    for kind, name in (("pen", "penalties"), ("so", "structured output")):
        print(f"== {name}, {text}")
        compare("block self-speculation", f"out_{how}_{kind}_plain.json", f"out_{how}_{kind}_spec.json")
        compare("pipeline self-speculation", f"out_{how}_{kind}_plain.json", f"out_{how}_{kind}_pipe.json")
        compare("refill, thr 0.5", f"out_{how}_{kind}_plain_thr05.json", f"out_{how}_{kind}_refill_thr05.json")
        if how == "all":
            compare("chain", f"out_{how}_{kind}_plain.json", f"out_{how}_{kind}_chain.json")
print("== structured output, 10 prompts together, refill BEFORE the fix")
compare("refill, thr 0.5", "out_all_so_plain_thr05.json", "out_all_so_refill_thr05_before_fix.json")
