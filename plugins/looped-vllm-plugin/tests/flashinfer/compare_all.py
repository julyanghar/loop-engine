"""The looped features under the FlashInfer attention backend, and an exact check of all of them in
vLLM's batch-invariant mode. Needs no GPU. Ouro-1.4B, bfloat16 (FlashInfer has no float32),
../prompts_ouro_long.json (10 prompts, 64 greedy tokens each), no compilation. Run on 2026-12-13.

Files: <mode>_<how>_<backend>_<setting>.json
  mode     out  ordinary run          bi  with VLLM_BATCH_INVARIANT=1 (see part 4)
  how      one  one prompt at a time  all  the 10 prompts together
  backend  fa2  FlashAttention 2 (vLLM's default for bfloat16)    fi  FlashInfer
  setting  ctl_*      loop control only: every token still computes all loops (the stock path)
           plain      the same without any exit setting
           compact    per-loop execution, eager            graph   per-loop CUDA graphs
           foldedeager / folded   the folded KV layout, eager / on the graphs
           refill, spec_k4_d2 (block self-speculation), pipeline_k4_d1, chain_k6_d1, wave (wavefront
           chunked prefill, 256 tokens per step), spec_k4_d2_seqs2 (max_num_seqs=2: more rows than requests)
           thr05 = exit threshold 0.5, min 2 loops; mixed = four exit settings, one per prompt in turn
  neg_*    negative control: a copy of the plugin in which the folded layout does not plan again
           before every loop, so the later loops read the KV blocks of the first one

Part 1. FlashInfer against FlashAttention 2, same setting. The two backends round differently, so the
        outputs part ways where the two best tokens are (nearly) tied: for each pair, the tokens that
        agree before the first disagreement, the gap between FlashAttention 2's two best log-probabilities
        at every first disagreement, and the exit depths that agree before it.
Part 2. FlashInfer against itself, one prompt at a time: the per-loop paths against the stock path.
        Here nothing but the code path differs, and the outputs must be bit-identical.
Part 3. The negative control against the same references.
Part 4. Batch-invariant mode. vLLM then uses matrix products whose result for a row does not depend on
        the other rows, so "10 prompts together with a looped feature" can be compared bit for bit with
        "one prompt at a time on the stock path": token ids, the five best log-probabilities and the exit
        depth of every position. FlashAttention 2 supports the mode. FlashInfer does not declare support
        (vLLM refuses the combination); the bi_*_fi_* runs force it with a test-only shim, and its prefill
        turns out to depend on the batch for one prompt of the ten (the stock model itself: part 4a), so
        FlashInfer's features are compared with a reference that has the same prefill steps (the 10
        prompts together on the stock path). Part 4d shows the same dependence without any looped
        feature: the stock path with 256 instead of 2,048 tokens per step (bi_all_*_ctl_thr05_b256 /
        _b2048, prefix caching off), which is why the wavefront run (256 per step) differs in 4b.

Part 5. TP=2 on two cards (tp2/out_one_<backend>_<setting>.json, one prompt at a time, ordinary mode): the
        same comparisons as parts 1 and 2. FlashInfer with TP is what the first version of the optimized
        engine decodes with.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    path = HERE / f"{name}.json"
    return json.load(open(path))["results"] if path.exists() else None


def loose(label, ref, out):
    a, b = load(ref), load(out)
    if a is None or b is None:
        print(f"  {label:44s} (not run)")
        return
    tokens = total = depths = bit = 0
    gaps = []
    for x, y in zip(a, b):
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        bit += sum(x["top_logprobs"][j][0][1] == y["top_logprobs"][j][0][1] for j in range(first))
        if "exit_depths" in x and "exit_depths" in y:
            depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
        if first < n:
            top = x["top_logprobs"][first]
            gaps.append(top[0][1] - top[1][1])
    line = f"  {label:44s} tokens {tokens}/{total}  depths {depths}/{tokens}  bit-identical log-probs {bit}/{tokens}"
    if gaps:
        line += "  gaps: " + " ".join(f"{g:.3f}" for g in sorted(gaps))
    print(line)


def exact(label, ref, out):
    """Positions at which the token, the five best log-probabilities and the exit depth are all identical."""
    a, b = load(ref), load(out)
    if a is None or b is None:
        print(f"  {label:44s} (not run)")
        return
    whole = same = total = 0
    bad = []
    for i, (x, y) in enumerate(zip(a, b)):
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
        if ok != n:
            bad.append(f"prompt {i}: {ok}/{n}")
    line = f"  {label:44s} prompts identical {whole}/{len(a)}  positions {same}/{total}"
    print(line + ("   (" + ", ".join(bad) + ")" if bad else ""))


ONE = ["graph_thr05", "compact_thr05", "foldedeager_thr05", "folded_thr05", "folded_mixed", "refill_thr05", "spec_k4_d2", "pipeline_k4_d1", "wave_thr05"]
ALL = ["ctl_thr05", "graph_thr05", "folded_mixed", "refill_thr05", "spec_k4_d2", "pipeline_k4_d1", "wave_thr05", "spec_k4_d2_seqs2", "chain_k6_d1"]

print("== 1. FlashInfer against FlashAttention 2 (first file: FlashAttention 2)")
loose("one at a time, ctl_thr05 (no looped feature)", "out_one_fa2_ctl_thr05", "out_one_fi_ctl_thr05")
for s in ONE:
    loose(f"one at a time, {s}", f"out_one_fa2_{s}", f"out_one_fi_{s}")
for s in ALL:
    loose(f"10 together, {s}", f"out_all_fa2_{s}", f"out_all_fi_{s}")

print("== 2. FlashInfer against itself, one prompt at a time, thr 0.5 (must be bit-identical)")
for s in ("graph_thr05", "compact_thr05", "foldedeager_thr05", "folded_thr05"):
    exact(s, "out_one_fi_ctl_thr05", f"out_one_fi_{s}")
print("   the same pairs under FlashAttention 2")
for s in ("graph_thr05", "compact_thr05", "foldedeager_thr05", "folded_thr05"):
    exact(s, "out_one_fa2_ctl_thr05", f"out_one_fa2_{s}")

print("== 3. negative control (folded layout without planning again before every loop)")
loose("against FlashInfer's stock path", "out_one_fi_ctl_thr05", "neg_one_fi_folded_thr05")
loose("against FlashAttention 2", "out_one_fa2_ctl_thr05", "neg_one_fi_folded_thr05")

REFS = {"ctl_thr05": "ctl_thr05", "graph_thr05": "ctl_thr05", "refill_thr05": "ctl_thr05", "wave_thr05": "ctl_thr05",
        "folded_mixed": "ctl_mixed", "spec_k4_d2": "plain", "pipeline_k4_d1": "plain", "spec_k4_d2_seqs2": "plain", "chain_k6_d1": "plain"}
print("== 4. batch-invariant mode, FlashAttention 2: 10 together against one at a time on the stock path")
for s in ALL:
    exact(s, f"bi_one_fa2_{REFS[s]}", f"bi_all_fa2_{s}")
print("== 4a. batch-invariant mode forced on FlashInfer: the stock model, one at a time against 10 together")
exact("stock model (no loop control)", "bi_one_fi_stock", "bi_all_fi_stock")
for r in ("plain", "ctl_thr05", "ctl_mixed"):
    exact(f"loop control only, {r}", f"bi_one_fi_{r}", f"bi_all_fi_{r}")
print("== 4b. batch-invariant mode forced on FlashInfer: 10 together against 10 together on the stock path")
for s in ALL[1:]:
    exact(s, f"bi_all_fi_{REFS[s]}", f"bi_all_fi_{s}")
print("   and against one at a time on the stock path (differs where the prefill does, see 4a)")
for s in ALL[1:]:
    exact(s, f"bi_one_fi_{REFS[s]}", f"bi_all_fi_{s}")
print("== 4c. negative control in batch-invariant mode (FlashInfer, 10 together, folded_mixed)")
exact("against 10 together on the stock path", "bi_all_fi_ctl_mixed", "bi_neg_all_fi_folded_mixed")
print("== 4d. the stock path with 256 against 2,048 tokens per step (no looped feature, thr 0.5)")
exact("FlashInfer", "bi_all_fi_ctl_thr05_b2048", "bi_all_fi_ctl_thr05_b256")
exact("FlashAttention 2", "bi_all_fa2_ctl_thr05_b2048", "bi_all_fa2_ctl_thr05_b256")
exact("FlashInfer: stock path at 256 against wavefront at 256", "bi_all_fi_ctl_thr05_b256", "bi_all_fi_wave_thr05")

print("== 5. TP=2, one prompt at a time, thr 0.5")
print("   FlashInfer against itself (graphs and folded must be bit-identical to the stock path)")
for name in ("graph_thr05", "folded_thr05"):
    exact(name, "tp2/out_one_fi_ctl_thr05", f"tp2/out_one_fi_{name}")
loose("refill_thr05 (other rows per step: not bitwise)", "tp2/out_one_fi_ctl_thr05", "tp2/out_one_fi_refill_thr05")
print("   the same under FlashAttention 2")
for name in ("graph_thr05", "folded_thr05"):
    exact(name, "tp2/out_one_fa2_ctl_thr05", f"tp2/out_one_fa2_{name}")
loose("refill_thr05", "tp2/out_one_fa2_ctl_thr05", "tp2/out_one_fa2_refill_thr05")
print("   FlashInfer against FlashAttention 2 (first file: FlashAttention 2)")
for name in ("ctl_thr05", "graph_thr05", "folded_thr05", "refill_thr05", "spec_k4_d2"):
    loose(name, f"tp2/out_one_fa2_{name}", f"tp2/out_one_fi_{name}")
print("   TP=2 against one card, same backend (first file: one card)")
loose("FlashInfer, ctl_thr05", "out_one_fi_ctl_thr05", "tp2/out_one_fi_ctl_thr05")
loose("FlashAttention 2, ctl_thr05", "out_one_fa2_ctl_thr05", "tp2/out_one_fa2_ctl_thr05")
