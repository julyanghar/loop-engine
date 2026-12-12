"""Recompute every per-loop-execution comparison from the result files. Needs no GPU.

Per-loop execution (hf_overrides loop_compact, and loop_graphs on top of it) must not change
any output: only tokens that have exited stop being computed. Each line checks one run of
this plugin (out_*.json) on the same prompts as its reference:
  tokens       generated tokens that agree with the reference before the first disagreement
  depths       of those tokens, how many have the same exit depth
  token-loops  what the run computed (sum over its steps and loops of the rows in the loop),
               against what it should compute: every prompt token for all loops (or for the
               request's `loops`), plus every generated token that is fed back for the number
               of loops it exited at. "all" is what the engine computes without per-loop
               execution.
  on graphs    steps that ran on the per-loop CUDA graphs / all steps (out_graph_* only;
               steps that contain a prompt chunk do not use the graphs)

out_eager_*: loop_compact only. out_graph_*: loop_compact + loop_graphs. out_tp2_*: two GPUs,
tensor parallel. out_folded_*: the same with loop_kv_layout "folded" (not every setting was
run in every mode; a setting without a result file prints nothing). References are in ../loop_control (vllm-rlt, HF) or, where no other engine
can run the setting in float32, this plugin without per-loop execution (ref_plugin_*.json).

The shared-KV runs with chunks of 2048 submit one prompt at a time: with a shared KV the
result depends on where the prompt is cut into chunks, and with all prompts submitted
together that depends on which requests have arrived when the first step starts.

bfloat16 (out_bf16_*, vLLM's default attention backend): rounding depends on how many rows a
kernel call has, so per-loop execution cannot reproduce the other path bit for bit. The
lines list where the two runs part: "gap a/b" is the distance between the two best tokens
in the reference and in the run; a gap of 0 is an exact tie.

timing/: decode step times (see ../time_decode_steps.py and ../time_decode_steps_rlt.py).

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
REFS = HERE.parent / "loop_control"
OURO = json.load(open(HERE.parent / "prompts_ouro_long.json"))["prompt_token_ids"]
HUGINN = json.load(open(HERE.parent / "prompts_huginn.json"))["prompt_token_ids"]


def results(name):
    path = HERE / name if (HERE / name).exists() else REFS / name
    return json.load(open(path))["results"]


def compare(label, refs, out, prompts=OURO, loops=4, prompt_loops=None, ties=False):
    """refs: one reference file, or a list of them: prompt i is then compared with file i % len.
    ties: also list the gap between the two best tokens where a prompt's tokens first differ."""
    if not (HERE / out).exists():
        return  # this setting was not run in this mode
    run = json.load(open(HERE / out))
    refs = [results(r) for r in ([refs] if isinstance(refs, str) else refs)]
    tokens = total = depths = 0
    notes = []
    for i, y in enumerate(run["results"]):
        x = refs[i % len(refs)][i]
        n = min(len(x["token_ids"]), len(y["token_ids"]))
        first = next((j for j in range(n) if x["token_ids"][j] != y["token_ids"][j]), n)
        tokens += first
        total += n
        depths += sum(x["exit_depths"][j] == y["exit_depths"][j] for j in range(first))
        if ties and first < n:
            a, b = x["top_logprobs"][first], y["top_logprobs"][first]
            notes.append(f"p{i}@{first} gap {a[0][1] - a[1][1]:.3f}/{b[0][1] - b[1][1]:.3f}")
    num_prompt = sum(len(p) for p in prompts)
    # A request's first output comes from its last prompt token; outputs 2.. come from fed-back tokens.
    fed = sum(sum(y["exit_depths"][1:]) for y in run["results"])
    expected = num_prompt * (prompt_loops or loops) + fed
    everything = (num_prompt + sum(len(y["token_ids"]) - 1 for y in run["results"])) * loops
    line = f"{label:46s} tokens {tokens}/{total}  depths {depths}/{tokens}  token-loops {run['token_loops']}"
    line += f" (expected {expected}, all {everything})" + ("" if run["token_loops"] == expected else "  MISMATCH")
    if "_graph_" in out:
        line += f"  on graphs {run['graph_steps']}/{run['steps']}"
    if notes:
        line += "  parts at: " + ", ".join(notes)
    print(line)


MIXED = [f"ref_vllmrlt_{s}.json" for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
for kind, title in (("eager", "per-loop execution"), ("graph", "per-loop execution on CUDA graphs")):
    print(f"== Ouro, float32 (Triton dot in IEEE float32), {title}")
    for s in ("thr05_min2", "thr02_min1", "thr035_min2", "thr09_min2", "max3", "max2", "fixed4"):
        compare(f"gate, {s}, vs vllm-rlt", f"ref_vllmrlt_{s}.json", f"out_{kind}_{s}.json")
    compare("delayed exit, thr05_min2, vs vllm-rlt", "ref_vllmrlt_delayed_thr05_min2.json", f"out_{kind}_delayed_thr05_min2.json")
    compare("replay of recorded depths, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", f"out_{kind}_trace_replay.json")
    compare("four settings mixed in one batch, vs vllm-rlt", MIXED, f"out_{kind}_mixed.json")
    compare("whole request 2 loops, vs plugin (= HF)", "out_loops2.json", f"out_{kind}_loops2.json", prompt_loops=2)
    compare("lookahead gate, thr05_min1, vs plugin", "ref_plugin_lookahead_thr05_min1_ieee.json", f"out_{kind}_lookahead_thr05_min1.json")
    compare("shared KV, chunks of 2048, thr05_min2, vs plugin", "ref_plugin_shared_chunk2048_thr05_min2_ieee.json", f"out_{kind}_shared_chunk2048_thr05_min2.json")  # one prompt at a time
    compare("shared KV, 1 token/step, thr05_min2, vs vllm-rlt", "ref_vllmrlt_shared_thr05_min2.json", f"out_{kind}_shared_seq_thr05_min2.json")
    compare("shared KV, 1 token/step, thr02_min1, vs vllm-rlt", "ref_vllmrlt_shared_thr02_min1.json", f"out_{kind}_shared_seq_thr02_min1.json")
    print(f"== Huginn, float32 (Triton dot in IEEE float32), {title}")
    compare("thr 0.03, vs HF adaptive compute", "ref_hf_huginn_adaptive_thr003.json", f"out_{kind}_huginn_thr003.json", HUGINN, 32)
    compare("thr 0.10, vs HF adaptive compute", "ref_hf_huginn_adaptive_thr010.json", f"out_{kind}_huginn_thr010.json", HUGINN, 32)
    compare("thr 0.03, delayed, vs plugin", "ref_plugin_huginn_thr003_delayed_ieee.json", f"out_{kind}_huginn_thr003_delayed.json", HUGINN, 32)
    compare("max_loops 8, vs plugin", "ref_plugin_huginn_max8.json", f"out_{kind}_huginn_max8.json", HUGINN, 32)

print("== Ouro, float32, two GPUs with tensor parallel")
compare("per-loop execution, thr05_min2, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", "out_tp2_eager_thr05_min2.json")
compare("CUDA graphs, thr05_min2, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", "out_tp2_graph_thr05_min2.json")
compare("CUDA graphs, thr02_min1, vs vllm-rlt", "ref_vllmrlt_thr02_min1.json", "out_tp2_graph_thr02_min1.json")
compare("CUDA graphs, four settings mixed, vs vllm-rlt", MIXED, "out_tp2_graph_mixed.json")

print("== Ouro, float32, folded KV layout (one KV module per layer, the loop is an offset in the block ids)")
for kind, title in (("eager", "per-loop execution"), ("graph", "CUDA graphs")):
    for s in ("thr05_min2", "thr02_min1", "max3", "fixed4"):
        compare(f"{title}, gate, {s}, vs vllm-rlt", f"ref_vllmrlt_{s}.json", f"out_folded_{kind}_{s}.json")
    compare(f"{title}, delayed exit, thr05_min2, vs vllm-rlt", "ref_vllmrlt_delayed_thr05_min2.json", f"out_folded_{kind}_delayed_thr05_min2.json")
    compare(f"{title}, replay of recorded depths, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", f"out_folded_{kind}_trace_replay.json")
    compare(f"{title}, four settings mixed, vs vllm-rlt", MIXED, f"out_folded_{kind}_mixed.json")
    compare(f"{title}, whole request 2 loops, vs plugin", "out_loops2.json", f"out_folded_{kind}_loops2.json", prompt_loops=2)
    compare(f"{title}, lookahead gate, thr05_min1, vs plugin", "ref_plugin_lookahead_thr05_min1_ieee.json", f"out_folded_{kind}_lookahead_thr05_min1.json")
compare("TP=2, CUDA graphs, thr05_min2, vs vllm-rlt", "ref_vllmrlt_thr05_min2.json", "out_folded_tp2_graph_thr05_min2.json")
compare("TP=2, CUDA graphs, four settings mixed, vs vllm-rlt", MIXED, "out_folded_tp2_graph_mixed.json")

print("== bfloat16, against this plugin without per-loop execution (rounding differs)")
for s in ("thr05_min2", "thr02_min1"):
    compare(f"Ouro, {s}, per-loop execution", f"ref_plugin_bf16_{s}.json", f"out_bf16_eager_{s}.json", ties=True)
    compare(f"Ouro, {s}, CUDA graphs", f"ref_plugin_bf16_{s}.json", f"out_bf16_graph_{s}.json", ties=True)
compare("Huginn, thr 0.03, CUDA graphs", "ref_plugin_bf16_huginn_thr003.json", "out_bf16_graph_huginn_thr003.json", HUGINN, 32, ties=True)
