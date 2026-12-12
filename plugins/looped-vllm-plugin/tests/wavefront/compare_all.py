"""Recompute the wavefront chunked prefill comparisons from the result files. Needs no GPU.

Wavefront chunked prefill (hf_overrides loop_wavefront; vllm-rlt calls it WCPB): a prompt
chunk runs one loop per engine step instead of all loops in the step that schedules it, so
one call holds the newest chunk at loop 0, the chunk before it at loop 1, and so on. It must
not change any output. Prompts: ../prompts_ouro_long.json (10 prompts, 8,451 tokens, two of
them 5,000 and 3,300 tokens long), 64 greedy tokens each, float32 with the Triton dot in IEEE
float32.

First, vllm-rlt with its WCPB on (ref_vllmrlt_wcpb_*) against vllm-rlt with it off
(../loop_control/ref_vllmrlt_*): the feature does not change vllm-rlt's own output either.

Then each run of this plugin (out_*.json) against its reference (vllm-rlt with WCPB off; for
the lookahead gate, this plugin without per-loop execution):
  tokens, depths  generated tokens that agree with the reference before the first
                  disagreement, and how many of those have the same exit depth
  token-loops     rows x loops computed, and what is needed: every prompt token for 4 loops
                  plus every fed-back token for its exit depth
  steps           engine steps of the run, and how many of them held a prompt chunk
  eager calls     model calls (one loop over some rows) that were not graph replays; all of
                  them are in the steps with a prompt chunk
out_one_*: one prompt at a time, at most c prompt tokens per step (c = 128, 64, 16).
out_all_*: the 10 prompts submitted together; b256 / b64 / b2048 is the token budget of a
step, c16 / c64 limits a request to that many prompt tokens per step. out_tp2_*: two GPUs,
tensor parallel. ref_plugin_no_wavefront_*: the same engine settings without loop_wavefront,
for the number of eager calls.

bfloat16 (out_bf16_*): against this plugin with the same settings but without loop_wavefront.
Rounding depends on which rows share a kernel call, so the two cannot agree bit for bit; the
line lists where prompts part and the gap between the two best tokens there in the reference
and in the run (0 is an exact tie).

timing/: seconds, bfloat16, one GPU, median of three runs after one warm-up run (all three
are in the files; see ../time_prefill.py and ../time_prefill_rlt.py).
  <engine>_c<chunk>_b<prompts>.json        prefill of 1 or 4 prompts of 2,048 tokens, at most
                                           `chunk` prompt tokens per request and step
  mixed_<engine>_c<chunk>_d<decode>.json   the same for 1 prompt while `decode` other requests
                                           generate one token per step (wall time until all
                                           have finished; this plugin and stock vLLM only).
                                           The decode requests run all 4 loops; in
                                           mixed_<engine>_thr05_* / _thr02_* they exit early
                                           (threshold 0.5 with at least 2 loops / 0.2 with 1)
Both tables are printed at the end.

usage: python compare_all.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PROMPTS = json.load(open(HERE.parent / "prompts_ouro_long.json"))["prompt_token_ids"]


def results(name):
    for folder in (HERE, HERE.parent / "loop_control", HERE.parent / "per_loop"):
        if (folder / name).exists():
            return json.load(open(folder / name))["results"]
    raise FileNotFoundError(name)


def compare(label, refs, out, ties=False):
    """refs: one reference file, or a list of them: prompt i is then compared with file i % len."""
    if not (HERE / out).exists():
        return  # this setting was not run
    refs = [results(r) for r in ([refs] if isinstance(refs, str) else refs)]
    run = json.load(open(HERE / out))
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
    needed = sum(len(p) for p in PROMPTS) * 4 + sum(sum(y["exit_depths"][1:]) for y in run["results"])
    line = f"{label:52s} tokens {tokens}/{total}  depths {depths}/{tokens}  token-loops {run['token_loops']}"
    line += f" (needed {needed})" + ("" if run["token_loops"] == needed else "  MISMATCH")
    line += f"  steps {run['steps']} ({run['steps'] - run['graph_steps']} with a prompt chunk)  eager calls {run['eager_step_calls']}"
    if notes:
        line += "  parts at: " + ", ".join(notes)
    print(line)


print("== vllm-rlt with WCPB against vllm-rlt without it")
for off, on in (("ref_vllmrlt_thr05_min2.json", "ref_vllmrlt_wcpb_c64_thr05_min2.json"), ("ref_vllmrlt_fixed4.json", "ref_vllmrlt_wcpb_c16_fixed4.json")):
    x, y = results(off), results(on)
    same_tokens = sum(p["token_ids"] == q["token_ids"] for p, q in zip(x, y))
    same_depths = sum(p["exit_depths"] == q["exit_depths"] for p, q in zip(x, y))
    print(f"{on:52s} prompts with identical tokens {same_tokens}/{len(x)}, with identical exit depths {same_depths}/{len(x)}")

MIXED = [f"ref_vllmrlt_{s}.json" for s in ("thr02_min1", "max3", "fixed4", "thr05_min2")]
T5, T2 = "ref_vllmrlt_thr05_min2.json", "ref_vllmrlt_thr02_min1.json"
print("== Ouro, float32, loop_wavefront against the references")
compare("one at a time, chunks of 128, thr05_min2", T5, "out_one_c128_thr05_min2.json")
compare("one at a time, chunks of 64, thr02_min1", T2, "out_one_c64_thr02_min1.json")
compare("one at a time, chunks of 16, fixed 4 loops", "ref_vllmrlt_fixed4.json", "out_one_c16_fixed4.json")
compare("10 together, 256 per step, thr05_min2", T5, "out_all_b256_thr05_min2.json")
compare("10 together, 256 per step, thr02_min1", T2, "out_all_b256_thr02_min1.json")
compare("10 together, 256 per step, max 3 loops", "ref_vllmrlt_max3.json", "out_all_b256_max3.json")
compare("10 together, 256 per step, four settings mixed", MIXED, "out_all_b256_mixed.json")
compare("10 together, 64 per step, 16 per request, mixed", MIXED, "out_all_b64_c16_mixed.json")
compare("10 together, 2048 per step, 64 per request, mixed", MIXED, "out_all_b2048_c64_mixed.json")
compare("10 together, 2048 per step, thr05_min2", T5, "out_all_b2048_thr05_min2.json")
compare("10 together, 256 per step, replay of depths", T5, "out_all_b256_trace_replay.json")
compare("10 together, 256 per step, delayed exit", "ref_vllmrlt_delayed_thr05_min2.json", "out_all_b256_delayed_thr05_min2.json")
compare("10 together, 256 per step, lookahead gate, vs plugin", "ref_plugin_lookahead_thr05_min1_ieee.json", "out_all_b256_lookahead_thr05_min1.json")
compare("TP=2, 10 together, 256 per step, thr05_min2", T5, "out_tp2_b256_thr05_min2.json")
compare("TP=2, 10 together, 256 per step, mixed", MIXED, "out_tp2_b256_mixed.json")
print("== the same engine settings without loop_wavefront")
compare("10 together, 256 per step, thr05_min2", T5, "ref_plugin_no_wavefront_b256_thr05_min2.json")

print("== bfloat16, loop_wavefront against this plugin without it (rounding differs)")
compare("10 together, 256 per step, thr05_min2", "ref_plugin_bf16_b256_thr05_min2.json", "out_bf16_b256_thr05_min2.json", ties=True)

TIMING = HERE / "timing"


def cell(name):
    path = TIMING / name
    if not path.exists():
        return f"{'-':>22s}"
    row = json.load(open(path))["rows"][0]
    low, high = min(row["seconds_runs"]), max(row["seconds_runs"])
    return f"{f'{row['seconds']:.2f} ({low:.2f}-{high:.2f})':>22s}"


if any(TIMING.glob("*.json")):
    print("== prefill seconds, 2,048-token prompts, bfloat16: median of 3 (lowest-highest)")
    engines = (
        ("stock", "stock vLLM"),
        ("fold", "plugin, no wavefront"),
        ("wave", "plugin, wavefront"),
        ("rlt_split", "vllm-rlt, WCPB off"),
        ("rlt_wcpb", "vllm-rlt, WCPB on"),
    )
    print(f"{'chunk':>6s} {'prompts':>8s}" + "".join(f"{title:>22s}" for _, title in engines))
    for chunk in (16, 64, 128, 512):
        for count in (1, 4):
            print(f"{chunk:6d} {count:8d}" + "".join(cell(f"{key}_c{chunk}_b{count}.json") for key, _ in engines))
    print("== the same for 1 prompt while other requests decode: median of 3 (lowest-highest)")
    for exits, title in (("", "decode requests run all 4 loops"), ("thr05_", "decode requests exit at threshold 0.5, at least 2 loops"), ("thr02_", "decode requests exit at threshold 0.2, at least 1 loop")):
        print(f"-- {title}")
        print(f"{'chunk':>6s} {'decode':>8s}" + "".join(f"{title:>22s}" for _, title in engines[:3]))
        for chunk, decode in ((16, 8), (64, 8), (64, 32), (128, 32)):
            names = [f"mixed_{key}_{exits}c{chunk}_d{decode}.json" for key, _ in engines[:3]]
            print(f"{chunk:6d} {decode:8d}" + "".join(cell(name) for name in names))
