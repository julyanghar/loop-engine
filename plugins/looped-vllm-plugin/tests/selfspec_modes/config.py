"""Name of an engine configuration -> hf_overrides, llm_kwargs, extra_args (three JSON words without spaces).

none | wave<d> | block[c]<K>d<d> | screen<margin> | pack<Q>[c][s][f][k<K>] | copy<K>[c][d<d>] | two
  c: co-read groups, s: screening (margin 0.125), f: only full blocks, k<K>: up to K copied tokens behind every new one
suffixes: _keep  exited rows go on reading their K/V;  _move  that, and they leave the batch before the last loop;
          _both  they leave the batch and read nothing until then;  _full  no early exit
Without a suffix: exited rows stay in the batch and read no K/V (the engine's default)."""
import json
import re
import sys


def config(name):
    parts = name.split("_")
    mode, flags = parts[0], set(parts[1:])
    hf = {"loop_control": True, "loop_compact": True, "loop_graphs": True, "loop_kv_layout": "folded", "loop_relay": True, "loop_exit_mode": "masked"}
    if flags & {"keep", "move"}:
        hf["loop_skip_exited_kv"] = False
    if flags & {"move", "both"}:
        hf.update(loop_shrink_rows=16 if mode.startswith("wave") else 1, loop_shrink_after=3)
    kw = {"attention_backend": "FLASHINFER", "enforce_eager": True}
    spec = None
    if m := re.fullmatch(r"wave([12])", mode):
        d = int(m[1])
        spec = dict(method="loop_self", num_speculative_tokens=4 // d - 1, speculator_options=dict(mode="wave", draft_loops=d))
    elif m := re.fullmatch(r"block(c?)(\d+)d(\d)", mode):
        spec = dict(method="loop_self", num_speculative_tokens=int(m[2]), speculator_options=dict(draft_loops=int(m[3]), **({"coread": True} if m[1] else {})))
    elif m := re.fullmatch(r"screen([\d.]+)", mode):
        spec = dict(method="loop_self", num_speculative_tokens=3, speculator_options=dict(mode="screen", draft_loops=1, margin=float(m[1])))
    elif m := re.fullmatch(r"pack(\d+)(c?)(s?)(f?)(?:k(\d+))?", mode):      # pack<Q>, c: co-read, s: screening, f: only full blocks, k<K>: copies in round 1
        q = int(m[1])
        options = dict(mode="pack", draft_loops=1, block=q, coread=bool(m[2]), least=q if m[4] else 1)
        if m[3]:
            options["margin"] = 0.125
        if m[5]:
            options["copies"] = int(m[5])
        spec = dict(method="loop_self", num_speculative_tokens=2 * q - 1, speculator_options=options)
    elif m := re.fullmatch(r"copy(\d+)(c?)(?:d(\d))?", mode):
        k, d = int(m[1]), int(m[3] or 1)
        spec = dict(method="loop_self", num_speculative_tokens=4 // d * (k + 1) - 1, speculator_options=dict(mode="copy", draft_loops=d, copies=k, coread=bool(m[2])))
    elif mode == "two":
        spec = dict(method="loop_self", num_speculative_tokens=3, speculator_options=dict(mode="two", draft_loops=1))
        kw["enable_extensible_kv_cache"] = False
    elif mode != "none":
        raise SystemExit(f"unknown configuration {name}")
    if spec:
        kw["speculative_config"] = spec
    return hf, kw, {} if "full" in flags else {"exit_threshold": 0.5, "min_loops": 2}


if __name__ == "__main__":
    print(*(json.dumps(x, separators=(",", ":")) for x in config(sys.argv[1])))
