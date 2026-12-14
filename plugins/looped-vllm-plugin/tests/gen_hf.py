"""Reference greedy generation with the official HF implementation (lmcache env).
One prompt at a time, prefill then token-by-token decode with the KV cache.
Huginn is run with init_scale=0 (all-zero initial state) so that it is deterministic.
usage: python gen_hf.py <ouro|ouro26|nanbeige|huginn> <prompts.json> <out.json> <dtype> [config_overrides_json]
config_overrides_json is passed to from_pretrained, e.g. '{"total_ut_steps": 2}' loads Ouro with two loops."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

MODEL = {
    "ouro": "/data/yilin/huggingface/local-models/Ouro-1.4B",
    "ouro26": "/data/yilin/huggingface/local-models/Ouro-2.6B",
    "huginn": "/data/yilin/huggingface/local-models/huginn-0125",
    "nanbeige": "/data/yilin/huggingface/local-models/Nanbeige4.2-3B",
}
# Ouro and Nanbeige take the standard arguments; Huginn needs its own cache class and loop count.
STANDARD = sys.argv[1] in ("ouro", "ouro26", "nanbeige")
name, prompts_json, out_path, dtype = sys.argv[1:5]
overrides = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
dev = "cuda"
model = (
    AutoModelForCausalLM.from_pretrained(
        MODEL[name], dtype=getattr(torch, dtype), trust_remote_code=True, **overrides
    )
    .to(dev)
    .eval()
)
MAX_NEW = 64


def forward(ids, past, pos):
    if STANDARD:
        return model(input_ids=ids, past_key_values=past, use_cache=True)
    return model(
        input_ids=ids,
        past_key_values=past,
        use_cache=True,
        num_steps=model.config.mean_recurrence,
        init_scale=0.0,
        cache_position=pos,
    )


res = []
with torch.no_grad():
    for p in json.load(open(prompts_json))["prompt_token_ids"]:
        ids = torch.tensor([p], device=dev)
        T = ids.shape[1]
        if STANDARD:
            past = None
        else:
            past = sys.modules[type(model).__module__].HuginnDynamicCache()
        out = forward(ids, past, torch.arange(T, device=dev))
        past = out.past_key_values
        toks, tops = [], []
        for i in range(MAX_NEW):
            lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
            v, idx = lp.topk(5)
            tops.append([(int(a), float(b)) for a, b in zip(idx, v)])
            nxt = idx[:1].view(1, 1)
            toks.append(int(nxt))
            if i == MAX_NEW - 1:
                break
            out = forward(nxt, past, torch.tensor([T + i], device=dev))
            past = out.past_key_values
        res.append({"token_ids": toks, "top_logprobs": tops})
        print(len(p), toks[:12])
json.dump({"impl": "hf", "dtype": dtype, "results": res}, open(out_path, "w"))
