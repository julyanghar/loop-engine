"""Reference for the "first_then_shared" KV layout (CDB paper's engine), built on the official HF
Ouro code (lmcache env), the same way as gen_hf_shared.py.

In this layout loop d of a layer writes KV slot min(d, slots - 1): the first slots - 1 loops
keep their own K/V per token, and every later loop reads and overwrites one shared slot. With
2 slots (the default), loop 1 has its own K/V and loops 2, 3, 4 share one, so a token attends
in loop 1 to the loop-1 K/V of earlier tokens and in later loops to the K/V each earlier token
wrote in its last loop. The rest is as in gen_hf_shared.py:

In the shared layout all loops of a layer read and overwrite one K/V entry per token, so a
token ends up attending to the K/V that each earlier token wrote in its last loop. The two
existing engines define the prefill differently:

  chunk = 1 (vllm-rlt): prompt tokens are processed one after another, each running all its
      loops before the next one starts. In every loop a token reads the final K/V of all
      earlier tokens.
  chunk = N (Loop-SGLang): N prompt tokens are processed together, loop by loop. Within the
      chunk a token reads the K/V the other tokens wrote in the same loop; tokens of earlier
      chunks are read with their final K/V.

Generated tokens are always fed one at a time. All loops run for every token (no early exit).
The HF model is used unchanged; only the cache object passed as past_key_values differs.

usage: python gen_hf_first_then_shared.py <prompts.json> <out.json> <dtype> <chunk> [slots]
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

MODEL = "/data/yilin/huggingface/local-models/Ouro-1.4B"
MAX_NEW = 64

prompts_json, out_path, dtype, chunk = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
SLOTS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, dtype), trust_remote_code=True).to("cuda").eval()
UniversalTransformerCache = sys.modules[type(model).__module__].UniversalTransformerCache
NUM_LAYERS = model.config.num_hidden_layers


class SharedCache(UniversalTransformerCache):
    """One K/V buffer per physical layer and slot; loops from SLOTS - 1 on share the last slot.

    `update` is called by every attention layer in every loop with the K/V of the tokens of
    the current forward. They are written after the committed tokens, overwriting what the
    previous loop wrote there, and the layer attends to committed tokens plus these.
    `commit` is called after the forward: what the last loop wrote stays as final K/V.
    """

    def __init__(self, capacity):
        super().__init__(None)
        self.capacity = capacity
        self.committed = 0
        self.pending = 0
        self.keys = [None] * (NUM_LAYERS * SLOTS)
        self.values = [None] * (NUM_LAYERS * SLOTS)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # the model passes loop * num_layers + layer; loop d writes slot min(d, SLOTS - 1)
        layer = min(layer_idx // NUM_LAYERS, SLOTS - 1) * NUM_LAYERS + layer_idx % NUM_LAYERS
        n = key_states.shape[2]
        if self.keys[layer] is None:
            shape = (*key_states.shape[:2], self.capacity, key_states.shape[3])
            self.keys[layer] = key_states.new_empty(shape)
            self.values[layer] = value_states.new_empty(shape)
        end = self.committed + n
        self.keys[layer][:, :, self.committed : end] = key_states
        self.values[layer][:, :, self.committed : end] = value_states
        self.pending = n
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]

    def commit(self):
        self.committed += self.pending
        self.pending = 0

    def get_seq_length(self, layer_idx=0):
        return self.committed


res = []
with torch.no_grad():
    for p in json.load(open(prompts_json))["prompt_token_ids"]:
        cache = SharedCache(len(p) + MAX_NEW)
        for start in range(0, len(p), chunk):
            ids = torch.tensor([p[start : start + chunk]], device="cuda")
            n = ids.shape[1]
            # Explicit causal mask: token i of the chunk sees the `start` earlier tokens and the
            # chunk's tokens up to itself. The mask the HF Ouro code builds on its own is wrong
            # when several tokens are fed on top of a cache (its chunked prefill then differs
            # from its full-prompt forward; with this mask the two agree to 1e-5).
            mask = torch.full((n, start + n), torch.finfo(model.dtype).min, dtype=model.dtype, device="cuda")
            mask = mask.triu(diagonal=start + 1)[None, None]
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, attention_mask=mask)
            cache.commit()
        toks, tops = [], []
        for i in range(MAX_NEW):
            lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
            v, idx = lp.topk(5)
            tops.append([(int(a), float(b)) for a, b in zip(idx, v)])
            toks.append(int(idx[0]))
            if i == MAX_NEW - 1:
                break
            out = model(input_ids=idx[:1].view(1, 1), past_key_values=cache, use_cache=True)
            cache.commit()
        res.append({"token_ids": toks, "top_logprobs": tops, "exit_depths": [model.config.total_ut_steps] * MAX_NEW})
        print(len(p), toks[:12], flush=True)
json.dump({"impl": f"hf-first-then-shared{SLOTS}-chunk{chunk}", "dtype": dtype, "results": res}, open(out_path, "w"))
