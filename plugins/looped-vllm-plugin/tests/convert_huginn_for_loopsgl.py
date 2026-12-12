"""Rewrite an original Huginn checkpoint with the config keys and weight names Loop-SGLang expects.

Loop-SGLang only loads Huginn in the layout of its author's fork (KristianS7/huginn-0125).
The fork holds the same weights under other names. This script produces that layout from
the original checkpoint, so that Loop-SGLang can serve as the reference for Huginn features.
The renaming rules are the ones published in the fork's convert_checkpoint.py (Apache-2.0);
this is an independent implementation of them. It only reads and writes safetensors files.

usage: python convert_huginn_for_loopsgl.py <original_dir> <new_dir> [state_init]
state_init, if given, overrides config["state_init"]; "zero" makes Loop-SGLang start every
token from an all-zero state, which is deterministic (the plugin's init_scale=0).
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CONFIG_RENAMES = {
    "n_embd": "hidden_size",
    "n_heads": "num_attention_heads",
    "n_layers": "num_hidden_layers",
    "block_size": "max_position_embeddings",
    "norm_eps": "rms_norm_eps",
    "rope_base": "rope_theta",
    "tie_embeddings": "tie_word_embeddings",
    "qk_bias": "attention_bias",
    "n_layers_in_prelude": "num_prelude_layers",
    "n_layers_in_recurrent_block": "num_core_layers",
    "n_layers_in_coda": "num_coda_layers",
    "mean_recurrence": "loop_steps",
}
CONFIG_DROPPED = [
    "activation_checkpoint_impl",
    "architecture_class_name",
    "block_class_name",
    "init_orthogonal",
    "init_strategy",
    "injection_type",
    "mlp_class_name",
    "nonlin_name",
    "norm_class_name",
    "padded_vocab_size",
    "padding_multiple",
    "sampling_scheme",
]
NAME_RENAMES = [
    (".wte.", ".embed_tokens."),
    (".core_block.", ".layers."),
    (".ln_f.", ".norm."),
    (".attn.", ".self_attn."),
    (".norm_1.", ".input_layernorm."),
    (".norm_2.", ".input_layernorm_2."),
    (".norm_3.", ".post_attention_layernorm."),
    (".norm_4.", ".post_attention_layernorm_2."),
]

if __name__ == "__main__":
    src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    assert src != dst
    dst.mkdir(parents=True, exist_ok=True)

    config = json.loads((src / "config.json").read_text())
    for old, new in CONFIG_RENAMES.items():
        if old in config:
            config[new] = config.pop(old)
    for key in CONFIG_DROPPED:
        config.pop(key, None)
    config["hidden_act"] = "silu"
    config["rope_is_neox"] = False
    # The new directory holds no custom model code; Loop-SGLang has its own Huginn classes.
    config.pop("auto_map", None)
    if len(sys.argv) > 3:
        config["state_init"] = sys.argv[3]
    hidden_size = config["hidden_size"]
    kv_size = config["num_key_value_heads"] * config["head_dim"]

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map, total_size = {}, 0
    for filename in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(src / filename, framework="pt", device="cpu") as reader:
            metadata = reader.metadata()
            for name in reader.keys():
                if name == "freqs_cis":  # RoPE table, rebuilt by the engine
                    continue
                weight = reader.get_tensor(name)
                name = name.replace("transformer.", "model.", 1)
                for old, new in NAME_RENAMES:
                    name = name.replace(old, new)
                if ".self_attn.Wqkv." in name:
                    # one merged matrix -> separate q, k, v projections
                    parts = weight.split((hidden_size, kv_size, kv_size), dim=0)
                    new_items = [(name.replace(".Wqkv.", f".{p}_proj."), w) for p, w in zip("qkv", parts)]
                elif name.endswith(".self_attn.qk_bias"):
                    # [2, 1, heads, head_dim] -> q bias, k bias; v has no bias
                    q_bias, k_bias = weight.flatten(1).unbind(0)
                    prefix = name.removesuffix("qk_bias")
                    new_items = [
                        (prefix + "q_proj.bias", q_bias),
                        (prefix + "k_proj.bias", k_bias),
                        (prefix + "v_proj.bias", torch.zeros_like(k_bias)),
                    ]
                elif ".mlp.fc." in name:
                    gate, up = weight.chunk(2, dim=0)
                    new_items = [(name.replace(".fc.", ".gate_proj."), gate), (name.replace(".fc.", ".up_proj."), up)]
                else:
                    name = name.replace(".self_attn.proj.", ".self_attn.o_proj.")
                    name = name.replace(".mlp.proj.", ".mlp.down_proj.")
                    new_items = [(name, weight)]
                for new_name, w in new_items:
                    tensors[new_name] = w.contiguous().clone()
                    weight_map[new_name] = filename
                    total_size += w.numel() * w.element_size()
        save_file(tensors, dst / filename, metadata=metadata)
        del tensors
        print("wrote", filename, flush=True)

    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}, indent=2) + "\n"
    )
    print("done:", len(weight_map), "tensors,", total_size, "bytes")
