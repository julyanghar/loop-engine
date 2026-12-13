"""Negative control for the PD check: copy an ExampleConnector store, with every saved KV tensor set to zero.
usage: python zero_store.py <store_dir> <new_dir>"""
import os
import sys

import safetensors.torch
import torch

src, dst = sys.argv[1:3]
n = 0
for root, _, files in os.walk(src):
    for name in files:
        if not name.endswith(".safetensors"):
            continue
        tensors = safetensors.torch.load_file(os.path.join(root, name))
        out_dir = os.path.join(dst, os.path.relpath(root, src))
        os.makedirs(out_dir, exist_ok=True)
        safetensors.torch.save_file({k: torch.zeros_like(v) for k, v in tensors.items()}, os.path.join(out_dir, name))
        n += 1
print("zeroed files", n)
