"""Recompute, from the checkpoint's weights alone, the exit depth the preloop gate gives every
generated token, and compare it with the depths a run recorded. Needs no GPU.

The preloop gate (model.preloop_exit_gate of the Loop-SGLang forks of Ouro-1.4B) reads the
embedding of the token fed into the model: generated token j (j >= 1) is computed from token
j - 1, and its depth is the first d whose cumulative softmax probability reaches the request's
exit threshold (the last depth if none does), kept within [min_loops, max_loops]. Token 0 comes
from the prompt, which runs all loops. Computed here in float64 (numpy; torch only to read the bfloat16 tensors).

usage: python check_preloop_depths.py <model_dir> <result.json> <threshold> <min_loops> [max_loops]
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open


def tensor(model_dir, name):
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(path), "pt") as f:  # torch: the checkpoint stores bfloat16, which numpy cannot read
            if name in f.keys():
                return f.get_tensor(name).double().numpy()
    raise KeyError(name)


if __name__ == "__main__":
    model_dir, result, threshold, min_loops = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    max_loops = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    embed = tensor(model_dir, "model.embed_tokens.weight")
    weight, bias = tensor(model_dir, "model.preloop_exit_gate.weight"), tensor(model_dir, "model.preloop_exit_gate.bias")
    same = total = 0
    close = []
    for i, row in enumerate(json.load(open(result))["results"]):
        tokens, depths = row["token_ids"], row["exit_depths"]
        inputs = np.array(tokens[:-1])
        logits = embed[inputs] @ weight.T + bias
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        cdf = np.cumsum(probs / probs.sum(axis=1, keepdims=True), axis=1)
        reached = cdf >= threshold
        steps = np.where(reached.any(axis=1), reached.argmax(axis=1), cdf.shape[1] - 1)
        want = np.clip(steps + 1, min_loops, max_loops)
        got = np.array(depths[1:])
        same += int((want == got).sum())
        total += len(want)
        for j in np.flatnonzero(want != got):
            close.append((i, int(j) + 1, int(want[j]), int(got[j]), float(np.abs(cdf[j] - threshold).min())))
    print(f"depths recomputed from the weights: {same}/{total} equal to the run's")
    for i, j, want, got, gap in close[:10]:
        print(f"  prompt {i} token {j}: weights give {want}, run has {got}; closest |cdf - threshold| = {gap:.2e}")
