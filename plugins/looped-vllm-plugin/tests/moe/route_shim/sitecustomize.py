"""只给测试用：记下 MoE 每次选专家的结果；还可以把每次选出的专家集合强制成另一次运行记下来的集合。

用来回答“float32 下 Loopie 的 TP=2 和单卡的首选 log 概率差了 0.036，是不是只因为某些 token 选了不同的专家”：
把 TP=2 每次调用选出的专家集合强制成单卡那次运行记下的集合，再看 log 概率差还在不在。

环境变量：
  MOE_ROUTE_LOG=<文件前缀>     每个进程把每次 select_experts 调用（强制之后）的 ids [token 数, k]（按号排序，int16）
                              和 margin [token 数]（router 分数里第 k 名减第 k+1 名，float32）接着写进 <前缀>.<pid>.npy
  MOE_ROUTE_REPLAY=<.npy 文件>  另一次运行（route_shim 或本文件）记下的文件。第 i 次调用按那边第 i 次调用的集合来：
                              这一行自己选的集合和那边不同，就换成那边的集合，权重用自己这次的 router 分数按 vLLM 的算法重算
                              （softmax 过全部专家，取这几个专家的概率，renormalize 为真时再除以它们的和）。
                              每次调用往 <前缀>.<pid>.forced.txt 写一行：调用序号、token 数、被换掉的行数、
                              “用上面的算法对全部行重算的权重”和 vLLM 自己给的权重的最大差（核对算法用）。
只支持 FusedTopKRouter 加 softmax（Loopie、MoE-Ouro 用的就是它），别的情况直接报错。
"""
import importlib.abc
import importlib.util
import os
import sys

_TARGET = "vllm.model_executor.layers.fused_moe.router.fused_moe_router"
_PREFIX = os.environ.get("MOE_ROUTE_LOG")
_REPLAY = os.environ.get("MOE_ROUTE_REPLAY")


def _patch(module):
    import numpy as np
    import torch

    cls = module.FusedMoERouter
    orig = cls.select_experts
    state = {"file": None, "note": None, "call": 0, "recorded": None}

    def load_ids(path):
        out = []
        with open(path, "rb") as f:
            while True:
                try:
                    ids = np.load(f)
                    np.load(f)
                except (EOFError, ValueError):
                    break
                out.append(ids)
        return out

    def select_experts(self, hidden_states, router_logits, *args, **kwargs):
        weights, ids = orig(self, hidden_states, router_logits, *args, **kwargs)
        if not ids.numel():
            return weights, ids
        if state["file"] is None:
            state["file"] = open(f"{_PREFIX}.{os.getpid()}.npy", "ab")
            print(f"ROUTE_SHIM2 logging to {_PREFIX}.{os.getpid()}.npy top_k={self.top_k} router={type(self).__name__} replay={_REPLAY}", flush=True)
            if _REPLAY:
                state["recorded"] = load_ids(_REPLAY)
                state["note"] = open(f"{_PREFIX}.{os.getpid()}.forced.txt", "a")
        call = state["call"]
        state["call"] += 1
        recorded = state["recorded"]
        if recorded is not None:
            if type(self).__name__ != "FusedTopKRouter" or self.scoring_func != "softmax":
                raise RuntimeError(f"route replay supports FusedTopKRouter with softmax only, got {type(self).__name__}")
            if call < len(recorded) and tuple(recorded[call].shape) == tuple(ids.shape):
                want = torch.from_numpy(recorded[call].astype(np.int64)).to(ids.device)
                own = ids.long().sort(dim=-1).values
                rows = (own != want).any(dim=-1).nonzero().flatten()
                prob = torch.softmax(router_logits.float(), dim=-1)
                mine = prob.gather(1, ids.long().clamp(min=0))
                if self.renormalize:
                    mine = mine / mine.sum(dim=-1, keepdim=True)
                err = float((mine - weights.float()).abs().max())
                if rows.numel():
                    forced = prob[rows].gather(1, want[rows])
                    if self.renormalize:
                        forced = forced / forced.sum(dim=-1, keepdim=True)
                    ids[rows] = want[rows].to(ids.dtype)
                    weights[rows] = forced.to(weights.dtype)
                state["note"].write(f"{call} {ids.shape[0]} {rows.numel()} {err:.3e}\n")
            else:
                state["note"].write(f"{call} {ids.shape[0]} SKIP no record of this shape\n")
            state["note"].flush()
        top = router_logits.float().topk(self.top_k + 1, dim=-1).values
        margin = (top[:, self.top_k - 1] - top[:, self.top_k]).cpu().numpy().astype(np.float32)
        np.save(state["file"], ids.sort(dim=-1).values.to(torch.int16).cpu().numpy())
        np.save(state["file"], margin)
        state["file"].flush()
        return weights, ids

    cls.select_experts = select_experts


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec):
            _orig(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if _PREFIX:
    sys.meta_path.insert(0, _Finder())
