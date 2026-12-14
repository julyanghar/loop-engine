"""小测试 2 第 3 部分（可选）：合作单元自己录的 CUDA 图，能不能放进 vLLM 的全局图内存池。

vLLM 录图时把图的输出改成弱引用，图内存池里那块显存就算空闲了，后面录的图可以再占它（vLLM 自己的图一次只跑一张，
所以它敢这样做）。如果合作单元把自己的图也录进同一个池，它的图一重放，就可能把单卡步刚算出来、还没拿去采样的
隐状态盖掉。

做法：原样单卡引擎（bfloat16，引擎核心和 worker 在本进程）。录两张一样的小图（对几种行数各算一次
relu(x @ w)，输出各 [n, 2048]）：一张录进 vLLM 的全局图池，一张录进自己新开的池。
给执行器的 sample_tokens 套一层：先重放小图，再照原样采样——也就是“单卡步的前向做完以后、采样之前”重放。
四次 generate（prompts_ouro.json，每条 64 个 token）：不重放、重放自己池里的图、重放全局池里的图、再不重放。
判定：重放自己池里的图，输出和不重放逐位相同；重放全局池里的图，输出变了 = 复现；两种都不变 = 没复现。

用法：python t2_graph_pool.py <Ouro-1.4B 目录> <结果 json>
环境：VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<一张卡>
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def main():
    model_dir, out_json = sys.argv[1:3]
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    from vllm import LLM, SamplingParams

    prompts = json.load(open(os.path.join(os.path.dirname(HERE), "prompts_ouro.json")))["prompt_token_ids"]
    llm = LLM(
        model=model_dir, trust_remote_code=True, dtype="bfloat16", max_model_len=8192, seed=0,
        enable_prefix_caching=False, async_scheduling=False, kv_cache_memory_bytes=8 << 30,
    )
    core = llm.llm_engine.engine_core.engine_core
    executor = core.model_executor
    hook = {"graph": None, "replays": 0}
    original = executor.sample_tokens

    def sample_tokens(grammar_output, non_block=False):
        if hook["graph"] is not None:
            hook["graph"].replay()
            hook["replays"] += 1
        return original(grammar_output, non_block=non_block)

    executor.sample_tokens = sample_tokens

    def gen():
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True), use_tqdm=False,
        )
        return [
            (list(o.outputs[0].token_ids), [sorted((int(t), float(lp.logprob)) for t, lp in s.items()) for s in o.outputs[0].logprobs])
            for o in outs
        ]

    graphs = {}

    @torch.inference_mode()
    def record(worker):
        from vllm.platforms import current_platform

        device = worker.model_runner.device
        gen_cpu = torch.Generator().manual_seed(0)
        x = torch.randn(max(ROWS), 2048, generator=gen_cpu).to(device=device, dtype=torch.bfloat16)
        w = torch.randn(2048, 2048, generator=gen_cpu).to(device=device, dtype=torch.bfloat16)
        torch.relu(x @ w)  # 先在图外跑一次，让库把自己的工作区建好
        torch.cuda.synchronize()
        info = {}
        for name, pool in (("own", torch.cuda.graph_pool_handle()), ("global", current_platform.get_global_graph_pool())):
            g = torch.cuda.CUDAGraph()
            before = torch.cuda.memory_reserved()
            with torch.cuda.graph(g, pool=pool):  # 不给 stream：torch 自己开一条录图用的流（RPC 里当前流是默认流，不能录）
                ys = [torch.relu(x[:n] @ w) for n in ROWS]
            graphs[name] = (g, ys, x, w)
            info[name] = {"pool": list(pool), "reserved_growth_bytes": torch.cuda.memory_reserved() - before,
                          "output_ptrs": [int(y.data_ptr()) for y in ys]}
        return info

    result = {"rows_of_small_graph": list(ROWS)}
    base = gen()
    result["graphs"] = llm.collective_rpc(record)[0]
    runs = {}
    for name in ("own", "global"):
        hook["graph"], hook["replays"] = graphs[name][0], 0
        out = gen()
        runs[name] = out
        result[f"replays_{name}"] = hook["replays"]
    hook["graph"] = None
    again = gen()

    def diff(a, b):
        tokens = sum(x[0] == y[0] for x, y in zip(a, b))
        exact = sum(x == y for x, y in zip(a, b))
        return {"prompts_with_same_tokens": f"{tokens}/{len(a)}", "prompts_bitwise_same": f"{exact}/{len(a)}"}

    result["own_pool_vs_no_replay"] = diff(base, runs["own"])
    result["global_pool_vs_no_replay"] = diff(base, runs["global"])
    result["no_replay_again_vs_first"] = diff(base, again)
    own_same = base == runs["own"]
    global_same = base == runs["global"]
    result["verdict"] = (
        "复现：重放全局池里的图会改掉单卡步的输出，自己的池不会" if own_same and not global_same
        else "没复现：两种重放都没改输出" if own_same and global_same
        else "自己的池也改了输出，要查"
    )
    json.dump(result, open(out_json, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
