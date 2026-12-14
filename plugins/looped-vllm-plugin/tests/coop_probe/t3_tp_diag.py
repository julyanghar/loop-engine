"""小测试 3 第 3 部分的拆时间：TP 半份的层那一步比原样 TP=2 慢在哪（求和、没经编译的图，还是 attention）。

和 t3_tp_step.py 的 speed 一样建两个单元、合作组、半份的层，16,000 token 的 prompt（bfloat16）。然后对同一个 decode 位置
录几张不同的图，各重放 30 次（先 5 次不计），用 CUDA event 计时：
  normal            整步（4 轮 × 24 层，每层两次求和）
  no_reduce         两次求和都不做（两边各算各的，结果不对，只看时间）
  no_attn           不调 attention
  no_attn+no_reduce
  no_mlp+no_attn+no_reduce   只剩 norm、qkv_proj、RoPE、o_proj
  full16            单卡模型自己的整份层（16 个 head、不求和），同样是 eager 录的图
每个变体再把 vLLM 的 IR 算子（RMSNorm、RoPE）的实现从当前的优先级换成 C kernel 跑一遍（如果有）。
另外用单元 A 的原样引擎量单卡 decode（编译加 vLLM 自己的图）：同一条 prompt，max_tokens=1 和 65 之差 ÷ 64。

用法：python t3_tp_diag.py <输出目录> [标签]
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def rpc_ir_info(worker):
    import vllm.ir as ir

    out = {}
    for name in dir(ir.ops):
        op = getattr(ir.ops, name)
        if hasattr(op, "impls") and hasattr(op, "get_priority"):
            out[name] = {"impls": sorted(op.impls), "priority": op.get_priority()}
    layer = worker._coop["layers"][0]
    out["act_fn_forward"] = getattr(layer.mlp.act_fn._forward_method, "__name__", str(layer.mlp.act_fn._forward_method))
    out["norm_forward"] = getattr(layer.input_layernorm._forward_method, "__name__", str(layer.input_layernorm._forward_method))
    out["rope_forward"] = getattr(layer.self_attn.rotary_emb._forward_method, "__name__", str(layer.self_attn.rotary_emb._forward_method))
    return out


def rpc_variant(worker, block_ids, pos, token, variant, c_kernels, warm, timed):
    """录一张图、重放、计时。有求和的变体两边要同时调。"""
    import contextlib
    import statistics

    import torch
    import vllm.ir as ir
    from t2_relay import make_context
    from t3_tp_step import _coop_step

    coop = worker._coop
    device = worker.model_runner.device
    group = coop["group"]
    positions = torch.tensor([pos], dtype=torch.int64, device=device)
    tok = torch.tensor([token], dtype=torch.int64, device=device)
    full = "full16" in variant
    group.tcp_store_group.barrier()
    with torch.inference_mode(), contextlib.ExitStack() as stack:
        if c_kernels:
            for name in dir(ir.ops):
                op = getattr(ir.ops, name)
                if hasattr(op, "impls") and "vllm_c" in op.impls and hasattr(op, "set_priority"):
                    stack.enter_context(op.set_priority(["vllm_c", "native"] if "native" in op.impls else ["vllm_c"]))
        if full:
            context, _ = make_context(worker, block_ids, positions, pos + 1, prefilling=False)
        else:
            context, _ = make_context(
                worker, block_ids, positions, pos + 1, attn_groups=[[coop["attn_group"]]],
                slot_layers=coop["attn_names"], prefilling=False,
            )
        eager = _coop_step(worker, tok, positions, context, variant)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with group.graph_capture() as cap:
            with torch.cuda.graph(graph, pool=pool, stream=cap.stream):
                out = _coop_step(worker, tok, positions, context, variant)
        torch.cuda.synchronize()
    group.tcp_store_group.barrier()
    events = []
    for _ in range(warm + timed):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        events.append((s, e))
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in events][warm:]
    token_out = int(out.argmax())
    del graph
    return {"variant": variant, "c_kernels": c_kernels, "ms_median": statistics.median(ms), "ms_min": min(ms), "ms_max": max(ms), "token": token_out, "eager_token": int(eager.argmax())}


def main():
    from coop_harness import Unit, default_sampling, load_prompts
    from t3_tp_step import borrow, both, free_port, rpc_build_layers, rpc_make_group, rpc_prompt_kv
    from torch.distributed import TCPStore

    out_dir = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else "diag"
    y = load_prompts("Y")
    prompt = ((y[8] + y[9]) * 3)[:16000]
    A = Unit("A", 0, "bfloat16", 16 << 30, max_model_len=20000)
    B = Unit("B", 1, "bfloat16", 16 << 30, max_model_len=20000)
    units = [A, B]
    result = {}

    # 单元 A 的原样引擎：单卡 decode 每 token 多久（先跑，免得后面借走的块不够）
    def stock(max_tokens):
        t = time.perf_counter()
        A.results.clear()
        A.add(f"s{max_tokens}-{time.perf_counter_ns()}", prompt, default_sampling(max_tokens=max_tokens, logprobs=None))
        while A.busy():
            A.step()
        return time.perf_counter() - t

    stock(1)
    stock(65)
    t1 = [stock(1) for _ in range(3)]
    t65 = [stock(65) for _ in range(3)]
    result["stock_single_card"] = {
        "seconds_max_tokens_1": t1, "seconds_max_tokens_65": t65,
        "ms_per_token": 1000 * (statistics.median(t65) - statistics.median(t1)) / 64,
    }
    print("stock single card:", result["stock_single_card"], flush=True)
    A.core.reset_prefix_cache()

    port = free_port()
    store = TCPStore("127.0.0.1", port, is_master=True, wait_for_workers=False, use_libuv=False)
    result["group"] = both(units, rpc_make_group, (0, port, True), (1, port, True))
    result["layers"] = [A.rpc(rpc_build_layers, 0), B.rpc(rpc_build_layers, 1)]
    result["ir"] = A.rpc(rpc_ir_info)
    print("ir:", json.dumps(result["ir"]), flush=True)
    need = -(-(len(prompt) + 64) // 64)
    blocks = [borrow(A, need), borrow(B, need)]
    first = both(units, rpc_prompt_kv, (prompt, blocks[0]), (prompt, blocks[1]))
    token0 = first[0]["token"]
    pos = len(prompt)
    rows = []
    has_c = any("vllm_c" in v.get("impls", []) for v in result["ir"].values() if isinstance(v, dict))
    for variant in ("normal", "no_reduce", "no_attn", "no_attn+no_reduce", "no_mlp+no_attn+no_reduce", "full16"):
        for c in ((False, True) if has_c else (False,)):
            r = both(units, rpc_variant, (blocks[0], pos, token0, variant, c, 5, 30), (blocks[1], pos, token0, variant, c, 5, 30))
            rows.append(r)
            print(variant, "c_kernels" if c else "as_is", [round(x["ms_median"], 3) for x in r], [x["token"] for x in r], flush=True)
    result["variants"] = rows
    for u, ids in zip(units, blocks):
        pool = u.core.scheduler.kv_cache_manager.block_pool
        pool.free_blocks([pool.blocks[i] for i in ids])
    result["shutdown_seconds"] = [A.shutdown(), B.shutdown()]
    del store
    json.dump(result, open(os.path.join(out_dir, f"result_{tag}.json"), "w"), indent=1)
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
