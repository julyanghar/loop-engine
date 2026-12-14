"""小测试 2 第 1、2 部分（一张卡）：接力半段直接用单卡模型的层；8-head 模块读写单卡模型 KV 的一半 head。

引擎是原样的单卡 Ouro-1.4B（不开 enforce_eager、不带 hf_overrides，KV 是 per_loop：每个（层，轮）一个 Attention
模块、一块自己的 KV 张量，共 96 个，共用一套块号）。引擎核心和 worker 都在本进程里
（VLLM_ENABLE_V1_MULTIPROCESSING=0），所以 llm.collective_rpc(fn) 就是在本进程调 fn(worker)。

第 1 部分。prompt P 是 prompts_ouro_long.json 第 9 条（5,000 token），按 2,048 切成三块。从 KV 池里直接取三组各 79 块：
X_F、X_A、X_B（引擎不知道这三组块上放了什么，只知道它们被占着）。
  路径 M（单卡对照）：每块用 X_F 依次跑 4 轮，24 层逐层 eager 调 model.model.layers[l]。
  路径 R（接力）：每块先用 X_A 跑第 0、1 轮，再用 X_B 从那个隐状态跑第 2、3 轮。块的先后照真实流水：
                 A 块 0，A 块 1，B 块 0，A 块 2，B 块 1，B 块 2。
  判定：M 和 R 每一块最后的隐状态、最后一个 token 的 logits 逐位相同；R 的首选 token 和 generate 相同。
  负对照 1：跑 A 块 1 之前把 X_A 上块 0 第 1 轮的 KV 清零，输出必须变。
  负对照 2：计划写的是“第 2、3 轮故意用第 0、1 轮的 KV 模块”，那只是把 KV 换个地方放，翻不了（照做一遍当记录）；
            实际用的是“第 2、3 轮都用第 2 轮的 KV 模块”，输出必须变。
  不干扰：三条路之前、路径 R 中途、之后，各 generate 一次 prompts_ouro.json，三次的 token 和 log 概率逐位相同。
  耗时（只在 bfloat16 记）：一个接力半段（2,048 token、两轮）对原样 generate 一条 2,048 token prompt 的一半。

第 2 部分。对若干（层，轮）建 8 个 head 的 Attention 模块，kv_cache 指向单卡模块张量的 narrow(1, h0, 8)，
另建一个 AttentionGroup 给它造元数据。用路径 M 留在 X_F 里的 5,000 个位置的 KV，造第 5,001 个 token 的随机 q、k、v：
  判定：8-head 模块（h0 = 0）的输出等于单卡 16-head 模块输出的 head 0–7；它写进去的 head 0–7 的 K/V 和单卡模块写的相同，
        head 8–15 没被碰；建模块没有多占显存。
  负对照：绑 narrow(1, 8, 8) 而 q 仍取 head 0–7，输出必须不同；绑到相邻一层的张量，输出必须不同。

用法：python t2_relay.py <Ouro-1.4B 目录> <输出目录> <float32|bfloat16> [标签]
环境：VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<一张卡>
      [VLLM_KV_CACHE_LAYOUT=LBHNC]；float32 另加 TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<目录>
      [COOP_ATTN_BACKEND=FLASHINFER]：换 attention 后端（不设就是引擎默认：float32 是 Triton，bfloat16 是 FlashAttention 2）。
      FlashInfer 不支持 float32，只能配 bfloat16。
"""
import dataclasses
import json
import os
import statistics
import sys
import time

import torch

LOOPS, LAYERS, CHUNK = 4, 24, 2048
HERE = os.path.dirname(os.path.abspath(__file__))


def make_context(worker, block_ids, positions, seq_len, attn_groups=None, slot_layers=None, prefilling=True):
    """这次调用的 forward context：一条序列，query 是 positions 这些位置，上下文到 seq_len 为止，
    KV 在 block_ids 这些块里。attn_groups / slot_layers 不给就用单卡模型自己的。"""
    from vllm.forward_context import create_forward_context
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer

    runner = worker.model_runner
    device = runner.device
    kv_cache_config = runner.kv_cache_config
    block_size = kv_cache_config.kv_cache_groups[0].block_size
    width = max(len(block_ids), runner.max_model_len // block_size + 1)
    table = torch.zeros((1, width), dtype=torch.int32, device=device)
    table[0, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32, device=device)
    block = table[0].to(torch.int64)[torch.div(positions, block_size, rounding_mode="floor")]
    slots = (block * block_size + positions % block_size).unsqueeze(0)
    n = positions.shape[0]
    query_start = torch.tensor([0, n], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    metadata = build_attn_metadata(
        attn_groups=attn_groups if attn_groups is not None else runner.attn_groups,
        num_reqs=1,
        num_tokens=n,
        query_start_loc_gpu=query_start.to(device),
        query_start_loc_cpu=query_start,
        max_query_len=n,
        seq_lens=seq_lens.to(device),
        max_seq_len=seq_len,
        block_tables=(table,),
        slot_mappings=slots,
        kv_cache_config=kv_cache_config,
        seq_lens_cpu_upper_bound=seq_lens,
        positions=positions,
        is_prefilling=torch.tensor([prefilling]),
    )
    if slot_layers is None:
        slot_mapping = build_slot_mappings_by_layer(slots, kv_cache_config)
    else:
        slot_mapping = {name: slots[0] for name in slot_layers}
    return create_forward_context(metadata, worker.vllm_config, slot_mapping=slot_mapping), slots


def run_loops(worker, hidden, start, end, block_ids, loops, kv_loop=lambda d: d):
    """[start, end) 这一块的 token 过 loops 这几轮，KV 读写 block_ids。kv_loop 把轮号映到用哪一轮的 KV 模块
    （权重各轮共用，层的 current_ut 参数只用来挑 KV 模块）。"""
    from vllm.forward_context import override_forward_context

    inner = worker.model_runner.model.model
    positions = torch.arange(start, end, dtype=torch.int64, device=worker.model_runner.device)
    context, _ = make_context(worker, block_ids, positions, end)
    # 每轮第一层把输入当 residual，后面的层可能原地改它；输入还要给别的路径用，所以先拷一份。
    hidden = hidden.clone()
    with override_forward_context(context):
        for d in loops:
            residual = None
            for layer in inner.layers:
                hidden, residual = layer(positions, hidden, kv_loop(d), residual)
            hidden, _ = inner.norm(hidden, residual)
    return hidden


def main():
    model_dir, out_dir, dtype = sys.argv[1:4]
    tag = sys.argv[4] if len(sys.argv) > 4 else dtype
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "引擎核心要在本进程里"
    from vllm import LLM, SamplingParams

    tests = os.path.dirname(HERE)
    prompts_long = json.load(open(os.path.join(tests, "prompts_ouro_long.json")))["prompt_token_ids"]
    prompts_short = json.load(open(os.path.join(tests, "prompts_ouro.json")))["prompt_token_ids"]
    P = prompts_long[8]
    assert len(P) == 5000
    chunks = [(s, min(s + CHUNK, len(P))) for s in range(0, len(P), CHUNK)]
    result = {"dtype": dtype, "layout_env": os.environ.get("VLLM_KV_CACHE_LAYOUT", ""), "chunks": chunks}

    # KV 显存定死（关掉按需扩）。要同时放下三组各 79 块，再加 generate 用的几十块：一块是 96 个模块 × 64 个 token，
    # bfloat16 下 48 MiB、float32 下 96 MiB，所以分别给 16 GiB（341 块）和 28 GiB（298 块）。
    kv_bytes = (28 if dtype == "float32" else 16) << 30
    llm = LLM(
        model=model_dir, trust_remote_code=True, dtype=dtype, max_model_len=8192, seed=0,
        enable_prefix_caching=False, async_scheduling=False, kv_cache_memory_bytes=kv_bytes,
        **({"attention_backend": os.environ["COOP_ATTN_BACKEND"]} if os.environ.get("COOP_ATTN_BACKEND") else {}),
    )
    result["kv_cache_memory_bytes"] = kv_bytes
    core = llm.llm_engine.engine_core.engine_core
    pool = core.scheduler.kv_cache_manager.block_pool
    rpc = lambda fn: llm.collective_rpc(fn)[0]  # noqa: E731

    def info(worker):
        runner = worker.model_runner
        cfg = worker.vllm_config
        some = next(iter(runner.kv_caches_by_layer.values()))
        main_attn = cfg.compilation_config.static_forward_context["model.layers.0.self_attn.attn"]
        return {
            "attn_backend": main_attn.attn_backend.get_name(),
            "resolved_layout": cfg.cache_config.get_resolved_kv_cache_layout().name,
            "num_blocks": runner.kv_cache_config.num_blocks,
            "block_size": runner.kv_cache_config.kv_cache_groups[0].block_size,
            "kv_groups": len(runner.kv_cache_config.kv_cache_groups),
            "kv_layers": len(runner.kv_caches_by_layer),
            "kv_view_shape": list(some.shape),
            "kv_view_stride": list(some.stride()),
            "needs_kv_cache_zeroing": bool(runner.kv_cache_config.needs_kv_cache_zeroing),
            "extensible_kv": runner.extensible_kv_cache is not None,
            "enforce_eager": bool(cfg.model_config.enforce_eager),
            "model_dtype": str(next(runner.model.parameters()).dtype),
        }

    result["engine"] = rpc(info)
    print("engine:", result["engine"], flush=True)

    def gen_short():
        outs = llm.generate(
            [{"prompt_token_ids": p} for p in prompts_short],
            SamplingParams(temperature=0.0, max_tokens=64, logprobs=5, ignore_eos=True), use_tqdm=False,
        )
        return [
            (list(o.outputs[0].token_ids), [sorted((int(t), float(lp.logprob)) for t, lp in s.items()) for s in o.outputs[0].logprobs])
            for o in outs
        ]

    def gen_first(prompt):
        o = llm.generate(
            [{"prompt_token_ids": prompt}], SamplingParams(temperature=0.0, max_tokens=1, logprobs=5), use_tqdm=False
        )[0].outputs[0]
        token = int(o.token_ids[0])
        return token, float(o.logprobs[0][token].logprob)

    # ---- 不干扰：三条路之前
    short_before = gen_short()
    ref_token, ref_logprob = gen_first(P)
    result["generate_first_token"] = {"token": ref_token, "logprob": ref_logprob}
    pp2 = json.load(open(os.path.join(tests, "out_ouro_long_vllm035_fp32_pp2.json")))["results"][8]["token_ids"][0]
    result["pp2_file_first_token"] = int(pp2)

    # ---- 取块（引擎空闲时）
    need = -(-len(P) // 64)
    free_before = pool.get_num_free_blocks()
    X = {name: [b.block_id for b in pool.get_new_blocks(need)] for name in ("F", "A", "B")}
    assert len({i for ids in X.values() for i in ids}) == 3 * need
    result["blocks"] = {"per_group": need, "free_before": free_before, "free_after": pool.get_num_free_blocks(),
                        "first_ids": {k: v[:3] for k, v in X.items()}}
    S = {}  # 跨 RPC 留在本进程里的张量

    @torch.inference_mode()
    def path_m(worker):
        model = worker.model_runner.model
        device = worker.model_runner.device
        ids = torch.tensor(P, dtype=torch.int64, device=device)
        S["embed"] = [model.embed_input_ids(ids[s:e]) for s, e in chunks]
        S["M"] = [run_loops(worker, S["embed"][c], s, e, X["F"], range(LOOPS)) for c, (s, e) in enumerate(chunks)]
        S["M_logits"] = model.compute_logits(S["M"][-1][-1:])
        return True

    @torch.inference_mode()
    def relay_a(worker, c, key="R"):
        s, e = chunks[c]
        S.setdefault(key + "_mid", {})[c] = run_loops(worker, S["embed"][c], s, e, X["A"], (0, 1))
        return True

    @torch.inference_mode()
    def relay_b(worker, c, key="R", kv_loop=lambda d: d):
        s, e = chunks[c]
        S.setdefault(key, {})[c] = run_loops(worker, S[key + "_mid"][c], s, e, X["B"], (2, 3), kv_loop)
        return True

    @torch.inference_mode()
    def zero_a_chunk0_loop1(worker):
        caches = worker.model_runner.kv_caches_by_layer
        ids = torch.tensor(X["A"][: CHUNK // 64], dtype=torch.int64, device=worker.model_runner.device)
        touched = 0.0
        for l in range(LAYERS):
            view = caches[f"model.layers.{LAYERS + l}.self_attn.attn"]
            touched += float(view[ids].float().abs().sum())
            view[ids] = 0
        return touched

    @torch.inference_mode()
    def logits_of(worker, key):
        return worker.model_runner.model.compute_logits(S[key][len(chunks) - 1][-1:])

    def relay(key, between=None, zero_before_chunk1=False, kv_loop=lambda d: d):
        """A 块 0，A 块 1，B 块 0，A 块 2，B 块 1，B 块 2；每一步是一次单独的 RPC。"""
        order = [("a", 0), ("a", 1), ("b", 0), ("a", 2), ("b", 1), ("b", 2)]
        for i, (side, c) in enumerate(order):
            if zero_before_chunk1 and (side, c) == ("a", 1):
                S[key + "_zeroed_abs_sum"] = rpc(zero_a_chunk0_loop1)
            if side == "a":
                rpc(lambda w: relay_a(w, c, key))
            else:
                rpc(lambda w: relay_b(w, c, key, kv_loop))
            if between is not None and i == 2:
                between()
        S[key + "_logits"] = rpc(lambda w: logits_of(w, key))

    rpc(path_m)
    mid = {}
    relay("R", between=lambda: mid.setdefault("short", gen_short()))
    relay("N1", zero_before_chunk1=True)
    # 计划里的负对照 2（第 2、3 轮读写第 0、1 轮的模块）在这里只是把 KV 换了个地方放：X_B 这些块在第 0、1 轮的
    # 模块里本来没人用，写和读用的是同一个错位置，算出来的东西不变，所以它翻不了。照做一遍当记录（N2），
    # 另加一个真正会读到别的轮的 KV 的负对照（N2b）：第 2、3 轮都用第 2 轮的模块，第 3 轮把第 2 轮写的 KV 盖掉，
    # 后面的块在第 2 轮读到的就是前面块第 3 轮的 KV。
    relay("N2", kv_loop=lambda d: d - 2)
    relay("N2b", kv_loop=lambda d: 2)
    # 两个负对照把 X_A、X_B 写乱了，这里不再用；X_F 里路径 M 的 KV 没人动过。
    short_after = gen_short()

    lp = torch.log_softmax(S["R_logits"].float(), dim=-1)[0]
    r_token = int(lp.argmax())
    part1 = {
        "M_vs_R_hidden_bitwise": [bool(torch.equal(S["M"][c], S["R"][c])) for c in range(len(chunks))],
        "M_vs_R_logits_bitwise": bool(torch.equal(S["M_logits"], S["R_logits"])),
        "M_vs_R_hidden_max_abs_diff": [float((S["M"][c].float() - S["R"][c].float()).abs().max()) for c in range(len(chunks))],
        "R_first_token": r_token,
        "R_first_token_logprob": float(lp[r_token]),
        "R_token_equals_generate": r_token == ref_token,
        "R_token_equals_pp2_file": r_token == int(pp2),
        "R_logprob_minus_generate": float(lp[ref_token]) - ref_logprob,
        "negative_1_zeroed_abs_sum": S["N1_zeroed_abs_sum"],
        "negative_1_logits_max_abs_diff": float((S["N1_logits"].float() - S["R_logits"].float()).abs().max()),
        "negative_1_flips": not torch.equal(S["N1_logits"], S["R_logits"]),
        "negative_2_as_planned_logits_max_abs_diff": float((S["N2_logits"].float() - S["R_logits"].float()).abs().max()),
        "negative_2_as_planned_flips": not torch.equal(S["N2_logits"], S["R_logits"]),
        "negative_2b_logits_max_abs_diff": float((S["N2b_logits"].float() - S["R_logits"].float()).abs().max()),
        "negative_2b_flips": not torch.equal(S["N2b_logits"], S["R_logits"]),
        "no_interference_before_vs_mid": short_before == mid["short"],
        "no_interference_before_vs_after": short_before == short_after,
        "short_prompts": len(prompts_short),
    }
    part1["pass"] = bool(
        all(part1["M_vs_R_hidden_bitwise"]) and part1["M_vs_R_logits_bitwise"] and part1["R_token_equals_generate"]
        and part1["negative_1_flips"] and part1["negative_2b_flips"]
        and part1["no_interference_before_vs_mid"] and part1["no_interference_before_vs_after"]
    )
    result["part1"] = part1
    print("part1:", json.dumps(part1, indent=1), flush=True)

    # ---- 耗时：一个接力半段（2,048 token、两轮）对原样 generate 一条 2,048 token prompt 的一半
    @torch.inference_mode()
    def time_half(worker):
        s, e = chunks[0]
        times = []
        for _ in range(12):
            torch.cuda.synchronize()
            t = time.perf_counter()
            run_loops(worker, S["embed"][0], s, e, X["A"], (0, 1))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        return times[2:]

    half = rpc(time_half)
    gen_times = []
    for _ in range(12):
        t = time.perf_counter()
        gen_first(P[:CHUNK])
        gen_times.append(time.perf_counter() - t)
    gen_times = gen_times[2:]
    result["timing"] = {
        "relay_half_ms_median": 1000 * statistics.median(half),
        "relay_half_ms_min_max": [1000 * min(half), 1000 * max(half)],
        "generate_2048_ms_median": 1000 * statistics.median(gen_times),
        "generate_2048_ms_min_max": [1000 * min(gen_times), 1000 * max(gen_times)],
        "ratio_relay_half_over_half_generate": statistics.median(half) / (statistics.median(gen_times) / 2),
    }
    print("timing:", json.dumps(result["timing"], indent=1), flush=True)

    # ---- 第 2 部分：8-head 模块读写单卡模型 KV 的一半 head
    pairs = [(0, 0), (3, 1), (11, 2), (23, 3)]  # （层，轮）

    @torch.inference_mode()
    def part2(worker):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import override_forward_context
        from vllm.model_executor.layers.attention import Attention
        from vllm.utils.torch_utils import set_default_torch_dtype
        from vllm.v1.worker.utils import AttentionGroup

        runner = worker.model_runner
        cfg = worker.vllm_config
        device = runner.device
        model_dtype = next(runner.model.parameters()).dtype
        ctx = cfg.compilation_config.static_forward_context
        group0 = runner.kv_cache_config.kv_cache_groups[0]
        out = {"pairs": []}
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        coop = {}
        try:
            with set_current_vllm_config(cfg), set_default_torch_dtype(model_dtype):
                for l, d in pairs:
                    name = f"model.layers.{LAYERS * d + l}.self_attn.attn"
                    main = ctx[name]
                    a = Attention(
                        8, 128, runner.model.model.layers[l].self_attn.scaling, num_kv_heads=8,
                        cache_config=cfg.cache_config, prefix="coop." + name, attn_backend=main.attn_backend,
                    ).to(device)
                    coop[(l, d)] = a
                spec16 = group0.kv_cache_specs["model.layers.0.self_attn.attn"]
                spec8 = dataclasses.replace(spec16, num_kv_heads=8)
                group = AttentionGroup(ctx["model.layers.0.self_attn.attn"].attn_backend, [a.layer_name for a in coop.values()], spec8, 0)
                group.create_metadata_builders(cfg, device, kernel_block_size=None, num_metadata_builders=1, kv_cache_group=group0)
        except Exception as e:  # 建不出来：这一项就是不行
            out["build_error"] = repr(e)
            return out
        torch.cuda.synchronize()
        out["build_memory_bytes"] = torch.cuda.memory_allocated() - mem_before
        out["spec16"] = {"num_kv_heads": spec16.num_kv_heads, "page_bytes": spec16.page_size_bytes}
        out["spec8"] = {"num_kv_heads": spec8.num_kv_heads, "page_bytes": spec8.page_size_bytes}

        pos = len(P)  # 第 5,001 个 token 的位置
        positions = torch.tensor([pos], dtype=torch.int64, device=device)
        blk, off = X["F"][pos // 64], pos % 64
        gen = torch.Generator(device="cpu").manual_seed(1)
        coop_layers = [a.layer_name for a in coop.values()]
        for l, d in pairs:
            rec = {"layer": l, "loop": d}
            name = f"model.layers.{LAYERS * d + l}.self_attn.attn"
            main, a = ctx[name], coop[(l, d)]
            q, k, v = (torch.randn(1, 16 * 128, generator=gen).to(device=device, dtype=model_dtype) for _ in range(3))
            cell = main.kv_cache[blk, :, off, :]  # [16 个 head, K 和 V 各 128]
            saved = cell.clone()
            try:
                # 单卡模块，16 个 head
                c_main, _ = make_context(worker, X["F"], positions, pos + 1, prefilling=False)
                with override_forward_context(c_main):
                    o_main = main(q, k, v).clone()
                kv_main = cell.clone()
                # 合作模块绑 head 0–7。先把这个位置 16 个 head 的 K/V 填成 3，看它写了哪些。
                sentinel = torch.full_like(saved, 3.0)

                def run_coop(view):
                    a.kv_cache = view
                    cell.copy_(sentinel)
                    c, _ = make_context(worker, X["F"], positions, pos + 1, attn_groups=[[group]], slot_layers=coop_layers, prefilling=False)
                    with override_forward_context(c):
                        o = a(q[:, :1024], k[:, :1024], v[:, :1024]).clone()
                    return o, cell.clone()

                o_coop, kv_coop = run_coop(main.kv_cache.narrow(1, 0, 8))
                rec["half_view_contiguous"] = bool(a.kv_cache.is_contiguous())
                rec["out_max_abs_diff"] = float((o_coop.float() - o_main[:, :1024].float()).abs().max())
                rec["out_bitwise"] = bool(torch.equal(o_coop, o_main[:, :1024]))
                rec["out_abs_max"] = float(o_main.float().abs().max())
                rec["written_heads_0_7_equal_main"] = bool(torch.equal(kv_coop[:8], kv_main[:8]))
                rec["heads_8_15_untouched"] = bool(torch.equal(kv_coop[8:], sentinel[8:]))
                # 负对照 a：绑 head 8–15，q 仍取 head 0–7
                o_na, kv_na = run_coop(main.kv_cache.narrow(1, 8, 8))
                rec["neg_other_half_max_abs_diff"] = float((o_na.float() - o_main[:, :1024].float()).abs().max())
                rec["neg_other_half_flips"] = not torch.equal(o_na, o_main[:, :1024])
                rec["neg_other_half_wrote_heads_8_15"] = bool(torch.equal(kv_na[8:], kv_main[:8]) and torch.equal(kv_na[:8], sentinel[:8]))
                # 负对照 b：绑到相邻一层的张量（同一轮的下一层；最后一层取上一层）
                l2 = l + 1 if l + 1 < LAYERS else l - 1
                other = ctx[f"model.layers.{LAYERS * d + l2}.self_attn.attn"]
                other_cell = other.kv_cache[blk, :, off, :]
                other_saved = other_cell.clone()
                a.kv_cache = other.kv_cache.narrow(1, 0, 8)
                c, _ = make_context(worker, X["F"], positions, pos + 1, attn_groups=[[group]], slot_layers=coop_layers, prefilling=False)
                with override_forward_context(c):
                    o_nb = a(q[:, :1024], k[:, :1024], v[:, :1024]).clone()
                other_cell.copy_(other_saved)
                rec["neg_other_layer_max_abs_diff"] = float((o_nb.float() - o_main[:, :1024].float()).abs().max())
                rec["neg_other_layer_flips"] = not torch.equal(o_nb, o_main[:, :1024])
            except Exception as e:  # kernel 不接受这个视图：记下报错
                rec["error"] = repr(e)
            finally:
                cell.copy_(saved)
                a.kv_cache = main.kv_cache.narrow(1, 0, 8)
            out["pairs"].append(rec)
        return out

    p2 = rpc(part2)
    limit = 1e-5 if dtype == "float32" else None
    ok = "build_error" not in p2 and all("error" not in r for r in p2["pairs"])
    if ok:
        ok = all(
            r["written_heads_0_7_equal_main"] and r["heads_8_15_untouched"] and r["neg_other_half_flips"] and r["neg_other_layer_flips"]
            and (limit is None or r["out_max_abs_diff"] <= limit)
            for r in p2["pairs"]
        ) and p2["build_memory_bytes"] < 16 << 20
    p2["pass"] = bool(ok)
    result["part2"] = p2
    print("part2:", json.dumps(p2, indent=1), flush=True)

    # 建了合作模块以后，原样路径还和开头一样吗
    short_final = gen_short()
    result["no_interference_after_part2"] = short_before == short_final
    # 路径 M 的 KV 还在不在：再跑一次路径 M 的最后一块，应和第一次逐位相同
    @torch.inference_mode()
    def m_again(worker):
        s, e = chunks[-1]
        return bool(torch.equal(run_loops(worker, S["embed"][-1], s, e, X["F"], range(LOOPS)), S["M"][-1]))

    result["path_M_last_chunk_repeatable"] = rpc(m_again)

    # 还块
    blocks = [pool.blocks[i] for name in X for i in X[name]]
    pool.free_blocks(blocks)
    result["blocks"]["free_at_end"] = pool.get_num_free_blocks()
    json.dump(result, open(os.path.join(out_dir, f"result_{tag}.json"), "w"), indent=1)
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
