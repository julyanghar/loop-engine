"""小测试 3 第 3 部分（两张卡）：TP 半份的层，一步端到端对不对、多快。

两个原样的单卡单元（A、B），各自的 worker 里另建：
  合作组    StatelessGroupCoordinator(group_name="coop")，求和用 coop_allreduce.py 的小类（或只用 PyNccl）。
  半份的层  24 个 OuroDecoderLayer：建的时候临时把 vllm.distributed.parallel_state._TP 换成合作组（线性层因此按
            两份切、Attention 只有 8 个 head），建完换回。o_proj、down_proj 的 reduce_results 关掉，算完由我们调
            合作组的 all_reduce。权重从单卡模型的整份里切第 r 份拷进去。每个合作 Attention 的 kv_cache 指向对应的
            单卡模块那块张量的 narrow(1, 8r, 8)（一半 head），不另分 KV。
prompt 的 KV 由两张卡各自用单卡模型的层整份算一遍（小测试 2 路径 M 的写法），写进各自借来的块；TP 步只读写自己那一半 head。

正确性（float32）：prompt 是 prompts_ouro_long.json 第 9 条（5,000 token），TP 步 eager 跑 32 个 token，贪心。
  通过：33 个 token（prompt 末位算出的第 1 个，加 TP 步的 32 个）和 out_ouro_long_vllm035_fp32_single.json、
        out_ouro_long_hf_fp32.json 里这条 prompt 的前 33 个 token 都相同；两张卡各自得到的 token 相同。
  负对照 1：去掉 down_proj 之后的求和，token 必须变。
  负对照 2：B 的合作模块也绑 head 0–7（和 A 绑同一半），token 必须变。
快慢（bfloat16）：16,000 token 的合成 prompt。两边同时录一张“1 行、整步 4 轮”的图（在合作组的 graph_capture() 里、
  用自己的图内存池），然后同时重放 64 次，用 CUDA event 计时。对照是另一个进程跑的原样 TP=2（t3_tp_ref.py）。
  判读：两边量的不完全一样（合作一侧只有 GPU 上的图重放，原样 TP=2 含调度和主机时间），只看量级：
  差在 10% 以内（分母是原样 TP=2 的每 token 时间）就算可以进正式的 3% 比较。

bfloat16 下的正确性（correct_bf16，12/13 晚定第一版 decode 用 FlashInfer 以后加的；FlashInfer 不支持 float32）：
  和 correct 一样跑 5,000 token 的 prompt 加 32 个 TP 步，但参照换成同一个 attention 后端下的原样单卡和原样 TP=2
  （tests/gen_vllm.py 一次交一条跑出来的两个文件，路径由环境变量 COOP_REF_SINGLE、COOP_REF_TP2 给）。
  bfloat16 的舍入会让贪心在前两名打平的位置选到不同的 token，而且三边算 prompt 的 KV 的方式不同（这里是两张卡各自整份算，
  原样 TP=2 是切开算），所以只能比到第一次分叉为止。
  通过（跑之前写下）：两张卡各自得到的 token 相同；对两个参照，要么 33 个 token 全同，要么第一次分叉处参照前两名的
  log 概率差不超过 0.25（bfloat16 在这个量级的两档）；两个负对照都要翻（和正常输出相同的 token 不到一半）。

用法：python t3_tp_step.py <输出目录> <correct|correct_bf16|speed> <small|pynccl> [ck] [标签]
      ck：半份的层里 RMSNorm、RoPE 用 C kernel（见 _ir_c_kernels）
环境：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡> VLLM_WORKER_MULTIPROC_METHOD=spawn；
      float32 另加 TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<目录>
"""
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LOOPS, LAYERS, CHUNK = 4, 24, 2048


# ---------------------------------------------------------------- worker 里跑的函数
def rpc_make_group(worker, rank, port, use_small, c_kernels=False):
    """建合作组；use_small 时把小类挂上去。两边要同时调。"""
    import sys as _sys

    import torch
    from torch.distributed import TCPStore
    from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator

    here = [p for p in _sys.path if p.endswith("coop_probe")]
    assert here, "worker 的 sys.path 里没有 coop_probe 目录"
    from coop_allreduce import CoopAllreduce

    store = TCPStore("127.0.0.1", port, is_master=False, wait_for_workers=False, use_libuv=False)
    group = StatelessGroupCoordinator(
        group_ranks=[[0, 1]], local_rank=0, torch_distributed_backend="nccl", use_device_communicator=True,
        coord_store=store, group_name="coop", global_rank=rank, global_world_size=2,
    )
    comm = group.device_communicator
    info = {
        "unique_name": group.unique_name, "device": str(group.device), "rank_in_group": group.rank_in_group,
        "ca_comm_before": None if comm.ca_comm is None else type(comm.ca_comm).__name__,
        "pynccl_disabled": bool(comm.pynccl_comm.disabled),
    }
    small = None
    if use_small:
        small = CoopAllreduce(group.tcp_store_group, group.device, fully_connected=False)
        comm.ca_comm = small
    info["ca_comm_after"] = None if comm.ca_comm is None else type(comm.ca_comm).__name__
    worker._coop = {"group": group, "store": store, "small": small, "rank": rank, "c_kernels": c_kernels}
    return info


def rpc_build_layers(worker, bind_half):
    """建半份的层、切权重、绑 KV、建合作的 AttentionGroup。bind_half：合作 Attention 绑哪一半 head（正常是自己的 rank）。"""
    import dataclasses

    import torch
    import vllm.distributed.parallel_state as ps
    from looped_vllm_plugin.ouro import OuroDecoderLayer
    from vllm.config import set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.utils import AttentionGroup

    coop = worker._coop
    rank = coop["rank"]
    runner = worker.model_runner
    cfg = worker.vllm_config
    device = runner.device
    model = runner.model
    inner = model.model
    dtype = next(model.parameters()).dtype
    ctx = cfg.compilation_config.static_forward_context
    hf = cfg.model_config.hf_config
    hidden, inter = hf.hidden_size, hf.intermediate_size
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated()
    with torch.inference_mode(), set_current_vllm_config(cfg), set_default_torch_dtype(dtype):
        if "layers" not in coop:
            old = ps._TP
            ps._TP = coop["group"]
            try:
                layers = [
                    OuroDecoderLayer(hf, cfg.cache_config, None, prefix=f"coop.model.layers.{l}") for l in range(LAYERS)
                ]
            finally:
                ps._TP = old
            half_h, half_i = hidden // 2, inter // 2
            hs = slice(rank * half_h, (rank + 1) * half_h)
            ms = slice(rank * half_i, (rank + 1) * half_i)
            for l, layer in enumerate(layers):
                layer.to(device=device, dtype=dtype)
                full = inner.layers[l]
                w = full.self_attn.qkv_proj.weight
                layer.self_attn.qkv_proj.weight.data.copy_(
                    torch.cat([w[0:hidden][hs], w[hidden : 2 * hidden][hs], w[2 * hidden : 3 * hidden][hs]], 0)
                )
                layer.self_attn.o_proj.weight.data.copy_(full.self_attn.o_proj.weight[:, hs])
                g = full.mlp.gate_up_proj.weight
                layer.mlp.gate_up_proj.weight.data.copy_(torch.cat([g[0:inter][ms], g[inter : 2 * inter][ms]], 0))
                layer.mlp.down_proj.weight.data.copy_(full.mlp.down_proj.weight[:, ms])
                for name in ("input_layernorm", "input_layernorm_2", "post_attention_layernorm", "post_attention_layernorm_2"):
                    getattr(layer, name).weight.data.copy_(getattr(full, name).weight)
                layer.self_attn.o_proj.reduce_results = False
                layer.mlp.down_proj.reduce_results = False
            coop["layers"] = layers
            names = [a.layer_name for layer in layers for a in layer.self_attn.attn]
            group0 = runner.kv_cache_config.kv_cache_groups[0]
            spec16 = group0.kv_cache_specs["model.layers.0.self_attn.attn"]
            spec8 = dataclasses.replace(spec16, num_kv_heads=spec16.num_kv_heads // 2)
            agroup = AttentionGroup(ctx["model.layers.0.self_attn.attn"].attn_backend, names, spec8, 0)
            agroup.create_metadata_builders(cfg, device, kernel_block_size=None, num_metadata_builders=1, kv_cache_group=group0)
            coop["attn_group"] = agroup
            coop["attn_names"] = names
        layers = coop["layers"]
        heads = layers[0].self_attn.num_kv_heads
        for l, layer in enumerate(layers):
            for d, a in enumerate(layer.self_attn.attn):
                main = ctx[f"model.layers.{LAYERS * d + l}.self_attn.attn"]
                a.kv_cache = main.kv_cache.narrow(1, heads * bind_half, heads)
    torch.cuda.synchronize()
    first = layers[0]
    return {
        "memory_bytes": torch.cuda.memory_allocated() - mem0,
        "num_heads": first.self_attn.num_heads, "num_kv_heads": first.self_attn.num_kv_heads,
        "qkv_shape": list(first.self_attn.qkv_proj.weight.shape), "o_shape": list(first.self_attn.o_proj.weight.shape),
        "gate_up_shape": list(first.mlp.gate_up_proj.weight.shape), "down_shape": list(first.mlp.down_proj.weight.shape),
        "attn_backend": first.self_attn.attn[0].attn_backend.get_name(),
        "bind_half": bind_half, "attn_modules": len(coop["attn_names"]),
    }


def rpc_prompt_kv(worker, prompt_ids, block_ids):
    """用单卡模型的层把 prompt 整份算一遍（4 轮、全部 head），KV 写进 block_ids。返回第一个 token。"""
    import torch
    from t2_relay import run_loops

    model = worker.model_runner.model
    device = worker.model_runner.device
    with torch.inference_mode():
        ids = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
        h = None
        for s in range(0, len(prompt_ids), 2048):
            e = min(s + 2048, len(prompt_ids))
            h = run_loops(worker, model.embed_input_ids(ids[s:e]), s, e, block_ids, range(4))
        logits = model.compute_logits(h[-1:])
        lp = torch.log_softmax(logits.float(), dim=-1)[0]
        token = int(lp.argmax())
        torch.cuda.synchronize()
    return {"token": token, "logprob": float(lp[token])}


def _ir_c_kernels(enable):
    """vLLM 的 IR 算子（RMSNorm、RoPE）在开着编译的引擎里优先级是 ["native"]：留给 inductor 去融合。
    半份的层不经编译、eager 调，native 实现是一串小 kernel（12/13 实测 1 行时每步多 5.2 ms）。
    这个上下文把它们临时换成 C kernel（"vllm_c"），出来以后恢复，不影响单卡模型编译好的路径。"""
    import contextlib

    import vllm.ir as ir

    stack = contextlib.ExitStack()
    if enable:
        for name in dir(ir.ops):
            op = getattr(ir.ops, name)
            if hasattr(op, "impls") and "vllm_c" in op.impls and hasattr(op, "set_priority"):
                stack.enter_context(op.set_priority(["vllm_c", "native"] if "native" in op.impls else ["vllm_c"]))
    return stack


def _coop_step(worker, token_tensor, positions, context, variant):
    """一个 decode 位置过 4 轮 × 24 个半份的层，返回 logits。variant: normal / no_down_reduce。"""
    import torch
    from vllm.forward_context import override_forward_context

    coop = worker._coop
    model = worker.model_runner.model
    inner = model.model
    reduce = coop["group"].device_communicator.all_reduce
    # 拆时间用的变体（t3_tp_diag.py）：no_reduce 两次求和都不做；no_attn 不调 attention（直接拿 q 当它的输出）；
    # no_mlp 不算 MLP；full16 用单卡模型自己的整份层（16 个 head，不求和）。
    parts = set(variant.split("+"))
    if "full16" in parts:
        h = model.embed_input_ids(token_tensor)
        with override_forward_context(context):
            for d in range(4):
                residual = None
                for layer in inner.layers:
                    h, residual = layer(positions, h, d, residual)
                h, _ = inner.norm(h, residual)
        return model.compute_logits(h[-1:])
    h = model.embed_input_ids(token_tensor)
    with override_forward_context(context):
        for d in range(4):
            residual = None
            for layer in coop["layers"]:
                if residual is None:
                    residual = h
                    h = layer.input_layernorm(h)
                else:
                    h, residual = layer.input_layernorm(h, residual)
                att = layer.self_attn
                qkv, _ = att.qkv_proj(h)
                q, k, v = qkv.split([att.q_size, att.kv_size, att.kv_size], dim=-1)
                q, k = att.rotary_emb(positions, q, k)
                o, _ = att.o_proj(q if "no_attn" in parts else att.attn[d](q, k, v))
                if "no_reduce" not in parts:
                    o = reduce(o)  # 第 1 次求和：o_proj 之后
                h = layer.input_layernorm_2(o)
                h, residual = layer.post_attention_layernorm(h, residual)
                if "no_mlp" in parts:
                    x = h
                else:
                    gate_up, _ = layer.mlp.gate_up_proj(h)
                    x, _ = layer.mlp.down_proj(layer.mlp.act_fn(gate_up))
                    if "no_down_reduce" not in parts and "no_reduce" not in parts:
                        x = reduce(x)  # 第 2 次求和：down_proj 之后
                h = layer.post_attention_layernorm_2(x)
            h, _ = inner.norm(h, residual)
    return model.compute_logits(h[-1:])


def rpc_tp_generate(worker, block_ids, prompt_len, first_token, num_tokens, variant):
    """TP 步 eager 跑 num_tokens 个 token（两边要同时调）。返回 token 和每步被选 token 的 log 概率。"""
    import torch
    from t2_relay import make_context

    coop = worker._coop
    device = worker.model_runner.device
    tokens, logprobs = [], []
    token = first_token
    coop["group"].tcp_store_group.barrier()
    with torch.inference_mode(), _ir_c_kernels(coop.get("c_kernels")):
        for t in range(num_tokens):
            pos = prompt_len + t
            positions = torch.tensor([pos], dtype=torch.int64, device=device)
            context, _ = make_context(
                worker, block_ids, positions, pos + 1, attn_groups=[[coop["attn_group"]]],
                slot_layers=coop["attn_names"], prefilling=False,
            )
            logits = _coop_step(worker, torch.tensor([token], dtype=torch.int64, device=device), positions, context, variant)
            lp = torch.log_softmax(logits.float(), dim=-1)[0]
            token = int(lp.argmax())
            tokens.append(token)
            logprobs.append(float(lp[token]))
        torch.cuda.synchronize()
    return {"tokens": tokens, "logprobs": logprobs}


def rpc_capture(worker, block_ids, pos, token):
    """先真算一步预热，再在合作组的 graph_capture() 里、用自己的图内存池录一张“1 行、整步 4 轮”的图。两边要同时调。"""
    import torch
    from t2_relay import make_context

    coop = worker._coop
    device = worker.model_runner.device
    group = coop["group"]
    positions = torch.tensor([pos], dtype=torch.int64, device=device)
    tok = torch.tensor([token], dtype=torch.int64, device=device)
    group.tcp_store_group.barrier()
    with torch.inference_mode(), _ir_c_kernels(coop.get("c_kernels")):
        context, _ = make_context(
            worker, block_ids, positions, pos + 1, attn_groups=[[coop["attn_group"]]],
            slot_layers=coop["attn_names"], prefilling=False,
        )
        eager = _coop_step(worker, tok, positions, context, "normal")
        torch.cuda.synchronize()
        # torch.cuda.graph 进去时会清一次缓存，所以先自己清一次，前后的 reserved 才可比
        torch.cuda.empty_cache()
        reserved0, allocated0 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
        graph = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        with group.graph_capture() as cap:
            with torch.cuda.graph(graph, pool=pool, stream=cap.stream):
                out = _coop_step(worker, tok, positions, context, "normal")
        torch.cuda.synchronize()
        reserved1, allocated1 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    coop.update(graph=graph, graph_out=out, graph_keep=(context, positions, tok, pool))
    return {
        "eager_token": int(eager.argmax()), "reserved_delta_bytes": reserved1 - reserved0,
        "allocated_delta_bytes": allocated1 - allocated0,
    }


def rpc_replay(worker, warm, timed):
    import statistics

    import torch

    coop = worker._coop
    coop["group"].tcp_store_group.barrier()
    events = []
    for _ in range(warm + timed):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        coop["graph"].replay()
        e.record()
        events.append((s, e))
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in events][warm:]
    return {
        "ms_median": statistics.median(ms), "ms_min": min(ms), "ms_max": max(ms), "ms_mean": sum(ms) / len(ms),
        "token_after_replay": int(coop["graph_out"].argmax()),
    }


def rpc_eager_time(worker, block_ids, pos, token, repeats):
    """不录图、eager 跑同一步 repeats 次的每步毫秒数（两边要同时调）。"""
    import statistics
    import time

    import torch
    from t2_relay import make_context

    coop = worker._coop
    device = worker.model_runner.device
    positions = torch.tensor([pos], dtype=torch.int64, device=device)
    tok = torch.tensor([token], dtype=torch.int64, device=device)
    coop["group"].tcp_store_group.barrier()
    ms = []
    with torch.inference_mode(), _ir_c_kernels(coop.get("c_kernels")):
        context, _ = make_context(
            worker, block_ids, positions, pos + 1, attn_groups=[[coop["attn_group"]]],
            slot_layers=coop["attn_names"], prefilling=False,
        )
        for _ in range(repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            _coop_step(worker, tok, positions, context, "normal")
            torch.cuda.synchronize()
            ms.append(1000 * (time.perf_counter() - t))
    return {"ms_median": statistics.median(ms[2:]), "ms_min": min(ms[2:])}


# ---------------------------------------------------------------- 主流程
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def both(units, fn, *per_unit_args):
    """两个单元同时发 RPC，等两边都回来。per_unit_args[i] 是第 i 个单元的参数元组。"""
    futures = [u.rpc(fn, *args, non_block=True) for u, args in zip(units, per_unit_args)]
    return [f.result()[0] for f in futures]


def borrow(unit, n):
    pool = unit.core.scheduler.kv_cache_manager.block_pool
    return [b.block_id for b in pool.get_new_blocks(n)]


def main():
    from coop_harness import TESTS, Unit, load_prompts
    from torch.distributed import TCPStore

    out_dir, what, reducer = sys.argv[1:4]
    rest = sys.argv[4:]
    c_kernels = "ck" in rest  # 半份的层里 IR 算子用 C kernel
    rest = [a for a in rest if a != "ck"]
    tag = rest[0] if rest else f"{what}_{reducer}" + ("_ck" if c_kernels else "")
    use_small = reducer == "small"
    result = {"what": what, "reducer": reducer, "c_kernels": c_kernels}
    long_prompts = load_prompts("Y")
    if what == "correct":
        dtype, kv, max_len = "float32", 16 << 30, 8192
        prompt = long_prompts[8]
    elif what == "correct_bf16":
        dtype, kv, max_len = "bfloat16", 16 << 30, 8192
        prompt = long_prompts[8]
    else:
        dtype, kv, max_len = "bfloat16", 16 << 30, 20000
        both_long = long_prompts[8] + long_prompts[9]
        prompt = (both_long * 3)[:16000]
    assert len(prompt) in (5000, 16000)
    result.update(dtype=dtype, prompt_tokens=len(prompt))
    A = Unit("A", 0, dtype, kv, max_model_len=max_len)
    B = Unit("B", 1, dtype, kv, max_model_len=max_len)
    units = [A, B]
    port = free_port()
    store = TCPStore("127.0.0.1", port, is_master=True, wait_for_workers=False, use_libuv=False)
    result["group"] = both(units, rpc_make_group, (0, port, use_small, c_kernels), (1, port, use_small, c_kernels))
    print("group:", result["group"], flush=True)
    result["layers"] = [A.rpc(rpc_build_layers, 0), B.rpc(rpc_build_layers, 1)]
    print("layers:", result["layers"], flush=True)
    need = -(-(len(prompt) + 64) // 64)
    blocks = [borrow(A, need), borrow(B, need)]
    t = time.perf_counter()
    first = both(units, rpc_prompt_kv, (prompt, blocks[0]), (prompt, blocks[1]))
    result["prompt_kv"] = {"first": first, "seconds": time.perf_counter() - t}
    print("prompt kv:", result["prompt_kv"], flush=True)
    assert first[0]["token"] == first[1]["token"]
    token0 = first[0]["token"]

    if what in ("correct", "correct_bf16"):
        def generate(variant):
            return both(units, rpc_tp_generate, (blocks[0], len(prompt), token0, 32, variant), (blocks[1], len(prompt), token0, 32, variant))

        if what == "correct":
            refs = {
                "vllm_single": json.load(open(os.path.join(TESTS, "out_ouro_long_vllm035_fp32_single.json")))["results"][8]["token_ids"][:33],
                "hf": json.load(open(os.path.join(TESTS, "out_ouro_long_hf_fp32.json")))["results"][8]["token_ids"][:33],
            }
        else:
            stock = {
                "stock_single": json.load(open(os.environ["COOP_REF_SINGLE"]))["results"][8],
                "stock_tp2": json.load(open(os.environ["COOP_REF_TP2"]))["results"][8],
            }
        out = generate("normal")
        mine = [token0] + out[0]["tokens"]
        if what == "correct":
            correct = {
                "tokens": mine, "A_equals_B": out[0]["tokens"] == out[1]["tokens"],
                "equals_vllm_single": mine == refs["vllm_single"], "equals_hf": mine == refs["hf"],
                "agree_vllm_single": sum(a == b for a, b in zip(mine, refs["vllm_single"])),
                "first_logprob_A": out[0]["logprobs"][:3],
            }
        else:
            correct = {"tokens": mine, "A_equals_B": out[0]["tokens"] == out[1]["tokens"], "first_logprob_A": out[0]["logprobs"][:3]}
            for name, ref in stock.items():
                theirs = ref["token_ids"][:33]
                first = next((j for j in range(33) if mine[j] != theirs[j]), 33)
                top = ref["top_logprobs"][first] if first < 33 else None
                correct[name] = {
                    "tokens_before_first_disagreement": first,
                    "reference_top2_gap_there": None if top is None else top[0][1] - top[1][1],
                    "reference_top2_there": None if top is None else [list(x) for x in top[:2]],
                    "my_token_there": None if first == 33 else mine[first],
                }
        # 负对照 1：去掉 down_proj 之后的求和
        n1 = generate("no_down_reduce")
        neg1 = [token0] + n1[0]["tokens"]
        correct["negative_1_tokens_same_as_normal"] = sum(a == b for a, b in zip(neg1, mine))
        correct["negative_1_flips"] = neg1 != mine
        # 负对照 2：B 也绑 head 0–7
        B.rpc(rpc_build_layers, 0)
        n2 = generate("normal")
        neg2 = [token0] + n2[0]["tokens"]
        correct["negative_2_tokens_same_as_normal"] = sum(a == b for a, b in zip(neg2, mine))
        correct["negative_2_flips"] = neg2 != mine
        correct["negative_2_A_equals_B"] = n2[0]["tokens"] == n2[1]["tokens"]
        # 绑回去再跑一遍，应和第一次相同（说明负对照没有留下影响）
        B.rpc(rpc_build_layers, 1)
        again = generate("normal")
        correct["repeat_after_negatives_equal"] = [token0] + again[0]["tokens"] == mine
        if what == "correct":
            correct["pass"] = bool(
                correct["equals_vllm_single"] and correct["equals_hf"] and correct["A_equals_B"]
                and correct["negative_1_flips"] and correct["negative_2_flips"]
            )
        else:
            near_tie = all(
                correct[name]["reference_top2_gap_there"] is None or correct[name]["reference_top2_gap_there"] <= 0.25 for name in stock
            )
            flips = correct["negative_1_tokens_same_as_normal"] < 17 and correct["negative_2_tokens_same_as_normal"] < 17
            correct["pass"] = bool(correct["A_equals_B"] and near_tie and flips)
        result["correct"] = correct
        print("correct:", json.dumps(correct), flush=True)
    else:
        pos = len(prompt)
        cap = both(units, rpc_capture, (blocks[0], pos, token0), (blocks[1], pos, token0))
        result["capture"] = cap
        print("capture:", cap, flush=True)
        runs = []
        for _ in range(3):
            runs.append(both(units, rpc_replay, (10, 64), (10, 64)))
        result["replay"] = runs
        print("replay:", runs, flush=True)
        result["eager"] = both(units, rpc_eager_time, (blocks[0], pos, token0, 12), (blocks[1], pos, token0, 12))
        print("eager:", result["eager"], flush=True)
    for u, ids in zip(units, blocks):
        pool = u.core.scheduler.kv_cache_manager.block_pool
        pool.free_blocks([pool.blocks[i] for i in ids])
    result["shutdown_seconds"] = [A.shutdown(), B.shutdown()]
    del store
    json.dump(result, open(os.path.join(out_dir, f"result_{tag}.json"), "w"), indent=1)
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
