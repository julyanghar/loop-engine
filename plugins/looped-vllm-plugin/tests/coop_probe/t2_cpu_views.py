"""小测试 2 第 0 部分（不用卡）：一半 head 的 KV 视图，和半份权重的切法。

0a. 用 vLLM 0.35.0 自己的 compute_layout_strides / create_kv_cache_views，在 CPU 上的 int8 缓冲里建
    Ouro-1.4B 那种 KV（每个模块 16 个 KV head、head_size 128、一块 64 个 token、bfloat16），4 个模块、6 块，
    默认排列 LBNHC 和 LBHNC 各一次。检查：
      1. 按（模块，块，head，token，元素）写进去的值，从 narrow(1, 0, 8) 和 narrow(1, 8, 8) 两个半 head 视图读回来逐个相同；
      2. 往半 head 视图里写，原始缓冲里变了的字节正好是按步长算出来的那些，别的字节一个没动；
      3. 两种排列下半 head 视图的 stride、is_contiguous；LBHNC 下每个（模块，块）的前 8 个 head 是连续的 256 KiB；
      4. 第 i 个模块第 b 块的起点 = 缓冲起点 + (i * 块数 + b) * 512 KiB。
0b. 从 Ouro-1.4B 的权重里读第 0 层，用 float64 手写这一层，比“整层”和“两份各算、在 o_proj 之后和 down_proj
    之后各相加一次”。负对照：漏掉 o_proj 之后那次相加，结果必须不同。

用法：CUDA_VISIBLE_DEVICES= python t2_cpu_views.py <Ouro-1.4B 目录> <结果 json>
"""
import json
import sys

import torch

KIB = 1024


def part_0a():
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheTensor, compute_layout_strides, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    modules, blocks, heads, block_size, head_size = 4, 6, 16, 64, 128
    spec = AttentionSpec(block_size=block_size, num_kv_heads=heads, head_size=head_size, dtype=torch.bfloat16)
    page = spec.page_size_bytes  # 一个模块一块
    out = {"page_bytes": page, "layouts": {}}
    assert page == 512 * KIB, page
    for layout in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC):
        res = {}
        size = modules * blocks * page
        raw = torch.zeros(size, dtype=torch.int8)
        strides = compute_layout_strides(spec, blocks, modules, layout)  # 字节步长，逻辑轴 [L, B, H, N, C]
        layer_stride, block_stride, head_stride, token_stride, c_stride = strides
        tensor = KVCacheTensor(size=size, layers=[f"m{i}" for i in range(modules)], layer_stride=layer_stride, block_stride=block_stride)
        views = create_kv_cache_views(raw, spec, blocks, layout, tensor)
        res["byte_strides_LBHNC_axes"] = list(strides)
        res["view_shape"] = list(views[0].shape)
        assert list(views[0].shape) == [blocks, heads, block_size, 2 * head_size]

        # 1. 写互不相同的值（bfloat16 位型当 int16 写；值 = 逻辑下标的线性编号乘一个奇数再取低 16 位，相邻格子都不同）
        width = 2 * head_size
        per_module = blocks * heads * block_size * width
        expected = []
        for i, view in enumerate(views):
            index = torch.arange(per_module, dtype=torch.int64) + i * per_module
            value = ((index * 40503) % 65536 - 32768).to(torch.int16).view(blocks, heads, block_size, width)
            view.view(torch.int16).copy_(value)
            expected.append(value)
        read_ok = True
        for i, view in enumerate(views):
            for h0 in (0, 8):
                half = view.narrow(1, h0, 8)
                read_ok &= torch.equal(half.view(torch.int16), expected[i][:, h0:h0 + 8])
        res["half_views_read_back_equal"] = bool(read_ok)

        # 2. 往一个半 head 视图里写，查原始缓冲里哪些字节变了
        before = raw.clone()
        i, h0 = 2, 8
        half = views[i].narrow(1, h0, 8)
        half.view(torch.int16).add_(1)  # 每个 int16 加 1：低字节必变
        changed = (raw != before).nonzero().flatten()
        # 按步长算这半边每个 int16 的低字节地址
        b = torch.arange(blocks).view(-1, 1, 1, 1)
        h = (torch.arange(8) + h0).view(1, -1, 1, 1)
        n = torch.arange(block_size).view(1, 1, -1, 1)
        c = (torch.arange(width) * 2).view(1, 1, 1, -1)  # 元素是 2 字节
        low = (i * layer_stride + b * block_stride + h * head_stride + n * token_stride + c * c_stride).flatten()
        owned = torch.zeros(size, dtype=torch.bool)
        owned[low] = True
        owned[low + 1] = True
        res["write_touches_only_own_bytes"] = bool(owned[changed].all())
        res["write_changes_every_low_byte"] = bool((raw[low] != before[low]).all())
        res["own_bytes"] = int(owned.sum())
        assert int(owned.sum()) == blocks * 8 * block_size * width * 2

        # 3. 半 head 视图的 stride、是否连续；每个（模块，块）前 8 个 head 是不是一段连续的 256 KiB
        half0 = views[0].narrow(1, 0, 8)
        res["half_view_stride_elements"] = list(half0.stride())
        res["half_view_is_contiguous"] = bool(half0.is_contiguous())
        res["one_block_half_is_contiguous"] = bool(half0[0].is_contiguous())
        base = raw.data_ptr()
        runs = []
        for i, view in enumerate(views):
            for blk in range(blocks):
                piece = view[blk].narrow(0, 0, 8)  # [8, N, C]
                start = piece.data_ptr() - base
                # 这一片实际占的地址范围：最后一个元素的地址 + 2
                last = piece[-1, -1, -1:].data_ptr() - base + 2
                runs.append((start, last - start, piece.is_contiguous()))
        res["half_block_span_bytes"] = sorted({r[1] for r in runs})
        res["half_block_all_contiguous"] = all(r[2] for r in runs)
        res["half_block_is_256KiB_run"] = all(r[1] == 256 * KIB and r[2] for r in runs)

        # 4. 第 i 个模块第 b 块的起点
        starts_ok = all(
            views[i][blk].data_ptr() - base == (i * blocks + blk) * page for i in range(modules) for blk in range(blocks)
        )
        res["block_start_is_i_B_plus_b_times_page"] = bool(starts_ok)
        out["layouts"][layout.name] = res
    return out


def part_0b(model_dir):
    from safetensors import safe_open

    names = {
        "q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight",
        "o": "self_attn.o_proj.weight", "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
        "down": "mlp.down_proj.weight", "n1": "input_layernorm.weight", "n1b": "input_layernorm_2.weight",
        "n2": "post_attention_layernorm.weight", "n2b": "post_attention_layernorm_2.weight",
    }
    with safe_open(f"{model_dir}/model.safetensors", "pt") as f:
        w = {key: f.get_tensor(f"model.layers.0.{name}").to(torch.float64) for key, name in names.items()}
    cfg = json.load(open(f"{model_dir}/config.json"))
    hidden, heads, eps, theta = cfg["hidden_size"], cfg["num_attention_heads"], cfg["rms_norm_eps"], cfg["rope_theta"]
    head_dim = hidden // heads
    inter = cfg["intermediate_size"]
    tokens = 32
    torch.manual_seed(0)
    x0 = torch.randn(tokens, hidden, dtype=torch.float64)
    position = torch.arange(tokens, dtype=torch.float64)

    def norm(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight

    def rope(x):  # x: [T, H, head_dim]，前一半和后一半配对旋转
        freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angle = position[:, None] * freq[None, :]
        cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def attention(x, rows):  # 只算 rows 这一段的 head（q、k、v 的行，o 的列），返回 o_proj 之后的值
        num = (rows.stop - rows.start) // head_dim
        q = rope((x @ w["q"][rows].T).view(tokens, num, head_dim))
        k = rope((x @ w["k"][rows].T).view(tokens, num, head_dim))
        v = (x @ w["v"][rows].T).view(tokens, num, head_dim)
        score = torch.einsum("thd,shd->hts", q, k) * head_dim**-0.5
        score = score.masked_fill(torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), 1), float("-inf"))
        out = torch.einsum("hts,shd->thd", score.softmax(-1), v).reshape(tokens, num * head_dim)
        return out @ w["o"][:, rows].T

    def mlp(x, rows):
        act = torch.nn.functional.silu(x @ w["gate"][rows].T) * (x @ w["up"][rows].T)
        return act @ w["down"][:, rows].T

    def layer(attn_parts, mlp_parts, sum_after_o=True):
        """attn_parts / mlp_parts：每一份算哪一段。整层就是各只有一份、覆盖全部。"""
        residual = x0
        x = norm(x0, w["n1"])
        partial = [attention(x, rows) for rows in attn_parts]
        if sum_after_o:
            a = norm(sum(partial), w["n1b"])
            residual = a + residual
            x = norm(residual, w["n2"])
            m = sum(mlp(x, rows) for rows in mlp_parts)
        else:
            # 负对照：每一份拿自己那一半的 attention 输出往下算，只在 down_proj 之后相加
            m = 0
            for part, rows in zip(partial, mlp_parts):
                a = norm(part, w["n1b"])
                r = a + residual
                m = m + mlp(norm(r, w["n2"]), rows)
            residual = norm(sum(partial), w["n1b"]) + residual
        return norm(m, w["n2b"]), residual

    whole = layer([slice(0, hidden)], [slice(0, inter)])
    half_q, half_m = hidden // 2, inter // 2
    attn_parts = [slice(0, half_q), slice(half_q, hidden)]
    mlp_parts = [slice(0, half_m), slice(half_m, inter)]
    split = layer(attn_parts, mlp_parts)
    wrong = layer(attn_parts, mlp_parts, sum_after_o=False)
    return {
        "tokens": tokens,
        "rows_per_half": {"q_k_v_o": half_q, "gate_up_down": half_m},
        "max_abs_error_hidden": float((whole[0] - split[0]).abs().max()),
        "max_abs_error_residual": float((whole[1] - split[1]).abs().max()),
        "hidden_abs_max": float(whole[0].abs().max()),
        "negative_control_max_abs_error_hidden": float((whole[0] - wrong[0]).abs().max()),
    }


if __name__ == "__main__":
    model_dir, out_json = sys.argv[1:3]
    result = {"0a": part_0a(), "0b": part_0b(model_dir)}
    a_ok = all(
        r["half_views_read_back_equal"] and r["write_touches_only_own_bytes"] and r["write_changes_every_low_byte"]
        and r["block_start_is_i_B_plus_b_times_page"]
        for r in result["0a"]["layouts"].values()
    ) and result["0a"]["layouts"]["LBHNC"]["half_block_is_256KiB_run"]
    b = result["0b"]
    b_ok = max(b["max_abs_error_hidden"], b["max_abs_error_residual"]) < 1e-10 and b["negative_control_max_abs_error_hidden"] > 1e-3
    result["pass_0a"], result["pass_0b"] = bool(a_ok), bool(b_ok)
    json.dump(result, open(out_json, "w"), indent=1)
    print(json.dumps(result, indent=1))
