"""小测试 3 第 1 部分（两张卡）：KV 池能不能跨进程共享；一半 head 怎么拷最快。

两个单元（A 在第 0 张可见卡，B 在第 1 张），各一个 worker 进程，两个 worker 都看得见两张卡。

共享：A 的 worker 把整块 KV 缓冲用 CUDA IPC 导出（torch.multiprocessing.reductions.reduce_tensor），B 的 worker 导入
（rebuild_cuda_tensor），读回 A 事先写在三处（偏移 0、1 MiB、末尾前 1 MiB）的已知字节。
  预言：单元按默认起（KV 按需扩，extensible 开着）时导出失败或读到的不对；给了 kv_cache_memory_bytes（关掉）时三处逐字节相同。

拷贝（只在关掉 extensible 那次做）：A 的池里随机挑 250 个块当“R 在 A 上的块”，B 的池里随机挑 250 个当“R 在 B 上的块”，
A 那些块先填随机数。模拟设计 7.4 节“B 从 A 拉第 1、2 轮的 head 8–15”（48 个模块 × 250 块 × 256 KiB = 3.15 GB）：
  m1  逐段 copy_：每个（模块，块）的后一半 head 一段。只在 LBHNC 排列下每段才是连续的 256 KiB（12,000 段）。
  m2  A 在本卡把一批块要发的 head 收拢到中转区（32 块一批，384 MiB）→ B 一次 copy_ 拉走 → B 在本卡散开。
  m3  vllm._custom_ops.swap_blocks_batch，指针表里放 A 的 IPC 地址（能不能用就是这一项要回答的）。
      LBHNC 下拷一半 head（256 KiB 一段）；默认排列下一半 head 不连续，改拷整页当能不能用的检查。
  m4  整页拉（模式 A 用的）：第 3、4 轮全部 head，每段 512 KiB，12,000 段，6.29 GB。
每种方法：拷之前把 B 的目标区清零，拷完逐字节和 A 的源比；跑 3 次取中位数。为了只量拷贝，每个 RPC 返回前
torch.cuda.synchronize()，这不代表正式做法。
通过标准（跑之前写下）：内容相同才算能用；3.15 GB 的方法和“按每秒 24.6 GiB 算的约 0.12 s”比，超过 2 倍（0.24 s）的不用。
负对照：把 B 的块号表打乱一位再比，必须报不相同。

用法：python t3_ipc_copy.py <输出目录> <标签> <ext|fixed>
环境：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡> VLLM_WORKER_MULTIPROC_METHOD=spawn [VLLM_KV_CACHE_LAYOUT=LBHNC]
"""
import json
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LAYERS, LOOPS, NBLK, HALF = 24, 4, 250, 8


# ---------------------------------------------------------------- worker 里跑的函数
def rpc_info(worker):
    runner = worker.model_runner
    some = next(iter(runner.kv_caches_by_layer.values()))
    return {
        "num_blocks": runner.kv_cache_config.num_blocks,
        "extensible_kv": runner.extensible_kv_cache is not None,
        "layout": worker.vllm_config.cache_config.get_resolved_kv_cache_layout().name,
        "view_shape": list(some.shape), "view_stride": list(some.stride()), "dtype": str(some.dtype),
        "storage_bytes": some.untyped_storage().nbytes(), "device": str(some.device),
        "kv_layers": len(runner.kv_caches_by_layer),
    }


def rpc_export_kv(worker):
    """把整块 KV 缓冲导出。先在三处写已知字节。"""
    import torch
    from torch.multiprocessing.reductions import reduce_tensor

    runner = worker.model_runner
    views = runner.kv_caches_by_layer
    some = next(iter(views.values()))
    out = {"meta": {
        name: {"offset": v.storage_offset(), "shape": list(v.shape), "stride": list(v.stride())} for name, v in views.items()
    }}
    try:
        storage = some.untyped_storage()
        whole = torch.empty(0, dtype=torch.int8, device=some.device).set_(storage, 0, (storage.nbytes(),), (1,))
        marks = {}
        for off in (0, 1 << 20, whole.numel() - (1 << 20)):
            pattern = (torch.arange(64, device=whole.device) * 3 + off % 101).to(torch.int8)
            whole[off : off + 64] = pattern
            marks[off] = pattern.cpu().tolist()
        torch.cuda.synchronize()
        _, args = reduce_tensor(whole)
        worker._coop_exported = whole
        out.update(ok=True, args=args, marks=marks, nbytes=whole.numel(), device_index=some.device.index)
    except Exception as e:  # noqa: BLE001
        import traceback

        out.update(ok=False, error=repr(e)[:500], trace=traceback.format_exc()[-1200:])
    return out


def rpc_import_kv(worker, args, marks, meta, src_device_index):
    """导入对方的 KV 缓冲，读回三处字节；再按对方每个模块的偏移、形状、步长建视图。"""
    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    my = worker.device
    out = {}
    try:
        # 先做一次小的跨卡拷贝（第 9 篇踩过的坑：不先建好两张卡的上下文，后面的拷贝会出错）
        torch.empty(1, device=my).copy_(torch.ones(1, device=f"cuda:{src_device_index}"))
        args = list(args)
        args[6] = src_device_index
        alias = rebuild_cuda_tensor(*args)
        read = {off: alias[off : off + 64].cpu().tolist() for off in marks}
        out["match"] = {int(off): read[off] == marks[off] for off in marks}
        out["alias_device"] = str(alias.device)
        some = next(iter(worker.model_runner.kv_caches_by_layer.values()))
        peer = {}
        for name, m in meta.items():
            peer[name] = torch.empty(0, dtype=some.dtype, device=alias.device).set_(
                alias.untyped_storage(), m["offset"], tuple(m["shape"]), tuple(m["stride"])
            )
        worker._coop_peer_alias = alias
        worker._coop_peer_views = peer
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        import traceback

        out.update(ok=False, error=repr(e)[:500], trace=traceback.format_exc()[-1200:])
    return out


def rpc_fill_random(worker, block_ids):
    """A：把这些块在全部 96 个模块里填上随机数（每个模块一个种子）。"""
    import torch

    views = worker.model_runner.kv_caches_by_layer
    dev = worker.device
    ids = torch.tensor(block_ids, dtype=torch.int64, device=dev)
    total = 0.0
    for name, view in views.items():
        g = torch.Generator(device=dev).manual_seed(int(name.split(".")[2]) + 1)
        data = torch.randn((len(block_ids),) + tuple(view.shape[1:]), generator=g, device=dev, dtype=torch.float32).to(view.dtype)
        view[ids] = data
        total += float(data.float().abs().sum())
    torch.cuda.synchronize()
    return total


def _names(loops):
    return [f"model.layers.{24 * d + l}.self_attn.attn" for d in loops for l in range(24)]


def rpc_zero(worker, block_ids, loops):
    import torch

    views = worker.model_runner.kv_caches_by_layer
    ids = torch.tensor(block_ids, dtype=torch.int64, device=worker.device)
    for name in _names(loops):
        views[name][ids] = 0
    torch.cuda.synchronize()
    return True


def rpc_compare(worker, ida, idb, loops, h0, h1):
    """B：自己的目标区和 A 的源区逐字节比（经导入的别名读 A）。返回 (相同的模块数, 模块数, 源区绝对值之和)。"""
    import torch

    mine = worker.model_runner.kv_caches_by_layer
    peer = worker._coop_peer_views
    a = torch.tensor(ida, dtype=torch.int64, device=next(iter(peer.values())).device)
    b = torch.tensor(idb, dtype=torch.int64, device=worker.device)
    same = 0
    mass = 0.0
    names = _names(loops)
    for name in names:
        src = peer[name][a][:, h0:h1].to(worker.device)
        dst = mine[name][b][:, h0:h1]
        same += bool(torch.equal(src, dst))
        mass += float(src.float().abs().sum())
    return same, len(names), mass


def rpc_copy_segments(worker, ida, idb, loops, h0, h1):
    """m1 / m4：逐段 copy_。每个（模块，块）一段：自己的视图[块, h0:h1] ← 对方的视图[块, h0:h1]。"""
    import time

    import torch

    mine = worker.model_runner.kv_caches_by_layer
    peer = worker._coop_peer_views
    names = _names(loops)
    seg_contiguous = bool(mine[names[0]][idb[0]].narrow(0, h0, h1 - h0).is_contiguous())
    torch.cuda.synchronize()
    t = time.perf_counter()
    for name in names:
        dst_view, src_view = mine[name], peer[name]
        for x, y in zip(ida, idb):
            dst_view[y].narrow(0, h0, h1 - h0).copy_(src_view[x].narrow(0, h0, h1 - h0))
    submit = time.perf_counter() - t
    torch.cuda.synchronize()
    return {"seconds": time.perf_counter() - t, "submit_seconds": submit, "segments": len(names) * len(ida), "segment_contiguous": seg_contiguous}


def rpc_copy_bytes(worker, ida, idb, loops, h0, h1):
    """按字节区间拷：自己和对方的 KV 缓冲各看成一维 int8，每段一次 copy_。只在这一段在内存里连续时能用
    （整页总是连续；一半 head 只在 LBHNC 下连续）。"""
    import time

    import torch

    mine = worker.model_runner.kv_caches_by_layer
    peer = worker._coop_peer_views
    names = _names(loops)
    some = next(iter(mine.values()))
    storage = some.untyped_storage()
    mine_flat = torch.empty(0, dtype=torch.int8, device=some.device).set_(storage, 0, (storage.nbytes(),), (1,))
    peer_flat = worker._coop_peer_alias
    base_mine, base_peer = mine_flat.data_ptr(), peer_flat.data_ptr()
    whole_page = h1 - h0 == some.shape[1]
    ranges = []
    for name in names:
        dst_view, src_view = mine[name], peer[name]
        for x, y in zip(ida, idb):
            sv = src_view[x].narrow(0, h0, h1 - h0)
            dv = dst_view[y].narrow(0, h0, h1 - h0)
            if not whole_page and not (sv.is_contiguous() and dv.is_contiguous()):
                return {"ok": False, "error": "这一段在内存里不连续，不能按字节区间拷"}
            n = sv.numel() * sv.element_size()
            ranges.append((sv.data_ptr() - base_peer, dv.data_ptr() - base_mine, n))
    torch.cuda.synchronize()
    t = time.perf_counter()
    for so, do, n in ranges:
        mine_flat[do : do + n].copy_(peer_flat[so : so + n])
    submit = time.perf_counter() - t
    torch.cuda.synchronize()
    return {"ok": True, "seconds": time.perf_counter() - t, "submit_seconds": submit, "segments": len(ranges), "bytes": int(sum(r[2] for r in ranges))}


def rpc_swap_batch(worker, ida, idb, loops, h0, h1):
    """m3：swap_blocks_batch，源指针指向对方 KV 缓冲在本进程里的 IPC 映射。"""
    import time

    import torch
    from vllm import _custom_ops as ops

    mine = worker.model_runner.kv_caches_by_layer
    peer = worker._coop_peer_views
    names = _names(loops)
    src, dst, sizes = [], [], []
    for name in names:
        dst_view, src_view = mine[name], peer[name]
        for x, y in zip(ida, idb):
            s = src_view[x].narrow(0, h0, h1 - h0)
            d = dst_view[y].narrow(0, h0, h1 - h0)
            whole_page = h1 - h0 == src_view.shape[1]  # 一整页在内存里总是连续的一段（逻辑视图可能转过轴）
            if not whole_page and not (s.is_contiguous() and d.is_contiguous()):
                return {"ok": False, "error": "这一段在内存里不连续，不能用一对指针表示"}
            src.append(s.data_ptr())
            dst.append(d.data_ptr())
            sizes.append(s.numel() * s.element_size())
    try:
        src_t, dst_t, size_t = (torch.tensor(v, dtype=torch.int64) for v in (src, dst, sizes))
        torch.cuda.synchronize()
        t = time.perf_counter()
        ops.swap_blocks_batch(src_t, dst_t, size_t)
        submit = time.perf_counter() - t
        torch.cuda.synchronize()
        for i in range(2):
            torch.cuda.synchronize(i)
        return {"ok": True, "seconds": time.perf_counter() - t, "submit_seconds": submit, "segments": len(src), "bytes": int(sum(sizes))}
    except Exception as e:  # noqa: BLE001
        import traceback

        return {"ok": False, "error": repr(e)[:500], "trace": traceback.format_exc()[-1200:]}


def rpc_stage_alloc(worker, chunk_blocks, half):
    """A：分一块中转区并导出（m2）。形状 [48 个模块, chunk_blocks 块, half 个 head, 块内 token, 2 × head 维]。"""
    import torch
    from torch.multiprocessing.reductions import reduce_tensor

    some = next(iter(worker.model_runner.kv_caches_by_layer.values()))
    stage = torch.empty((48, chunk_blocks, half) + tuple(some.shape[2:]), dtype=some.dtype, device=worker.device)
    if not hasattr(worker, "_coop_stages"):
        worker._coop_stages = {}
    worker._coop_stages[half] = stage
    worker._coop_stage = stage
    _, args = reduce_tensor(stage)
    return {"args": args, "bytes": stage.numel() * stage.element_size(), "device_index": stage.device.index}


def rpc_stage_import(worker, args, src_device_index):
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    args = list(args)
    args[6] = src_device_index
    alias = rebuild_cuda_tensor(*args)
    if not hasattr(worker, "_coop_stage_aliases"):
        worker._coop_stage_aliases = {}
    worker._coop_stage_aliases[alias.shape[2]] = alias
    worker._coop_stage_alias = alias
    return str(alias.device)


def rpc_stage_gather(worker, block_ids, loops, h0, h1):
    """A：把这一批块要发的 head 收拢进中转区。"""
    import time

    import torch

    views = worker.model_runner.kv_caches_by_layer
    stage = worker._coop_stages[h1 - h0]
    ids = torch.tensor(block_ids, dtype=torch.int64, device=worker.device)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for m, name in enumerate(_names(loops)):
        stage[m, : len(block_ids)] = views[name][ids][:, h0:h1]
    torch.cuda.synchronize()
    return time.perf_counter() - t


def rpc_stage_pull(worker, block_ids, loops, h0, h1):
    """B：一次 copy_ 把中转区拉过来，再散进自己的块。返回 (拉的秒数, 散开的秒数)。"""
    import time

    import torch

    views = worker.model_runner.kv_caches_by_layer
    alias = worker._coop_stage_aliases[h1 - h0]
    ids = torch.tensor(block_ids, dtype=torch.int64, device=worker.device)
    torch.cuda.synchronize()
    t = time.perf_counter()
    local = alias.to(worker.device)
    torch.cuda.synchronize()
    pull = time.perf_counter() - t
    t = time.perf_counter()
    for m, name in enumerate(_names(loops)):
        views[name][ids, h0:h1] = local[m, : len(block_ids)]
    torch.cuda.synchronize()
    return pull, time.perf_counter() - t


# ---------------------------------------------------------------- 主流程
def median3(fn):
    runs = [fn() for _ in range(3)]
    return runs


def main():
    from coop_harness import Unit

    out_dir, tag, kind = sys.argv[1:4]
    kv = None if kind == "ext" else (16 << 30)
    result = {"tag": tag, "kind": kind, "layout_env": os.environ.get("VLLM_KV_CACHE_LAYOUT", "")}
    A = Unit("A", 0, "bfloat16", kv)
    B = Unit("B", 1, "bfloat16", kv)
    result["A"], result["B"] = A.rpc(rpc_info), B.rpc(rpc_info)
    print("units:", result["A"], result["B"], flush=True)

    # ---- 共享
    exp = A.rpc(rpc_export_kv)
    share = {"export_ok": exp["ok"], "export_error": exp.get("error"), "export_trace": exp.get("trace")}
    if exp["ok"]:
        imp = B.rpc(rpc_import_kv, exp["args"], exp["marks"], exp["meta"], exp["device_index"])
        share.update(import_ok=imp["ok"], import_error=imp.get("error"), import_trace=imp.get("trace"),
                     match=imp.get("match"), alias_device=imp.get("alias_device"), nbytes=exp["nbytes"])
    share["works"] = bool(exp["ok"] and share.get("import_ok") and all(share["match"].values()))
    result["share"] = share
    print("share:", json.dumps({k: v for k, v in share.items() if "trace" not in k}), flush=True)

    # ---- 拷贝
    if kind == "fixed" and share["works"]:
        lbhnc = result["A"]["layout"] == "LBHNC"
        rng = random.Random(0)
        ida = rng.sample(range(1, result["A"]["num_blocks"]), NBLK)
        idb = rng.sample(range(1, result["B"]["num_blocks"]), NBLK)
        result["fill_abs_sum"] = A.rpc(rpc_fill_random, ida)
        copy = {}

        def check(loops, h0, h1, ids_b=None):
            same, total, mass = B.rpc(rpc_compare, ida, ids_b or idb, loops, h0, h1)
            return {"modules_identical": f"{same}/{total}", "ok": same == total, "source_abs_sum": mass}

        def timed(name, loops, h0, h1, run):
            rows = []
            for _ in range(3):
                B.rpc(rpc_zero, idb, loops)
                r = run()
                r["check"] = check(loops, h0, h1)
                rows.append(r)
            ok_rows = [r for r in rows if r.get("ok", True) and "seconds" in r]
            entry = {"runs": rows}
            if ok_rows:
                entry["seconds_median"] = statistics.median(r["seconds"] for r in ok_rows)
                entry["content_identical"] = all(r["check"]["ok"] for r in ok_rows)
            copy[name] = entry
            print(name, json.dumps({k: v for k, v in entry.items() if k != "runs"}), flush=True)

        # 负对照：清零以后不拷就比，必须不相同；拷对以后把块号表错开一位比，也必须不相同
        B.rpc(rpc_zero, idb, (0, 1, 2, 3))
        copy["negative_zero_vs_source"] = check((0, 1), HALF, 16)
        def stage_method(loops, h0, h1, st):
            def run():
                gather = pull = scatter = 0.0
                for i in range(0, NBLK, 32):
                    gather += A.rpc(rpc_stage_gather, ida[i : i + 32], loops, h0, h1)
                    p, sc = B.rpc(rpc_stage_pull, idb[i : i + 32], loops, h0, h1)
                    pull += p
                    scatter += sc
                return {"seconds": gather + pull + scatter, "gather_seconds": gather, "pull_seconds": pull, "scatter_seconds": scatter, "stage_bytes": st["bytes"]}
            return run

        # 一半 head（第 1、2 轮的 head 8–15，3.15 GB）
        name1 = "m1_logical_half_heads" + ("" if lbhnc else "_strided")
        timed(name1, (0, 1), HALF, 16, lambda: B.rpc(rpc_copy_segments, ida, idb, (0, 1), HALF, 16))
        timed("m1b_bytes_half_heads", (0, 1), HALF, 16, lambda: B.rpc(rpc_copy_bytes, ida, idb, (0, 1), HALF, 16))
        timed("m3_swap_batch_half_heads", (0, 1), HALF, 16, lambda: B.rpc(rpc_swap_batch, ida, idb, (0, 1), HALF, 16))
        st_half = A.rpc(rpc_stage_alloc, 32, HALF)
        B.rpc(rpc_stage_import, st_half["args"], st_half["device_index"])
        timed("m2_gather_pull_scatter_half_heads", (0, 1), HALF, 16, stage_method((0, 1), HALF, 16, st_half))
        # 整页（第 3、4 轮全部 head，6.29 GB）
        timed("m4_logical_whole_pages", (2, 3), 0, 16, lambda: B.rpc(rpc_copy_segments, ida, idb, (2, 3), 0, 16))
        timed("m4b_bytes_whole_pages", (2, 3), 0, 16, lambda: B.rpc(rpc_copy_bytes, ida, idb, (2, 3), 0, 16))
        timed("m3_swap_batch_whole_pages", (2, 3), 0, 16, lambda: B.rpc(rpc_swap_batch, ida, idb, (2, 3), 0, 16))
        st_whole = A.rpc(rpc_stage_alloc, 32, 16)
        B.rpc(rpc_stage_import, st_whole["args"], st_whole["device_index"])
        timed("m4c_gather_pull_scatter_whole_pages", (2, 3), 0, 16, stage_method((2, 3), 0, 16, st_whole))
        # 负对照：块号表错开一位
        shifted = idb[1:] + idb[:1]
        copy["negative_shifted_block_table"] = check((2, 3), 0, 16, shifted)
        result["copy"] = copy
    result["A_shutdown_seconds"] = A.shutdown()
    result["B_shutdown_seconds"] = B.shutdown()
    json.dump(result, open(os.path.join(out_dir, f"result_{tag}.json"), "w"), indent=1, default=str)
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
