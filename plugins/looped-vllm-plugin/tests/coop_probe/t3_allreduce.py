"""小测试 3 第 2 部分（两张卡，不建 vLLM 引擎）：合作组的求和能不能和原样 TP=2 的一样快。

两个 spawn 出来的进程，进程 r 用 cuda:r。每种实现录一张 CUDA Graph，图里对同一个输入连做 192 次 all-reduce
（Ouro-1.4B 一个 token 4 轮 × 24 层 × 每层 2 次 = 192 次）；预热 10 次、重放 50 次，用 CUDA event 计时，
每次 all-reduce 的微秒数 = 一次重放的中位数 ÷ 192。输入 x = randn(n, 2048)，bfloat16，n 取 1、8、32、128。
每种实现都核对结果等于两边 x 之和。

  模式 A（原样做法当基准）：两边 torch.distributed.init_process_group(gloo)，默认组当 CPU 组；
      vLLM 的 CustomAllreduce(group, device) 和 PyNcclCommunicator(group, device)。
  模式 B（合作做法）：不建共同的 torch 分布式世界，0 号进程开一个 TCPStore。
      B1  StatelessGroupCoordinator(group_name="tp")：预言在 CustomAllreduce 的构造里抛异常（设计 6.4 节的推断）；
      B2  group_name="coop"：只有 PyNccl；
      B3  自写的小类 CoopAllreduce（coop_allreduce.py）挂到 coop 组的 device_communicator.ca_comm 上。
  先到的卡空转：1 号进程每次重放前先让自己的 GPU 空转 5 ms 或 15 ms，看 0 号进程一次重放的时间是不是多出约同样多。

通过标准（跑之前写下）：n = 1 时，B3 每次 all-reduce 比 A 的 CustomAllreduce 慢不超过 2.4 µs
（= 原样 TP=2 每个 token 15.69 ms × 3% ÷ 192 次）。只用 PyNccl（B2）超出而 B3 不超出，小类就必须做。
负对照：把 1 号进程的输入换成别的数，核对必须报不相等（证明核对查得出错）。

用法：python t3_allreduce.py <输出目录>
环境：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡>
"""
import json
import multiprocessing as mp
import os
import socket
import statistics
import sys
import time
import traceback
from contextlib import nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
N_LIST = (1, 8, 32, 128)
REDUCES = 192
WARM, TIMED = 10, 50


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_inputs(n, device, salt=0):
    import torch

    xs = []
    for r in range(2):
        g = torch.Generator(device="cpu").manual_seed(1000 + r + salt * (r == 1))
        xs.append(torch.randn(n, 2048, generator=g).to(device=device, dtype=torch.bfloat16))
    return xs


def bench(rank, label, n, reduce_fn, capture, barrier, delay_cycles=0, salt=0):
    """录一张图（REDUCES 次 all-reduce），两边对齐以后重放，返回这一边的计时和核对结果。"""
    import torch

    device = torch.device(f"cuda:{rank}")
    xs = make_inputs(n, device, salt)
    x = xs[rank]
    expect = make_inputs(n, device)[0] + make_inputs(n, device)[1]  # 没加 salt 的两边之和
    graph = torch.cuda.CUDAGraph()
    with capture() as cap:
        # GroupCoordinator.graph_capture() 给一条录图用的流；别的 capture 不给，torch 自己开一条。
        with torch.cuda.graph(graph, stream=getattr(cap, "stream", None)):
            y = x + 0  # 图里分配的输入缓冲（录图时 custom all-reduce 直接用它，录完登记它的 IPC 句柄）
            out = None
            for _ in range(REDUCES):
                out = reduce_fn(y)
    barrier()
    events = []
    for _ in range(WARM + TIMED):
        if delay_cycles and rank == 1:
            torch.cuda._sleep(delay_cycles)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in events][WARM:]
    result = {
        "label": label, "n": n, "rank": rank,
        "replay_ms_median": statistics.median(ms), "replay_ms_min": min(ms), "replay_ms_max": max(ms),
        "us_per_allreduce": 1000 * statistics.median(ms) / REDUCES,
        "equal_to_sum": bool(torch.equal(out, expect)),
        "max_abs_diff": float((out.float() - expect.float()).abs().max()),
    }
    barrier()
    del graph
    return result


def cycles_per_ms():
    import torch

    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    t = time.perf_counter()
    torch.cuda._sleep(20_000_000)
    torch.cuda.synchronize()
    return 20_000_000 / ((time.perf_counter() - t) * 1000)


def run_suite(rank, name, reduce_fn, capture, barrier, per_ms, out):
    """一种实现的全部测量：四档行数、对端晚到 5 / 15 ms、负对照。"""
    for n in N_LIST:
        out.append(bench(rank, name, n, reduce_fn, capture, barrier))
    for delay in (5, 15):
        r = bench(rank, f"{name}+peer_late_{delay}ms", 1, reduce_fn, capture, barrier, delay_cycles=int(per_ms * delay))
        out.append(r)
    r = bench(rank, f"{name}+negative_control", 1, reduce_fn, capture, barrier, salt=7)
    r["flips"] = not r["equal_to_sum"]
    out.append(r)


def rank_main(mode, rank, port, queue):
    try:
        import torch

        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        per_ms = cycles_per_ms()
        out = []
        info = {"rank": rank, "mode": mode, "cycles_per_ms": per_ms, "gpu": torch.cuda.get_device_name(rank)}
        if mode == "A":
            import torch.distributed as dist
            from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

            dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank)
            group = dist.group.WORLD
            barrier = lambda: dist.barrier(group)  # noqa: E731
            ca = CustomAllreduce(group=group, device=device)
            info["stock_ca_disabled"] = bool(ca.disabled)
            info["stock_ca_fully_connected"] = bool(getattr(ca, "fully_connected", False))
            nccl = PyNcclCommunicator(group=group, device=device)
            info["nccl_disabled"] = bool(nccl.disabled)
            if not ca.disabled:
                run_suite(rank, "A_stock_custom_allreduce", ca.custom_all_reduce, ca.capture, barrier, per_ms, out)
            run_suite(rank, "A_stock_pynccl", lambda y: nccl.all_reduce(y), nullcontext, barrier, per_ms, out)
        else:
            from torch.distributed import TCPStore
            from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator

            sys.path.insert(0, HERE)
            from coop_allreduce import CoopAllreduce

            store = TCPStore("127.0.0.1", port, is_master=(rank == 0), wait_for_workers=False, use_libuv=False)

            def make_group(name):
                return StatelessGroupCoordinator(
                    group_ranks=[[0, 1]], local_rank=rank, torch_distributed_backend="nccl",
                    use_device_communicator=True, coord_store=store, group_name=name,
                    global_rank=rank, global_world_size=2,
                )

            # B1：名字叫 tp 的无状态组
            try:
                tp_group = make_group("tp")
                comm = tp_group.device_communicator
                info["B1"] = {
                    "raised": False,
                    "ca_comm": None if comm.ca_comm is None else type(comm.ca_comm).__name__,
                    "ca_disabled": None if comm.ca_comm is None else bool(comm.ca_comm.disabled),
                }
                if comm.ca_comm is not None and not comm.ca_comm.disabled:
                    barrier = tp_group.tcp_store_group.barrier
                    run_suite(rank, "B1_stateless_tp_stock_custom_allreduce", comm.all_reduce, tp_group.graph_capture, barrier, per_ms, out)
            except Exception as e:  # noqa: BLE001
                info["B1"] = {"raised": True, "type": type(e).__name__, "message": str(e)[:400], "where": traceback.format_exc()[-1500:]}
            # B2：coop 组，只有 PyNccl
            group = make_group("coop")
            comm = group.device_communicator
            barrier = group.tcp_store_group.barrier
            info["B2"] = {
                "unique_name": group.unique_name,
                "ca_comm": None if comm.ca_comm is None else type(comm.ca_comm).__name__,
                "pynccl_disabled": bool(comm.pynccl_comm.disabled),
            }
            run_suite(rank, "B2_coop_pynccl", comm.all_reduce, group.graph_capture, barrier, per_ms, out)
            # B3：小类挂到 coop 组上
            from vllm.platforms import current_platform

            phys = [current_platform.visible_device_id_to_physical_device_id(i) for i in range(2)]
            fully = bool(current_platform.is_fully_connected(phys))
            peer_ok = bool(torch.cuda.can_device_access_peer(rank, 1 - rank))
            small = CoopAllreduce(group.tcp_store_group, device, fully_connected=fully)
            comm.ca_comm = small
            info["B3"] = {"fully_connected": fully, "can_device_access_peer": peer_ok, "physical_ids": phys}
            run_suite(rank, "B3_coop_small_class", comm.all_reduce, group.graph_capture, barrier, per_ms, out)
        queue.put({"info": info, "results": out})
    except Exception as e:  # noqa: BLE001
        queue.put({"info": {"rank": rank, "mode": mode, "fatal": repr(e), "trace": traceback.format_exc()[-3000:]}, "results": []})


def run_mode(mode):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=rank_main, args=(mode, r, port, queue)) for r in range(2)]
    for p in procs:
        p.start()
    got = []
    deadline = time.time() + 1200
    while len(got) < 2 and time.time() < deadline:
        try:
            got.append(queue.get(timeout=5))
        except Exception:  # noqa: BLE001
            if not any(p.is_alive() for p in procs) and queue.empty():
                break
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    return got


if __name__ == "__main__":
    out_dir = sys.argv[1]
    modes = sys.argv[2:] or ["A", "B"]
    result = {}
    for mode in modes:
        result[mode] = run_mode(mode)
        json.dump(result, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
        print("mode", mode, "done:", [g["info"] for g in result[mode]], flush=True)
    print("RESULT_WRITTEN", flush=True)
