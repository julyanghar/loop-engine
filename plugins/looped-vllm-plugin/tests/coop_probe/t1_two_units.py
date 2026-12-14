"""小测试 1 第 1 部分（两张卡）：一个进程里放两套原样的单卡单元，会不会互相干扰。

预言和通过标准（跑之前写下）：
  输出   H2（两个单元同进程）里 A 跑的 X、B 跑的 Y、B 跑的 Z，token 和每一步前 5 名的 log 概率，分别和
         H1（同样的 harness 只建一个单元）、R1（tests/gen_vllm.py，mp 执行器）、R0（tests/gen_vllm.py，默认执行器）
         的对应输出逐个相同。不同的话按 R0 对 R1（执行器类型）、R1 对 H1（harness 写法）、H1 对 H2（同进程有另一套）定位。
         负对照：A 的 X 输出对 Z 的参照必须不同（计划写的是对 Y 的参照，但 Y 的前 8 条 prompt 就是 X）；
         bfloat16 的输出对 float32 的参照必须不同。
  统计   每个单元每一步的“运行数 + 排队数”不超过它自己交的请求数；H2 里 A 的逐步统计序列和 H1 里 X 那一组逐步相同；
         结束时都是 0。
  日志   不出现：We must use the `spawn`、conflicting values、Duplicated timeseries、sending SIGTERM、died unexpectedly、
         Executor failed。
  清理   A.shutdown() 小于 1 秒；关掉 A 以后 B 的 Z 输出仍和参照相同；全部关完以后没有子进程、卡上没有 worker。
  阶段三 f2 进入 worker 的时刻早于 f1 的 GPU 事件完成的时刻（worker 主线程没被 f1 堵住）；f1 的结果约 50 ms 以后才回来。
  区分实验（VLLM_WORKER_MULTIPROC_METHOD=fork 只跑阶段二）：预言 A.shutdown() 要 5 秒以上，日志里有
         workers still running after grace period; sending SIGTERM。

用法：
  python t1_two_units.py h1 <输出目录> <float32|bfloat16> <X|Y|Z> <第几张可见卡>
  python t1_two_units.py h2 <输出目录> <float32|bfloat16> [标签] [--only-phase2]
  python t1_two_units.py check <输出目录> <float32|bfloat16>         （不用 GPU）
环境（进程启动前设好）：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡> VLLM_WORKER_MULTIPROC_METHOD=spawn
"""
import gc
import json
import multiprocessing
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

KEYS = {"X": [f"X-{i}" for i in range(8)], "Y": [f"Y-{i}" for i in range(10)], "Z": [f"Z-{i}" for i in range(4)]}
BAD_LOG_LINES = [
    "We must use the `spawn`", "conflicting values", "Duplicated timeseries", "sending SIGTERM",
    "died unexpectedly", "Executor failed",
]


def kv_bytes(dtype):
    # Y 那一组要约 149 块（5,000 和 3,300 token 两条长 prompt 加 8 条短的）；一块 bfloat16 是 48 MiB、float32 是 96 MiB。
    return (16 if dtype == "float32" else 8) << 30


def gpu_apps():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gpu_index_of_uuid():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout
    return {line.split(", ")[1].strip(): int(line.split(", ")[0]) for line in out.splitlines() if line.strip()}


def card_of_pid(pid):
    uuid_to_index = gpu_index_of_uuid()
    return [uuid_to_index.get(line.split(", ")[1]) for line in gpu_apps() if int(line.split(", ")[0]) == pid]


def add_set(unit, key):
    from coop_harness import default_sampling, load_prompts

    for name, ids in zip(KEYS[key], load_prompts(key)):
        unit.add(name, ids, default_sampling())


def dump_unit(unit, key):
    return {"results": unit.results_in_order(KEYS[key]), "stats": unit.stats, "steps": unit.steps}


def envs_cache_on():
    import vllm.envs as envs

    return bool(envs._is_envs_cache_enabled())


# ---------------------------------------------------------------- 在 worker 里跑的函数（阶段三）
def rpc_calibrate(worker):
    """这张卡上 torch.cuda._sleep 每毫秒多少个周期。"""
    import time

    import torch

    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    t = time.perf_counter()
    torch.cuda._sleep(20_000_000)
    torch.cuda.synchronize()
    return 20_000_000 / ((time.perf_counter() - t) * 1000)


def rpc_f1(worker, cycles):
    """让 GPU 空转 cycles 个周期，记一个 CUDA event，返回一个异步输出：等 event 完成再交结果。"""
    import time

    import torch
    from vllm.v1.outputs import AsyncModelRunnerOutput

    entered = time.time()
    torch.cuda._sleep(cycles)
    event = torch.cuda.Event()
    event.record()
    returned = time.time()

    class GpuDone(AsyncModelRunnerOutput):
        def get_output(self):
            event.synchronize()
            return {"f1_entered": entered, "f1_returned_from_call": returned, "f1_gpu_done": time.time()}

        def get_kv_connector_output(self):
            return None

    return GpuDone()


def rpc_f2(worker):
    import time

    return {"f2_entered": time.time()}


# ---------------------------------------------------------------- 模式
def mode_h1(out_dir, dtype, key, device_index, name=None):
    from coop_harness import Unit, run_until_done

    unit = Unit("H1", device_index, dtype, kv_bytes(dtype))
    add_set(unit, key)
    run_until_done([unit])
    result = dump_unit(unit, key)
    result.update(dtype=dtype, set=key, device_index=device_index, worker_card=card_of_pid(unit.worker_pid))
    result["shutdown_seconds"] = unit.shutdown()
    result["cache_root"] = unit.cache_root
    json.dump(result, open(os.path.join(out_dir, f"h1_{dtype}_{name or key}.json"), "w"))
    print("RESULT_WRITTEN", flush=True)


def mode_h2(out_dir, dtype, tag, only_phase2):
    from coop_harness import Unit, run_until_done

    result = {
        "dtype": dtype, "start_method_env": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", ""),
        "only_phase2": only_phase2, "apps_before": gpu_apps(),
    }
    # 依次建（不并行：两个单元的编译缓存目录相同）
    A = Unit("A", 0, dtype, kv_bytes(dtype))
    B = Unit("B", 1, dtype, kv_bytes(dtype))
    result["build_seconds"] = {"A": A.build_seconds, "B": B.build_seconds}
    result["worker_pid"] = {"A": A.worker_pid, "B": B.worker_pid}
    result["worker_card"] = {"A": card_of_pid(A.worker_pid), "B": card_of_pid(B.worker_pid)}
    result["async_scheduling"] = {"A": bool(A.cfg.scheduler_config.async_scheduling), "B": bool(B.cfg.scheduler_config.async_scheduling)}
    result["batch_queue_size"] = {"A": A.core.batch_queue_size, "B": B.core.batch_queue_size}
    result["mp_start_method"] = type(A.core.model_executor.workers[0].proc).__name__
    print("units:", result["worker_pid"], result["worker_card"], result["mp_start_method"], flush=True)

    if not only_phase2:
        # ---- 阶段三：worker 报“GPU 算完了”时，主线程有没有被堵住
        per_ms = A.rpc(rpc_calibrate)
        cycles = int(per_ms * 50)
        phase3 = {"cycles_per_ms": per_ms, "cycles": cycles, "trials": []}
        for _ in range(5):
            sent = time.time()
            f1 = A.rpc(rpc_f1, cycles, non_block=True)
            f2 = A.rpc(rpc_f2, non_block=True)
            polls = 0
            while not f1.poll():
                polls += 1
                time.sleep(0.0005)
            f1_seen = time.time()
            r1, r2 = f1.result()[0], f2.result()[0]
            phase3["trials"].append({
                "f1_result_seen_after_ms": 1000 * (f1_seen - sent),
                "f1_call_ms": 1000 * (r1["f1_returned_from_call"] - r1["f1_entered"]),
                "f1_gpu_ms": 1000 * (r1["f1_gpu_done"] - r1["f1_entered"]),
                "f2_entered_before_f1_gpu_done_ms": 1000 * (r1["f1_gpu_done"] - r2["f2_entered"]),
                "polls_false": polls,
            })
        phase3["pass"] = all(
            t["f2_entered_before_f1_gpu_done_ms"] > 10 and t["f1_result_seen_after_ms"] > 40 for t in phase3["trials"]
        )
        result["phase3"] = phase3
        print("phase3:", json.dumps(phase3), flush=True)

        # ---- 阶段一：A 跑 X，B 跑 Y，两个单元一起
        add_set(A, "X")
        add_set(B, "Y")
        t = time.perf_counter()
        run_until_done([A, B])
        result["phase1_seconds"] = time.perf_counter() - t
        result["A_X"] = dump_unit(A, "X")
        result["B_Y"] = dump_unit(B, "Y")
        print("phase1 done", result["phase1_seconds"], flush=True)

    # ---- 阶段二：B 跑 Z，走 10 步以后关掉 A，B 继续
    stats_before_z = len(B.stats)
    result["B_reset_prefix_cache"] = bool(B.core.reset_prefix_cache())
    add_set(B, "Z")
    for _ in range(10):
        if B.busy():
            B.step()
    import torch

    result["before_A_shutdown"] = {
        "gc_freeze_count": gc.get_freeze_count(), "envs_cache": envs_cache_on(), "harness_cuda_initialized": torch.cuda.is_initialized(),
    }
    result["A_shutdown_seconds"] = A.shutdown()
    result["after_A_shutdown"] = {
        "gc_freeze_count": gc.get_freeze_count(), "envs_cache": envs_cache_on(), "harness_cuda_initialized": torch.cuda.is_initialized(),
    }
    print("A.shutdown seconds:", result["A_shutdown_seconds"], flush=True)
    run_until_done([B])
    result["B_Z"] = {"results": B.results_in_order(KEYS["Z"]), "stats": B.stats[stats_before_z:], "steps": B.steps}
    result["apps_after_A_shutdown"] = gpu_apps()
    result["B_shutdown_seconds"] = B.shutdown()
    time.sleep(1.0)
    result["apps_after_all"] = gpu_apps()
    result["children_after_all"] = [p.pid for p in multiprocessing.active_children()]
    try:
        import psutil

        result["psutil_children_after_all"] = [(p.pid, p.name(), " ".join(p.cmdline())[-120:]) for p in psutil.Process().children(recursive=True)]
    except Exception as e:  # noqa: BLE001
        result["psutil_children_after_all"] = repr(e)
    name = f"h2_{dtype}" + (f"_{tag}" if tag else "") + ".json"
    json.dump(result, open(os.path.join(out_dir, name), "w"))
    print("RESULT_WRITTEN", flush=True)


def mode_check(out_dir, dtype):
    from coop_harness import same_outputs

    def load(name):
        path = os.path.join(out_dir, name)
        return json.load(open(path)) if os.path.exists(path) else None

    h2 = load(f"h2_{dtype}.json")
    other = "bfloat16" if dtype == "float32" else "float32"
    report = {"dtype": dtype}
    ok = True
    for key, part in (("X", "A_X"), ("Y", "B_Y"), ("Z", "B_Z")):
        mine = h2[part]["results"]
        row = {"tokens_returned": [len(r["token_ids"]) for r in mine]}
        for ref_name in ("h1", "h1_other_card", "r1", "r0"):
            # H2 里 X 在第 0 张卡、Y 和 Z 在第 1 张卡。同一张卡（同一份编译产物）上的 H1 才是“同进程有没有另一套”的对照；
            # h1_other_card 是另一张卡上的 H1，R0、R1 都在单卡进程里当 cuda:0 跑，它们和 H2 的差别还混着“编译产物不是同一份”。
            file = {
                ("h1", "Z"): f"h1_{dtype}_Zdev1.json", ("h1_other_card", "Z"): f"h1_{dtype}_Z.json",
                ("h1_other_card", "Y"): f"h1_{dtype}_Ydev0.json", ("h1_other_card", "X"): f"h1_{dtype}_Xdev1.json",
            }.get((ref_name, key), f"{ref_name}_{dtype}_{key}.json")
            if ref_name == "h1_other_card" and not os.path.exists(os.path.join(out_dir, file)):
                continue
            ref = load(file)
            if ref is None:
                row[ref_name] = "没有参照"
                ok = False
                continue
            tok, total, lp_same, worst = same_outputs(ref["results"], mine)
            row[ref_name] = {"tokens": f"{tok}/{total}", "logprob_steps_identical": f"{lp_same}/{tok}", "max_abs_dlogprob": worst}
            if ref_name == "h1":
                ok = ok and tok == total and lp_same == tok
            else:
                row[ref_name]["bitwise"] = tok == total and lp_same == tok
        # 参照之间：定位用
        for a, b in (("r0", "r1"), ("r1", "h1")):
            ra, rb = load(f"{a}_{dtype}_{key}.json"), load(f"{b}_{dtype}_{key}.json")
            if ra and rb:
                tok, total, lp_same, worst = same_outputs(ra["results"], rb["results"])
                row[f"{a}_vs_{b}"] = {"tokens": f"{tok}/{total}", "logprob_steps_identical": f"{lp_same}/{tok}", "max_abs_dlogprob": worst}
        report[key] = row
    # 负对照
    neg = {}
    # 计划写的是“A 的输出对 Y 的参照”，但 Y 的前 8 条 prompt 就是 X 的 8 条，比不出差别；改成对 Z 的参照（4 条别的 prompt）。
    ref_z = load(f"h1_{dtype}_Z.json")
    tok, total, lp_same, _ = same_outputs(ref_z["results"], h2["A_X"]["results"][:4])
    neg["A_X_vs_Z_reference"] = {"tokens": f"{tok}/{total}", "flips": tok < total}
    ref_other = load(f"h1_{other}_X.json")
    if ref_other is not None:
        tok, total, lp_same, _ = same_outputs(ref_other["results"], h2["A_X"]["results"])
        neg["A_X_vs_other_dtype_reference"] = {"tokens": f"{tok}/{total}", "logprob_steps_identical": f"{lp_same}/{tok}", "flips": lp_same < total}
    report["negative_controls"] = neg
    ok = ok and all(v["flips"] for v in neg.values())
    # 统计
    h1x = load(f"h1_{dtype}_X.json")
    stats = {}
    for part, n in (("A_X", 8), ("B_Y", 10), ("B_Z", 4)):
        seq = h2[part]["stats"]
        stats[part] = {
            "steps_with_stats": len(seq),
            "max_running_plus_waiting": max((s[0] + s[1] for s in seq), default=0),
            "within_own_requests": all(s[0] + s[1] <= n for s in seq),
            "ends_at_zero": bool(seq) and seq[-1][0] == 0 and seq[-1][1] == 0,
        }
    stats["A_X_sequence_equals_H1_X"] = h2["A_X"]["stats"] == h1x["stats"]
    report["stats"] = stats
    ok = ok and all(v["within_own_requests"] and v["ends_at_zero"] for k, v in stats.items() if isinstance(v, dict))
    ok = ok and stats["A_X_sequence_equals_H1_X"]
    # 日志
    log_path = os.path.join(out_dir, f"run_h2_{dtype}.log")
    log = open(log_path, errors="replace").read() if os.path.exists(log_path) else ""
    report["bad_log_lines"] = {s: log.count(s) for s in BAD_LOG_LINES}
    ok = ok and not any(report["bad_log_lines"].values())
    # 清理和阶段三
    report["A_shutdown_seconds"] = h2["A_shutdown_seconds"]
    report["B_shutdown_seconds"] = h2["B_shutdown_seconds"]
    report["worker_card"] = h2["worker_card"]
    report["before_after_A_shutdown"] = [h2["before_A_shutdown"], h2["after_A_shutdown"]]
    report["children_after_all"] = h2["children_after_all"]
    report["psutil_children_after_all"] = h2["psutil_children_after_all"]
    pids = {str(p) for p in h2["worker_pid"].values()}
    report["workers_left_on_cards"] = [line for line in h2["apps_after_all"] if line.split(", ")[0] in pids]
    report["phase3"] = h2.get("phase3")
    ok = ok and h2["A_shutdown_seconds"] < 1.0 and not report["children_after_all"] and not report["workers_left_on_cards"]
    ok = ok and bool(h2.get("phase3", {}).get("pass"))
    report["pass"] = bool(ok)
    json.dump(report, open(os.path.join(out_dir, f"check_{dtype}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    mode, out_dir, dtype = sys.argv[1:4]
    if mode == "h1":
        mode_h1(out_dir, dtype, sys.argv[4], int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)
    elif mode == "h2":
        rest = sys.argv[4:]
        only2 = "--only-phase2" in rest
        tags = [a for a in rest if not a.startswith("--")]
        mode_h2(out_dir, dtype, tags[0] if tags else "", only2)
    elif mode == "check":
        mode_check(out_dir, dtype)
