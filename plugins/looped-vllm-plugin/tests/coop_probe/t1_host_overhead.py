"""小测试 1 第 2 部分（两张卡）：一个引擎线程替两个单卡单元做事，主机够不够。

跑法（每种一个新进程；每个负载先跑一遍预热，只记第二遍）：
  A1  一个单元，原样的 step_fn 循环（单个原样引擎，mp 执行器）。
  C   两个单元一个进程，不阻塞循环：把 step_with_batch_queue 拆成“能排就排”和“最早一步 poll() 为真才取”两半，
      对每个单元按“排、取”轮流调；两个单元都没有进展时 os.sched_yield()。
  D   两个独立的进程各跑 A1，同时用两张卡（两个进程等同一个开始信号）。
  B   两个单元一个进程，但轮流调会阻塞的原样 step_fn。只用在负载 2，当 P4 的正对照（看到 P4 的结果以后补的）。
负载（bfloat16，max_tokens=256，不 detokenize，关前缀缓存，KV 定死 32 GiB）：
  1   每个单元 b 条短 prompt 同时交，b = 1、8、32、128，齐步 decode 256 步；每步时间 = 总墙钟时间 ÷ 256。
  2   队头阻塞：单元 A 交一条 16,000 token 的 prompt，同时单元 B 有 8 条在 decode；记 A 做 prefill 期间 B 每一步的时间。
      对照是 B 单独跑同样的 8 条（跑法 A1，放在 B 那张卡上）。
  3   正对照：hf_overrides={"total_ut_steps": 1}（每个 token 只跑 1 轮，一步很短，主机压力最大），b = 128。

跑之前写下的预言和判定：
  P1  b ≤ 32 时，C 里每个单元的每步时间和 D 里对应单元相差不超过 3%（分母是 D 的每步时间）。
  P2  b = 128 时，C 的引擎线程忙碌比例 = 两个单元 schedule、入队（execute_model、sample_tokens）、取结果、
      update_from_output 的时间之和 ÷ 墙钟时间，不超过 50%（估计约 30%）。
  P3  正对照：1 轮、b = 128 时 C 比 D 慢 3% 以上。这里也测不出差别的话，说明量法不灵敏，要先查清楚再下结论。
      （12/13 跑出来 C 和 D 一样快：这时引擎线程也只忙 27%，两个单元的主机活碰不上。于是加了 P3b。）
  P3b 加强的正对照（看到 P3 的结果以后补的，预言写在跑之前）：COOP_INJECT_HOST_MS=A:8，每处理完单元 A 的一步让引擎线程
      再空转 8 ms。C 里单元 B 的每步时间应该比 D 里的 B 慢 3% 以上（D 里 A、B 各有各的引擎线程，B 不受影响）。
  P4  负载 2 里，C 跑法下单元 B 在 A 做 prefill 期间每步时间的 p90，和 B 单独跑同样负载时的 p90 相差不超过 10%
      （分母是单独跑的 p90）。
      正对照（跑法 B）：预言 A 做 prefill 期间 B 的步明显变慢或者一步也走不成；翻不了说明这个量法查不出队头阻塞。

计时不改 vLLM 的文件：给每个单元的实例属性套计时包装（scheduler.schedule、scheduler.update_from_output、
model_executor.execute_model、model_executor.sample_tokens），取结果在不阻塞循环里是 poll() 返回 True 之后的那一段。
每项同时记 perf_counter_ns 和 thread_time_ns。

用法：python t1_host_overhead.py <输出目录> <标签> <A1|C|D|B> <load 1|2|3|2ref> <第几张可见卡（A1、D 用；C 用两张）> [等开始信号的文件]
环境：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡> VLLM_WORKER_MULTIPROC_METHOD=spawn
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KV = 32 << 30
MAX_TOKENS = 256


class Timers:
    """给一个单元的四个入口套计时：累计墙钟和本线程 CPU 时间（纳秒）、调用次数。"""

    def __init__(self, unit):
        self.t = {}
        core = unit.core
        self.wrap(core.scheduler, "schedule")
        self.wrap(core.scheduler, "update_from_output")
        self.wrap(core.model_executor, "execute_model")
        self.wrap(core.model_executor, "sample_tokens")

    def wrap(self, obj, name):
        fn = getattr(obj, name)
        rec = self.t[name] = [0, 0, 0]

        def timed(*args, **kwargs):
            w, c = time.perf_counter_ns(), time.thread_time_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                rec[0] += time.perf_counter_ns() - w
                rec[1] += time.thread_time_ns() - c
                rec[2] += 1

        setattr(obj, name, timed)

    def add(self, name, wall_ns, cpu_ns):
        rec = self.t.setdefault(name, [0, 0, 0])
        rec[0] += wall_ns
        rec[1] += cpu_ns
        rec[2] += 1

    def reset(self):
        for rec in self.t.values():
            rec[0] = rec[1] = rec[2] = 0

    def snapshot(self):
        return {k: {"wall_ms": v[0] / 1e6, "cpu_ms": v[1] / 1e6, "calls": v[2]} for k, v in self.t.items()}


def sampling():
    from vllm import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, detokenize=False)


def short_prompts(b):
    from coop_harness import load_prompts

    base = load_prompts("X")
    return [base[i % len(base)] for i in range(b)]


def long_prompt():
    from coop_harness import load_prompts

    y = load_prompts("Y")
    return ((y[8] + y[9]) * 3)[:16000]


# ---------------------------------------------------------------- 两种循环
def inject_host_ms(unit_name):
    """正对照用：COOP_INJECT_HOST_MS=A:8 表示每处理完单元 A 的一步，引擎线程再空转 8 ms（模拟更重的主机活）。"""
    spec = os.environ.get("COOP_INJECT_HOST_MS", "")
    if not spec:
        return
    name, ms = spec.split(":")
    if name == unit_name:
        end = time.perf_counter() + float(ms) / 1000
        while time.perf_counter() < end:
            pass


def loop_stock(units, marks):
    """原样循环：轮流调 step_fn（会阻塞在最早一步的结果上）。marks[u.name] 记每次拿到新 token 的时刻。"""
    while any(u.busy() for u in units):
        for u in units:
            if u.busy():
                before = sum(len(r["token_ids"]) for r in u.results.values())
                u.step()
                inject_host_ms(u.name)
                if sum(len(r["token_ids"]) for r in u.results.values()) > before:
                    marks[u.name].append(time.perf_counter())


def try_schedule(u):
    """step_with_batch_queue 的前一半：批队列没满、有东西可排，就排一步并把 execute_model、sample_tokens 发出去（不等）。"""
    core = u.core
    bq = core.batch_queue
    if len(bq) >= core.batch_queue_size or core.deferred_step is not None or not core.scheduler.should_schedule():
        return False
    so = core.scheduler.schedule(core._should_throttle_prefills())
    exec_future = core.model_executor.execute_model(so, non_block=True)
    executed = so.total_num_scheduled_tokens > 0
    if executed:
        core.num_executed_steps += 1
        assert not so.pending_structured_output_tokens
        future = core.model_executor.sample_tokens(core.scheduler.get_grammar_bitmask(so), non_block=True)
    else:
        future = exec_future
    bq.appendleft((future, so, exec_future))
    return True


def try_collect(u, timers):
    """后一半：最早一步的结果到了才取，然后 update_from_output。没到就返回 False，不等。"""
    core = u.core
    bq = core.batch_queue
    if not bq:
        return False
    future, so, exec_future = bq[-1]
    if not future.poll():
        return False
    w, c = time.perf_counter_ns(), time.thread_time_ns()
    bq.pop()
    model_output = future.result()
    timers.add("fetch_result", time.perf_counter_ns() - w, time.thread_time_ns() - c)
    if model_output is None:
        exec_future.result()
        raise RuntimeError("unexpected error")
    core._process_aborts_queue()
    outs = core.scheduler.update_from_output(so, model_output)
    u.steps += 1
    u.collect(outs)
    inject_host_ms(u.name)
    return True


def loop_nonblocking(units, timers, marks):
    idle_yields = 0
    while any(u.busy() for u in units):
        progressed = False
        for u in units:
            if not u.busy():
                continue
            if try_schedule(u):
                progressed = True
            before = sum(len(r["token_ids"]) for r in u.results.values())
            if try_collect(u, timers[u.name]):
                progressed = True
                if sum(len(r["token_ids"]) for r in u.results.values()) > before:
                    marks[u.name].append(time.perf_counter())
        if not progressed:
            idle_yields += 1
            os.sched_yield()
    return idle_yields


# ---------------------------------------------------------------- 一次测量
def measure(units, timers, loop, submit):
    """submit(units) 交请求；跑到全部结束；返回每个单元的墙钟时间、主机时间分项、拿到 token 的时刻。"""
    for u in units:
        u.results.clear()
        u.external.clear()
        u.stats.clear()
    for t in timers.values():
        t.reset()
    marks = {u.name: [] for u in units}
    submit(units)
    cpu0 = time.process_time_ns()
    thread0 = time.thread_time_ns()
    start = time.perf_counter()
    extra = loop(units, marks)
    end = time.perf_counter()
    out = {
        "wall_seconds": end - start, "start": start,
        "main_thread_cpu_ms": (time.thread_time_ns() - thread0) / 1e6,
        "process_cpu_ms": (time.process_time_ns() - cpu0) / 1e6,
        "idle_yields": extra,
        "units": {},
    }
    for u in units:
        m = marks[u.name]
        tokens = sum(len(r["token_ids"]) for r in u.results.values())
        out["units"][u.name] = {
            "requests": len(u.results), "tokens": tokens,
            "done_after_seconds": (m[-1] - start) if m else None,
            "token_marks": [x - start for x in m],
            "host": timers[u.name].snapshot(),
        }
    return out


def per_step_ms(unit_result):
    return 1000 * unit_result["done_after_seconds"] / MAX_TOKENS


def main():
    from coop_harness import Unit

    out_dir, tag, mode, load = sys.argv[1:5]
    dev = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    go_file = sys.argv[6] if len(sys.argv) > 6 else None
    extra = {"enable_prefix_caching": False}
    max_len = 8192
    if load == "3":
        extra["hf_overrides"] = {"total_ut_steps": 1}
    if load in ("2", "2ref"):
        max_len = 20000
    if mode in ("C", "B"):  # B：两个单元一个进程，但轮流调原样的 step_fn（会阻塞），当负载 2 的正对照
        units = [Unit("A", 0, "bfloat16", KV, max_model_len=max_len, **extra), Unit("B", 1, "bfloat16", KV, max_model_len=max_len, **extra)]
    else:
        units = [Unit("AB"[dev], dev, "bfloat16", KV, max_model_len=max_len, **extra)]
    timers = {u.name: Timers(u) for u in units}
    result = {
        "mode": mode, "load": load, "dev": dev, "pid": os.getpid(),
        "async_scheduling": bool(units[0].cfg.scheduler_config.async_scheduling),
        "batch_queue_size": units[0].core.batch_queue_size,
        "worker_pids": [u.worker_pid for u in units], "runs": [],
    }

    if mode == "C":
        loop = lambda us, marks: loop_nonblocking(us, timers, marks)  # noqa: E731
    else:
        loop = lambda us, marks: loop_stock(us, marks)  # noqa: E731

    def submit_short(b):
        def go(us):
            for u in us:
                for i, ids in enumerate(short_prompts(b)):
                    u.add(f"{u.name}-{i}", ids, sampling())
        return go

    def submit_load2(us):
        for u in us:
            if u.name == "A" and load == "2":
                u.add("A-long", long_prompt(), sampling())
            else:
                for i, ids in enumerate(short_prompts(8)):
                    u.add(f"{u.name}-{i}", ids, sampling())

    if load in ("1", "3"):
        plans = [(f"b{b}", submit_short(b)) for b in ((1, 8, 32, 128) if load == "1" else (128,))]
    else:
        plans = [("hol", submit_load2)]
    # 预热一遍
    for name, submit in plans:
        measure(units, timers, loop, submit)
    # 等开始信号（跑法 D 的两个进程靠它同时开始）
    if go_file:
        open(go_file + f".ready{dev}", "w").write("ready")
        while not os.path.exists(go_file):
            time.sleep(0.01)
    for name, submit in plans:
        r = measure(units, timers, loop, submit)
        r["plan"] = name
        if load in ("1", "3"):
            for uname, ur in r["units"].items():
                ur["ms_per_step"] = per_step_ms(ur)
                ur.pop("token_marks")
        result["runs"].append(r)
        print(name, {k: v.get("ms_per_step", v.get("done_after_seconds")) for k, v in r["units"].items()}, flush=True)
    result["shutdown_seconds"] = [u.shutdown() for u in units]
    json.dump(result, open(os.path.join(out_dir, f"result_{tag}.json"), "w"))
    print("RESULT_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
