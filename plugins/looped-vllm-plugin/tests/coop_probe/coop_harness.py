"""第 8 步小测试共用的 harness：一个 Python 进程里放几套原样的 vLLM 单卡单元。

一个“单元”= 一个 EngineCore（调度器、KV 块池都在本进程）加一个 MultiprocExecutor（它起一个 worker 进程，
worker 进程里是原样的 GPU worker：整份权重、自己的 KV 池）。本进程不碰 torch.cuda。
加请求的两步和 LLMEngine.add_request 一样；推进一步和 InprocClient.get_output 一样（step_fn 加 post_step）。

用法见 t1_two_units.py。要求环境变量在进程启动前设好：
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡> VLLM_WORKER_MULTIPROC_METHOD=spawn
"""
import json
import os
import time

M_DEFAULT = "/data/yilin/huggingface/local-models/Ouro-1.4B"
TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_FILES = {"X": "prompts_ouro.json", "Y": "prompts_ouro_long.json", "Z": "prompts_ouro_repeat.json"}


def load_prompts(key):
    return json.load(open(os.path.join(TESTS, PROMPT_FILES[key])))["prompt_token_ids"]


def default_sampling(max_tokens=64, logprobs=5, **kw):
    from vllm import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=logprobs, ignore_eos=True, **kw)


class Unit:
    """一套单卡单元。device_index 是 CUDA_VISIBLE_DEVICES 里的第几张卡。"""

    def __init__(self, name, device_index, dtype, kv_bytes=None, model=M_DEFAULT, max_model_len=8192, **extra):
        from vllm.engine.arg_utils import EngineArgs
        from vllm.renderers import renderer_from_config
        from vllm.v1.engine.core import EngineCore
        from vllm.v1.engine.input_processor import InputProcessor
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        args = dict(
            model=model, trust_remote_code=True, dtype=dtype, max_model_len=max_model_len, seed=0,
            device_ids=[device_index], distributed_executor_backend="mp",
        )
        if kv_bytes:
            args["kv_cache_memory_bytes"] = kv_bytes
        if os.environ.get("COOP_ATTN_BACKEND"):  # 例如 FLASHINFER；不设就是引擎默认
            args["attention_backend"] = os.environ["COOP_ATTN_BACKEND"]
        args.update(extra)
        self.name = name
        self.device_index = device_index
        # 用 LLM 类的那套默认值（usage_context=LLM_CLASS），和 tests/gen_vllm.py 的参照一致：
        # 不给的话是服务端默认，每步预算 2,048 个 token、图录到 256 行；LLM 类是 8,192 和 512。
        # 编译的形状范围不同，bfloat16 下输出就不逐位相同（12/13 第一轮：R1 对 H1 只有 425/512 个 token 相同）。
        # COOP_USAGE=server 时用服务端默认。
        from vllm.usage.usage_lib import UsageContext

        usage = UsageContext.ENGINE_CONTEXT if os.environ.get("COOP_USAGE") == "server" else UsageContext.LLM_CLASS
        self.cfg = EngineArgs(**args).create_engine_config(usage_context=usage)
        # 编译缓存按卡分开（12/13 实测）：vLLM 的 AOT 编译缓存目录是 <根>/torch_aot_compile/<配置哈希>/rank_<rank>_<dp>/，
        # 两个单元的 rank 都是 0，所以共用一份；而编译出来的代码里写死了设备号（torch.cuda._DeviceGuard(0)）。
        # 第二张卡上的单元读到给 cuda:0 编的那份，发 kernel 时报 "CUDA driver error: invalid argument"。
        # worker 进程启动时继承这里的 os.environ，所以给不在第 0 张卡上的单元换一个缓存根目录。
        # COOP_SHARED_COMPILE_CACHE=1 时不换（用来重现这个错）。
        base = os.environ.get("COOP_CACHE_ROOT_BASE") or os.path.expanduser("~/.cache/vllm")
        os.environ.setdefault("COOP_CACHE_ROOT_BASE", base)
        if device_index != 0 and os.environ.get("COOP_SHARED_COMPILE_CACHE") != "1":
            os.environ["VLLM_CACHE_ROOT"] = f"{base}-coop-dev{device_index}"
        else:
            os.environ["VLLM_CACHE_ROOT"] = base
        self.cache_root = os.environ["VLLM_CACHE_ROOT"]
        # 第一个 EngineCore 建完会打开 vllm.envs 的缓存。用 fork 起 worker 时，子进程连这份缓存一起继承，
        # 读到的还是旧的 VLLM_CACHE_ROOT（12/13 的 fork 区分实验第一次就是这样失败的）；先关掉，EngineCore 建完会再打开。
        import vllm.envs as envs

        envs.disable_envs_cache()
        t = time.perf_counter()
        self.core = EngineCore(self.cfg, MultiprocExecutor, collect_stats=True)
        self.build_seconds = time.perf_counter() - t
        self.ip = InputProcessor(self.cfg, renderer_from_config(self.cfg))
        self.worker_pid = self.core.model_executor.workers[0].proc.pid
        self.external = {}  # 内部请求 id -> 我们起的名字
        self.pending = set()  # 还没结束的内部请求 id
        self.results = {}  # 名字 -> {"token_ids", "logprob_ids", "logprobs", "finish"}
        self.stats = []  # 每次带统计的输出：(运行数, 排队数, kv_cache_usage)
        self.steps = 0  # step_fn 调用次数
        self.alive = True

    # ---- 请求
    def add(self, key, prompt_token_ids, sampling_params):
        ecr = self.ip.process_inputs(
            key, {"prompt_token_ids": prompt_token_ids}, sampling_params,
            supported_tasks=self.core.get_supported_tasks(),
        )
        self.ip.assign_request_id(ecr)
        self.core.add_request(*self.core.preprocess_add_request(ecr))
        self.external[ecr.request_id] = key
        self.pending.add(ecr.request_id)
        self.results[key] = {"token_ids": [], "logprob_ids": [], "logprobs": [], "finish": None}

    def busy(self):
        return bool(self.pending) or self.core.scheduler.has_requests() or bool(self.core.batch_queue)

    # ---- 推进
    def step(self):
        """原样的一步：InprocClient.get_output 的写法。"""
        outs, ran = self.core.step_fn()
        self.core.post_step(ran)
        self.steps += 1
        self.collect(outs)
        return ran

    def collect(self, outs):
        if not outs:
            return
        eco = outs.get(0)
        if eco is None:
            return
        for o in eco.outputs:
            key = self.external.get(o.request_id)
            if key is None:
                continue
            r = self.results[key]
            r["token_ids"].extend(int(t) for t in o.new_token_ids)
            if o.new_logprobs is not None:
                r["logprob_ids"].extend(o.new_logprobs.logprob_token_ids.tolist())
                r["logprobs"].extend(o.new_logprobs.logprobs.tolist())
            if o.finish_reason is not None:
                r["finish"] = str(o.finish_reason)
                self.pending.discard(o.request_id)
        s = eco.scheduler_stats
        if s is not None:
            self.stats.append((int(s.num_running_reqs), int(s.num_waiting_reqs), float(s.kv_cache_usage)))

    def rpc(self, fn, *args, non_block=False, **kwargs):
        """在 worker 进程里跑 fn(worker, *args, **kwargs)。返回值是每个 worker 一项的列表（这里只有一个 worker）。"""
        out = self.core.model_executor.collective_rpc(fn, args=args, kwargs=kwargs, non_block=non_block)
        return out if non_block else out[0]

    def shutdown(self):
        t = time.perf_counter()
        self.core.shutdown()
        self.alive = False
        return time.perf_counter() - t

    def results_in_order(self, keys):
        return [self.results[k] for k in keys]


def run_until_done(units):
    """轮流对每个单元调原样的 step_fn，直到都没活。"""
    while any(u.alive and u.busy() for u in units):
        for u in units:
            if u.alive and u.busy():
                u.step()


def top_dict(ids_row, lps_row):
    """一步的（被选 token，前 5 名）整理成 {token: log 概率}。"""
    return {int(t): float(p) for t, p in zip(ids_row, lps_row)}


def same_outputs(a, b):
    """两组结果（results_in_order 的返回值，或 gen_vllm.py 的 results）逐个相同吗：token 和每一步的前 5 名 log 概率。
    返回 (相同的 token 数, 总 token 数, 每步 log 概率字典完全相同的步数, 最大 log 概率差)。"""
    tok = total = lp_same = 0
    worst = 0.0
    for ra, rb in zip(a, b):
        ta, tb = ra["token_ids"], rb["token_ids"]
        n = min(len(ta), len(tb))
        first = next((j for j in range(n) if ta[j] != tb[j]), n)
        tok += first
        total += max(len(ta), len(tb))
        for j in range(first):
            da, db = step_dict(ra, j), step_dict(rb, j)
            lp_same += da == db
            common = set(da) & set(db)
            if common:
                worst = max(worst, max(abs(da[t] - db[t]) for t in common))
    return tok, total, lp_same, worst


def step_dict(r, j):
    if "top_logprobs" in r:  # gen_vllm.py 的格式：[(token, log 概率), ...]
        return {int(t): float(p) for t, p in r["top_logprobs"][j]}
    return top_dict(r["logprob_ids"][j], r["logprobs"][j])
