"""Multi-unit engine process: one engine-core process that owns several stock single-GPU units.

A unit is a stock vLLM `EngineCore` (its own scheduler and KV block pool) plus a
`MultiprocExecutor` that runs one stock GPU worker on one card. The front end sees a
single engine (DP=1, TP=1, PP=1); requests are handed to one of the units inside this
process. With only this module the units never cooperate: it is the base that the
cooperative request handling is built on, and it must behave like N independent replicas.

Enable with LOOPED_UNITS=<N>. The units use the first N entries of CUDA_VISIBLE_DEVICES.
A request can name its unit with `SamplingParams(extra_args={"looped_unit": k})`; without
it the unit with the smallest `4 * waiting + running` is used (the rule of vLLM's own DP
front end). With LOOPED_UNITS_TRACE=<file> one JSON line per request says which unit got it.

LOOPED_TP_UNIT=<file>: one more unit after the N single-card ones, a stock TP engine over
the same N cards. The file is its pickled VllmConfig, written by the front end with
`write_tp_config()` below (vLLM derives many settings from the TP size when it builds a
config, so the config is built by vLLM's own code, not patched here). Nothing is routed to
that unit by this module; it exists for the Flying-Serving-style comparison in fs_style.py.

No vLLM file is edited. Two names are replaced at run time, both in `install()` /
`run_engine_core()` below: the function the front end starts in the engine-core process,
and, inside that process, the class the stock launcher instantiates.

Known limits of this version: utility calls from the front end (profile, sleep, cache
resets, LoRA) reach unit 0 only; requests with structured output always go to unit 0;
the scheduler gauges sent to the front end are the sum over units, the KV usage is the
largest of the units.
"""
import copy
import json
import os
import time

ENV = "LOOPED_UNITS"
_proc_class = None
_stock_launcher = None
# Set by code that makes units work together (coop.py); called with the engine process once all
# units exist. The object it returns handles some requests itself, see the uses of `self.ext`.
extension_factory = None


def stock_launcher():
    """vLLM's own EngineCoreProc.run_engine_core, saved before anything here replaces it."""
    global _stock_launcher
    if _stock_launcher is None:
        from vllm.v1.engine.core import EngineCoreProc

        cls = EngineCoreProc.__mro__[1] if getattr(EngineCoreProc, "_looped_multi_unit", False) else EngineCoreProc
        fn = cls.__dict__["run_engine_core"].__func__
        assert fn is not run_engine_core
        _stock_launcher = fn
    return _stock_launcher


def install():
    """Called from the plugin's register(). Does nothing unless LOOPED_UNITS is set."""
    if not os.environ.get(ENV):
        return
    from vllm.v1.engine.core import EngineCoreProc

    stock_launcher()
    # The front end reads this attribute at the moment it creates the engine-core process.
    EngineCoreProc.run_engine_core = staticmethod(run_engine_core)


def run_engine_core(*args, **kwargs):
    """Target of the engine-core process. Runs the stock launcher with our class in place."""
    import vllm.v1.engine.core as core

    launcher = stock_launcher()
    # The stock launcher instantiates the class it finds under this module-level name.
    core.EngineCoreProc = proc_class()
    return launcher(*args, **kwargs)


def unit_devices(n):
    """Physical ids of the first n visible cards (same mapping as vLLM's --device-ids)."""
    from vllm.platforms import current_platform

    cvd = os.environ.get(current_platform.device_control_env_var, "")
    ids = [current_platform.device_control_id_to_physical_device_id(x) for x in cvd.split(",") if x]
    if len(ids) < n:
        raise ValueError(f"{ENV}={n} needs {n} cards in {current_platform.device_control_env_var}, got {cvd!r}")
    return ids[:n]


def set_compile_cache_root(index):
    """Each unit needs its own compile cache directory.

    vLLM keys the AOT compile cache by config hash and rank; every unit has rank 0, and
    the compiled code has the device index baked in, so a second unit that reads the
    first unit's cache fails with a CUDA driver error.
    """
    import vllm.envs as envs

    base = os.environ.setdefault("LOOPED_UNITS_CACHE_BASE", os.environ.get("VLLM_CACHE_ROOT") or os.path.expanduser("~/.cache/vllm"))
    envs.disable_envs_cache()  # the first EngineCore turned it on; the next one turns it on again
    os.environ["VLLM_CACHE_ROOT"] = base if index == 0 else f"{base}-unit{index}"


def write_tp_config(engine_args, path):
    """Front end: build the VllmConfig of the extra TP unit from vLLM engine arguments (an AsyncEngineArgs with
    tensor_parallel_size set to the number of cards) and store it where LOOPED_TP_UNIT points."""
    import pickle

    with open(path, "wb") as f:
        pickle.dump(engine_args.create_engine_config(), f)


class LoopTrace:
    """Diagnosis only, LOOPED_LOOP_TRACE=<path>: what the engine loop does and when (CLOCK_MONOTONIC, the clock
    the front end stamps its outputs with). Lines: ["out", unit, submitted, collected, put, [request ids]] per
    step whose outputs were taken, and ["slow", what, unit, start, seconds] per piece of work over 3 ms."""

    def __init__(self, path):
        self.file, self.rows, self.flushed, self.sent = open(f"{path}.{os.getpid()}", "a"), [], time.monotonic(), {}

    def timed(self, what, unit, fn, *args):
        t = time.monotonic()
        result = fn(*args)
        d = time.monotonic() - t
        if d > 3e-3:
            self.rows.append(["slow", what, unit, round(t, 6), round(d, 6)])
        return result

    def flush(self):
        now = time.monotonic()
        if self.rows and now - self.flushed > 5:
            self.file.write("".join(json.dumps(r) + "\n" for r in self.rows))
            self.file.flush()
            self.rows, self.flushed = [], now


def try_schedule(u, limit=None):
    """First half of EngineCore.step_with_batch_queue: schedule one step and send it, without waiting.
    `limit` lowers the number of steps the unit may have in flight (0: the unit starts no step now)."""
    bq = u.batch_queue
    most = u.batch_queue_size if limit is None else limit
    if len(bq) >= most or u.deferred_step is not None or not u.scheduler.should_schedule():
        return False
    so = u.scheduler.schedule(u._should_throttle_prefills())
    with u.log_error_detail(so):
        exec_future = u.model_executor.execute_model(so, non_block=True)
    executed = so.total_num_scheduled_tokens > 0 and not u.is_mm_encoder_only
    if executed:
        u.num_executed_steps += 1
    if u.is_pooling_model or not executed:
        future = exec_future
    elif not so.pending_structured_output_tokens:
        if so.has_structured_output_spec_decode:
            draft = u.model_executor.take_draft_token_ids()
            if draft is not None:
                u.scheduler.update_draft_token_ids_in_output(draft, so)
        future = u.model_executor.sample_tokens(u.scheduler.get_grammar_bitmask(so), non_block=True)
    else:
        u.deferred_step = (so, exec_future)  # sampling waits for the outputs of the earlier steps
        future = None
    if future is not None:
        bq.appendleft((future, so, exec_future))
    u.post_step(executed)
    return True


def try_collect(u, process_aborts):
    """Second half: take the oldest step's result if it is ready. Returns its outputs, or None."""
    bq = u.batch_queue
    if not bq or not bq[-1][0].poll():
        return None
    future, so, exec_future = bq.pop()
    with u.log_error_detail(so):
        model_output = future.result()
        if model_output is None:
            exec_future.result()  # raises the error of the failed execute_model
            raise RuntimeError("unexpected error")
    details = u._untimed_iteration_details(so)
    process_aborts()
    outputs = u.scheduler.update_from_output(so, model_output)
    u._attach_iteration_details(outputs, details)
    u._attach_weight_version(outputs)
    if u.deferred_step is not None and not any(s.shares_requests_with(u.deferred_step[0]) for _, s, _ in bq):
        so2, exec2 = u.deferred_step
        u.deferred_step = None
        if so2.has_structured_output_spec_decode:
            draft = u.model_executor.take_draft_token_ids()
            if draft is not None:
                u.scheduler.update_draft_token_ids_in_output(draft, so2)
        bq.appendleft((u.model_executor.sample_tokens(u.scheduler.get_grammar_bitmask(so2), non_block=True), so2, exec2))
    return outputs


def proc_class():
    """Build the EngineCoreProc subclass on first use (keeps `import multi_unit` light)."""
    global _proc_class
    if _proc_class is not None:
        return _proc_class
    from contextlib import contextmanager

    from vllm.utils.watch_dog import get_watch_dog
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.request import RequestStatus

    class MultiUnitEngineCoreProc(EngineCoreProc):
        """`self` is unit 0; `self.units[1:]` are plain EngineCore objects for the other cards."""

        _looped_multi_unit = True

        def __init__(self, vllm_config, local_client, handshake_address, executor_class, collect_stats, *args, **kwargs):
            n = int(os.environ[ENV])
            pc = vllm_config.parallel_config
            if pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1:
                raise ValueError(f"{ENV} needs TP=1, PP=1 and DP=1 in the front end; each unit is one card")
            if not vllm_config.scheduler_config.async_scheduling:
                raise ValueError(f"{ENV} needs async scheduling (the units are stepped without blocking)")
            self._devices = unit_devices(n)
            self._collect_stats = collect_stats
            self.units = [self]
            self._turn = 0
            self._tp_config = os.environ.get("LOOPED_TP_UNIT")
            self._tp_units = self._tp_size = 0
            if self._tp_config:
                # One TP unit per group of cards of the TP size in that config: with 4 cards and TP=2, cards 0,1 and cards 2,3.
                import pickle

                with open(self._tp_config, "rb") as f:
                    self._tp_size = pickle.load(f).parallel_config.tensor_parallel_size
                if n % self._tp_size:
                    raise ValueError(f"LOOPED_TP_UNIT: the TP size {self._tp_size} must divide {ENV}={n}")
                self._tp_units = n // self._tp_size
            total = n + self._tp_units
            self._counts = [(0, 0, 0.0)] * total  # per unit: running, waiting, KV usage
            self._served = [0] * total            # per unit: requests handed to it
            self._trace = os.environ.get("LOOPED_UNITS_TRACE")
            # The executor class chosen by the front end is ignored: every unit runs one worker process.
            self.ext = None
            super().__init__(vllm_config, local_client, handshake_address, MultiprocExecutor, collect_stats, *args, **kwargs)
            assert len(self.units) == total and all(u.batch_queue is not None for u in self.units)
            if extension_factory is not None:
                self.ext = extension_factory(self)

        @contextmanager
        def _perform_handshakes(self, handshake_address, identity, local_client, vllm_config, client_handshake_address):
            """Unit 0 is built in the body of this context by the stock code; the other units are
            built right after it, before the READY message goes to the front end."""
            before = dict(vars(vllm_config.parallel_config))
            with super()._perform_handshakes(handshake_address, identity, local_client, vllm_config, client_handshake_address) as addresses:
                # What the handshake wrote into the parallel config (addresses the front end chose): the TP unit's
                # config was built before the handshake and needs the same values.
                edits = {k: v for k, v in vars(vllm_config.parallel_config).items() if before.get(k) != v}
                # One config per unit, copied after the handshake's edits and before unit 0's EngineCore edits its own.
                configs = [copy.deepcopy(vllm_config) for _ in self._devices[1:]]
                vllm_config.parallel_config.assigned_physical_gpu_ids = [self._devices[0]]
                set_compile_cache_root(0)
                yield addresses
                fail = lambda: self.input_queue.put_nowait((EngineCoreRequestType.EXECUTOR_FAILED, b""))
                for i, cfg in enumerate(configs, start=1):
                    cfg.parallel_config.assigned_physical_gpu_ids = [self._devices[i]]
                    set_compile_cache_root(i)
                    self.units.append(EngineCore(cfg, MultiprocExecutor, self._collect_stats, fail))
                for k in range(self._tp_units):
                    import pickle

                    with open(self._tp_config, "rb") as f:
                        cfg = pickle.load(f)
                    for key, value in edits.items():
                        setattr(cfg.parallel_config, key, value)
                    cfg.parallel_config.assigned_physical_gpu_ids = list(self._devices[k * self._tp_size : (k + 1) * self._tp_size])
                    set_compile_cache_root(len(self.units))
                    self.units.append(EngineCore(cfg, MultiprocExecutor, self._collect_stats, fail))

        # ---- requests
        def pick_unit(self, request):
            extra = getattr(request.sampling_params, "extra_args", None) or {}
            if "looped_unit" in extra:
                return self.units[int(extra["looped_unit"])]
            if request.use_structured_output:
                # The grammar was set up by unit 0's structured-output manager in the input thread.
                return self
            n = len(self._devices)  # the single-card units; a TP unit gets requests only from an extension
            order = [(self._turn + k) % n for k in range(n)]  # ties go round-robin
            self._turn += 1
            scores = {}
            for i in order:
                running, waiting = self.units[i].scheduler.get_request_counts()
                scores[i] = 4 * waiting + running
            return self.units[min(order, key=scores.get)]

        def add_request(self, request, request_wave=0):
            if self.ext is not None and self.ext.take(request):
                return
            unit = self.pick_unit(request)
            i = self.units.index(unit)
            self._served[i] += 1
            if self._trace:
                with open(self._trace, "a") as f:
                    f.write(json.dumps({"t": time.time(), "request": request.request_id, "unit": i}) + "\n")
            EngineCore.add_request(unit, request, request_wave)

        def abort_requests(self, request_ids):
            for u in self.units:  # the scheduler ignores ids it does not hold
                EngineCore.abort_requests(u, request_ids)
            if self.ext is not None:
                self.ext.abort(request_ids)

        # ---- main loop
        def has_work(self):
            return (
                self.engines_running
                or any(u.scheduler.has_requests() or bool(u.batch_queue) for u in self.units)
                or (self.ext is not None and self.ext.has_work())
            )

        def _process_engine_step(self):
            get_watch_dog().feed()
            ext = self.ext
            if "_loop_trace" not in self.__dict__:
                path = os.environ.get("LOOPED_LOOP_TRACE")
                self._loop_trace = LoopTrace(path) if path else None
            trace = self._loop_trace
            run = trace.timed if trace else lambda what, unit, fn, *args: fn(*args)
            progressed = ext is not None and run("relay", -1, ext.step)
            for i, u in enumerate(self.units):
                if run("schedule", i, try_schedule, u, ext.depth(i) if ext is not None else None):
                    progressed = True
                    if trace:
                        trace.sent.setdefault(i, []).append(time.monotonic())
                    if ext is not None:
                        ext.own_submitted(i)
                outputs = run("collect", i, try_collect, u, self._process_aborts_queue)
                if outputs is None:
                    continue
                progressed = True
                collected = time.monotonic() if trace else 0.0
                if ext is not None:
                    ext.collected(i, outputs)
                self.merge_stats(i, outputs)
                for item in outputs.items():
                    self.output_queue.put_nowait(item)
                if trace:
                    sent = trace.sent.get(i)
                    trace.rows.append(["out", i, round(sent.pop(0), 6) if sent else None, round(collected, 6), round(time.monotonic(), 6),
                                       [o.request_id for eco in outputs.values() for o in eco.outputs]])
                    trace.flush()
            if not progressed:
                os.sched_yield()
            return progressed

        def merge_stats(self, i, outputs):
            """The front end keeps one set of gauges; give it the totals over the units."""
            for eco in outputs.values():
                s = eco.scheduler_stats
                if s is None:
                    continue
                self._counts[i] = (s.num_running_reqs, s.num_waiting_reqs, s.kv_cache_usage)
                s.num_running_reqs = sum(c[0] for c in self._counts)
                s.num_waiting_reqs = sum(c[1] for c in self._counts)
                s.kv_cache_usage = max(c[2] for c in self._counts)

        # ---- shutdown
        def _handle_shutdown(self):
            if self.shutdown_state == EngineShutdownState.REQUESTED and self.vllm_config.shutdown_timeout == 0:
                for u in self.units[1:]:
                    self._send_abort_outputs(u.scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED))
            return super()._handle_shutdown()

        def shutdown(self):
            if "_served" in self.__dict__:
                from vllm.logger import init_logger

                init_logger(__name__).info("multi-unit engine: requests handed to each unit %s", self._served)
            if self.__dict__.get("ext") is not None:
                self.ext.shutdown()
            for u in self.__dict__.get("units", [self])[1:]:
                EngineCore.shutdown(u)
            super().shutdown()

    _proc_class = MultiUnitEngineCoreProc
    return _proc_class
