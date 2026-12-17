"""Comparison arm in the style of Flying Serving (needs the multi-unit engine process).

What it reproduces is what a switch does to the requests, as read from the authors' code
(github Picomp-lab fork of vLLM, commit 0a4f122; scheduler.py `_hard_preempt_dp_requests`,
`_exit_long_request_mode`, and the README's switch table):

  * by default every card is an independent instance. When a long request arrives the cards
    merge into one tensor-parallel instance; when no long request is left they split back.
    (The original has no load-driven trigger, only an operator endpoint; this trigger is ours.)
  * no request keeps its KV across a switch, in either direction. At the merge every request
    on the merging instances is stopped, its KV is dropped and the tokens it has produced are
    appended to its prompt; these requests cannot run in the merged instance and wait until
    the split. At the split every request of the merged instance is stopped the same way and
    restarts on one card, handed out in turn; an unfinished long request too.
  * while merged, every arriving request, short or long, runs in the one TP instance.
  * a switch takes effect only after the instances have agreed on it. The original measures
    0.19 s (merge) and 0.04 s (split) on an idle deployment and more under load; these two
    idle figures are the defaults of LOOPED_FS_MERGE_MS and LOOPED_FS_SPLIT_MS.

What it does not reproduce is how the original computes in the merged state. There the two
instances keep their weights and take shards of them by views, and reinterpret their KV pool;
it runs without CUDA graphs or compilation and reports the merged instance 19% slower per
token than a static TP=2 one. Here the merged instance is a third, stock vLLM TP unit that
is loaded next to the single-card units from the start (LOOPED_TP_UNIT, see multi_unit.py).
That favours this arm (stock TP speed); the price is a second copy of the weights and
separate KV pools, which the caller sizes with `kv_cache_memory_bytes` per kind of unit.

LOOPED_FS=recompute turns it on (the original's default policy, "hard-preempt"). LOOPED_FS=wait
is a variant the original does not have in working form: the instances that are about to stop
finish their running requests first, and only requests that had not started are moved.

A request is long if its prompt has at least LOOPED_FS_MIN_PROMPT tokens (default 2048).
LOOPED_FS_TRACE=<file> gets one JSON line per switch.

The same sequence is simulated in the replay study (research notes, problem-check-results/27,
class FS in path6-replay/replay.py: its `hard` is `recompute` here, its `seq` is `wait`).
"""
import copy
import json
import os
import time

ENV = "LOOPED_FS"


def install():
    """Called from the plugin's register(). Does nothing unless LOOPED_FS is set."""
    if not os.environ.get(ENV):
        return
    from . import multi_unit

    multi_unit.extension_factory = FlyingStyle


class FlyingStyle:
    """The single-card units in groups of the TP size (cards 0,1 | 2,3 | ...), one TP unit per group. Every
    group regroups on its own: a long request merges the group of its home card, the other groups go on as
    independent instances. (The original also forms groups of part of the instances.)"""

    def __init__(self, proc):
        tp_units = getattr(proc, "_tp_units", 0)
        self.n = len(proc.units) - tp_units
        if not tp_units:
            raise ValueError(f"{ENV} needs LOOPED_TP_UNIT (single-card units and one TP unit per group of them)")
        self.size = self.n // tp_units
        self.groups = [FlyingGroup(proc, list(range(k * self.size, (k + 1) * self.size)), self.n + k, k) for k in range(tp_units)]
        self.turn = 0

    def group_of(self, i):
        return self.groups[i // self.size if i < self.n else i - self.n]

    def take(self, request):
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        home = int(extra["looped_unit"]) if "looped_unit" in extra else self.turn % self.n
        self.turn += 1
        return self.groups[home // self.size].take(request, home)

    def depth(self, i):
        return self.group_of(i).depth(i)

    def own_submitted(self, i):
        pass

    def collected(self, i, outputs):
        self.group_of(i).collected(i, outputs)

    def abort(self, request_ids):
        for group in self.groups:
            group.abort(request_ids)

    def has_work(self):
        return any(group.has_work() for group in self.groups)

    def step(self):
        progressed = False
        for group in self.groups:
            progressed = group.step() or progressed
        return progressed

    def shutdown(self):
        for group in self.groups:
            group.shutdown()


class FlyingGroup:
    def __init__(self, proc, unit_ids, tp_index, index):
        self.proc = proc
        self.unit_ids, self.tp_index, self.index = unit_ids, tp_index, index   # positions in proc.units
        self.singles, self.tp = [proc.units[i] for i in unit_ids], proc.units[tp_index]
        self.mode = os.environ[ENV]
        if self.mode not in ("wait", "recompute"):
            raise ValueError(f"{ENV} must be wait or recompute")
        self.min_prompt = int(os.environ.get("LOOPED_FS_MIN_PROMPT", 2048))
        self.merge_s = float(os.environ.get("LOOPED_FS_MERGE_MS", 190)) / 1e3
        self.split_s = float(os.environ.get("LOOPED_FS_SPLIT_MS", 40)) / 1e3
        self.trace = os.environ.get("LOOPED_FS_TRACE")
        self.state = "dp"          # dp, merging, tp, splitting
        self.quiet_since = None    # when the instances that must stop first became quiet (start of the switch pause)
        self.limbo = []            # requests that arrived while the cards were regrouping
        self.paused = []           # recompute mode: requests stopped at a merge, to be computed again after the split
        self.home = {}             # request id -> the single-card unit it belongs to
        self.longs = set()         # ids of the long requests the TP unit has not finished
        self.turn = 0
        self.t_change = time.time()
        self.counts = dict(merges=0, splits=0, recomputed_requests=0, recomputed_tokens=0, tp_seconds=0.0)

    # ---- the hooks multi_unit.py calls
    def take(self, request, home):
        """Every request of this group comes through here; `home` is its single-card unit (position in proc.units)."""
        self.home[request.request_id] = home
        self.route(request)
        return True

    def depth(self, i):
        """recompute mode: a unit that is about to be stopped starts no new step."""
        if self.mode != "recompute":
            return None
        if (self.state == "merging" and i != self.tp_index) or (self.state == "splitting" and i == self.tp_index):
            return 0
        return None

    def own_submitted(self, i):
        pass

    def collected(self, i, outputs):
        """A unit of this group returned the outputs of a step: note which requests finished."""
        for eco in outputs.values():
            for out in eco.outputs:
                if out.finish_reason is not None:
                    self.home.pop(out.request_id, None)
                    self.longs.discard(out.request_id)
        if self.state == "tp" and not self.longs:
            self.begin("splitting", [self.tp])

    def abort(self, request_ids):
        ids = set(request_ids)
        self.limbo = [r for r in self.limbo if r.request_id not in ids]
        self.paused = [r for r in self.paused if r.request_id not in ids]
        for rid in ids:
            self.home.pop(rid, None)
            self.longs.discard(rid)
        if self.state == "tp" and not self.longs:
            self.begin("splitting", [self.tp])

    def has_work(self):
        return bool(self.limbo or self.paused) or self.state in ("merging", "splitting")

    def step(self):
        """Called once per pass of the engine loop: finish a regrouping once the stopping instances are quiet."""
        if self.state not in ("merging", "splitting"):
            return False
        stopping = self.singles if self.state == "merging" else [self.tp]
        if not all(self.quiet(u) for u in stopping):
            self.quiet_since = None
            return False
        if self.quiet_since is None:
            self.quiet_since = time.time()
        if time.time() - self.quiet_since < (self.merge_s if self.state == "merging" else self.split_s):
            return False
        (self.merge if self.state == "merging" else self.split)()
        return True

    def shutdown(self):
        from vllm.logger import init_logger

        init_logger(__name__).info("Flying-Serving-style arm (%s), group %d (units %s): %s", self.mode, self.index, self.unit_ids, self.counts)

    # ---- routing and regrouping
    def is_long(self, request):
        return request.prompt_token_ids is not None and len(request.prompt_token_ids) >= self.min_prompt

    def route(self, request):
        from vllm.v1.engine.core import EngineCore

        if self.state == "dp" and not self.is_long(request):
            EngineCore.add_request(self.proc.units[self.home[request.request_id]], request)
        elif self.state == "dp":
            self.limbo.append(request)
            self.begin("merging", self.singles)
        elif self.state == "tp":
            if self.is_long(request):
                self.longs.add(request.request_id)
            EngineCore.add_request(self.tp, request)
        else:
            self.limbo.append(request)

    def begin(self, state, stopping):
        from vllm.v1.core.sched.interface import PauseState

        self.state, self.quiet_since = state, None
        if self.mode == "wait":
            for u in stopping:
                u.scheduler.set_pause_state(PauseState.PAUSED_NEW)

    def quiet(self, unit):
        """No step of the unit is in flight; in wait mode also no request is running."""
        if unit.batch_queue or unit.deferred_step is not None:
            return False
        return self.mode != "wait" or not unit.scheduler.running

    def strip(self, unit):
        """Take every unfinished request out of the unit. Returns (the ones that had started, the ones still
        waiting) as new requests; the started ones carry the tokens produced so far in their prompt."""
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.request import RequestStatus

        sched = unit.scheduler
        started, waiting = [], []
        for request in list(sched.requests.values()):
            if request.is_finished():
                continue
            (started if request.num_computed_tokens > 0 or request.status == RequestStatus.RUNNING else waiting).append(request)
        started.sort(key=lambda r: r.arrival_time)
        waiting.sort(key=lambda r: r.arrival_time)
        for request in started:
            self.counts["recomputed_requests"] += 1
            self.counts["recomputed_tokens"] += request.num_tokens
        fresh = [self.again(r) for r in started], [self.again(r) for r in waiting]
        if started or waiting:
            sched.finish_requests([r.request_id for r in started + waiting], RequestStatus.FINISHED_ABORTED)
        sched.set_pause_state(PauseState.UNPAUSED)
        return fresh

    def again(self, request):
        """The same request as a new one: prompt plus the tokens produced so far, and as many fewer tokens to produce."""
        from vllm.v1.request import Request

        params = copy.copy(request.sampling_params)
        params.max_tokens = request.max_tokens - request.num_output_tokens
        return Request(
            request_id=request.request_id,
            prompt_token_ids=list(request.prefill_token_ids),
            sampling_params=params,
            pooling_params=None,
            client_index=request.client_index,
            arrival_time=request.arrival_time,
            priority=request.priority,
            trace_headers=request.trace_headers,
        )

    def merge(self):
        from vllm.v1.engine.core import EngineCore

        moved = []
        for unit in self.singles:
            started, waiting = self.strip(unit)
            if self.mode == "recompute":
                # A request that belongs to one instance cannot run in the merged one: it waits for the split.
                self.paused += started + waiting
            else:
                moved += waiting        # nothing had started (the units were quiet only once their requests were done)
        self.note("merge")
        self.counts["merges"] += 1
        self.state = "tp"
        for request in sorted(moved, key=lambda r: r.arrival_time) + self.limbo:
            if self.is_long(request):
                self.longs.add(request.request_id)
            EngineCore.add_request(self.tp, request)
        self.limbo = []
        if not self.longs:              # the long request that asked for the merge was cancelled meanwhile
            self.begin("splitting", [self.tp])

    def split(self):
        from vllm.v1.engine.core import EngineCore

        started, waiting = self.strip(self.tp)
        self.note("split")
        self.counts["splits"] += 1
        self.state = "dp"
        # The requests of the merged instance go to the cards in turn; the ones set aside at the merge go home.
        for k, request in enumerate(started + waiting):
            self.home[request.request_id] = self.unit_ids[k % len(self.singles)]
        back = sorted(self.paused + started, key=lambda r: r.arrival_time) + waiting
        late, self.paused, self.limbo = self.limbo, [], []
        for request in back:
            EngineCore.add_request(self.proc.units[self.home[request.request_id]], request)
        for request in late:
            self.route(request)

    def note(self, what):
        now = time.time()
        if what == "split":
            self.counts["tp_seconds"] += now - self.t_change
        if self.trace:
            with open(self.trace, "a") as f:
                f.write(json.dumps(dict(t=now, group=self.index, what=what, since_last=now - self.t_change, paused=len(self.paused), limbo=len(self.limbo),
                                        recomputed_requests=self.counts["recomputed_requests"], recomputed_tokens=self.counts["recomputed_tokens"])) + "\n")
        self.t_change = now
