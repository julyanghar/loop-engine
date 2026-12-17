"""Round relay for long requests, engine-process half (needs the multi-unit engine process).

With LOOPED_UNITS=2 and LOOPED_COOP=1 a request whose prompt has at least
LOOPED_COOP_MIN_PROMPT tokens (default 2048) is not given to a unit's scheduler. Its
prompt is cut into chunks; for every chunk the home card runs the first half of the
loops and the other card the second half, and the K/V of each half stays on the card
that computed it. Output tokens are produced the same way, one token at a time. The
short requests of both units keep running on the stock path; a relay half is a separate
piece of work placed between a unit's own steps.

Rules that decide how the two kinds of work share a card (from the replay study,
problem-check-results/27 of the research notes):
  * a prefill half is sized so that its predicted time stays under LOOPED_COOP_HALF_MS
    (default 80), so chunks shrink as the prefix grows;
  * between two own steps of a unit the relay halves add up to at most
    LOOPED_COOP_SLOT_MS (default 100);
  * while a long request is active a unit keeps only one own step in flight, so a relay
    half waits for the running step only;
  * the next long request starts its prefill as soon as the previous one finished its
    prefill.

LOOPED_COOP_DECODE=home: only the prompt is relayed. After the first output token the K/V
of the helper's loops is copied to the home card (LOOPED_COOP_KV_BATCH blocks at a time,
default 32, between the cards' own steps like any other relay work), and the request is
handed to the home unit's scheduler, which decodes it in the same batch as its other
requests. The default, "relay", keeps the K/V where it was computed.

First version: two units; greedy decoding only (requests with other sampling settings go
to a unit as ordinary requests); hidden states travel through host memory.

With LOOPED_COOP_TRACE=<file> every finished long request appends one JSON line: when it
arrived, started, produced its first token and finished (seconds, time.time()), and for
every half the card, the positions, the predicted and the measured time and when the
engine submitted and collected it. Between "arrive" and "head" the request waited for the
prefill of an earlier long request, between "head" and "start" for KV blocks.
"""
import json
import os
import time
from collections import deque

ENV = "LOOPED_COOP"

# Predicted time (ms) of a half, before the online correction, with n tokens after h prefix tokens.
#   several tokens: max(FLOOR, B0 + B1*n + B2*h + B3*(2*h*n + n*n)); the layers are called one by one,
#                   which takes about FLOOR ms however few the tokens are.
#   one token:      D0 + D1*h (a CUDA graph).
# Fitted to tests/coop/bench.sh (Ouro-1.4B, bfloat16, FlashInfer, RTX 6000 Ada with a 300 W cap, random
# tokens, cards otherwise idle): chunks of 512 to 2,048 tokens after 0 to 12,288 within 5.3%, one token
# after 1,024 to 16,000 within 1%. LOOPED_COOP_COST="floor,b0,b1,b2,b3,d0,d1" replaces them for another
# model or card.
FLOOR, B0, B1, B2, B3, D0, D1 = (float(x) for x in os.environ.get("LOOPED_COOP_COST", "20,7.6,0.0406,0.164e-3,1.149e-6,7.5,0.442e-3").split(","))

# Copying K/V between the cards, ms per block (Ouro-1.4B: 48 layer-loops, 512 KiB each): collecting the
# pages on the sending card, and copying them across plus storing them on the receiving card.
GATHER_MS, PULL_MS = 0.12, 1.0


def install():
    """Called from the plugin's register(). Does nothing unless LOOPED_COOP is set."""
    if not os.environ.get(ENV):
        return
    from . import multi_unit

    if os.environ[ENV] == "rounds":
        # Instances with engine processes of their own, whose cards take loops of a long request into their calls
        # (coop_rounds.py). Each engine process is the multi-unit one with a single unit.
        from .coop_rounds import RoundCoop

        if os.environ.get(multi_unit.ENV, "1") != "1":
            raise ValueError(f"{ENV}=rounds: one engine process per card (LOOPED_PEERS, LOOPED_PEER), not {multi_unit.ENV}")
        os.environ[multi_unit.ENV] = "1"
        multi_unit.install()
        multi_unit.extension_factory = RoundCoop
    else:
        multi_unit.extension_factory = Coop


class Long:
    """One long request while it is handled here."""

    def __init__(self, request, home, helper):
        self.req = request
        self.a, self.b = home, helper
        self.ids = list(request.prompt_token_ids)
        self.P = len(self.ids)
        self.max_tokens = request.max_tokens
        self.sets = {}         # unit index -> the borrowed block set (see Coop.sets) it uses on that card
        self.issued = 0        # prompt tokens whose first half has been issued
        self.a_chunks = self.b_chunks = 0
        self.tokens = []
        self.jobs = 0          # halves issued and not yet collected
        self.t_arrive = time.time()
        self.t_head = self.t_start = self.t_first = None
        self.halves = []       # trace: one dict per half
        self.over = False       # finished or aborted: nothing more to compute
        self.handed = False     # given to its home unit, which produces the remaining tokens
        self.closed = False     # blocks given back


class Coop:
    any_units = False   # this class pairs two units; RoundCoop takes any number

    def __init__(self, proc):
        self.proc = proc
        self.units = proc.units
        if len(self.units) != 2 and not self.any_units:
            raise ValueError(f"{ENV} needs exactly two units in this version")
        self.min_prompt = int(os.environ.get("LOOPED_COOP_MIN_PROMPT", 2048))
        self.half_ms = float(os.environ.get("LOOPED_COOP_HALF_MS", 80))
        self.slot_ms = float(os.environ.get("LOOPED_COOP_SLOT_MS", 100))
        self.chunks_in_flight = 3
        # LOOPED_COOP_NO_HELPER=1: both halves run on the home card (ablation: the long request is still kept
        # out of the unit's scheduler and placed between its steps, but no second card is borrowed).
        self.no_helper = bool(os.environ.get("LOOPED_COOP_NO_HELPER"))
        info = self.card_info()
        if info["kv_groups"] != 1:
            raise ValueError(f"{ENV} needs a model with one KV cache group")
        self.block_size = info["block_size"]
        self.max_model_len = info["max_model_len"]
        loops = info["loops"]
        self.first, self.second = tuple(range(loops // 2)), tuple(range(loops // 2, loops))
        if os.environ.get("LOOPED_COOP_DEBUG_LOOPS"):
            # Tests only: deliberately wrong loops, e.g. "0,1;2,2" (negative control: the output must change).
            self.first, self.second = (tuple(int(x) for x in part.split(",")) for part in os.environ["LOOPED_COOP_DEBUG_LOOPS"].split(";"))
        n = len(self.units)
        self.waiting = deque()
        self.prefilling = None
        self.active = []
        self.pending = [deque() for _ in range(n)]    # ready halves: (estimate ms, submit, done)
        self.inflight = [deque() for _ in range(n)]   # submitted halves: (future, done)
        self.tail = [None] * n                        # kind of the last piece of work submitted to the card
        self.relay_run = [0.0] * n                    # relay ms submitted since the card's last own step
        self.scale = 1.0                              # measured / predicted time of the halves of prompt chunks
        self.decode_scale = 1.0                       # the same for one-token halves
        self.turn = 0
        self.counts = dict(requests=0, halves=0, tokens=0)
        self.trace = os.environ.get("LOOPED_COOP_TRACE")
        self.decode_mode = os.environ.get("LOOPED_COOP_DECODE", "relay")
        if self.decode_mode not in ("relay", "home"):
            raise ValueError("LOOPED_COOP_DECODE must be relay or home")
        self.kv_batch = int(os.environ.get("LOOPED_COOP_KV_BATCH", 32))
        # A card lends new blocks only if this share of its pool stays free afterwards (room for its own requests).
        # 0 (the default since 2026-12-14, the user's decision): lend whenever the free blocks cover the request.
        self.kv_reserve = float(os.environ.get("LOOPED_COOP_KV_RESERVE", 0))
        # Blocks borrowed from the units' pools, per card: a list of sets {"blocks": [...], "first": user, "second": user}.
        # A block has room for every loop of a token, and a relayed request uses only the loops its card runs: as home
        # card the first loops, as helper the others. So one set serves two long requests at a time, one in each role.
        # Not with decode on the home card, where the home unit takes the request's blocks over with all loops.
        self.sets = [[] for _ in range(n)]
        self.pull_queue = deque()                     # long requests whose K/V waits to be copied to the home card
        self.pulling = None                           # the one being copied (one staging buffer per card)
        self.start()

    def card_info(self):
        from .coop_worker import model_info

        return self.units[0].model_executor.collective_rpc(model_info, unique_reply_rank=0)

    def start(self):
        self.warm_up()
        if self.decode_mode == "home" and not self.no_helper:
            self.connect_kv()

    def connect_kv(self):
        """Each card allocates the staging buffer it sends K/V from; the other card's worker maps it."""
        from .coop_worker import kv_map, kv_stage

        for i, unit in enumerate(self.units):
            args, device = unit.model_executor.collective_rpc(kv_stage, args=(self.kv_batch, self.second), unique_reply_rank=0)
            self.units[1 - i].model_executor.collective_rpc(kv_map, args=(args, device), unique_reply_rank=0)

    def warm_up(self):
        """Before the engine reports ready: every card runs each kind of half once (the first call of a kind
        takes up to a second, and the one-token halves capture their CUDA graphs here).

        LOOPED_COOP_BENCH=<json file> (timing study, not for serving): after the warm-up run the listed halves
        and write their times to <file>.out. The file is a list of runs, each {"unit": 0 | 1 | "both",
        "cases": [[kind, tokens, prefix, pause before it in ms], ...]}, kind "first" or "second".
        """
        from .coop_worker import relay_bench, relay_warmup

        sizes = (64, 1024)
        bench = os.environ.get("LOOPED_COOP_BENCH")
        runs = json.load(open(bench)) if bench else []
        most = max([sizes[-1] + 1] + [c[1] + c[2] for run in runs for c in run["cases"]])
        cards = range(len(self.units))
        blocks = [self.pool(i).get_new_blocks(-(-most // self.block_size)) for i in cards]

        def call(i, fn, *args):
            ids = [b.block_id for b in blocks[i]]
            return self.units[i].model_executor.collective_rpc(fn, args=(ids, self.first, self.second, *args), non_block=True, unique_reply_rank=0)

        for i, future in [(i, call(i, relay_warmup, sizes)) for i in cards]:
            print(f"LOOPED_COOP pid={os.getpid()} warm-up of card {i}, ms of the first and the second call of each kind: {future.result()}", flush=True)
        for run in runs:
            futures = [call(i, relay_bench, run["cases"]) for i in (cards if run["unit"] == "both" else [run["unit"]])]
            run["ms"] = [f.result() for f in futures]
        if bench:
            with open(bench + ".out", "w") as f:
                json.dump(runs, f)
        for i in cards:
            self.pool(i).free_blocks(blocks[i])

    # ---- which requests are handled here
    def take(self, request):
        sp = request.sampling_params
        ids = request.prompt_token_ids
        if sp is None or ids is None or len(ids) < self.min_prompt:
            return False
        plain = (
            sp.temperature == 0 and sp.n == 1 and sp.logprobs is None and sp.prompt_logprobs is None
            and sp.repetition_penalty == 1 and sp.presence_penalty == 0 and sp.frequency_penalty == 0
            and not sp.min_tokens and not sp.logit_bias and not request.use_structured_output
        )
        if not plain or len(ids) + request.max_tokens > self.max_model_len:
            return False
        from vllm.v1.engine import EngineCoreEventType

        extra = sp.extra_args or {}
        home = int(extra["looped_unit"]) if "looped_unit" in extra else self.turn % len(self.units)
        self.turn += 1
        request.record_event(EngineCoreEventType.QUEUED)
        self.waiting.append(self.new_long(request, home))
        self.counts["requests"] += 1
        return True

    def new_long(self, request, home):
        return Long(request, home, home if self.no_helper else 1 - home)

    def prefill_over(self, long):
        if self.prefilling is long:
            self.prefilling = None

    def abort(self, request_ids):
        ids = set(request_ids)
        for long in list(self.waiting) + self.active:
            if long.req.request_id in ids:
                long.over = True
        self.waiting = deque(x for x in self.waiting if not x.over)
        for long in list(self.active):
            self.maybe_close(long)

    def has_work(self):
        return bool(self.waiting or self.active)

    def depth(self, i):
        return 1 if self.active else None

    def collected(self, i, outputs):
        pass

    # ---- prediction of a prefill half
    def raw_ms(self, n, h):
        return max(FLOOR, B0 + B1 * n + B2 * h + B3 * (2 * h * n + n * n))

    def chunk(self, left, h):
        n = min(left, 4096)
        while n > 64 and self.scale * self.raw_ms(n, h) > self.half_ms:
            n -= 64
        return n

    # ---- life of a long request
    def pool(self, i):
        return self.units[i].scheduler.kv_cache_manager.block_pool

    def maybe_start(self):
        if self.prefilling is not None or not self.waiting:
            return
        long = self.waiting[0]
        if long.t_head is None:
            long.t_head = time.time()   # no other prefill is in the way from now on; what it still waits for is blocks
        need = -(-(long.P + long.max_tokens) // self.block_size)
        roles = {long.a: ("first", "second")} if long.a == long.b else {long.a: ("first",), long.b: ("second",)}
        share = self.decode_mode == "relay"
        chosen = {}
        for i, slots in roles.items():
            free = lambda s: all(s[slot] is None for slot in slots) and len(s["blocks"]) >= need
            chosen[i] = next((s for s in self.sets[i] if free(s)), None) if share else None
            # A card that has to lend new blocks keeps a share of its pool free; if it cannot lend now, try again later.
            pool = self.pool(i)
            if chosen[i] is None and pool.get_num_free_blocks() - need < int(pool.num_gpu_blocks * self.kv_reserve):
                return
        self.waiting.popleft()
        for i, slots in roles.items():
            if chosen[i] is None:
                chosen[i] = dict(blocks=self.pool(i).get_new_blocks(need), first=None, second=None)
                self.sets[i].append(chosen[i])
            for slot in slots:
                chosen[i][slot] = long
            long.sets[i] = chosen[i]
        from vllm.v1.engine import EngineCoreEventType

        long.req.record_event(EngineCoreEventType.SCHEDULED)
        long.t_start = time.time()
        self.prefilling = long
        self.active.append(long)
        self.issue(long)

    def block_ids(self, long, i):
        return [b.block_id for b in long.sets[i]["blocks"]]

    def release(self, long, keep=None):
        """The request leaves its block sets; a set nobody uses goes back to the unit's pool. `keep`: the card whose
        set is not given back (its blocks now belong to a request of that unit). Returns that set's blocks."""
        kept = None
        for i, s in long.sets.items():
            for slot in ("first", "second"):
                if s[slot] is long:
                    s[slot] = None
            if s["first"] is None and s["second"] is None:
                self.sets[i].remove(s)
                if i == keep:
                    kept = s["blocks"]
                else:
                    self.pool(i).free_blocks(s["blocks"])
        long.sets = {}
        return kept

    def issue(self, long):
        """Issue first halves of the next chunks; at most `chunks_in_flight` chunks are between the two cards."""
        while long.issued < long.P and long.a_chunks - long.b_chunks < self.chunks_in_flight and not long.over:
            s = long.issued
            e = s + self.chunk(long.P - s, s)
            long.issued = e
            long.a_chunks += 1
            raw = self.raw_ms(e - s, s)
            self.put(long, long.a, self.scale * raw, False,
                     dict(start=s, end=e, loops=self.first, token_ids=long.ids[s:e]),
                     lambda res, s=s, e=e, raw=raw: self.first_done(long, s, e, raw, res))

    def first_done(self, long, s, e, raw, res):
        # One slow half (another process on the card, a pause of the worker) must not shrink every later chunk.
        self.scale = 0.8 * self.scale + 0.2 * min(2.0, max(0.5, res["ms"] / raw))
        last = e == long.P
        self.put(long, long.b, self.scale * raw, False,
                 dict(start=s, end=e, loops=self.second, hidden=res["hidden"], sample=last, keep_hidden=False),
                 lambda res2: self.second_done(long, last, res2))

    def second_done(self, long, last, res):
        long.b_chunks += 1
        if not last:
            self.issue(long)
            return
        self.prefilling = None
        self.emit(long, res["token"])

    def decode(self, long):
        p = long.P + len(long.tokens) - 1      # position of the token sampled last; it is the next input
        raw = D0 + D1 * p
        self.put(long, long.a, self.decode_scale * raw, True,
                 dict(start=p, end=p + 1, loops=self.first, token_ids=[long.tokens[-1]]),
                 lambda res: self.put(long, long.b, self.decode_scale * raw, True,
                                      dict(start=p, end=p + 1, loops=self.second, hidden=res["hidden"], sample=True, keep_hidden=False),
                                      lambda res2: self.decode_done(long, raw, res2)))

    def decode_done(self, long, raw, res):
        self.decode_scale = 0.8 * self.decode_scale + 0.2 * min(2.0, max(0.5, res["ms"] / raw))
        self.emit(long, res["token"])

    def emit(self, long, token):
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason

        req = long.req
        long.tokens.append(token)
        self.counts["tokens"] += 1
        if long.t_first is None:
            long.t_first = time.time()
        sp = req.sampling_params
        stop = token == sp.eos_token_id or token in sp.stop_token_ids_set
        finish = FinishReason.STOP if stop else FinishReason.LENGTH if len(long.tokens) >= long.max_tokens else None
        out = EngineCoreOutput(request_id=req.request_id, new_token_ids=[token], finish_reason=finish,
                               stop_reason=token if stop and token != sp.eos_token_id else None,
                               events=req.take_events(), trace_headers=req.trace_headers)
        self.proc.output_queue.put_nowait((req.client_index, EngineCoreOutputs(outputs=[out])))
        if finish is not None or long.over:
            long.over = True
            self.maybe_close(long)
        elif self.decode_mode == "relay":
            self.decode(long)
        else:
            self.pull_queue.append(long)
            self.next_pull()

    # ---- decode on the home card
    def next_pull(self):
        if self.pulling is None and self.pull_queue:
            self.pulling = self.pull_queue.popleft()
            self.pull(self.pulling, 0)

    def pull(self, long, k):
        """Copy the K/V of the helper's loops for prompt blocks k, k+1, ... to the home card, then hand the request over."""
        from .coop_worker import kv_gather, kv_pull

        # LOOPED_COOP_DEBUG_SKIP_PULL (tests only, negative control): hand over without copying; the output must change.
        if long.a == long.b or k * self.block_size >= long.P or os.environ.get("LOOPED_COOP_DEBUG_SKIP_PULL"):
            self.hand_over(long)
            return
        mine, theirs = (self.block_ids(long, i)[k : k + self.kv_batch] for i in (long.a, long.b))
        mine, theirs = (ids[: -(-long.P // self.block_size) - k] for ids in (mine, theirs))
        span = dict(start=k, end=k + len(mine))
        self.put(long, long.b, GATHER_MS * len(mine), True, {}, fn=kv_gather, args=(theirs, self.second), rec=dict(kind="gather", **span),
                 done=lambda res: self.put(long, long.a, PULL_MS * len(mine), True, {}, fn=kv_pull, args=(mine, self.second),
                                           rec=dict(kind="pull", **span), done=lambda res2: self.pull(long, k + self.kv_batch)))

    def hand_over(self, long):
        """The home card holds the K/V of all loops for the whole prompt: the request becomes an ordinary request
        of the home unit. It enters that unit's scheduler in the state of a request whose KV arrived from another
        instance and which has one output token: waiting, the prompt counted as computed, its blocks attached."""
        request, unit = long.req, self.units[long.a]
        manager = unit.scheduler.kv_cache_manager.coordinator.single_type_managers[0]
        request.append_output_token_ids(long.tokens[0])
        request.num_computed_tokens = long.P
        manager.req_to_blocks[request.request_id].extend(self.release(long, keep=long.a))
        manager.num_cached_block[request.request_id] = 0
        unit.scheduler.add_request(request)
        long.handed = True
        long.over = True
        self.maybe_close(long)

    def maybe_close(self, long):
        """Give the blocks back once the request is over and none of its halves is still on a card."""
        if long.closed or not long.over or long.jobs:
            return
        long.closed = True
        self.release(long)
        if long.t_first is not None:
            now = time.time()
            end = "handed to its home unit" if long.handed else "finished"
            print(f"LOOPED_COOP pid={os.getpid()} long request done: prompt {long.P}, output {len(long.tokens)}, halves {len(long.halves)}, "
                  f"first token after {long.t_first - long.t_arrive:.3f} s, {end} after {now - long.t_arrive:.3f} s", flush=True)
            if self.trace:
                with open(self.trace, "a") as f:
                    f.write(json.dumps(dict(request=long.req.request_id, prompt=long.P, output=len(long.tokens), home=long.a, cards=getattr(long, "cards", None), arrive=long.t_arrive,
                                            head=long.t_head, start=long.t_start, first=long.t_first, done=now, handed=long.handed, halves=long.halves)) + "\n")
        if long in self.active:
            self.active.remove(long)
        self.prefill_over(long)
        if long in self.pull_queue:
            self.pull_queue.remove(long)
        if self.pulling is long:
            self.pulling = None
            self.next_pull()

    # ---- placing halves on the cards
    def put(self, long, i, estimate, front, kwargs, done, fn=None, args=None, rec=None):
        """Queue one piece of relay work for card i: by default a half (`kwargs` for relay_half); with `fn` and
        `args` another worker function. `rec` starts its line in the trace."""
        from .coop_worker import relay_half

        if long.over:
            self.maybe_close(long)
            return
        long.jobs += 1
        executor = self.units[i].model_executor
        if fn is None:
            fn, args = relay_half, (self.block_ids(long, i),)
            rec = dict(kind="first" if "token_ids" in kwargs else "second", start=kwargs["start"], end=kwargs["end"])
        rec.update(unit=i, predicted=round(estimate, 2))
        long.halves.append(rec)

        def submit():
            rec["submitted"] = time.time()
            return executor.collective_rpc(fn, args=args, kwargs=kwargs, non_block=True, unique_reply_rank=0)

        def finished(res):
            rec["collected"], rec["ms"] = time.time(), round(res["ms"], 2)
            long.jobs -= 1
            if long.over:
                self.maybe_close(long)
            else:
                done(res)

        (self.pending[i].appendleft if front else self.pending[i].append)((estimate, submit, finished))

    def own_submitted(self, i):
        """The unit just submitted one of its own steps: a new slot for relay halves opens behind it."""
        self.tail[i], self.relay_run[i] = "own", 0.0
        self.submit_ready(i)

    def submit_ready(self, i):
        while self.pending[i]:
            estimate = self.pending[i][0][0]
            if self.tail[i] == "relay" and self.relay_run[i] + estimate > self.slot_ms:
                return
            _, submit, finished = self.pending[i].popleft()
            self.inflight[i].append((submit(), finished))
            self.tail[i] = "relay"
            self.relay_run[i] += estimate
            self.counts["halves"] += 1

    def step(self):
        """Called once per pass of the engine loop. Returns True if anything moved."""
        progressed = False
        for i, unit in enumerate(self.units):
            while self.inflight[i] and self.inflight[i][0][0].poll():
                future, finished = self.inflight[i].popleft()
                finished(future.result())
                progressed = True
            if not self.inflight[i] and not unit.batch_queue:
                self.tail[i], self.relay_run[i] = None, 0.0   # the card is idle: halves may follow each other
        self.maybe_start()
        for i in range(len(self.units)):
            before = len(self.inflight[i])
            self.submit_ready(i)
            progressed = progressed or len(self.inflight[i]) > before
        return progressed

    def shutdown(self):
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "round relay: %d long requests, %d halves, %d output tokens; first loops %s, second loops %s; "
            "prefill half time is %.2f times the built-in prediction",
            self.counts["requests"], self.counts["halves"], self.counts["tokens"], self.first, self.second, self.scale,
        )
