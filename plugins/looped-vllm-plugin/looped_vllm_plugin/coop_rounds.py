"""Several instances on one machine compute a long request together, loop by loop (LOOPED_COOP=rounds).

Every instance is a vLLM of its own on one card: its own front end, engine-core process (scheduler and KV block
pool) and GPU worker. Nothing is shared and no instance waits for another one's steps. This module runs in every
engine-core process, next to the stock scheduler, which never sees the long requests. It plays two parts:

  * Home. A request with at least LOOPED_COOP_MIN_PROMPT prompt tokens belongs to the instance that received it. Its
    loops are split over several cards, the home card first (two cards: loops 0-1 at home, 2-3 on the next card).
    Home borrows KV blocks for it on every one of them, hands the rows to the cards' workers, passes the hidden
    states on from one card to the next, sends the tokens to the client and gives the blocks back at the end.
    The K/V of a loop stays on the card that computed it.
  * Lender. The blocks come out of the lending instance's own pool, and only that instance touches its pool. It
    lends them to any home that asks, in the order of asking. While it has lent blocks to a request in prefill its
    own steps get a smaller token budget, and while it has no step of its own it lets its card go on with the
    borrowed rows.

The workers do not know whose row a row is: they take all rows that are due into the calls they make anyway
(relay_rounds.py).

Who talks to whom (zmq ipc sockets in the directory LOOPED_PEERS; LOOPED_PEER=<index>/<count>):
  engine i -> engine j   borrow, prefill_over, give_back; answer: lent. While one depends on the other: are_you_there,
                         i_am (see look_after)
  engine i -> worker j   task (rows to compute), limit, cancel, kv_get, kv_put
  worker j -> engine i   result, ack (of a cancel), kv
A message to the own engine is a function call.

Prompt: chunks of LOOPED_COOP_CHUNK tokens. A card puts at most LOOPED_COOP_CALL_CHUNKS of them into one call, so in
steady state every call of either of two cards holds one chunk in each of its two loops.
Output: one row per token. With LOOPED_COOP_SPEC=W (W >= 2) the home card, when it has done its loops for a token,
goes straight on to the next position with the token those loops propose, while the other cards do the remaining
loops and so verify it. Up to W positions are under way at a time. If the verified token is another one, the cards
drop everything behind it and the home card starts again from there. The output is the one without speculation.

Where the output is computed (LOOPED_COOP_DECODE):
  relay (default)   as above, on the same cards as the prompt.
  home              on the home card alone. The home card's blocks are borrowed for all loops. Whenever a later card has
                    done a prompt chunk, the K/V of its loops is copied into the home card's blocks (fetch). With the
                    first token out and all K/V there, the request goes to the own stock scheduler, in the state of a
                    request whose K/V came from another instance (hand_over), and the other cards are done with it.
                    The home card always takes part then, free or not (LOOPED_COOP_WHEN is about the other cards).

Two long requests that borrow from the same two cards could each hold one card's blocks and wait for the other's.
So every home asks the cards in the order of their index, one after the other.

When to work together (LOOPED_COOP_WHEN):
  always (default)  every long request is split over LOOPED_COOP_STAGES cards, the home card and the next ones.
  idle              only cards without a long request take part: as many of them as LOOPED_COOP_STAGES allows (4 or 2
                    for a model with 4 loops), the home card first. With fewer than two of them the request runs on
                    its own instance like any other, on the stock scheduler. A request that is spread over all cards
                    is in the way of every other long request on all of them.
  prefill           the same, but a card counts as free once its long request is past its prompt.
Every instance tells the others how many long requests its card serves whenever that changes.
"""
import json
import os
import pickle
import threading
import time
from collections import deque

ENV = "LOOPED_COOP"


class Long:
    """A long request at its home."""

    def __init__(self, request, key, cards, stages, in_flight):
        self.req, self.key, self.cards = request, key, cards      # cards[k] runs stage k
        self.stages = stages                # the loops of every stage
        self.in_flight = in_flight          # prompt chunks under way at a time
        self.ids = list(request.prompt_token_ids)
        self.P, self.max_tokens = len(self.ids), request.max_tokens
        self.need = 0                       # KV blocks on every card
        self.blocks = {}                    # card -> ids of the blocks borrowed there
        self.issued = 0                     # prompt tokens handed to the first stage
        self.out_chunks = 0                 # chunks under way
        self.tokens = []
        self.jobs = 0                       # answers the cards owe it
        extra = request.sampling_params.extra_args or {}
        self.exit = {name: extra[name] for name in ("exit_threshold", "min_loops", "max_loops") if name in extra}
        # Decode. A position is the place of an input token; the token that comes out of it is the next input.
        self.epoch = 0                      # goes up whenever the positions under way are dropped: answers of older epochs are ignored
        self.started = {}                   # position -> input token the home card runs it with
        self.verified = {}                  # position -> the token that comes out of it, known before the ones in front of it
        self.held = []                      # (stage, position, state, payload) not sent on yet, because K/V of an earlier token must go first
        self.kv_wait = {}                   # position -> epoch: K/V of a token that exited on an earlier card, asked for and not here yet
        self.over = self.stopping = self.closed = False     # finished or aborted; the cards were told; everything given back
        self.t_arrive = self.t_last = time.time()           # t_last: when a card last answered
        self.t_start = self.t_first = None
        self.halves = []                    # trace: one dict per visit to a card
        # Output on the home card alone: the (stage, chunk) pairs whose K/V is not in the home card's blocks yet.
        self.to_land = 0
        self.handed = False


class RoundCoop:
    def __init__(self, proc):
        import zmq

        from .relay_rounds import relay_connect

        self.proc, self.unit = proc, proc.units[0]
        index, count = os.environ["LOOPED_PEER"].split("/")
        self.me, self.n = int(index), int(count)
        where = os.environ["LOOPED_PEERS"]
        number = lambda name, default: int(os.environ.get(name, default))
        self.min_prompt = number("LOOPED_COOP_MIN_PROMPT", 2048)
        self.chunk_tokens = number("LOOPED_COOP_CHUNK", 384)
        stages = number("LOOPED_COOP_STAGES", min(2, self.n))
        # With two loops per card a chunk stays two calls, so two per call keep one chunk moving per call; with one
        # loop per card one is enough.
        self.call_chunks = number("LOOPED_COOP_CALL_CHUNKS", 2 if stages == 2 else 1)
        self.width = max(1, number("LOOPED_COOP_SPEC", 0))
        self.timeout = number("LOOPED_COOP_TIMEOUT", 60)
        self.decode_home = os.environ.get("LOOPED_COOP_DECODE", "relay") == "home"
        self.slots = deque(range(number("LOOPED_COOP_KV_SLOTS", 12) if self.decode_home else 0))     # free places of the memory the K/V goes through
        self.fetches = deque()              # K/V to copy to the home card, waiting for a free place
        # A place takes the K/V of one chunk in all loops of one later card (at most half of the loops).
        info = self.unit.model_executor.collective_rpc(relay_connect, args=(where, self.me, self.call_chunks * self.chunk_tokens, len(self.slots), self.chunk_tokens), unique_reply_rank=0)
        self.area = info.get("kv_area")
        if info["kv_groups"] != 1:
            raise ValueError(f"{ENV} needs a model with one KV cache group")
        self.block_size, self.max_model_len, loops = info["block_size"], info["max_model_len"], info["loops"]
        if stages > self.n or loops % stages:
            raise ValueError(f"LOOPED_COOP_STAGES={stages} needs at least that many instances and a divisor of {loops} loops")
        split = lambda n: [tuple(range(k * loops // n, (k + 1) * loops // n)) for k in range(n)]
        self.stages = split(stages)
        if os.environ.get("LOOPED_COOP_DEBUG_STAGES"):
            # Tests only: deliberately wrong loops per stage, e.g. "0,1;2,2" (negative control: the output must change).
            self.stages = [tuple(int(x) for x in part.split(",")) for part in os.environ["LOOPED_COOP_DEBUG_STAGES"].split(";")]
        # Every card holds `call_chunks` chunks, and one chunk is on its way between each pair of neighbouring cards.
        self.chunks_in_flight = number("LOOPED_COOP_INFLIGHT", self.call_chunks * stages + stages - 1)
        self.when = os.environ.get("LOOPED_COOP_WHEN", "always")
        if self.when not in ("always", "idle", "prefill"):
            raise ValueError("LOOPED_COOP_WHEN must be always, idle or prefill")
        # number of cards -> (stages, chunks under way). A chunk is on a card for the calls of its loops and about two
        # more (it arrives while a call runs and the next one is launched already); enough of them fill every call.
        self.splits = {stages: (self.stages, self.chunks_in_flight)}
        if self.when != "always":
            full = lambda n: -(-self.call_chunks * n * n * (loops // n + 2) // loops)
            self.splits = {n: (split(n), full(n)) for n in range(stages, 1, -1) if loops % n == 0}
        self.stock = set()                  # long requests on the own stock scheduler
        self.load = dict.fromkeys(range(self.n), 0)     # card -> long requests it serves, as last heard (not always)

        context = zmq.Context.instance()
        connect = lambda name: [self.socket(context, zmq.PUSH, f"ipc://{where}/{name}{j}", bind=False) for j in range(self.n)]
        self.workers, self.engines = connect("worker"), connect("engine")
        self.replies = self.socket(context, zmq.PULL, f"ipc://{where}/reply{self.me}", bind=True)
        self.inbox = deque()                # what other engines have said
        threading.Thread(target=self.listen, args=(context, f"ipc://{where}/engine{self.me}"), daemon=True).start()

        # Lender
        self.pool = self.unit.scheduler.kv_cache_manager.block_pool
        self.asked = deque()                # borrow messages not granted yet
        self.lent = {}                      # key of a long request -> its set, its stage, and whether it is in prefill
        # A block has room for every loop of a token, and a long request uses only the loops of its stage on this card:
        # one set {"blocks", "users": {key: loops}} serves several long requests, each in other loops.
        self.sets = []
        self.max_prefills = number("LOOPED_COOP_PREFILLS", 1)       # long requests in prefill on this card at the same time
        self.full_budget = self.unit.scheduler.max_num_scheduled_tokens
        self.own_budget = number("LOOPED_COOP_OWN_BUDGET", max(128, self.full_budget - self.call_chunks * self.chunk_tokens))
        self.alone = None                   # the "go on with the borrowed rows" call in flight

        # Home
        self.longs = {}                     # key -> Long
        self.tasks = {}                     # id -> (long or None, callback, trace record): chunks under way
        self.next_id = 0
        self.looked = 0.0                   # when look_after last looked
        self.watched = {}                   # instances this one depends on right now -> when they were last heard
        self.counts = dict(requests=0, visits=0, tokens=0, proposed=0, kept=0)
        self.trace = os.environ.get("LOOPED_COOP_TRACE")
        self.warm_up()

    @staticmethod
    def socket(context, kind, address, bind):
        import zmq

        sock = context.socket(kind)
        sock.setsockopt(zmq.LINGER, 0)      # do not wait for an instance that is gone when this one ends
        sock.setsockopt(zmq.SNDHWM, 0)      # nor when sending to it
        sock.bind(address) if bind else sock.connect(address)
        return sock

    def listen(self, context, address):
        """Thread: what the other engines say. An idle engine process sleeps on its input queue, so wake it up."""
        import zmq

        from vllm.v1.engine import EngineCoreRequestType

        sock = self.socket(context, zmq.PULL, address, bind=True)
        while True:
            self.inbox.append(pickle.loads(sock.recv()))
            self.proc.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

    def warm_up(self):
        """The own card computes one chunk and one token in each role before requests arrive (the first eager pass
        and the capture of the per-loop graphs take up to seconds)."""
        t0, got = time.time(), []
        blocks = self.pool.get_new_blocks(-(-(self.chunk_tokens + 1) // self.block_size))
        ids = [b.block_id for b in blocks]
        roles = [loops for stages, _ in self.splits.values() for loops in stages]
        for loops in roles:
            for start, end in ((0, self.chunk_tokens), (self.chunk_tokens, self.chunk_tokens + 1)):
                self.send(self.me, dict(blocks=ids, start=start, end=end, loops=loops, sample=False, tokens=[0] * (end - start)), None, got.append)
        while len(got) < 2 * len(roles):
            self.receive()
            self.drive(True)
            if time.time() - t0 > 600:
                raise RuntimeError("the card did not finish the warm-up of the round relay")
        self.pool.free_blocks(blocks)
        print(f"{ENV} pid={os.getpid()} instance {self.me} of {self.n} ready: warm-up {time.time() - t0:.1f} s, stages {self.stages}, chunk {self.chunk_tokens} tokens, "
              f"{self.call_chunks} per call, {self.chunks_in_flight} under way, positions under way in decode {self.width}, "
              f"own step budget {self.full_budget} ({self.own_budget} next to a long prompt)"
              + (", output on the home card" if self.decode_home else "")
              + (f", together when {self.when}: cards -> chunks under way {({n: f for n, (_, f) in self.splits.items()})}" if self.when != "always" else ""), flush=True)

    # ---- called by the engine's main loop (multi_unit.py)
    def has_work(self):
        return bool(self.longs or self.lent or self.asked or self.inbox or self.stock or self.load[self.me] is None)

    def step(self):
        progressed = bool(self.inbox)
        while self.inbox:
            self.heard(self.inbox.popleft())
        progressed |= self.receive()
        if self.asked:
            self.lend()         # blocks come back from the own requests too, and nobody sends a message about those
        self.count_longs()
        self.look_after()
        return self.drive(bool(self.lent)) or progressed

    def depth(self, i):
        """Right before the instance may schedule a step of its own: the token budget of that step."""
        self.unit.scheduler.max_num_scheduled_tokens = self.own_budget if any(x["prefill"] for x in self.lent.values()) else self.full_budget
        return None

    def own_submitted(self, i):
        pass

    def collected(self, i, outputs):
        pass

    def drive(self, wanted):
        """While the card has borrowed rows and no step of its own, its worker goes on with those rows."""
        from .relay_rounds import relay_rounds

        if self.alone is not None and self.alone.poll():
            self.alone.result()
            self.alone = None
        if not wanted or self.alone is not None or self.unit.batch_queue:
            return False
        self.alone = self.unit.model_executor.collective_rpc(relay_rounds, non_block=True, unique_reply_rank=0)
        return True

    def count_longs(self):
        """Tell the other instances when the number of long requests this card serves has changed."""
        if self.when == "always":
            return
        requests = self.unit.scheduler.requests
        self.stock = {i for i in self.stock if i in requests}
        waiting = sum(not long.over and self.me in long.cards and self.me not in long.blocks for long in self.longs.values())    # own ones that have chosen this card
        if self.when == "idle":
            n = waiting + len(self.lent) + len(self.stock) + sum(ask["from"] != self.me for ask in self.asked)
        else:
            n = waiting + sum(x["prefill"] for x in self.lent.values()) + sum(requests[i].num_computed_tokens < requests[i].num_prompt_tokens for i in self.stock)
        if n != self.load[self.me]:
            self.load[self.me] = n
            for card in range(self.n):
                if card != self.me:
                    self.tell(card, dict(kind="load", n=n))

    # ---- between engines
    def tell(self, card, message):
        message["from"] = self.me
        if card == self.me:
            self.heard(message)
        else:
            self.engines[card].send(pickle.dumps(message))

    def heard(self, message):
        kind, key = message["kind"], message.get("key")
        if message["from"] in self.watched:
            self.watched[message["from"]] = time.time()
        if kind == "borrow":
            self.asked.append(message)
            self.lend()
        elif kind == "are_you_there":
            self.tell(message["from"], dict(kind="i_am"))
        elif kind == "prefill_over":
            self.lent[key]["prefill"] = False
            self.lend()
        elif kind == "give_back":
            self.take_back(key)
            self.lend()
        elif kind == "lent":
            self.borrowed(key, message["from"], message["blocks"])
        elif kind == "load":
            self.load[message["from"]] = message["n"]

    # ---- lender
    def lend(self):
        while self.asked and sum(x["prefill"] for x in self.lent.values()) < self.max_prefills:
            ask = self.asked[0]
            chosen = next((s for s in self.sets if len(s["blocks"]) >= ask["need"] and not any(set(ask["loops"]) & set(x) for x in s["users"].values())), None)
            if chosen is None:
                if self.pool.get_num_free_blocks() < ask["need"]:
                    return
                chosen = dict(blocks=self.pool.get_new_blocks(ask["need"]), users={})
                self.sets.append(chosen)
            self.asked.popleft()
            chosen["users"][ask["key"]] = ask["loops"]
            self.lent[ask["key"]] = dict(set=chosen, stage=ask["stage"], prefill=True, home=ask["from"], dropping=False)
            self.tell(ask["from"], dict(kind="lent", key=ask["key"], blocks=[b.block_id for b in chosen["blocks"]]))

    def take_back(self, key):
        self.asked = deque(a for a in self.asked if a["key"] != key)
        loan = self.lent.pop(key, None)
        if loan is None:
            return
        del loan["set"]["users"][key]
        if self.when != "always":
            self.load[self.me] = None       # tell the others in any case: a home counts a card it has chosen as busy until the card speaks
        if not loan["set"]["users"]:
            self.sets.remove(loan["set"])
            self.pool.free_blocks(loan["set"]["blocks"])

    # ---- home: from the arrival to the first chunk
    def take(self, request):
        """Is this a request for here? (Called for every request before the stock scheduler gets it.)"""
        sp, ids = request.sampling_params, request.prompt_token_ids
        if sp is None or ids is None or len(ids) < self.min_prompt:
            return False
        plain = (
            sp.temperature == 0 and sp.n == 1 and sp.logprobs is None and sp.prompt_logprobs is None
            and sp.repetition_penalty == 1 and sp.presence_penalty == 0 and sp.frequency_penalty == 0
            and not sp.min_tokens and not sp.logit_bias and not request.use_structured_output
        )
        if not plain or len(ids) + request.max_tokens > self.max_model_len:
            return False
        cards = self.choose()
        if cards is None:
            self.stock.add(request.request_id)
            return False
        from vllm.v1.engine import EngineCoreEventType

        request.record_event(EngineCoreEventType.QUEUED)
        long = Long(request, f"{self.me}:{request.request_id}", cards, *self.splits[len(cards)])
        long.need = -(-(long.P + long.max_tokens) // self.block_size)
        self.longs[long.key] = long
        self.counts["requests"] += 1
        self.borrow(long)
        return True

    def choose(self):
        """The cards that compute a long request that has just arrived, or None: the own instance alone."""
        ring = [(self.me + k) % self.n for k in range(self.n)]
        if self.when == "always":
            return ring[: len(self.stages)]
        self.count_longs()
        # With the output at home the home card takes part in any case: it waits there for its turn (lend).
        free = [card for card in ring if not self.load[card] or card == self.me and self.decode_home]
        most = max((n for n in self.splits if n <= len(free)), default=None)
        if most is None:
            return None
        for card in free[:most]:
            if card != self.me:
                self.load[card] += 1        # until the card says so itself (its next message)
        return free[:most]

    def borrow(self, long):
        """Ask the next card, in the order of the cards' index."""
        card = min(c for c in long.cards if c not in long.blocks)
        stage = long.cards.index(card)
        loops = sum(long.stages, ()) if self.decode_home and stage == 0 else long.stages[stage]
        self.tell(card, dict(kind="borrow", key=long.key, stage=stage, loops=loops, need=long.need))

    def borrowed(self, key, card, blocks):
        long = self.longs.get(key)
        if long is None or long.over:
            self.tell(card, dict(kind="give_back", key=key))        # aborted while it was waiting
            return
        long.blocks[card] = blocks
        if len(long.blocks) < len(long.cards):
            self.borrow(long)
            return
        from vllm.v1.engine import EngineCoreEventType

        long.req.record_event(EngineCoreEventType.SCHEDULED)
        long.t_start = long.t_last = time.time()
        long.to_land = (len(long.cards) - 1) * -(-long.P // self.chunk_tokens)
        self.issue(long)

    # ---- home: to and from the workers
    def post(self, card, message, payload=None):
        message["home"] = self.me
        self.workers[card].send_multipart([pickle.dumps(message)] + ([payload] if payload is not None else []), copy=False)

    def send(self, card, task, payload, done, long=None, rec=None):
        """A prompt chunk (or a warm-up row): its result goes to `done`."""
        task.update(kind="task", id=self.next_id, req=None if long is None else long.key)
        self.tasks[self.next_id] = (long, done, rec)
        self.next_id += 1
        if long is not None:
            long.jobs += 1
            self.counts["visits"] += 1
        self.post(card, task, payload)

    def receive(self):
        """Take in what the workers have answered. Returns True if there was anything."""
        import zmq

        got = False
        while True:
            try:
                frames = self.replies.recv_multipart(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return got
            got = True
            res = pickle.loads(frames[0].buffer)
            res["payload"] = frames[1].buffer if len(frames) > 1 else None
            long = self.longs.get(res["req"])
            if res["kind"] in ("pushed", "landed"):
                self.fetched(long, res)
                continue
            if long is None and res["req"] is not None:
                if res["kind"] == "ack" and res["req"] in self.lent:
                    self.take_back(res["req"])      # the rows of a home that is gone (look_after)
                    self.lend()
                continue        # else: a request that was given up after a timeout
            if long is not None:
                long.t_last = time.time()
            if res["kind"] == "ack":
                for task in res["ids"]:
                    self.tasks.pop(task)
                long.jobs -= 1 + len(res["ids"]) + res["rows"]
                self.maybe_close(long)
            elif res["kind"] == "kv":
                self.kv_arrived(long, res)
            elif res["id"] is None:
                self.token_done(long, res)
            else:
                _, done, rec = self.tasks.pop(res["id"])
                if long is not None:
                    long.jobs -= 1
                    self.record(long, res, **rec)
                    if long.over:
                        self.maybe_close(long)
                        continue
                done(res)

    def record(self, long, res, stage, epoch=0, stale=False, submitted=None):
        long.halves.append(dict(kind="first" if stage == 0 else "second", stage=stage, start=res["start"], end=res["end"], unit=long.cards[stage], epoch=epoch, stale=stale,
                                submitted=submitted or res["recv"], recv=res["recv"], sent=res["sent"], collected=time.time(), ms=round(res["seconds"] * 1e3, 2)))

    # ---- home: prompt
    def issue(self, long):
        while long.issued < long.P and long.out_chunks < long.in_flight and not long.over:
            s = long.issued
            long.issued = e = min(long.P, s + self.chunk_tokens)
            long.out_chunks += 1
            self.chunk(long, 0, s, e, long.ids[s:e], None)

    def chunk(self, long, k, s, e, tokens, payload):
        """Stage k of the prompt positions [s, e). Its hidden states go on to the next stage."""
        last = k == len(long.stages) - 1
        task = dict(start=s, end=e, loops=long.stages[k], sample=last and e == long.P, blocks=long.blocks[long.cards[k]])
        if tokens is not None:
            task["tokens"] = tokens

        def done(res):
            if k and self.decode_home:
                self.fetch(long, k, s, e)
            if last:
                self.chunk_done(long, e, res)
            else:
                self.chunk(long, k + 1, s, e, None, res["payload"])

        self.send(long.cards[k], task, payload, done, long, dict(stage=k, submitted=time.time()))

    def chunk_done(self, long, e, res):
        long.out_chunks -= 1
        if e < long.P:
            self.issue(long)
            return
        for card in long.cards:
            self.tell(card, dict(kind="prefill_over", key=long.key))
        self.emit(long, res["token"])

    # ---- home: the output on the home card alone
    def fetch(self, long, k, s, e):
        """Stage k has done the prompt positions [s, e): copy the K/V of its loops to the home card."""
        # LOOPED_COOP_DEBUG_SKIP_KV (tests only, negative control): hand over without it; the output must change.
        if os.environ.get("LOOPED_COOP_DEBUG_SKIP_KV"):
            long.to_land -= 1
            return
        long.jobs += 1
        self.fetches.append((long, k, s // self.block_size, -(-e // self.block_size)))
        self.next_fetch()

    def next_fetch(self):
        """The later card writes the K/V into a free place of the shared memory (kv_push), the home card reads it (kv_land)."""
        while self.fetches and self.slots:
            long, k, first, end = self.fetches.popleft()
            if long.over:
                long.jobs -= 1
                self.maybe_close(long)
                continue
            self.post(long.cards[k], dict(kind="kv_push", req=long.key, area=self.area, slot=self.slots.popleft(), stage=k, first=first, end=end,
                                          blocks=long.blocks[long.cards[k]][first:end], loops=long.stages[k], asked=time.time()))

    def fetched(self, long, res):
        if long is None:                    # given up after a timeout: the place is free all the same
            self.slots.append(res["slot"])
        elif res["kind"] == "pushed" and not long.over:
            self.post(self.me, dict(kind="kv_land", req=long.key, area=self.area, slot=res["slot"], stage=res["stage"], first=res["first"], end=res["end"],
                                    blocks=long.blocks[self.me][res["first"] : res["end"]], loops=long.stages[res["stage"]], asked=res["asked"], pushed=res["sent"]))
            return
        else:
            self.slots.append(res["slot"])
            long.t_last = time.time()
            long.jobs -= 1
            if long.over:
                self.maybe_close(long)
            else:
                long.to_land -= 1
                long.halves.append(dict(kind="kv", stage=res["stage"], start=res["first"] * self.block_size, end=res["end"] * self.block_size, unit=long.cards[res["stage"]], epoch=0, stale=False,
                                        submitted=res["asked"], recv=res["pushed"], sent=res["sent"], collected=time.time(), ms=round((res["sent"] - res["asked"]) * 1e3, 2)))
                self.hand_over(long)
        self.next_fetch()

    def hand_over(self, long):
        """The first token is out and the home card has the K/V of all loops for the whole prompt: from now on an
        ordinary request of this instance. It enters the stock scheduler in the state of a request whose K/V came from
        another instance and which has one output token: waiting, its prompt counted as computed, its blocks attached."""
        if not long.tokens or long.to_land or long.over:
            return
        request, scheduler = long.req, self.unit.scheduler
        loan = self.lent.pop(long.key)
        self.sets.remove(loan["set"])       # nobody shares it: it was borrowed for all loops
        for card in long.cards[1:]:
            self.tell(card, dict(kind="give_back", key=long.key))
        manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
        request.append_output_token_ids(long.tokens[0])
        request.num_computed_tokens = long.P
        manager.req_to_blocks[request.request_id].extend(loan["set"]["blocks"])
        manager.num_cached_block[request.request_id] = 0
        scheduler.add_request(request)
        if self.when != "always":
            self.stock.add(request.request_id)
        long.handed = long.over = long.closed = True
        self.longs.pop(long.key)
        self.report(long)
        self.lend()

    # ---- home: decode
    def decode(self, long):
        """The last token of long.tokens is final: see that its position is computed with it."""
        p, token = long.P + len(long.tokens) - 1, long.tokens[-1]
        final = long.P + long.max_tokens - 2              # the last position that is computed at all
        limit = min(p + self.width - 1, final)            # how far the home card may go on its own proposals
        if p in long.started:
            self.counts["proposed"] += 1
            if long.started.pop(p) == token:
                self.counts["kept"] += 1
                self.post(long.cards[0], dict(kind="limit", req=long.key, limit=limit))
                return
            # The home card went on with another token: drop that position and everything behind it.
            long.epoch += 1
            long.started, long.verified, long.held = {}, {}, []
            long.kv_wait = {q: epoch for q, epoch in long.kv_wait.items() if q < p}     # final tokens: still needed
            self.cancel(long, p)
        self.token(long, 0, p, dict(tokens=[token], draft=self.width > 1, limit=limit, last=final))

    def cancel(self, long, start):
        for card in long.cards:
            long.jobs += 1
            self.post(card, dict(kind="cancel", req=long.key, start=start))

    def token(self, long, k, p, task, payload=None):
        """Stage k of position p."""
        task.update(kind="task", id=None, req=long.key, epoch=long.epoch, stage=k, start=p, end=p + 1, loops=long.stages[k],
                    sample=k == len(long.stages) - 1, exit=long.exit, blocks=long.blocks[long.cards[k]])
        self.counts["visits"] += 1
        long.jobs += 1
        self.post(long.cards[k], task, payload)

    def token_done(self, long, res):
        """A card has done its loops for one position."""
        p, k = res["start"], res["stage"]
        long.jobs -= 1
        went_on = k == 0 and self.width > 1 and p + 1 <= long.P + long.max_tokens - 2
        if went_on:
            long.jobs += 1      # the home card went on to the next position by itself, and answers for that too
        stale = long.over or res["epoch"] != long.epoch
        self.record(long, res, k, res["epoch"], stale)
        if stale:
            self.maybe_close(long)
            return
        if went_on:
            long.started[p + 1] = res["token"]
        if k == len(long.stages) - 1:
            self.verify(long, p, res["token"])
        elif res["done"]:
            # It exited here: the token is final, and the later cards only need the K/V of its exit loop.
            long.kv_wait[p] = long.epoch
            long.jobs += 1
            self.post(long.cards[k], dict(kind="kv_get", req=long.key, epoch=long.epoch, pos=p, stage=k, loop=long.stages[k][-1], blocks=long.blocks[long.cards[k]]))
            self.verify(long, p, res["token"])
        else:
            long.held.append((k + 1, p, dict(remaining=res["remaining"], pending=res["pending"]), res["payload"]))
            self.pass_on(long)

    def pass_on(self, long):
        """Send the held positions on to their next stages, unless K/V of an earlier token has to get there first."""
        while long.held and not long.kv_wait and not long.over:
            self.token(long, *long.held.pop(0))

    def kv_arrived(self, long, res):
        long.jobs -= 1
        if long.over or long.kv_wait.get(res["pos"]) != res["epoch"]:
            self.maybe_close(long)
            return
        # LOOPED_COOP_DEBUG_SKIP_KV (tests only, negative control): later cards compute on without it; the output must change.
        for k in range(res["stage"] + 1, len(long.stages)) if not os.environ.get("LOOPED_COOP_DEBUG_SKIP_KV") else ():
            self.post(long.cards[k], dict(kind="kv_put", req=long.key, pos=res["pos"], loops=long.stages[k], blocks=long.blocks[long.cards[k]]), res["payload"])
        long.kv_wait.pop(res["pos"])
        self.pass_on(long)

    def verify(self, long, p, token):
        long.verified[p] = token
        while not long.over:
            token = long.verified.pop(long.P + len(long.tokens) - 1, None)
            if token is None:
                return
            self.emit(long, token)

    def emit(self, long, token):
        from vllm.v1.engine import FinishReason

        long.tokens.append(token)
        self.counts["tokens"] += 1
        if long.t_first is None:
            long.t_first = time.time()
        sp = long.req.sampling_params
        stop = token == sp.eos_token_id or token in sp.stop_token_ids_set
        finish = FinishReason.STOP if stop else FinishReason.LENGTH if len(long.tokens) >= long.max_tokens else None
        self.output(long, [token], finish, token if stop and token != sp.eos_token_id else None)
        if finish is not None:
            long.over = True
            self.maybe_close(long)
        elif self.decode_home:
            self.hand_over(long)
        else:
            self.decode(long)

    def output(self, long, tokens, finish, stop_reason=None):
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs

        req = long.req
        out = EngineCoreOutput(request_id=req.request_id, new_token_ids=tokens, finish_reason=finish, stop_reason=stop_reason,
                               events=req.take_events(), trace_headers=req.trace_headers)
        self.proc.output_queue.put_nowait((req.client_index, EngineCoreOutputs(outputs=[out])))

    # ---- home: the end
    def abort(self, request_ids):
        for request_id in request_ids:
            long = self.longs.get(f"{self.me}:{request_id}")
            if long is not None:
                long.over = True
                self.maybe_close(long)

    def maybe_close(self, long):
        """Once the request is over, have its cards drop what is left of it; when every card has said so, give the
        blocks back."""
        if not long.over or long.closed:
            return
        if not long.stopping:
            long.stopping = True
            if long.t_start is not None:
                self.cancel(long, 0)
        if not long.jobs:
            self.close(long)

    def close(self, long):
        long.closed = True
        for card in long.cards:
            self.tell(card, dict(kind="give_back", key=long.key))
        self.longs.pop(long.key)
        if long.t_first is not None:
            self.report(long)

    def report(self, long):
        now = time.time()
        end = "handed to the own scheduler" if long.handed else "finished"
        print(f"{ENV} pid={os.getpid()} long request done: prompt {long.P}, output {len(long.tokens)}, visits {len(long.halves)}, "
              f"first token after {long.t_first - long.t_arrive:.3f} s, {end} after {now - long.t_arrive:.3f} s", flush=True)
        if self.trace:
            with open(self.trace, "a") as f:
                f.write(json.dumps(dict(request=long.req.request_id, prompt=long.P, output=len(long.tokens), home=self.me, cards=long.cards, arrive=long.t_arrive, head=long.t_arrive,
                                        start=long.t_start, first=long.t_first, done=now, handed=long.handed, halves=long.halves)) + "\n")

    # ---- instances that are gone
    def look_after(self):
        """An instance this one depends on (a home it has lent blocks to, a lender it waits for) is asked every now and
        then whether it is there. One that has been silent for LOOPED_COOP_TIMEOUT seconds is gone: its rows leave
        this card and the blocks come back; long requests that need it end with an error. The same for a card that
        owes a long request an answer for that long."""
        now = time.time()
        if now - self.looked < self.timeout / 8:
            return
        self.looked = now
        next_card = {long.key: min(c for c in long.cards if c not in long.blocks) for long in self.longs.values() if long.t_start is None and not long.over}
        depends = {loan["home"] for loan in self.lent.values()} | set(next_card.values())
        self.watched = {card: self.watched.get(card, now) for card in depends - {self.me}}
        for card in self.watched:
            self.tell(card, dict(kind="are_you_there"))
        gone = {card for card, heard in self.watched.items() if now - heard > self.timeout}
        self.asked = deque(a for a in self.asked if a["from"] not in gone)
        for key, loan in self.lent.items():
            if loan["home"] in gone and not loan["dropping"]:
                loan["dropping"] = True
                self.post(self.me, dict(kind="cancel", req=key, start=0))       # receive() takes the blocks back
        for long in list(self.longs.values()):
            if next_card.get(long.key) not in gone and not (long.jobs and now - long.t_last > self.timeout):
                continue
            if not long.over:
                from vllm.v1.engine import FinishReason

                self.output(long, [], FinishReason.ERROR)
                long.over, long.t_last = True, now
                self.maybe_close(long)      # the cards that are still there answer and drop its rows
            else:
                self.tasks = {i: t for i, t in self.tasks.items() if t[0] is not long}
                self.close(long)

    def shutdown(self):
        from vllm.logger import init_logger

        init_logger(__name__).info("round relay: %d long requests, %d visits to a card, %d output tokens, %d of %d proposals kept",
                                   self.counts["requests"], self.counts["visits"], self.counts["tokens"], self.counts["kept"], self.counts["proposed"])
