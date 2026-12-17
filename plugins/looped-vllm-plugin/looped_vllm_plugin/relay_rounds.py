"""Round relay inside the per-loop engine: worker-side half.

The unit runs its model one loop at a time (hf_overrides loop_compact, loop_graphs, the folded KV layout and
loop_exit_mode "masked"): a call of the layer stack computes one loop for every row that is due, whatever loop
each row is in. A long request that several cards compute together adds rows to these calls: the card runs some
of the loops of the request's tokens ("guest" rows) in the same calls as the loops of its own requests. Nothing
is computed for a guest outside the loops the card was asked for, and the K/V of those loops stays on this
card, in blocks the engine process borrowed from the unit's pool.

Guest work arrives and leaves over two sockets to the engine process, not through the executor's RPC channel:
the worker reads them between two calls, so a guest row that becomes due while the unit is inside a step joins
one of the step's next calls. When the unit has no step of its own, the engine process sends `relay_rounds` to
have the guests computed.

One call is either
  * a replay of the per-loop CUDA graph, when every row of the call is a one-token sequence (output tokens of own
    requests and of guests), or
  * one eager pass over everything, when the call holds prompt chunks (own or guest).
No row leaves the batch within a step, and exits are applied inside the call (Ouro's loop_run_masked), so the
host launches one call after the other without waiting for the GPU. Results of guests are sent by a thread that
waits for the GPU on its own.

hf_overrides {"loop_relay": true, "loop_exit_mode": "masked"} turns this on (see LoopedModelState). Which loops
of which tokens go to which card is decided in coop_rounds.py.
"""
import os
import pickle
import queue
import threading
import time
from collections import deque

import numpy as np
import torch

from vllm.forward_context import create_forward_context, override_forward_context
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer


# Everything that goes from the host to the GPU here goes through async_tensor_h2d: a plain .to(device), or
# torch.tensor(..., device=device), waits until the GPU has finished all the work launched before it.

# Tests only: LOOPED_MASKED_REPLAN=1 makes the masked calls plan the attention before every loop instead of
# moving the page ids on the GPU (the two must give the same result).
MASKED_REPLAN = os.environ.get("LOOPED_MASKED_REPLAN") == "1"
# Tests only: LOOPED_SHRINK_EVERY=k lets only every k-th step drop its exited rows, so that the same requests
# go back and forth between the two ways of running a step.
SHRINK_EVERY = int(os.environ.get("LOOPED_SHRINK_EVERY", 1))
# Tests only: LOOPED_SPEC_CHECK=1 checks that every row that joins from a draft pass's state is the token and
# the position that pass ran on (the host waits for the GPU).
SPEC_CHECK = os.environ.get("LOOPED_SPEC_CHECK") == "1"
# For measurements: LOOPED_READOUTS=1 keeps what every decode row would put out after every loop (the 5 largest logits), without
# self-speculation. The host waits for the GPU. Worker.looped_readouts() hands it over (patched in by __init__.register).
READOUTS = os.environ.get("LOOPED_READOUTS") == "1"
# While a card serves long requests, a call is launched only when at most this many earlier calls are unfinished:
# a guest can join no call that is launched already. 0: no limit (the host runs ahead as without guests).
CALLS_AHEAD = int(os.environ.get("LOOPED_COOP_CALLS_AHEAD", 1))


class Sender(threading.Thread):
    """Sends results to the engine process they are for, once the GPU has computed them, so that the thread that launches the
    calls never waits for them. Everything the card sends goes through here, in order."""

    def __init__(self, where):
        super().__init__(daemon=True)
        self.where = where      # the directory of the ipc sockets; engine process i listens on reply<i>
        self.items = queue.SimpleQueue()
        self.start()

    def put(self, home, header, tensors, event=None):
        """home: the number of the engine process. tensors: name -> GPU tensor, copied to the host now (in the order of the GPU's work). "hidden" and "kv"
        travel as raw bytes, the others become numbers of the header. event: send only after this event of the GPU."""
        copies = {}
        for name, tensor in tensors.items():
            copies[name] = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            copies[name].copy_(tensor, non_blocking=True)
        if copies:
            event = torch.cuda.Event(blocking=True)
            event.record()
        self.items.put((home, header, copies, event))

    def run(self):
        import zmq

        sockets = {}
        while True:
            home, header, copies, event = self.items.get()
            if home not in sockets:
                sockets[home] = zmq.Context.instance().socket(zmq.PUSH)
                sockets[home].setsockopt(zmq.LINGER, 0)
                sockets[home].connect(f"ipc://{self.where}/reply{home}")
            if event is not None:
                event.synchronize()
            data = None
            for name, copy in copies.items():
                if name in ("hidden", "kv"):
                    data = copy.contiguous().view(torch.uint8).numpy()
                else:
                    header[name] = copy.item()
            now = time.time()
            header["sent"] = now
            if "recv" in header:
                header["seconds"] = now - header["recv"]
            sockets[home].send_multipart([pickle.dumps(header)] + ([data] if data is not None else []), copy=True)


class Guests:
    """The guest rows of this card: what the engine process sent and what has not gone back yet."""

    def __init__(self, loop_state):
        self.ls = loop_state
        self.socket = None
        self.tasks = []            # in the order they arrived
        self.max_chunk_tokens = 0  # 0: no limit on the prompt-chunk tokens of one call
        self.limit = {}            # long request -> the last position this card may start on its own (see follow)
        self.parked = {}           # long request -> (task, next token on the GPU) waiting for that limit to move
        self.last_seen = -1.0      # when a guest was last here
        self.events = deque()      # the ends of the calls launched since then
        self.entered = 0           # how many guests have come in: their serial numbers
        self.area = None           # the shared memory for K/V that comes back to this card: (path, places, bytes per place)
        self.areas = {}            # that of every card this one has sent K/V to -> the mapped memory
        self.landing = deque()     # K/V on its way from such memory to this card
        self.transfers = None      # the stream of the transfers between such memory and the GPU
        self.stats = dict(calls=0, graph_calls=0, eager_calls=0, guest_rows=0)

    # ---- what the engine process sends
    def connect(self, where, index, max_chunk_tokens, kv_slots, chunk_tokens):
        import zmq

        if kv_slots:
            # The memory through which the K/V of prompts comes back to this card (kv_push, kv_land). The other
            # cards' workers open it by its path under /proc; it is gone when the last process that uses it ends.
            page = self.pages()[0]
            blocks = -(-chunk_tokens // self.ls.round_plans.page_size()) + 1
            self.slot_bytes = len(self.pages()) * (self.ls.total_loops // 2) * blocks * page[0].numel() * page.element_size()
            fd = os.memfd_create("looped-kv")
            os.ftruncate(fd, kv_slots * self.slot_bytes)
            self.area = (f"/proc/{os.getpid()}/fd/{fd}", kv_slots, self.slot_bytes)
            self.open_area(self.area)

        self.socket = zmq.Context.instance().socket(zmq.PULL)
        self.socket.bind(f"ipc://{where}/worker{index}")      # every engine process that has a long request sends here
        self.sender = Sender(where)
        self.max_chunk_tokens = max_chunk_tokens

    def poll(self):
        """Take in what the engine process has sent since the last call."""
        import zmq

        if self.socket is None:
            return
        while True:
            try:
                frames = self.socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            message, payload = pickle.loads(frames[0]), frames[1] if len(frames) > 1 else None
            kind = message.pop("kind")
            if kind == "task":
                self.add(message, payload)
            elif kind == "limit":
                self.limit[message["req"]] = message["limit"]
                if message["req"] in self.parked:
                    self.follow(*self.parked.pop(message["req"]))
            elif kind == "cancel":
                self.cancel(message)
            elif kind == "kv_get":
                self.kv_get(message)
            elif kind == "kv_put":
                self.kv_put(message, payload)
            elif kind == "kv_push":
                self.kv_push(message)
            elif kind == "kv_land":
                self.kv_land(message)
        if self.landing:
            self.land()
        if self.tasks:
            self.last_seen = time.perf_counter()

    def add(self, task, payload):
        """task: id, req (the long request), blocks (this card's block ids of it), start, end (positions), loops (the
        loops to run here, in order), sample (return the greedy next token after the last loop), and either tokens
        (ids at these positions) or a payload with the hidden states the previous card left. An output token (one
        position) also has exit (the request's exit settings), draft (see follow), last (the last position of the
        request that is computed at all), and on a later card the exit state: remaining, pending."""
        model, device = self.ls.model, self.ls.device
        if task.get("tokens") is not None:
            hidden = model.embed_input_ids(async_tensor_h2d(task["tokens"], device, torch.int64))
        else:
            dtype = next(model.parameters()).dtype
            hidden = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(dtype).view(task["end"] - task["start"], -1)
            hidden = async_tensor_h2d(hidden, device)
        if "limit" in task:
            self.limit[task["req"]] = task["limit"]
        table = torch.zeros(self.ls.g_base_table.shape[1], dtype=self.ls.g_base_table.dtype, device=device)
        table[: len(task["blocks"])] = async_tensor_h2d(task["blocks"], device, table.dtype)
        ctl = self.ls.request_ctl(task.get("exit") or {})
        task.update(table=table, ctl=async_tensor_h2d(list(ctl), device, torch.float32),
                    may_exit=self.ls.gate_active(ctl[0]) or ctl[2] < self.ls.total_loops)
        self.enter(task, hidden)

    def enter(self, task, hidden):
        ls = self.ls
        n = task["end"] - task["start"]
        state = ls.model.loop_graph_state(n, ls.device)
        ls.model.loop_graph_begin(state, slice(None), hidden)
        if task["loops"][0]:
            state["depth"].fill_(float(task["loops"][0]))   # the masked graphs read the loop of a row from its state
        if "remaining" in task:
            state["remaining"].fill_(task["remaining"])
            state["pending"].fill_(task["pending"])
        task.update(state=state, position=torch.arange(task["start"], task["end"], dtype=torch.int64, device=ls.device),
                    length=n, at=0, recv=time.time(), serial=self.entered)
        self.entered += 1
        self.tasks.append(task)

    def cancel(self, message):
        """Forget the rows of a long request from position `start` on. A call that is running keeps them, but no
        later one has them; what they wrote is overwritten when the positions are computed again."""
        gone = [t for t in self.tasks if t["req"] == message["req"] and t["end"] > message["start"]]
        self.tasks = [t for t in self.tasks if not any(t is g for g in gone)]
        parked = self.parked.pop(message["req"], None) is not None
        if message["start"] == 0:
            self.limit.pop(message["req"], None)
        self.sender.put(message["home"], dict(kind="ack", req=message["req"], ids=[t["id"] for t in gone if t["id"] is not None],
                             rows=sum(t["id"] is None for t in gone) + parked), {})

    def pages(self):
        """The KV tensor of every looped layer: [block * loops + loop, head, entry of the block, key and value]."""
        return [modules[0].kv_cache for modules in self.ls.model.loop_graph_kv()]

    def kv_get(self, message):
        """Read the K/V of one position in one loop, for all layers."""
        block, entry = divmod(message["pos"], self.ls.round_plans.page_size())
        page = message["blocks"][block] * self.ls.fold + message["loop"]
        kv = torch.stack([pages[page, :, entry] for pages in self.pages()])
        self.sender.put(message["home"], dict(kind="kv", req=message["req"], epoch=message["epoch"], pos=message["pos"], stage=message["stage"]), {"kv": kv})

    def kv_put(self, message, payload):
        """Write such K/V into this card's loops: the token exited on an earlier card, and its later loops hold the
        K/V of its exit loop."""
        block, entry = divmod(message["pos"], self.ls.round_plans.page_size())
        pages = self.pages()
        kv = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(pages[0].dtype).view(len(pages), pages[0].shape[1], pages[0].shape[3])
        kv = async_tensor_h2d(kv, self.ls.device)
        for layer, page in zip(pages, kv):
            for loop in message["loops"]:
                layer[message["blocks"][block] * self.ls.fold + loop, :, entry] = page

    # The K/V of a prompt chunk on its way to the home card, for the output there. On each card one copy between its
    # KV and a buffer runs in the order of the card's work (a few ms per GB), and the transfer between the buffer and
    # the host's memory beside it, on a stream of its own.
    def open_area(self, area):
        """Shared memory [places, bytes] that the GPU can read and write directly."""
        if area not in self.areas:
            path, slots, slot_bytes = area
            memory = torch.from_file(path, shared=True, size=slots * slot_bytes, dtype=torch.uint8)
            code = int(torch.cuda.cudart().cudaHostRegister(memory.data_ptr(), slots * slot_bytes, 0))
            if code:
                raise RuntimeError(f"cudaHostRegister of {slots * slot_bytes} bytes: error {code}")
            self.areas[area] = memory.view(slots, slot_bytes)
            self.transfers = self.transfers or torch.cuda.Stream()
        return self.areas[area]

    def kv_place(self, message):
        """(the KV of every layer, the page ids of these blocks in these loops, shape of their K/V, its place in the shared memory)"""
        pages = self.pages()
        ids = async_tensor_h2d([block * self.ls.fold + loop for loop in message["loops"] for block in message["blocks"]], self.ls.device, torch.int64)
        shape = (len(pages), len(ids)) + tuple(pages[0].shape[1:])
        size = len(pages) * len(ids) * pages[0][0].numel() * pages[0].element_size()
        return pages, ids, shape, self.open_area(message["area"])[message["slot"]][:size]

    def kv_push(self, message):
        """Write the K/V of these blocks in these loops to the shared memory."""
        pages, ids, shape, place = self.kv_place(message)
        buffer = torch.empty(shape, dtype=pages[0].dtype, device=self.ls.device)
        for page, out in zip(pages, buffer):
            torch.index_select(page, 0, ids, out=out)
        self.transfers.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.transfers):
            place.copy_(buffer.view(-1).view(torch.uint8), non_blocking=True)
            event = torch.cuda.Event(blocking=True)
            event.record()
        buffer.record_stream(self.transfers)
        self.sender.put(message["home"], {"kind": "pushed", **{name: message[name] for name in ("req", "slot", "stage", "first", "end", "asked")}}, {}, event)

    def kv_land(self, message):
        """Start to read such K/V from the shared memory; `land` puts it into this card's KV once it is on the card."""
        pages, ids, shape, place = self.kv_place(message)
        with torch.cuda.stream(self.transfers):
            buffer = torch.empty(shape, dtype=pages[0].dtype, device=self.ls.device)
            buffer.view(-1).view(torch.uint8).copy_(place, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        self.landing.append((event, buffer, ids, message))

    def land(self):
        while self.landing and self.landing[0][0].query():
            _, buffer, ids, message = self.landing.popleft()
            for page, values in zip(self.pages(), buffer):
                page.index_copy_(0, ids, values)
            buffer.record_stream(torch.cuda.current_stream())
            event = torch.cuda.Event(blocking=True)
            event.record()
            self.sender.put(message["home"], {"kind": "landed", **{name: message[name] for name in ("req", "slot", "stage", "first", "end", "asked", "pushed")}}, {}, event)

    # ---- which rows a call takes
    def pace(self):
        """Wait until at most CALLS_AHEAD of the launched calls are unfinished, while long requests are served here."""
        if not CALLS_AHEAD or time.perf_counter() - self.last_seen > 0.2:
            self.events.clear()
            return
        while len(self.events) > CALLS_AHEAD:
            self.events.popleft().synchronize()

    def launched(self):
        if CALLS_AHEAD and time.perf_counter() - self.last_seen <= 0.2:
            event = torch.cuda.Event()
            event.record()
            self.events.append(event)

    def due(self):
        """(one-token guests, prompt-chunk guests) for the next call. Chunks are taken in arrival order up to
        the token limit; the first one always goes. The first chunk that does not fit ends the list: a later
        chunk may be of the same request, and a request's chunks must pass a loop in order."""
        ones = [t for t in self.tasks if t["length"] == 1]
        chunks, tokens = [], 0
        for t in self.tasks:
            if t["length"] == 1:
                continue
            if chunks and self.max_chunk_tokens and tokens + t["length"] > self.max_chunk_tokens:
                break
            chunks.append(t)
            tokens += t["length"]
        return ones, chunks

    # ---- after a call
    def advance(self, tasks):
        """These guests have just done one more loop: send back the ones that have done all loops asked for."""
        for t in tasks:
            t["at"] += 1
            if t["at"] == len(t["loops"]):
                self.tasks = [x for x in self.tasks if x is not t]
                self.finish(t)

    def finish(self, t):
        model, state = self.ls.model, t["state"]
        header = {name: t.get(name) for name in ("id", "req", "epoch", "start", "end", "stage", "recv")}
        header["kind"] = "result"
        tensors = {}
        hidden = state["hidden"]
        if t["sample"] or t.get("draft") or t["may_exit"]:
            # The token this state proposes: of a row that has exited, from its exit loop.
            read = torch.where(state["done"][-1:].unsqueeze(-1), state["out"][-1:], hidden[-1:]) if t["length"] == 1 else hidden[-1:]
            tensors["token"] = model.compute_logits(read).argmax(dim=-1)
        if not t["sample"]:
            if t["length"] == 1:
                tensors.update(done=state["done"], remaining=state["remaining"], pending=state["pending"])
            tensors["hidden"] = hidden
        self.sender.put(t["home"], header, tensors)
        if t.get("draft") and t["end"] <= t["last"]:
            self.follow(t, tensors["token"])

    def follow(self, t, token):
        """Self-speculation of a long request: go on to the next position with the token the first loops propose,
        without waiting for the other cards, up to the position the engine process allows."""
        if t["end"] > self.limit.get(t["req"], -1):
            self.parked[t["req"]] = (t, token)
            return
        task = {name: t[name] for name in ("home", "req", "epoch", "blocks", "loops", "sample", "draft", "last", "stage", "table", "ctl", "may_exit")}
        task.update(id=None, start=t["end"], end=t["end"] + 1)
        self.enter(task, self.ls.model.embed_input_ids(token))


# ---- one call of the layer stack


def place_ones(ls, n, ones):
    """Write the one-token guests into the buffer rows n, n + 1, ..., for one call. Returns their lengths (host)."""
    rows = slice(n, n + len(ones))
    for name, buffer in ls.g_state.items():
        buffer[rows] = torch.cat([t["state"][name] for t in ones])
    ends = torch.tensor([t["end"] for t in ones], dtype=torch.int32)
    block_size = ls.round_plans.page_size()
    slots = [int(t["blocks"][t["start"] // block_size]) * block_size + t["start"] % block_size for t in ones]
    ls.g_positions[rows] = torch.cat([t["position"] for t in ones])
    ls.g_seq_lens[rows] = async_tensor_h2d(ends, ls.device, ls.g_seq_lens.dtype)
    ls.g_base_table[rows] = torch.stack([t["table"] for t in ones])
    ls.g_base_slots[0, rows] = async_tensor_h2d(slots, ls.device, ls.g_base_slots.dtype)
    ls.g_ctl[rows] = torch.stack([t["ctl"] for t in ones])
    ls.g_last_loop[rows] = async_tensor_h2d([t["loops"][-1] for t in ones], ls.device, torch.int64)
    return ends


def graph_call(ls, n, seq_bound, key, flags):
    """One loop for the first n buffer rows on the graph of their number. The loop of every row is read from its
    state on the GPU. The lengths are written again only when the rows are not the ones of the previous call."""
    padded = next(s for s in ls.graph_sizes if s >= n)
    key = ("graph", n, padded, key)
    if key != ls.masked_plan or MASKED_REPLAN:
        # The lengths of the rows (and a plan, if the one at hand does not fit); the graph itself moves the block
        # table, the slots and the page ids to each loop.
        ls.round_plans.set_rows(n, padded, seq_bound)
        ls.masked_plan = key
    ls.profile.mark("plan")
    ls.loop_graphs[flags, padded].replay()
    ls.profile.mark("replay")


def mixed_call(ls, n, seq_bound, loops, chunks, flags, step, key):
    """One eager pass for a call with prompt chunks: the first n buffer rows (one-token rows, own and guests') and
    the chunks (own and guests'). One pass instead of a graph for the rows and a pass for the chunks: the weights
    are read once per loop. loops: the loop every buffer row runs (host). While the rows stay the same from call
    to call (`step` keeps what the last pass was made of), the attention plan is made once and only the page ids
    and write slots move to the next loop, on the GPU; the host then waits for nothing between the calls."""
    model, device = ls.model, ls.device
    _, _, _, attn_groups, kv_cache_config = ls.attn_args
    key = ("mixed", n, key, tuple(c.get("serial", -1 - i) for i, c in enumerate(chunks)))
    if key != ls.masked_plan or MASKED_REPLAN:
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        lengths = [1] * n + [c["length"] for c in chunks]
        total = sum(lengths)
        ends = torch.cat([seq_bound, torch.tensor([c["end"] for c in chunks], dtype=torch.int32)])
        tables = torch.cat([ls.g_base_table[:n]] + [c["table"].unsqueeze(0) for c in chunks])
        position = torch.cat([ls.g_positions[:n].to(torch.int64)] + [c["position"] for c in chunks])
        seq_of_row = async_tensor_h2d(np.repeat(np.arange(len(lengths)), lengths), device)
        block = tables[seq_of_row].gather(1, torch.div(position, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
        query_start = torch.from_numpy(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
        step.update(total=total, tables=tables, position=position, seq_of_row=seq_of_row,
                    base_slots=(block.to(torch.int64) * block_size + position % block_size).unsqueeze(0),
                    hidden=torch.cat([ls.g_state["hidden"][:n]] + [c["state"]["hidden"] for c in chunks]), context=None)
    loops = torch.cat([loops, torch.tensor([c["loops"][c["at"]] if "loops" in c else c["loop"] for c in chunks], dtype=torch.int64)])
    if step["context"] is not None and bool((loops == step["loops"] + 1).all()):
        loop_dev = step["loop_dev"].add_(1)     # the usual case: every row goes on to its next loop
    else:
        loop_dev = step["loop_dev"] = async_tensor_h2d(loops, device)
    step["loops"] = loops
    folded = ls.fold_tables((step["tables"],), loop_dev)[0]
    slots = ls.fold_slots(step["base_slots"], loop_dev[step["seq_of_row"]])
    if step["context"] is None:
        step["folded"], step["slots"] = folded, slots
        # ends are upper bounds for own rows of a self-speculating engine; the GPU has the real lengths.
        seq_lens = async_tensor_h2d(ends, device)
        if n and ls.spec_drafts:
            seq_lens[:n] = ls.g_seq_lens[:n]
        metadata = build_attn_metadata(
            attn_groups=attn_groups, num_reqs=len(lengths), num_tokens=step["total"],
            query_start_loc_gpu=async_tensor_h2d(query_start, device), query_start_loc_cpu=query_start, max_query_len=max(lengths),
            seq_lens=seq_lens, max_seq_len=int(ends.max()), block_tables=(folded,), slot_mappings=slots,
            kv_cache_config=kv_cache_config, seq_lens_cpu_upper_bound=ends, positions=step["position"],
            is_prefilling=torch.ones(len(lengths), dtype=torch.bool),
        )
        if n and ls.spec_drafts and ls.host_planners:
            ls.round_plans.patch_prompt_call(metadata, seq_lens, folded)
        step["context"] = create_forward_context(metadata, ls.vllm_config, slot_mapping=build_slot_mappings_by_layer(slots, kv_cache_config))
        step["metadata"], step["seq_lens"], step["lengths"] = metadata, seq_lens, seq_lens.clone()
        ls.masked_plan = key
    else:
        # The context and the plan point at these two tensors.
        step["folded"].copy_(folded)
        step["slots"].copy_(slots)
        if n and ls.skip_exited:
            # Rows that have exited read no K/V from here on: they get a history of one token.
            step["seq_lens"][:n] = torch.where(ls.g_state["done"][:n], 1, step["lengths"][:n])
            if ls.host_planners:
                ls.round_plans.patch_prompt_call(step["metadata"], step["seq_lens"], step["folded"])
        else:
            ls.repoint_pages(folded.shape[0], step["folded"])
    later, exited = flags
    if n and exited:
        step["slots"][0, :n] = torch.where(ls.g_state["done"][:n], PAD_SLOT_ID, step["slots"][0, :n])
    later_slots = ls.later_slots(n, loop_dev[:n], step["base_slots"][0, :n], later, exited) if n else []
    ls.profile.mark("eager_plan")
    with override_forward_context(step["context"]):
        hidden = model.loop_run_masked(n, step["hidden"], ls.g_state, step["position"], ls.g_ctl, later_slots)
    step["hidden"] = hidden
    ls.profile.mark("eager_run")
    at = n
    for c in chunks:
        c["state"]["hidden"] = hidden[at : at + c["length"]]
        c["state"]["depth"].add_(1.0)
        at += c["length"]
    ls.profile.mark("eager_store")


def masked_call(ls, n, seq_bound, own_chunks, loops, flags, mixed):
    """One call: one loop for the first n buffer rows (own decode rows; loops: which one, per row, on the host;
    flags: see LoopedModelState.round_kind) and for the given own prompt chunks that have loops left, plus one
    loop of every guest that is due. Returns how many rows it computed."""
    guests = ls.guests
    guests.pace()
    ls.profile.mark("pace")
    guests.poll()
    ones, guest_chunks = guests.due()
    ones = ones[: max(0, ls.graph_sizes[-1] - n)]
    rows = n + len(ones)
    if ones:
        seq_bound = torch.cat([seq_bound, place_ones(ls, n, ones)])
        loops = torch.cat([loops, torch.tensor([t["loops"][t["at"]] for t in ones], dtype=torch.int64)])
        if any(t["may_exit"] for t in ones):
            flags = (ls.total_loops - 1, True)      # whatever loop a row is in
    ls.profile.mark("guests")
    key = (n, tuple(t["serial"] for t in ones))
    own_chunks = [c for c in own_chunks if c["loop"] < ls.total_loops]
    chunks = own_chunks + guest_chunks
    if chunks:
        mixed_call(ls, rows, seq_bound, loops, chunks, flags, mixed, key)
        for c in own_chunks:
            c["loop"] += 1
        guests.stats["eager_calls"] += 1
    else:
        graph_call(ls, rows, seq_bound, key, flags)
        mixed["context"] = None
        guests.stats["graph_calls"] += 1
    guests.launched()
    if ones:
        after = {name: buffer[n:rows].clone() for name, buffer in ls.g_state.items()}
        for j, t in enumerate(ones):
            t["state"] = {name: values[j : j + 1] for name, values in after.items()}
    guests.advance(ones + guest_chunks)
    guests.stats["calls"] += 1
    guests.stats["guest_rows"] += len(ones) + sum(t["length"] for t in guest_chunks)
    ls.profile.mark("advance")
    return rows + sum(c["length"] for c in chunks)


def drop_exited_rows(ls, n, seq_bound):
    """Between two loops of a masked step: read once which of the n own rows have exited, and move the others
    to the front of the buffers. The K/V of an exited row needs no more work: the call of its exit loop wrote
    it into the KV of all later loops (loop_run_masked). Returns None if the smaller batch would run on a
    graph of the same size, else (rows left, their old places, outputs and exit depths of all n rows, the
    length bounds of the rows left)."""
    done = ls.g_state["done"][:n].cpu().numpy()    # the one place where the host waits for the GPU
    keep = torch.from_numpy(np.flatnonzero(~done))
    m = len(keep)
    size = lambda k: next(s for s in ls.graph_sizes if s >= k)
    if m and size(m) == size(n):
        return None
    out, exit_depth = ls.g_state["out"][:n].clone(), ls.g_state["exit_depth"][:n].clone()
    places = async_tensor_h2d(keep, ls.device)
    if m:
        for buffer in (*ls.g_state.values(), ls.g_positions, ls.g_seq_lens, ls.g_base_table, ls.g_ctl):
            buffer[:m] = buffer[places]
        ls.g_base_slots[0, :m] = ls.g_base_slots[0, places]
    ls.masked_plan = None
    return m, places, out, exit_depth, seq_bound[keep]


def join_groups(ls, req_of_row, index_in_req, tokens_per_req, table, seq_bound):
    """Verification of the block mode, once all rows of a request are in the same loop: lay them out as one co-read group
    per request, in the order of their positions (until here the rows drafted last came first). A request with fewer rows
    than the others has empty ones in front. Returns (requests of the graph, the new place of every row, length bounds)."""
    from .coread import request_size

    device, members, state, kind = ls.device, ls.spec_drafts + 1, ls.g_state, ls.block_passes.kinds[0]
    n = len(req_of_row)
    reqs, request = np.unique(req_of_row, return_inverse=True)
    place = request * members + members - tokens_per_req[req_of_row] + index_in_req
    P = request_size(len(reqs))
    where, rows = async_tensor_h2d(place.astype(np.int64), device), slice(0, P * members)
    moved = [b[:n].clone() for b in (*state.values(), ls.g_positions, ls.g_ctl, ls.g_last_loop)]
    slots = ls.g_base_slots[0, :n].clone()
    state["done"][rows], state["depth"][rows] = True, float(ls.spec_loops)
    ls.g_positions[rows], ls.g_base_slots[0, rows] = 0, PAD_SLOT_ID
    for b, old in zip((*state.values(), ls.g_positions, ls.g_ctl, ls.g_last_loop), moved):
        b[where] = old
    ls.g_base_slots[0, where] = slots
    # The last row of every group is the request's last one.
    last = np.flatnonzero(index_in_req == tokens_per_req[req_of_row] - 1)
    last = last[np.argsort(request[last])]
    last_dev = async_tensor_h2d(last, device)
    kind.base_table[: len(reqs)] = table[last_dev]
    kind.seq_lens[:P] = members
    kind.seq_lens[: len(reqs)] = (moved[len(state)][last_dev] + 1).to(kind.seq_lens.dtype)
    return P, where, np.maximum(seq_bound.numpy()[last], members)


def store_chunks(ls, chunks, output, depth):
    """The own prompt chunks of a step have done all loops: their rows of the step's output."""
    for c in chunks:
        # Every row: vLLM may have put placeholder proposals behind the last prompt token.
        output[c["rows"]] = ls.model.loop_graph_output(c["state"], slice(None)).to(output.dtype)
        depth[c["rows"]] = float(ls.total_loops)


def first_exit_of(ls, ctl):
    """The fewest loops after which a row can have exited, from the rows' settings (host array)."""
    gate = ls.gate_active(ctl[:, 0])
    return int(min(ctl[:, 2].min(), ctl[gate, 1].min() if gate.any() else ls.total_loops))


# ---- a step of the unit


def relay_step(ls, embeddings, positions, loop_ctl):
    """A step of the unit's own requests, with the guests of this card in its calls. Returns what the model's
    forward returns for the step: one output row per token, and the depths and the rows of every call.

    No row leaves the batch: a call runs one loop for all own decode rows, the guests that are due and the own
    prompt chunks, and the host reads no exit flags. The calls are launched one after the other without waiting for the GPU (with
    guests here: at most CALLS_AHEAD of them in advance), and this
    function returns while they are still running.

    With self-speculation (block mode, K proposals of d loops each) a request has up to 1 + K rows. The draft
    passes of the last step (draft_masked) have taken all but the last of them through their first d loops.
    Those "kept" rows wait while the "fresh" ones do loops 0 .. d-1, and join at loop d from the states the
    draft passes left, so every call still runs one loop, the same for all own rows."""
    model, device = ls.model, ls.device
    if ls.flight is not None and ls.flight.stale():
        ls.flight.allocate()
        ls.loop_graphs = {}
    if ls.loop_graphs is None:
        ls.capture_graphs()
    profile = ls.profile
    profile.begin("relay_masked")
    input_batch, block_tables, slot_mappings, _, _ = ls.attn_args
    num_reqs = input_batch.num_reqs
    starts = input_batch.query_start_loc_np[: num_reqs + 1]
    tokens_per_req = np.diff(starts)
    prefilling = input_batch.is_prefilling_np[:num_reqs]
    total = ls.total_loops
    output = torch.zeros_like(embeddings)
    depth = torch.zeros(embeddings.shape[0], dtype=torch.float32, device=device)
    calls = []
    ls.masked_plan = None

    # Own prompt chunks: every chunk runs all loops in this step.
    chunks = []
    bound = input_batch.seq_lens_cpu_upper_bound[:num_reqs]
    for r in np.flatnonzero(prefilling):
        rows = slice(int(starts[r]), int(starts[r + 1]))
        state = model.loop_graph_state(int(tokens_per_req[r]), device)
        model.loop_graph_begin(state, slice(None), embeddings[rows])
        chunks.append(dict(rows=rows, state=state, position=positions[rows].to(torch.int64).clone(), length=int(tokens_per_req[r]),
                           end=int(bound[r]), loop=0, table=block_tables[0][r]))

    ls.step_log.begin((~prefilling).sum(), sum(c["length"] for c in chunks))
    if (ls.spec_wave or ls.flight is not None) and not prefilling.all():
        if ls.spec_wave:
            from .wave import wave_calls

            calls = wave_calls(ls, chunks, positions, loop_ctl, output, depth)
        else:
            calls = ls.flight.step(chunks, positions, loop_ctl, output, depth)
        ls.step_log.calls(calls)
        store_chunks(ls, chunks, output, depth)
        profile.end(rows=calls, own_rows=(ls.spec_drafts + 1) * int((~prefilling).sum()), prompt_tokens=sum(c["length"] for c in chunks), plans=ls.round_plans.made)
        return output, depth, calls

    # Own decode rows, as host arrays in the order they get in the graph buffers: fresh rows, then kept ones.
    decode_tokens = np.where(prefilling, 0, tokens_per_req)
    req_of_row = np.repeat(np.arange(num_reqs), decode_tokens)
    index_in_req = np.arange(len(req_of_row)) - np.repeat(np.cumsum(decode_tokens) - decode_tokens, decode_tokens)
    slot_of_row = input_batch.idx_mapping_np[:num_reqs][req_of_row]
    if input_batch.prefill_len_np[0] == 0:
        ls.spec_kept[:] = 0     # a made-up step: it takes the slots of earlier warm-up requests, but no draft pass ran for it
    kept = index_in_req < ls.spec_kept[slot_of_row]
    order = np.concatenate([np.flatnonzero(~kept), np.flatnonzero(kept)])
    req_of_row, index_in_req, slot_of_row = req_of_row[order], index_in_req[order], slot_of_row[order]
    rows_np = (starts[req_of_row] + index_in_req).astype(np.int64)
    n_all = len(order)
    n_fresh = n_all - int(kept.sum())
    assert n_all <= ls.graph_sizes[-1]
    first_exit, seq_bound, own_rows = total, torch.zeros(0, dtype=torch.int32), slice(0, 0)
    if n_all:
        if n_all == embeddings.shape[0] == num_reqs and n_fresh == n_all:
            # One row per request, all of them decoding, in order: slices, nothing goes from the host to the GPU.
            own_rows, table = slice(0, n_all), block_tables[0][:n_all]
        else:
            own_rows = async_tensor_h2d(rows_np, device)
            table = block_tables[0][:num_reqs][async_tensor_h2d(req_of_row, device, torch.int64)]
        first_exit = first_exit_of(ls, ls.step_ctl_np[rows_np])
        # Upper bounds of the lengths: with self-speculation the host does not know yet how many proposals were kept.
        seq_bound = torch.from_numpy((input_batch.num_computed_tokens_np[:num_reqs][req_of_row] + index_in_req + 1).astype(np.int32))

    def load(at, upto):
        """Own rows at .. upto - 1 of that order into the buffer rows of the same numbers."""
        rows = own_rows if isinstance(own_rows, slice) else own_rows[at:upto]
        ls.g_positions[at:upto] = positions[rows]
        ls.g_seq_lens[at:upto] = positions[rows] + 1
        ls.g_base_table[at:upto] = table[at:upto]
        ls.g_base_slots[0, at:upto] = slot_mappings[0, rows]
        ls.g_ctl[at:upto] = loop_ctl[rows]
        ls.g_last_loop[at:upto] = total - 1
        return rows

    n = n_fresh
    if n_fresh:
        rows = load(0, n_fresh)
        model.loop_graph_begin(ls.g_state, slice(0, n_fresh), embeddings[rows])
    mixed = dict(context=None)      # what mixed_call keeps between the calls of this step
    # Drop the exited rows once, after loop shrink_after? Only in a step of many own decode rows and nothing
    # else, and only if a row can have exited by then.
    shrink_after, shrunk = model.loop_shrink_after, None
    ls.shrink_steps += 1
    may_shrink = (0 < model.loop_shrink_rows <= n_all and not chunks and first_exit <= shrink_after
                  and (n_fresh == n_all or shrink_after >= ls.spec_loops)
                  and (SHRINK_EVERY < 2 or ls.shrink_steps % SHRINK_EVERY == 0))
    profile.mark("fill")
    prompt_tokens = sum(c["length"] for c in chunks)
    groups = None       # the rows as co-read groups, once they are all in the same loop

    # Every step makes as many calls as the model has loops: a row that has exited goes through the later
    # calls too, with its output frozen, unless the step drops its exited rows (drop_exited_rows).
    first_call = ls.spec_loops if n_all and not n_fresh and not chunks else 0      # nothing to do before the kept rows join
    for call in range(first_call, total if n_all or chunks else 0):
        if n_fresh < n_all and call == ls.spec_loops:
            load(n_fresh, n_all)
            slot = async_tensor_h2d(slot_of_row[n_fresh:], device, torch.int64)
            passes = async_tensor_h2d(index_in_req[n_fresh:], device)
            for name, buffer in ls.g_state.items():
                buffer[n_fresh:n_all] = ls.spec_state[name][slot, passes]
            if SPEC_CHECK:
                assert (ls.spec_position[slot, passes] == ls.g_positions[n_fresh:n_all]).all(), "a kept state of another position"
                assert (ls.spec_token[slot, passes] == input_batch.input_ids[own_rows[n_fresh:]]).all(), "a kept state of another token"
            n = n_all
            profile.mark("join")
            if ls.block_passes is not None and not chunks and not ls.guests.tasks:
                groups, may_shrink = join_groups(ls, req_of_row, index_in_req, tokens_per_req, table, seq_bound), False
                profile.mark("group")
        ls.guests.poll()
        may_shrink = may_shrink and not ls.guests.tasks     # a step that has had a guest in any call stays as it is
        if may_shrink and call == shrink_after:
            shrunk = drop_exited_rows(ls, n, seq_bound)
            if shrunk is not None:
                n, seq_bound = shrunk[0], shrunk[4]
            profile.mark("shrink")
            if n == 0:
                break       # every row has exited
        if groups is not None:
            P, where, group_bound = groups
            ls.block_passes.call(P, group_bound, ls.round_kind(call, first_exit)[0])
            calls.append(P * (ls.spec_drafts + 1))
            profile.mark("replay")
            continue
        calls.append(masked_call(ls, n, seq_bound[:n], chunks, torch.full((n,), call, dtype=torch.int64),
                                 ls.round_kind(call, first_exit) if n else (0, False), mixed))
        if READOUTS and n and not ls.spec_drafts:
            s = ls.g_state
            logits = model.compute_logits(torch.where(s["done"][:n].unsqueeze(-1), s["out"][:n], s["hidden"][:n]))
            # Two tokens can have the same logit in bf16: the sampler takes the one argmax names, so that one comes first.
            top = logits.float().scatter_add(1, logits.argmax(dim=-1, keepdim=True), torch.full((n, 1), 1e-4, device=device)).topk(5, dim=-1)
            if call == 0:
                ls.readouts.append(dict(requests=[input_batch.req_ids[r] for r in req_of_row], ids=[], logits=[]))
            ls.readouts[-1]["ids"].append(top.indices.cpu().tolist())
            ls.readouts[-1]["logits"].append(top.values.cpu().tolist())
            ls.readouts[-1]["exit"] = s["exit_depth"][:n].cpu().tolist()      # after the last loop: where every row exited

    if groups is not None:
        output[own_rows], depth[own_rows] = ls.g_state["out"][where].to(output.dtype), ls.g_state["exit_depth"][where]
    elif shrunk is not None:
        _, places, out, exit_depth, _ = shrunk
        if n:
            out[places], exit_depth[places] = ls.g_state["out"][:n], ls.g_state["exit_depth"][:n]
        output[own_rows], depth[own_rows] = out.to(output.dtype), exit_depth
    elif n:
        output[own_rows] = ls.g_state["out"][:n].to(output.dtype)
        depth[own_rows] = ls.g_state["exit_depth"][:n]
    store_chunks(ls, chunks, output, depth)
    if ls.spec_drafts:
        ls.spec_kept[input_batch.idx_mapping_np[:num_reqs]] = 0    # used up; draft_masked sets them again
    profile.mark("output")
    profile.end(rows=calls, own_rows=n_all, prompt_tokens=prompt_tokens, plans=ls.round_plans.made)
    ls.step_log.calls(calls)
    return output, depth, calls


def draft_masked(ls, input_batch, num_sampled, last_sampled, num_computed, drafts):
    """Self-speculation in the masked by-round engine: propose drafts.shape[1] tokens for every request that has
    just sampled one (the others get -1), in as many passes of the model's first d loops.

    Like LoopedModelState.draft, with two differences. The passes run through masked_call: guests of this card
    join them as they join the calls of a step, and the host waits for nothing. And each token keeps its
    request's exit settings: a token that exits within the first d loops proposes from its exit loop, and its
    K/V is in the later loops' KV at once, as in a step."""
    drafts.fill_(-1)
    num_reqs = input_batch.num_reqs
    ls.spec_kept[input_batch.idx_mapping_np[:num_reqs]] = 0
    k = drafts.shape[1]
    # Who has sampled a token: every decoding request, and those whose prompt ended in this step.
    ends = input_batch.num_computed_prefill_tokens_np[:num_reqs] + input_batch.num_scheduled_tokens[:num_reqs]
    reqs = np.flatnonzero(~input_batch.is_prefilling_np[:num_reqs] | (ends >= input_batch.prefill_len_np[:num_reqs]))
    n = len(reqs)
    if not n or not k or ls.attn_args is None:
        return
    if ls.loop_graphs is None:
        ls.capture_graphs()
    model, device, profile = ls.model, ls.device, ls.profile
    profile.begin("draft_masked")
    _, block_tables, _, _, kv_cache_config = ls.attn_args
    block_size = kv_cache_config.kv_cache_groups[0].block_size
    slot_np = input_batch.idx_mapping_np[:num_reqs][reqs]
    every = n == num_reqs
    reqs_dev = slice(0, n) if every else async_tensor_h2d(reqs, device, torch.int64)
    slot = input_batch.idx_mapping[:num_reqs][reqs_dev]
    table = block_tables[0][:num_reqs][reqs_dev]
    active = num_sampled[:num_reqs][reqs_dev] > 0
    tokens = last_sampled.view(-1)[slot].to(torch.int64)
    first = num_computed[slot].to(torch.int64)       # position of the token just sampled
    ctl = np.stack([ls.req_threshold[slot_np], ls.req_min_loops[slot_np], ls.req_max_loops[slot_np]], axis=1).astype(np.float32)
    first_exit = first_exit_of(ls, ctl)
    ls.g_base_table[:n] = table
    ls.g_ctl[:n] = async_tensor_h2d(ctl, device)
    ls.g_last_loop[:n] = ls.total_loops - 1
    bound = input_batch.seq_lens_cpu_upper_bound[:num_reqs][torch.from_numpy(reqs)].to(torch.int32)
    profile.mark("fill")
    calls = []
    for j in range(k):
        position = first + j
        # A request at the end of its context has no room for proposals: its row writes nothing and proposes -1.
        column = torch.div(position, block_size, rounding_mode="floor")
        active = active & (column < table.shape[1])
        column = column.clamp(max=table.shape[1] - 1)
        model.loop_graph_begin(ls.g_state, slice(0, n), model.embed_input_ids(tokens))
        ls.g_positions[:n] = position
        ls.g_seq_lens[:n] = torch.clamp(position + 1, max=table.shape[1] * block_size)
        block = table.gather(1, column.unsqueeze(1)).squeeze(1)
        ls.g_base_slots[0, :n] = torch.where(active, block * block_size + position % block_size, PAD_SLOT_ID)
        ls.masked_plan = None
        mixed = dict(context=None)
        profile.mark("fill")
        for loop in range(ls.spec_loops):
            calls.append(masked_call(ls, n, bound + j + 1, [], torch.full((n,), loop, dtype=torch.int64), ls.round_kind(loop, first_exit), mixed))
        for name, buffer in ls.g_state.items():
            ls.spec_state[name][slot, j] = buffer[:n]
        ls.spec_position[slot, j] = torch.where(active, position, -1)
        ls.spec_token[slot, j] = tokens
        state = ls.g_state
        hidden = torch.where(state["done"][:n].unsqueeze(-1), state["out"][:n], state["hidden"][:n]) if first_exit <= ls.spec_loops else state["hidden"][:n]
        tokens = model.compute_logits(hidden).argmax(-1)
        drafts[reqs_dev, j] = torch.where(active, tokens, -1).to(drafts.dtype)
        profile.mark("propose")
    ls.spec_kept[slot_np] = k
    ls.step_log.calls(calls)
    profile.end(rows=calls, own_rows=n, prompt_tokens=0, plans=ls.round_plans.made)
    ls.log_loop_rows(calls, on_graphs=True, kind="draft_rows")


@torch.inference_mode()
def relay_rounds(worker, budget_ms=20.0):
    """Sent by the engine process when the instance has no step of its own: compute the guests that are due, call
    after call, until the time is up or none has come for 2 ms (a step of the instance that arrives meanwhile
    waits for this function). Returns how many calls it made."""
    from .loop_state import LoopedModelState

    ls = LoopedModelState.current
    if ls.loop_graphs is None:
        ls.capture_graphs()
    ls.masked_plan = None
    nobody, mixed = torch.zeros(0, dtype=torch.int32), dict(context=None)
    calls, t0 = 0, time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < budget_ms:
        ls.guests.poll()
        if not ls.guests.tasks:
            if not ls.guests.socket.poll(2):
                break
            continue
        masked_call(ls, 0, nobody, [], nobody.to(torch.int64), (0, False), mixed)
        calls += 1
    return calls


def relay_connect(worker, where, index, max_chunk_tokens, kv_slots=0, chunk_tokens=0):
    """Sent once by the engine process: open this card's sockets for guest work, in the directory `where`."""
    from .loop_state import LoopedModelState

    ls = LoopedModelState.current
    if ls is None or ls.guests is None:
        raise ValueError('the round relay needs hf_overrides {"loop_relay": true} (with loop_compact, loop_graphs, loop_exit_mode masked and the folded KV layout)')
    runner = worker.model_runner
    with torch.inference_mode():
        # The graphs and their buffers take their shapes from a step. One made-up step now, with the KV cache in
        # its final size, so that guests can be computed before the unit has had a request of its own.
        runner._dummy_run(runner.decode_query_len, uniform_decode=True)     # one request: 1 row, or 1 + K with self-speculation
        if ls.loop_graphs is None:
            ls.capture_graphs()
    ls.guests.connect(where, index, max_chunk_tokens, kv_slots, chunk_tokens)
    return {
        "kv_area": ls.guests.area,
        "loops": int(ls.total_loops),
        "block_size": int(runner.kv_cache_config.kv_cache_groups[0].block_size),
        "kv_groups": len(runner.kv_cache_config.kv_cache_groups),
        "max_model_len": int(runner.max_model_len),
        "has_step_shapes": ls.attn_args is not None,
    }


def looped_readouts(worker):
    from .loop_state import LoopedModelState

    ls = LoopedModelState.current
    out, ls.readouts = ls.readouts, []
    return out


def relay_stats(worker):
    from .loop_state import LoopedModelState

    return dict(LoopedModelState.current.guests.stats)
