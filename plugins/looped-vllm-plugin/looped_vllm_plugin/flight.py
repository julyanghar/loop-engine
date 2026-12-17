"""More self-speculation modes of the masked by-round engine (loop_exit_mode masked), next to the block mode
(relay_rounds.py) and WaveFront (wave.py): screening, PackLoop and CopyLoop.

In all of them a request has several tokens in flight, and which token starts, waits or is dropped is decided on the GPU
after every call, so the host launches one call after the other without waiting. A step makes as many calls as the model
has loops. Tokens that have done all loops and follow from what is before them go back as rows of the step, as in wave.py:
vLLM's sampler reads out every one of them, finds the next one in its input, and takes them all.

speculator_options:
  {"mode": "screen", "draft_loops": 1, "margin": 0.125}
      LoopCache's first method. Every token proposes the next one from its first loop, as in WaveFront with depth 1; but
      after every call all tokens in flight are read out, and the oldest one whose readout prefers another token than the
      one behind it, by `margin` in logits or more, replaces that one and drops what was built on it.
  {"mode": "pack", "draft_loops": 1, "block": 3, "least": 1[, "margin": 0.125]}
      PackLoop with a fixed block. Loop 0 takes one new token in every call. The later loops
      take up to `block` tokens that have done loop 0 and move them on together, one loop per call; the next block
      starts when the last one is done and at least `least` tokens wait. With a margin: screening inside the block. With
      "copies": k the new token brings up to k copied ones along in loop 0, as in CopyLoop.
  {"mode": "copy", "draft_loops": 1, "copies": 6}
      CopyLoop. What is in flight are groups: a head and up to `copies` tokens copied from behind the latest earlier
      place in prompt and output where the last 4 (else 3, 2, 1) tokens occur. After its first draft_loops loops a group
      is cut at the first token its readouts do not agree with, and the last readout heads the next group.
  {"mode": "two", "draft_loops": 1}
      LoopSpec with its depths 1 and 2. The readout after the second loop starts a second candidate for the next position
      when it is another token than the first; both go on until the token before them has done all loops. Needs
      LOOPED_SCRATCH_BLOCKS >= 4 * max_num_seqs in the environment (KV blocks vLLM does not know of, for the second
      ones) and enable_extensible_kv_cache=False.
  "coread": true hands rows of one request and one loop to the attention as one sequence (coread.py).

Every request has the same fixed places for its tokens, [request, place]; the rows of the places that run in every call
are laid out by coread.Passes, and tokens that wait keep their state in rows behind those.

A step without prompt chunks is one CUDA graph: for every call it writes what the call reads, runs the loop, reads out and
decides what comes next. All of it works on tensors with one row per request of the
graph (padded to coread.REQUEST_SIZES) that stay at their address, the registers. A step with prompt chunks runs the same
code eagerly.
"""
import os

import numpy as np
import torch

from vllm.forward_context import create_forward_context, override_forward_context
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer

from .coread import Passes, capture, request_size

MODES = ("screen", "pack", "copy", "two")


def lookahead_of(options, drafts):
    """Positions behind the rows of a step for which vLLM must reserve KV blocks: as many as can be in flight."""
    if options["mode"] == "pack":
        return int(options["block"]) + waiting_of(options) + int(options.get("copies", 0))
    return drafts


def make_mode(ls, options, drafts):
    mode = options["mode"]
    cls = {"screen": Screen, "pack": Pack, "copy": Copy, "two": Two}[mode]
    return cls(ls, options, drafts)


class Step:
    """The own decode requests of one engine step: where their tokens come from and where the finished ones go."""

    def __init__(self, ls, positions, loop_ctl, output, depth, lookahead):
        input_batch, block_tables, _, _, kv_cache_config = ls.attn_args
        device = ls.device
        num_reqs = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[: num_reqs + 1]
        reqs = np.flatnonzero(~input_batch.is_prefilling_np[:num_reqs])
        n = self.n = len(reqs)
        reqs_dev = slice(0, n) if n == num_reqs else async_tensor_h2d(reqs, device, torch.int64)
        self.first_np = starts[reqs].astype(np.int64)
        self.first_row = async_tensor_h2d(self.first_np, device)
        self.room = async_tensor_h2d(np.diff(starts)[reqs], device, torch.int64)        # rows vLLM gave the request
        slot_np = self.slot_np = input_batch.idx_mapping_np[:num_reqs][reqs]
        self.slot = input_batch.idx_mapping[:num_reqs][reqs_dev].to(torch.int64)
        self.go_on = async_tensor_h2d(ls.req_greedy[slot_np], device)                   # may start tokens on its own
        self.table = block_tables[0][:num_reqs][reqs_dev]
        self.block_size = kv_cache_config.kv_cache_groups[0].block_size
        self.capacity = self.table.shape[1] * self.block_size
        self.ids = input_batch.input_ids                                                # vLLM's buffer
        self.head_token = self.ids[self.first_row].to(torch.int64)
        self.head_position = positions[self.first_row].to(torch.int64)
        # vLLM has reserved KV blocks for the rows it gave the request and `lookahead` more positions.
        self.last_position = torch.clamp(self.head_position + self.room - 1 + lookahead, max=self.capacity - 1)
        self.ctl = loop_ctl[self.first_row]
        most_rows = int(np.diff(starts)[reqs].max())
        self.bound = np.minimum(input_batch.num_computed_tokens_np[:num_reqs][reqs] + most_rows + lookahead + 1, self.capacity)
        self.count = output.shape[0]
        self.outputs, self.depths = output.new_zeros((self.count + 1, output.shape[1])), depth.new_zeros(self.count + 1)
        self.out_ids = torch.cat([self.ids[: self.count], self.ids.new_zeros(1)])
        self.completed = torch.zeros(n, dtype=torch.int64, device=device)
        self.lost = torch.zeros(n, dtype=torch.bool, device=device)     # finished a token vLLM gave no row for: starts over in the next step
        self.nowhere = self.count       # row of `outputs` for what goes nowhere

    # What the calls read and write, one row per request
    PER_REQUEST = ("first_row", "room", "go_on", "table", "last_position", "completed", "lost", "slot")

    def deliver(self, mask, token, out, exit_depth):
        """[request, m]: rows that have finished, in the order of their positions. They fill the next rows of the request."""
        mask = mask & ~self.lost.unsqueeze(1)
        place = self.completed.unsqueeze(1) + torch.cumsum(mask, dim=1) - 1
        fits = mask & (place < self.room.unsqueeze(1))
        row = torch.where(fits, self.first_row.unsqueeze(1) + place, self.nowhere).view(-1)
        self.outputs[row] = out.reshape(len(row), -1).to(self.outputs.dtype)
        self.depths[row] = exit_depth.reshape(-1)
        self.out_ids[row] = token.reshape(-1).to(self.out_ids.dtype)
        self.completed += fits.sum(dim=1)
        self.lost |= (mask & ~fits).any(dim=1)


def first_true(mask):
    """[request, m] -> (is there one, index of the first one)."""
    return mask.any(dim=1), mask.to(torch.int32).argmax(dim=1)


class Mode:
    fresh = slice(0, 1)         # the places new tokens enter
    own = ("token", "position", "valid", "depth")       # [request, ...] tensors of a mode that the calls change

    def __init__(self, ls, parts, stored, drafts, completes, lookahead, name):
        self.ls, self.parts, self.stored, self.lookahead = ls, parts, stored, lookahead
        self.running = sum(q * per for q, per in parts)         # places that run in every call
        self.places = self.running + stored
        if drafts != completes - 1:
            raise ValueError(f"{name}: a step can finish {completes} tokens of a request, so num_speculative_tokens must be {completes - 1}, not {drafts}")
        self.passes = None      # allocated in the first step
        n, p, device = ls.max_num_reqs, self.places, ls.device
        self.kept = {"token": torch.zeros((n, p), dtype=torch.int64, device=device), "position": torch.zeros((n, p), dtype=torch.int64, device=device),
                     "valid": torch.zeros((n, p), dtype=torch.bool, device=device), "depth": torch.zeros((n, p), dtype=torch.int64, device=device)}
        self.kept_state = None
        self.registers, self.graphs = {}, {}

    def add_request(self, slot, new_req_data):
        self.kept["valid"][slot] = False

    def kv(self):
        tensor = self.ls.model.loop_graph_kv()[0][0].kv_cache
        return tensor.data_ptr(), tuple(tensor.shape)

    def stale(self):
        """Nothing allocated yet, or for another KV cache: vLLM runs made-up steps on a small one before it makes the real one."""
        return self.passes is None or self.allocated_for != self.kv()

    def allocate(self):
        ls = self.ls
        self.allocated_for, self.registers, self.graphs = self.kv(), {}, {}
        most = request_size(ls.max_num_reqs)
        ls.allocate_buffers(most * self.places)
        ls.prepare_host_planners(most * self.running)
        self.passes = Passes(ls, self.parts, ls.max_num_reqs)
        self.kept_state = {name: b.new_zeros((ls.max_num_reqs, self.places, *b.shape[1:])) for name, b in ls.g_state.items()}

    # ---- one step
    def step(self, chunks, positions, loop_ctl, output, depth):
        """The calls of a step. Fills the rows of the decode requests in `output` and `depth`; returns the rows of every call."""
        from .relay_rounds import first_exit_of

        ls = self.ls
        s = self.s = Step(ls, positions, loop_ctl, output, depth, self.lookahead)
        # vLLM's made-up steps at the start: the KV cache may not be there yet in its full size.
        self.made_up = ls.attn_args[0].prefill_len_np[0] == 0
        n = s.n
        P = n if chunks else request_size(n)
        rows_of = self.passes.place_rows(P, self.stored)
        self.P, self.rows_of = P, rows_of
        self.rows, self.flat = rows_of[:n], rows_of[:n].reshape(-1)
        self.run_rows = rows_of[:n, : self.running].reshape(-1)
        state = ls.g_state
        # What stays the same in this step: the requests' settings and block tables; and the rows of nobody.
        ls.g_ctl[self.run_rows] = s.ctl.repeat_interleave(self.running, dim=0)
        # index_fill_: assigning a number through an index tensor makes the host wait until the GPU is done with everything.
        ls.g_last_loop.index_fill_(0, self.run_rows, ls.total_loops - 1)
        for k, kind in enumerate(self.passes.kinds):
            groups = self.passes.group_rows(P, k)
            kind.base_table[groups[:n].reshape(-1)] = s.table.repeat_interleave(groups.shape[1], dim=0)
            kind.seq_lens[: groups.numel()] = kind.q
        if n < P:
            nobody = rows_of[n:, : self.running].reshape(-1)
            for tensor, value in ((state["done"], True), (state["depth"], 0.0), (ls.g_positions, 0), (ls.g_base_slots[0], PAD_SLOT_ID)):
                tensor.index_fill_(0, nobody, value)
        self.load()
        first_exit = first_exit_of(ls, ls.step_ctl_np[s.first_np])
        later = max(0, ls.total_loops - first_exit)     # loops still to come for a row that exits as early as it may
        ls.profile.mark("fill")
        calls = []
        if chunks:
            for call in range(ls.total_loops):
                self.place()
                self.eager_call(chunks, later, call)
                self.after_call(call)
                calls.append(n * self.running + sum(c["length"] for c in chunks))
                ls.profile.mark("eager")
        else:
            self.passes.plan(P, s.bound)
            shape = self.enter_registers()
            ls.profile.mark("registers")
            self.graph_step(shape, later)
            calls = [P * self.running] * ls.total_loops
            ls.profile.mark("replay")
            self.leave_registers()
        self.save()
        output.copy_(s.outputs[: s.count])
        depth.copy_(s.depths[: s.count])
        s.ids[: s.count] = s.out_ids[: s.count]
        ls.profile.mark("output")
        return calls

    def after_call(self, call):
        self.depth += 1
        s = self.s
        self.limit = s.last_position if call < self.ls.total_loops - 1 else torch.full_like(s.last_position, s.capacity - 1)
        self.decide(call)

    # ---- calls as CUDA graphs
    def enter_registers(self):
        """The tensors of this step move to the registers of P requests; requests nobody has get empty ones."""
        s, n, P = self.s, self.s.n, self.P
        shape = (P,) + tuple(getattr(self, name).shape[1:] for name in self.own)
        if shape not in self.registers:
            new = lambda x: x.new_zeros((P, *x.shape[1:]))
            self.registers[shape] = ({name: new(getattr(s, name)) for name in s.PER_REQUEST}, {name: new(getattr(self, name)) for name in self.own})
        if not hasattr(self, "outputs"):
            most = self.ls.max_num_tokens
            self.outputs = (s.outputs.new_zeros((most + 1, s.outputs.shape[1])), s.depths.new_zeros(most + 1), s.out_ids.new_zeros(most + 1))
        self.before = (s, n, self.rows, self.flat, self.run_rows)
        for owner, registers in zip((s, self), self.registers[shape]):
            for name, register in registers.items():
                register[:n] = getattr(owner, name)
                if n < P:
                    register[n:] = 0
                setattr(owner, name, register)
        count = s.count
        for name, register in zip(("outputs", "depths", "out_ids"), self.outputs):
            register[:count] = getattr(s, name)[:count]
            setattr(s, name, register)
        s.n, s.nowhere = P, self.outputs[0].shape[0] - 1
        # A graph keeps the addresses of the tensors it was captured with: these must stay too, not only what they say.
        self.rows, self.flat, self.run_rows = self.passes.fixed_rows(P, self.stored)
        return shape

    def leave_registers(self):
        s, n, self.rows, self.flat, self.run_rows = self.before
        s.n = n
        for owner, names in ((s, s.PER_REQUEST), (self, self.own)):
            for name in names:
                setattr(owner, name, getattr(owner, name)[:n])

    def graph_step(self, shape, later):
        """All calls of the step as one graph: between two graphs the GPU would stand idle for about 0.25 ms."""
        def run():
            for call in range(self.ls.total_loops):
                self.place()
                self.passes.run(self.P, later)
                self.after_call(call)
                for name, register in self.registers[shape][1].items():
                    register.copy_(getattr(self, name))
                    setattr(self, name, register)

        if self.made_up or os.environ.get("FLIGHT_EAGER") == "1":       # the second: tests, the same code without graphs
            run()
        elif (shape, later) in self.graphs:
            self.graphs[shape, later].replay()
        else:       # the first one of its kind runs as it is, and is captured afterwards
            run()
            self.graphs[shape, later] = capture(self.ls, run)

    def load(self):
        """What the last step left in flight. It counts if its oldest token is the one vLLM now waits for; else the
        request starts over from that one."""
        s = self.s
        self.token, self.position, self.valid, self.depth = (self.kept[k][s.slot] for k in ("token", "position", "valid", "depth"))
        for name, b in self.ls.g_state.items():
            b[self.flat] = self.kept_state[name][s.slot].flatten(0, 1)
        self.load_more()
        there, oldest = self.oldest()
        oldest = oldest.unsqueeze(1)
        same = there & (self.token.gather(1, oldest).squeeze(1) == s.head_token) & (self.position.gather(1, oldest).squeeze(1) == s.head_position)
        self.valid &= same.unsqueeze(1)
        self.restart(~same)
        self.limit = s.last_position
        token, position, valid = self.enter(s.head_token, s.head_position, ~same)
        self.start(token, position, valid, ~same)

    def save(self):
        s = self.s
        valid = self.valid & ~s.lost.unsqueeze(1)
        for name, value in (("token", self.token), ("position", self.position), ("valid", valid), ("depth", self.depth)):
            self.kept[name][s.slot] = value
        for name, b in self.ls.g_state.items():
            self.kept_state[name][s.slot] = b[self.flat].view(s.n, self.places, *b.shape[1:])
        self.save_more()

    def load_more(self):
        pass

    def save_more(self):
        pass

    def restart(self, who):
        pass

    def enter(self, token, position, valid):
        """The new token of every request as the tokens of the fresh places: [request, fresh places] each."""
        return token.unsqueeze(1), position.unsqueeze(1), valid.unsqueeze(1)

    def start(self, token, position, valid, who=None):
        """Tokens into the fresh places, before their first loop. who: only these requests (None: all)."""
        f, state = self.fresh, self.ls.g_state
        rows = self.rows[:, f].reshape(-1)
        if who is not None:
            some = who.unsqueeze(1)
            token, position, valid = (torch.where(some, new, old[:, f]) for new, old in ((token, self.token), (position, self.position), (valid, self.valid)))
        self.token[:, f], self.position[:, f], self.valid[:, f] = token, position, valid
        hidden = self.ls.model.embed_input_ids(torch.where(valid, token, 0).view(-1))
        if who is None:
            # What the model's loop_graph_begin does, in a form that can be captured (no value comes from the host).
            state["hidden"].index_copy_(0, rows, hidden.to(state["hidden"].dtype))
            for name, value in (("remaining", 1.0), ("pending", False), ("depth", 0.0), ("done", False), ("exit_depth", 0.0)):
                state[name].index_fill_(0, rows, value)
            self.depth[:, f] = 0
            return
        some = some.expand(-1, token.shape[1]).reshape(-1)
        self.depth[:, f] = torch.where(who.unsqueeze(1), 0, self.depth[:, f])
        state["hidden"][rows] = torch.where(some.unsqueeze(1), hidden.to(state["hidden"].dtype), state["hidden"][rows])
        for name, value in (("remaining", 1.0), ("pending", False), ("depth", 0.0), ("done", False), ("exit_depth", 0.0)):
            state[name][rows] = torch.where(some, value, state[name][rows]).to(state[name].dtype)

    def move(self, source, valid, depth):
        """Tokens go to other places: place p takes what place source[:, p] holds. valid, depth: of the places afterwards.
        The fresh places are filled by `start` after this."""
        self.token, self.position = self.token.gather(1, source), self.position.gather(1, source)
        self.valid, self.depth = valid, depth
        rows = self.rows.gather(1, source).view(-1)
        for b in self.ls.g_state.values():
            b[self.flat] = b[rows]

    def place(self):
        """Everything a call reads besides the states of the rows."""
        ls, s, r = self.ls, self.s, self.running
        at = self.position[:, :r].clamp(0, s.capacity - 1)
        block = s.table.gather(1, torch.div(at, s.block_size, rounding_mode="floor"))
        state = ls.g_state
        idle = ~self.runs()
        state["done"][self.run_rows] |= idle.view(-1)
        # All rows of a co-read group say which loop it is in, also those without a token. A group without any may say
        # anything, but a loop that exists.
        state["depth"][self.run_rows] = self.depth[:, :r].clamp(max=ls.total_loops - 1).reshape(-1).to(state["depth"].dtype)
        ls.g_positions[self.run_rows] = at.view(-1).to(ls.g_positions.dtype)
        ls.g_base_slots[0, self.run_rows] = (block.to(torch.int64) * s.block_size + at % s.block_size).view(-1).to(ls.g_base_slots.dtype)
        start = 0
        for k, (kind, (q, per)) in enumerate(zip(self.passes.kinds, self.parts)):
            last = at[:, start + q - 1 : start + per * q : q]           # the last row of every group
            kind.seq_lens[self.passes.group_rows(self.P, k)[: s.n].reshape(-1)] = (last + 1).reshape(-1).to(kind.seq_lens.dtype)
            start += per * q

    def runs(self):
        """Which of the running places hold a token that does its next loop in this call."""
        return self.valid[:, : self.running]

    def read(self, places):
        """What the rows of these places put out: logits, outputs, exit loops, each [request, place, ...]. A token that
        exited is read from its exit loop."""
        state, rows = self.ls.g_state, self.rows[:, places]
        shape, rows = rows.shape, rows.reshape(-1)
        out = torch.where(state["done"][rows].unsqueeze(-1), state["out"][rows], state["hidden"][rows])
        exit_depth = state["exit_depth"][rows]
        logits = self.ls.model.compute_logits(out)
        return logits.view(*shape, -1), out.view(*shape, -1), exit_depth.view(shape)

    def may_start(self, position, valid):
        s = self.s
        return valid & s.go_on & ~s.lost & (position <= self.limit)

    # ---- a call together with prompt chunks
    def eager_call(self, chunks, later, call):
        """One eager pass over the running rows and the chunks: the weights are read once. The attention is planned in the
        first call of the step, for the longest histories the step can have; after that only what the kernels read changes
        (lengths, pages, write slots), on the GPU, and the host waits for nothing. See relay_rounds.mixed_call."""
        ls, s, model, own = self.ls, self.s, self.ls.model, self.P * self.running
        state, device = ls.g_state, ls.device
        done, loop, base = state["done"][:own], state["depth"][:own].to(torch.int64), ls.g_base_slots[0, :own]
        if call == 0:
            self.together = self.plan_together(chunks)
        t = self.together
        loop_of, seq_lens, start = [], [], 0
        for kind, (q, per) in zip(self.passes.kinds, self.parts):
            groups = per * self.P
            loop_of.append(loop[start : start + groups * q].view(groups, q)[:, -1])
            # As in GroupKind.refresh: a group of which no row runs any more reads nothing.
            over = done[start : start + groups * q].view(groups, q).all(dim=1)
            seq_lens.append(torch.where(over, q, kind.seq_lens[:groups]))
            start += groups * q
        tables = torch.cat([kind.base_table[: per * self.P] for kind, (q, per) in zip(self.passes.kinds, self.parts)] + [t["chunk_tables"]])
        t["folded"].copy_(ls.fold_tables((tables,), torch.cat(loop_of + [t["chunk_loop"]]))[0])
        t["slots"][0, :own] = torch.where(done, PAD_SLOT_ID, ls.fold_slots(base, loop))
        t["slots"][0, own:] = ls.fold_slots(t["chunk_slots"], t["chunk_loop"][t["of_row"]])
        t["seq_lens"][: t["groups"]] = torch.cat(seq_lens)
        if ls.host_planners:
            ls.round_plans.patch_prompt_call(t["metadata"], t["seq_lens"], t["folded"])
        position = torch.cat([ls.g_positions[:own].to(torch.int64), t["chunk_position"]])
        later_slots = ls.later_slots(own, loop, base, later, True) + self.passes.mirror_slots(self.P, loop, done, later)
        hidden = torch.cat([state["hidden"][:own]] + [c["state"]["hidden"] for c in chunks])
        with override_forward_context(t["context"]):
            hidden = model.loop_run_masked(own, hidden, state, position, ls.g_ctl, later_slots)
        t["chunk_loop"] += 1
        at = own
        for c in chunks:
            c["state"]["hidden"] = hidden[at : at + c["length"]]
            c["state"]["depth"].add_(1.0)
            at += c["length"]
            c["loop"] += 1

    def plan_together(self, chunks):
        ls, s, P, device = self.ls, self.s, self.P, self.ls.device
        _, _, _, attn_groups, kv_cache_config = ls.attn_args
        lengths, ends = [], []
        for q, per in self.parts:
            lengths += [q] * (per * P)
            ends.append(np.tile(np.maximum(s.bound, q), per))
        groups = len(lengths)
        lengths += [c["length"] for c in chunks]
        ends = torch.from_numpy(np.concatenate(ends + [np.array([c["end"] for c in chunks])]).astype(np.int32))
        chunk_position, chunk_tables = torch.cat([c["position"] for c in chunks]), torch.stack([c["table"] for c in chunks])
        of_row = async_tensor_h2d(np.repeat(np.arange(len(chunks)), [c["length"] for c in chunks]), device)
        block = chunk_tables[of_row].gather(1, torch.div(chunk_position, s.block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
        seq_lens = async_tensor_h2d(ends, device)
        folded = torch.zeros((len(lengths), chunk_tables.shape[1]), dtype=chunk_tables.dtype, device=device)
        slots = torch.full((1, sum(lengths)), PAD_SLOT_ID, dtype=ls.g_base_slots.dtype, device=device)
        query_start = torch.from_numpy(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
        # Groups of several rows must not have their histories cut into pieces: see coread.GroupKind.
        whole = [b.disable_split_kv for b in ls.host_planners]
        for b in ls.host_planners:
            b.disable_split_kv = b.disable_split_kv or any(q > 1 for q, _ in self.parts)
        metadata = build_attn_metadata(
            attn_groups=attn_groups, num_reqs=len(lengths), num_tokens=int(query_start[-1]),
            query_start_loc_gpu=async_tensor_h2d(query_start, device), query_start_loc_cpu=query_start, max_query_len=max(lengths),
            seq_lens=seq_lens, max_seq_len=int(ends.max()), block_tables=(folded,), slot_mappings=slots, kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=ends, positions=None, is_prefilling=torch.ones(len(lengths), dtype=torch.bool),
        )
        for b, old in zip(ls.host_planners, whole):
            b.disable_split_kv = old
        return dict(
            metadata=metadata, context=create_forward_context(metadata, ls.vllm_config, slot_mapping=build_slot_mappings_by_layer(slots, kv_cache_config)),
            groups=groups, seq_lens=seq_lens, folded=folded, slots=slots, of_row=of_row, chunk_position=chunk_position, chunk_tables=chunk_tables,
            chunk_slots=block.to(torch.int64) * s.block_size + chunk_position % s.block_size, chunk_loop=async_tensor_h2d([c["loop"] for c in chunks], device, torch.int64),
        )


class Screen(Mode):
    """Place l: the token that has done l loops. A token that replaces another one starts in place 0 while older ones are
    further up, so there can be empty places between two tokens that follow each other."""

    def __init__(self, ls, options, drafts):
        loops = ls.total_loops
        super().__init__(ls, [(1, loops)], 0, drafts, loops, loops - 1, "screen mode")
        self.margin = float(options.get("margin", 0.0))

    def oldest(self):
        order = torch.arange(1, self.places + 1, device=self.ls.device)
        return self.valid.any(dim=1), (self.valid * order).argmax(dim=1)

    def decide(self, call):
        s, n, loops = self.s, self.s.n, self.places
        token, position, valid = self.token, self.position, self.valid
        logits, out, exit_depth = self.read(slice(0, loops))
        top, best = logits.max(dim=-1)
        # The token behind every token: in the nearest place below that holds one.
        lanes = torch.arange(loops, device=valid.device)
        below = torch.cummax(torch.where(valid, lanes, -1), dim=1).values
        below = torch.cat([torch.full_like(below[:, :1], -1), below[:, :-1]], dim=1)
        guess = token.gather(1, below.clamp(min=0))
        other = valid & (below >= 0) & (best != guess)
        wrong = other & (top - logits.gather(2, guess.unsqueeze(2)).squeeze(2) >= self.margin)
        wrong[:, -1] = valid[:, -1] & ((below[:, -1] < 0) | other[:, -1])      # after the last loop there is no doubt left
        s.deliver(valid[:, -1:], token[:, -1:], out[:, -1:], exit_depth[:, -1:])
        # The oldest token with a wrong one behind it decides: what is behind it goes, its readout comes next.
        # Without one the token in place 0 proposes the next.
        fix = (wrong * (lanes + 1)).amax(dim=1)
        source = (fix - 1).clamp(min=0).unsqueeze(1)
        new, at = best.gather(1, source).squeeze(1), position.gather(1, source).squeeze(1) + 1
        fresh = self.may_start(at, valid.gather(1, source).squeeze(1))
        stays = valid & (lanes >= (fix - 1).unsqueeze(1))
        up = torch.cat([torch.zeros_like(lanes[:1]), lanes[:-1]]).expand(n, -1)
        self.move(up, torch.cat([stays[:, :1] & False, stays[:, :-1]], dim=1) & ~s.lost.unsqueeze(1), lanes.repeat(n, 1))
        self.start(*self.enter(new, at, fresh))


class Copying:
    """For modes whose new tokens come as groups: a head and up to `copies` tokens copied from behind the latest earlier
    place that looks the same. `text`: the token at every position of a request, along the path in flight."""

    def init_texts(self, copies):
        self.copies = copies
        self.texts = torch.zeros((self.ls.max_num_reqs, self.ls.max_model_len + 1), dtype=torch.int32, device=self.ls.device)

    def add_text(self, slot, new_req_data):
        ids = torch.as_tensor(list(new_req_data.prefill_token_ids), dtype=torch.int32)
        self.texts[slot, : len(ids)] = async_tensor_h2d(ids, self.ls.device)

    def load_text(self):
        # As many positions as any token of this step can have; in few sizes, for the graphs.
        most = int(self.s.bound.max()) + 1
        self.text = self.texts[self.s.slot, : min(next(1024 * 2**i for i in range(20) if 1024 * 2**i >= most), self.texts.shape[1])]

    def save_text(self):
        self.texts[self.s.slot, : self.text.shape[1]] = self.text

    def group_of(self, token, position, valid):
        """[request, 1 + copies]: the tokens of the group of this head, their positions, and which of them there are. The
        group stands at the end of its places."""
        last = position.clamp(0, self.text.shape[1] - 1)
        here = last.unsqueeze(1)
        text = self.text
        text.scatter_(1, here, torch.where(valid.unsqueeze(1), token.unsqueeze(1).to(text.dtype), text.gather(1, here)))
        count, copies = lookup(text, last, self.copies)
        count = torch.minimum(count, (self.limit - position).clamp(min=0)).unsqueeze(1)
        index = torch.arange(self.copies + 1, device=text.device) - (self.copies - count)       # 0: the head
        group = torch.where(index == 0, token.unsqueeze(1), copies.gather(1, (index - 1).clamp(0, self.copies - 1)).to(torch.int64)) if self.copies else token.unsqueeze(1)
        at, there = position.unsqueeze(1) + index, (index >= 0) & valid.unsqueeze(1)
        spot = at.clamp(0, text.shape[1] - 1)
        # Where the group has no token the text stays as it is.
        text.scatter_(1, spot, torch.where(there, group.to(text.dtype), text.gather(1, spot)))
        return group, at, there


def cut(token, valid, best):
    """A group [request, place] after its first loops: which rows stay (up to the first one whose readout is not the token
    behind it), and the place of the last one, whose readout comes next."""
    members = torch.arange(valid.shape[1], device=valid.device)
    inside = torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], dim=1)
    miss, first = first_true(valid & inside & (best != torch.cat([token[:, 1:], token[:, :1]], dim=1)))
    end = torch.where(miss, first, (valid * (members + 1)).argmax(dim=1)).unsqueeze(1)
    return valid & (members <= end), end


class Pack(Copying, Mode):
    """Places 0 .. m - 1: the new tokens, in loop 0: one, or with {"copies": m - 1} a group of CopyLoop. The next q places:
    the block, in one loop, at the end of these places. Then the tokens that have done loop 0 and wait, oldest first.
    `held`: the new ones do not run yet, there may be no room for them to wait."""

    def __init__(self, ls, options, drafts):
        loops, q, m = ls.total_loops, int(options["block"]), 1 + int(options.get("copies", 0))
        self.q, self.m, self.least, self.wait = q, m, int(options.get("least", 1)), waiting_of(options)
        if not 1 <= self.least <= q:
            raise ValueError("pack mode needs 1 <= least <= block")
        margin = options.get("margin")
        self.margin = None if margin is None else float(margin)
        self.fresh = slice(0, m)
        blocks = -(-loops // (loops - 1))                   # blocks that can end in one step
        parts = [(m, 1), (q, 1)] if options.get("coread") and q > 1 else [(1, m + q)]
        super().__init__(ls, parts, self.wait, drafts, blocks * q, lookahead_of(options, drafts), "pack mode")
        assert self.wait >= loops - 1, "pack mode is written for models of up to 4 loops"
        self.kept["held"] = torch.zeros(ls.max_num_reqs, dtype=torch.bool, device=ls.device)
        self.own = Mode.own + (("held", "text") if m > 1 else ("held",))
        if m > 1:
            self.init_texts(m - 1)

    def add_request(self, slot, new_req_data):
        super().add_request(slot, new_req_data)
        self.kept["held"][slot : slot + 1] = False      # one element by itself would make the host wait for the GPU
        if self.m > 1:
            self.add_text(slot, new_req_data)

    def load_more(self):
        self.held = self.kept["held"][self.s.slot]
        if self.m > 1:
            self.load_text()

    def save_more(self):
        self.kept["held"][self.s.slot] = self.held
        if self.m > 1:
            self.save_text()

    def oldest(self):
        # In the order of positions: block, waiting, new.
        order = (torch.arange(self.places, 0, -1, device=self.ls.device) - 1 + self.m) % self.places
        return self.valid.any(dim=1), torch.where(self.valid, order, -1).argmax(dim=1)

    def restart(self, who):
        self.held = self.held & ~who

    def enter(self, token, position, valid):
        return self.group_of(token, position, valid) if self.m > 1 else super().enter(token, position, valid)

    def runs(self):
        runs = self.valid[:, : self.running].clone()
        runs[:, : self.m] &= ~self.held.unsqueeze(1)
        return runs

    def decide(self, call):
        s, q, w, m, loops = self.s, self.q, self.wait, self.m, self.ls.total_loops
        device = self.ls.device
        logits, out, exit_depth = self.read(slice(0, m + q))
        top, best = logits.max(dim=-1)
        token, position, valid = self.token, self.position, self.valid
        # The new ones: what their readouts cut off goes; the readout of the last one that stays is the next draft.
        ran = valid[:, :m] & ~self.held.unsqueeze(1)
        if m > 1:
            ran, end = cut(token[:, :m], ran, best[:, :m])
        else:
            end = torch.zeros_like(position[:, :1])
        head = valid[:, :m].to(torch.int32).argmax(dim=1, keepdim=True)         # place of the first of them
        block, waits = valid[:, m : m + q], valid[:, m + q :]
        busy, rounds = block.any(dim=1), self.depth[:, m + q - 1]               # loops the block has done
        waiting = waits.sum(dim=1)
        # The token in flight behind every one of the block: the next of the block, behind its last one the first that waits, else the first new one.
        behind = torch.where(waits[:, :1], token[:, m + q : m + q + 1], token.gather(1, head))
        any_behind = waits[:, :1] | valid[:, :m].any(dim=1, keepdim=True)
        inside = torch.cat([block[:, 1:], torch.zeros_like(block[:, :1])], dim=1)
        guess = torch.where(inside, torch.cat([token[:, m + 1 : m + q], token[:, :1]], dim=1), behind)
        known = inside | any_behind
        ended = busy & (rounds == loops)
        wrong = block & (~known | (best[:, m:] != guess))
        bad = wrong & ended.unsqueeze(1)
        if self.margin is not None:
            sure = top[:, m:] - logits[:, m:].gather(2, guess.unsqueeze(2)).squeeze(2) >= self.margin
            bad = bad | (wrong & known & sure & ~ended.unsqueeze(1))
        miss, first = first_true(bad)
        members = torch.arange(q, device=device)
        good = block & (~miss.unsqueeze(1) | (members <= first.unsqueeze(1)))
        s.deliver(good & ended.unsqueeze(1), token[:, m : m + q], out[:, m:], exit_depth[:, m:])
        # The next new token: what a wrong one is replaced by, or what this call's last new one proposes.
        source = torch.where(miss, m + first, end.squeeze(1)).unsqueeze(1)
        new, at = best.gather(1, source).squeeze(1), position.gather(1, source).squeeze(1) + 1
        appended = torch.where(miss, 0, ran.sum(dim=1))
        waiting = torch.where(miss, 0, waiting)
        total = waiting + appended
        free = ended | ~busy
        # vLLM reads out one token of every request after every step: a block that is to end in this step starts now at the latest.
        least = self.least if call else torch.where(s.completed > 0, self.least, 1)
        taken = torch.where(free & (total >= least) & (total > 0), total.clamp(max=q), 0).unsqueeze(1)
        starts = taken > 0
        waiting, total = waiting.unsqueeze(1), total.unsqueeze(1)
        index = members - (q - taken)                       # which of the waiting tokens comes to each place of the block
        # The i-th of the tokens that wait after this call: one that waited, or one of the new ones.
        pick = lambda i: torch.where(i < waiting, m + q + i, head + i - waiting).clamp(0, self.places - 1)
        block_source = torch.where(starts, pick(index.clamp(min=0)), m + members)
        block_valid = torch.where(starts, index >= 0, good & ~ended.unsqueeze(1))
        rest = torch.arange(w, device=device) + taken
        here = torch.arange(m, device=device).expand(len(token), -1)
        depth = torch.cat([here * 0, torch.where(starts, 1, torch.where(free, 0, rounds).unsqueeze(1)).expand(-1, q), torch.ones_like(waits, dtype=torch.int64)], dim=1)
        stays = valid[:, :m].any(dim=1) & self.held & ~miss         # the new ones have not run: they stay the new ones
        kept_token, kept_position = token.gather(1, head).squeeze(1), position.gather(1, head).squeeze(1)
        alive = ~s.lost.unsqueeze(1)
        fresh = torch.where(stays, True, self.may_start(at, miss | ran.any(dim=1))) & ~s.lost
        self.move(torch.cat([here, block_source, pick(rest)], dim=1), torch.cat([here < 0, block_valid, rest < total], dim=1) & alive, depth)
        self.held = total.squeeze(1) - taken.squeeze(1) > w - m
        self.start(*self.enter(torch.where(stays, kept_token, new), torch.where(stays, kept_position, at), fresh))


def waiting_of(options):
    """Pack mode: how many tokens can wait for the block."""
    return max(int(options["block"]), 3) + int(options.get("copies", 0))


def lookup(text, last, most, longest=4):
    """CopyLoop's copy, for every request: the last `longest` tokens up to position `last` (else fewer), found again as
    late as possible before that; the up to `most` tokens behind the earlier place. text: [request, position].
    Returns (how many, the tokens [request, most])."""
    n, length = text.shape
    at = torch.arange(length, device=text.device)
    match = at < last.unsqueeze(1)                          # places the earlier occurrence can end at
    found = torch.full_like(last, -1)
    for back in range(longest):
        wanted = text.gather(1, (last - back).clamp(min=0).unsqueeze(1))
        shifted = text if back == 0 else torch.nn.functional.pad(text[:, :-back], (back, 0), value=-1)
        match = match & (shifted == wanted) & (last >= back).unsqueeze(1)
        end = torch.where(match, at, -1).amax(dim=1)
        found = torch.where(end >= 0, end, found)           # a longer match counts more
    count = torch.where(found >= 0, (last - found).clamp(max=most), 0)
    copies = text.gather(1, (found.unsqueeze(1) + 1 + torch.arange(max(most, 1), device=text.device)).clamp(max=length - 1))
    return count, copies


class Copy(Copying, Mode):
    """Lane a: the group that has done a * draft_loops loops, 1 + copies places each. The tokens of a group stand at the
    end of its places when it starts; what the readouts cut off later leaves gaps at the end."""

    own = Mode.own + ("text",)

    def __init__(self, ls, options, drafts):
        loops, d = ls.total_loops, ls.spec_loops
        if loops % d:
            raise ValueError("copy mode needs draft_loops dividing the loops")
        copies, self.lanes = int(options["copies"]), loops // d
        q = self.q = copies + 1
        self.fresh = slice(0, q)
        parts = [(q, self.lanes)] if options.get("coread") and q > 1 else [(1, self.lanes * q)]
        super().__init__(ls, parts, 0, drafts, self.lanes * q, self.lanes * q - 1, "copy mode")
        self.read_out = torch.cat([torch.arange(q), torch.arange((self.lanes - 1) * q, self.lanes * q)]).to(ls.device)     # youngest and oldest group
        self.init_texts(copies)

    def add_request(self, slot, new_req_data):
        super().add_request(slot, new_req_data)
        self.add_text(slot, new_req_data)

    def load_more(self):
        self.load_text()

    def save_more(self):
        self.save_text()

    def oldest(self):
        order = torch.arange(self.lanes, device=self.ls.device).repeat_interleave(self.q) * self.q + torch.arange(self.q, 0, -1, device=self.ls.device).repeat(self.lanes)
        return self.valid.any(dim=1), torch.where(self.valid, order, -1).argmax(dim=1)

    def enter(self, token, position, valid):
        return self.group_of(token, position, valid)

    def decide(self, call):
        s, n, q, lanes, d = self.s, self.s.n, self.q, self.lanes, self.ls.spec_loops
        if (call + 1) % d:
            return          # the groups are between two decisions
        device = self.ls.device
        token, position, valid = (x.view(n, lanes, q) for x in (self.token, self.position, self.valid))
        logits, out, exit_depth = self.read(self.read_out)
        best = logits.argmax(dim=-1)
        members = torch.arange(q, device=device)
        # The youngest group: cut where a readout is not the token behind it. The readout of its last token heads the next group.
        young, end = cut(token[:, 0], valid[:, 0], best[:, :q])
        head, at, there = best[:, :q].gather(1, end).squeeze(1), position[:, 0].gather(1, end).squeeze(1) + 1, young.any(dim=1)
        # The oldest group has done all loops.
        old = valid[:, -1]
        inside = torch.cat([old[:, 1:], torch.zeros_like(old[:, :1])], dim=1)
        follows, where = first_true(valid[:, -2])
        guess = torch.where(inside, torch.cat([token[:, -1, 1:], token[:, -1, :1]], dim=1), token[:, -2].gather(1, where.unsqueeze(1)))
        bad, first = first_true(old & (~(inside | follows.unsqueeze(1)) | (best[:, q:] != guess)))
        s.deliver(old & (~bad.unsqueeze(1) | (members <= first.unsqueeze(1))), token[:, -1], out[:, q:], exit_depth[:, q:])
        first = first.unsqueeze(1)
        head = torch.where(bad, best[:, q:].gather(1, first).squeeze(1), head)
        at = torch.where(bad, position[:, -1].gather(1, first).squeeze(1) + 1, at)
        fresh = self.may_start(at, bad | there)
        stays = torch.cat([young.unsqueeze(1), valid[:, 1:]], dim=1) & ~(bad | s.lost).view(n, 1, 1)
        places = torch.arange(self.places, device=device)
        up = torch.where(places >= q, places - q, places).expand(n, -1)
        shifted = torch.cat([torch.zeros_like(stays[:, :1]), stays[:, :-1]], dim=1).view(n, -1)
        self.move(up, shifted, torch.div(places, q, rounding_mode="floor").repeat(n, 1) * d)
        self.start(*self.enter(head, at, fresh))


class Two(Mode):
    """Seven places, by what their tokens are to each other and the loop they run:
      0  the oldest token, loop 3            3  second candidate behind 0, loop 1
      1  first candidate behind 0, loop 2    4  first behind 2, loop 0
      2  first behind 1, loop 1              5  second behind 1, loop 0     6  first behind 3, loop 0
    (LoopSpec's recursion for depths 1 and 2 and 4 loops.) After a call the token in 0 is done: if the one in 1 is right
    everything behind it moves up; if the one in 3 is right, it and what is behind it; else the right token starts in 4.

    Tokens on different branches have the same positions, so their K/V cannot share vLLM's blocks. The main path
    0-1-2-4 uses vLLM's; 0-1-5 (path 1) and 0-3-6 (path 2) have a block table each in which the block of the first
    position behind the oldest token and the one after it are scratch blocks: two sets of two per request, the block's
    number modulo 2 says which. A set holds everything its path reads in those blocks:
      - the oldest token writes its K/V into both sets too, the token in 1 into path 1's (Passes.mirrors);
      - when everything moves up, path 1 with its second candidate becomes path 2, and the other set becomes the new
        path 1: it gets the K/V of the tokens that were in 1 and 2;
      - when the second candidate is right, the K/V of the tokens in 3 and 6 goes into vLLM's blocks and path 1's set."""

    fresh = slice(4, 7)
    own = Mode.own + ("first_set",)

    def __init__(self, ls, options, drafts):
        if ls.total_loops != 4 or ls.spec_loops != 1:
            raise ValueError("two-candidate mode is written for 4 loops and draft_loops 1")
        super().__init__(ls, [(1, 7)], 0, drafts, 4, 3, "two-candidate mode")
        self.kept["first_set"] = torch.zeros(ls.max_num_reqs, dtype=torch.int64, device=ls.device)      # which set path 1 has
        self.new = set()            # request slots whose scratch blocks hold nothing yet
        table = lambda *x: torch.tensor(x, device=ls.device)
        self.ages, self.read_out = table(7, 6, 5, 0, 4, 0, 0), table(0, 2, 3, 4, 5, 6)
        self.up_from, self.over_from, self.depths = table(1, 2, 4, 5, 4, 5, 6), table(0, 3, 6, 0, 4, 5, 6), table(3, 2, 1, 1, 0, 0, 0)
        self.up_copies, self.second_copies = table(1, 2), table(3, 6)

    def add_request(self, slot, new_req_data):
        super().add_request(slot, new_req_data)
        self.new.add(int(slot))

    def allocate(self):
        super().allocate()
        ls, most = self.ls, request_size(self.ls.max_num_reqs)
        self.pages = [modules[0].kv_cache for modules in ls.model.loop_graph_kv()]          # [block * loops + loop, head, position, K and V]
        blocks, wanted = self.pages[0].shape[0] // ls.fold, 4 * ls.max_num_reqs
        if scratch_blocks() < wanted:
            raise ValueError(f"two-candidate mode needs LOOPED_SCRATCH_BLOCKS >= {wanted}")
        if ls.vllm_config.cache_config.enable_extensible_kv_cache:
            # vLLM then runs its first steps before the end of the KV cache, where the scratch blocks are, has any memory.
            raise ValueError("two-candidate mode needs enable_extensible_kv_cache=False")
        self.first_scratch = blocks - scratch_blocks() if blocks > 2 * scratch_blocks() else None      # None: not the real KV cache yet
        slots = lambda per: torch.full((per * most,), PAD_SLOT_ID, dtype=ls.g_base_slots.dtype, device=ls.device)
        self.mirror = [slots(2), slots(1)]
        self.passes.mirrors = [(self.mirror[0], 2), (self.mirror[1], 1)]

    def load_more(self):
        s, ls = self.s, self.ls
        self.first_set = self.kept["first_set"][s.slot]
        for m in self.mirror:
            m.fill_(PAD_SLOT_ID)
        new = [i for i, slot in enumerate(s.slot_np) if int(slot) in self.new]
        if new and not self.made_up:
            # The prompt's K/V is in vLLM's blocks only: the block of the first position behind the head, into both sets.
            self.new -= {int(s.slot_np[i]) for i in new}
            i = async_tensor_h2d(new, ls.device, torch.int64)
            block = torch.div(s.head_position[i] + 1, s.block_size, rounding_mode="floor").clamp(max=s.table.shape[1] - 1)
            loops = torch.arange(ls.fold, device=ls.device)
            source = (s.table[i, block].to(torch.int64).unsqueeze(1) * ls.fold + loops).repeat(2, 1).view(-1)
            target = torch.cat([self.scratch(which, block, s.slot[i]).unsqueeze(1) * ls.fold + loops for which in (0, 1)]).view(-1)
            for page in self.pages:
                page[target] = page[source]

    def save_more(self):
        self.kept["first_set"][self.s.slot] = self.first_set

    def scratch(self, which, block, slot=None):
        """Scratch block of set `which` for the request's block number `block`."""
        if self.first_scratch is None or self.made_up:
            return block * 0
        return self.first_scratch + (self.s.slot if slot is None else slot) * 4 + which * 2 + block % 2

    def oldest(self):
        return self.valid.any(dim=1), torch.where(self.valid, self.ages, -1).argmax(dim=1)

    def enter(self, token, position, valid):
        none = torch.zeros_like(token)
        return torch.stack([token, none, none], dim=1), torch.stack([position, none, none], dim=1), torch.stack([valid, none.bool(), none.bool()], dim=1)

    def place(self):
        super().place()
        ls, s, kind, P, n = self.ls, self.s, self.passes.kinds[0], self.P, self.s.n
        last = s.table.shape[1] - 1
        _, oldest = self.oldest()
        tail = torch.div(self.position.gather(1, oldest.unsqueeze(1)) + 1, s.block_size, rounding_mode="floor").clamp(0, last)    # [request, 1]
        pair = (tail + torch.arange(2, device=ls.device)).clamp(max=last)
        tables = []
        for which in (self.first_set, 1 - self.first_set):
            tables.append(s.table.scatter(1, pair, self.scratch(which.unsqueeze(1), pair, s.slot.unsqueeze(1)).to(s.table.dtype)))
        at = self.position.clamp(0, s.capacity - 1)
        block, offset = torch.div(at, s.block_size, rounding_mode="floor"), at % s.block_size

        def slots(table, places):
            of = lambda x: torch.stack([x[:, p] for p in places], dim=1)
            return (table.gather(1, of(block)).to(torch.int64) * s.block_size + of(offset)).to(ls.g_base_slots.dtype)

        for table, places in ((tables[0], [5]), (tables[1], [3, 6])):
            mine = slots(table, places)
            for j, place in enumerate(places):
                rows = slice(place * P, place * P + n)
                kind.base_table[rows], ls.g_base_slots[0, rows] = table, mine[:, j]
        both = torch.where(block[:, :2] >= tail, slots(tables[0], [0, 1]), PAD_SLOT_ID)
        self.mirror[0][:n], self.mirror[0][P : P + n] = both[:, 0], both[:, 1]
        self.mirror[1][:n] = torch.where(block[:, 0] >= tail.squeeze(1), slots(tables[1], [0])[:, 0], PAD_SLOT_ID)

    def decide(self, call):
        s, n, ls = self.s, self.s.n, self.ls
        token, position, valid = self.token, self.position, self.valid
        logits, out, exit_depth = self.read(self.read_out)
        best = torch.zeros_like(token)
        best[:, self.read_out] = logits.argmax(dim=-1)
        real, done = best[:, 0], valid[:, 0]
        s.deliver(valid[:, :1], token[:, :1], out[:, :1], exit_depth[:, :1])
        first = valid[:, 1] & (token[:, 1] == real)
        second = done & valid[:, 3] & (token[:, 3] == real) & ~first
        up = ~done | first                                  # everything on the main path moves up
        over = done & ~first & ~second                      # neither candidate: the right token starts over
        choose = lambda a, b: torch.where(up.unsqueeze(1), torch.stack(a, dim=1), torch.stack(b, dim=1))
        col = lambda x, i: x[:, i]
        no, zero = torch.zeros_like(done), torch.zeros_like(real)
        # Tokens that go on, then the new ones in places 4, 5, 6. A second candidate starts only if it is another token than the first.
        stays = choose([col(valid, 1), col(valid, 2), col(valid, 4), col(valid, 5)], [no, col(valid, 3), col(valid, 6), no]) & ~over.unsqueeze(1)
        new = choose([best[:, 4], best[:, 2], best[:, 5]], [best[:, 6], best[:, 3], zero])
        at = choose([position[:, 4] + 1, position[:, 2] + 1, position[:, 5] + 1], [position[:, 6] + 1, position[:, 3] + 1, zero])
        there = choose([valid[:, 4], valid[:, 2] & valid[:, 4] & (best[:, 2] != token[:, 4]), valid[:, 5]],
                       [valid[:, 6], valid[:, 3] & valid[:, 6] & (best[:, 3] != token[:, 6]), no]) & ~over.unsqueeze(1)
        new[:, 0], at[:, 0] = torch.where(over, real, new[:, 0]), torch.where(over, position[:, 0] + 1, at[:, 0])
        there[:, 0] |= over
        there = there & (s.go_on & ~s.lost).unsqueeze(1) & (at <= self.limit.unsqueeze(1))
        if not self.made_up:
            self.copy_tail(up, second)
        self.first_set = torch.where(up, 1 - self.first_set, self.first_set)
        source = torch.where(up.unsqueeze(1), self.up_from, self.over_from)
        self.move(source, torch.cat([stays & ~s.lost.unsqueeze(1), there], dim=1), self.depths.repeat(n, 1))
        self.start(new, at, there)

    def copy_tail(self, up, second):
        """The K/V of two tokens, in all loops, to where the paths after this call need it (see the class)."""
        s, ls, n = self.s, self.ls, self.s.n
        last = s.table.shape[1] - 1
        pick = torch.where(up.unsqueeze(1), self.up_copies, self.second_copies)         # whose K/V: [request, 2]
        at, there = self.position.gather(1, pick).clamp(0, s.capacity - 1), self.valid.gather(1, pick) & (up | second).unsqueeze(1)
        block, offset = torch.div(at, s.block_size, rounding_mode="floor"), at % s.block_size
        real = s.table.gather(1, block).to(torch.int64)
        slot = s.slot.unsqueeze(1)
        path1, path2 = self.scratch(self.first_set.unsqueeze(1), block, slot), self.scratch(1 - self.first_set.unsqueeze(1), block, slot)
        # Moving up: from vLLM's blocks into the set path 1 gets now. The oldest token then is the first of the two that is
        # there; a block that ends with it is no scratch block any more.
        oldest = torch.where(self.valid[:, 1], self.position[:, 1], self.position[:, 2]).unsqueeze(1)
        tail = torch.div(oldest + 1, s.block_size, rounding_mode="floor").clamp(max=last)
        up = up.unsqueeze(1)
        source = torch.where(up, real, path2)
        target1 = torch.where(up, torch.where(block >= tail, path2, real), path1)
        target2 = torch.where(up, source, real)
        source, target1, target2 = (torch.where(there, x, real) for x in (source, target1, target2))
        loops = torch.arange(ls.fold, device=ls.device)
        page = lambda b: (b.unsqueeze(2) * ls.fold + loops).view(n, -1)              # [request, 2 tokens * loops]
        where = offset.unsqueeze(2).expand(-1, -1, ls.fold).reshape(n, -1)
        where = torch.cat([where, where]).view(-1)
        source, target = torch.cat([page(source)] * 2).view(-1), torch.cat([page(target1), page(target2)]).view(-1)
        for kv in self.pages:
            kv[target, :, where] = kv[source, :, where]


def scratch_blocks():
    return int(os.environ.get("LOOPED_SCRATCH_BLOCKS", 0))


def install_scratch_blocks():
    """LOOPED_SCRATCH_BLOCKS=<N>: vLLM's scheduler does not get the last N blocks of the KV cache."""
    if not scratch_blocks():
        return
    from vllm.v1.core.block_pool import BlockPool

    if getattr(BlockPool, "looped_scratch", False):
        return              # vLLM loads its plugins more than once in a process
    init, BlockPool.looped_scratch = BlockPool.__init__, True

    def without_scratch(self, num_gpu_blocks, *args, **kwargs):
        init(self, num_gpu_blocks - scratch_blocks(), *args, **kwargs)
        print(f"LOOPED_SCRATCH_BLOCKS: {num_gpu_blocks} KV blocks, {self.num_gpu_blocks} of them for the scheduler", flush=True)

    BlockPool.__init__ = without_scratch
