"""Co-read groups: rows of one request that are in the same loop, handed to the attention kernel as one sequence.

A decode row reads the whole K/V history of its request in its loop. Rows of one request in the same loop read the same
history; as sequences of their own (what graph_attn makes of every row) each of them fetches it, as one sequence of q
queries they fetch it once. On the RTX 6000 Ada the L2 cache hands out repeated reads at about four times the bandwidth of
the memory, so groups of up to four rows gain little.

`Passes` runs one loop for a fixed arrangement of rows on CUDA graphs. An arrangement is a list of parts (q, groups per
request): for every part, P requests times that many groups of q consecutive rows. All groups of a part go through one
attention call; a pass with two parts makes two attention calls per layer, and one matrix multiplication over all rows.

Every group has exactly q rows, as FlashInfer needs for a CUDA graph. A row that holds no token is marked as exited: it
writes no K/V and nobody reads its output. Missing rows stand in front of the tokens of a group, because the causal mask
is aligned at its end: query j of a group with length L reads the first L - (q - 1 - j) positions. Rows cut off behind
the tokens keep their places and the length keeps counting them, so the rows before them read what they did before.
"""
import copy

import numpy as np
import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.distributed.parallel_state import graph_capture
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.utils import CpuGpuBuffer

from .round_plans import SLACK, write_lengths

# Numbers of requests a pass is captured for.
REQUEST_SIZES = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128)


def capture(ls, run):
    """run() as a CUDA graph. Capturing computes nothing."""
    torch.cuda.synchronize(ls.device)
    graph = torch.cuda.CUDAGraph()
    with graph_capture(ls.device) as context:
        with capture_pool(current_platform.get_global_graph_pool(), ls.vllm_config) as pool, torch.cuda.graph(graph, pool, stream=context.stream):
            run()
    torch.cuda.synchronize(ls.device)
    return graph


def request_size(n):
    return next(s for s in REQUEST_SIZES if s >= n)


class GroupKind:
    """The attention inputs of up to `most` groups of q rows: static buffers, which the graphs read and partly write."""

    def __init__(self, ls, q, most):
        input_batch, block_tables, _, attn_groups, _ = ls.attn_args
        self.ls, self.q = ls, q
        device, table = ls.device, block_tables[0]
        self.base_table = torch.zeros((most, table.shape[1]), dtype=table.dtype, device=device)     # vLLM's blocks of the group's request
        self.table = torch.zeros_like(self.base_table)                                               # ... in the group's loop
        self.seq_lens = torch.full((most,), q, dtype=input_batch.seq_lens.dtype, device=device)     # position of the last row + 1
        self.lens = self.seq_lens.clone()                                                            # ... q if no row of the group is left
        self.query_start = torch.arange(most + 1, dtype=input_batch.query_start_loc.dtype, device=device) * q
        (builder,) = [b for groups in attn_groups for g in groups for b in g.metadata_builders]
        self.planned = any(builder is b for b in ls.host_planners)      # FlashInfer plans every call on the host
        if self.planned:
            # A planner of its own: its buffers hold the lengths and the pages of these groups while a graph runs.
            builder, planner = copy.copy(builder), builder
            buffer = dict(dtype=torch.int32, device=device, pin_memory=False)
            builder.paged_kv_indptr = CpuGpuBuffer(most + 1, **buffer)
            builder.paged_kv_last_page_len = CpuGpuBuffer(most, **buffer)
            builder.paged_kv_indices = torch.zeros(most * table.shape[1], dtype=torch.int32, device=device)
            builder._plan_copied = torch.cuda.Event(blocking=True)
            builder._decode_wrappers_cudagraph, builder._decode_cudagraph_max_bs = {}, most * q
            builder.enable_cuda_graph, builder.reorder_batch_threshold, builder._num_speculative_tokens = True, q, 0
            # FlashInfer 0.7.6 cuts long histories into pieces when a call has few sequences. With several queries per
            # sequence the result is wrong as soon as a piece lies behind the end of the real history, and these plans are
            # made for longer ones (tests/selfspec_modes/flashinfer_split_history.py). One query per sequence is fine.
            builder.disable_split_kv = q > 1 or builder.disable_split_kv
        self.builder, self.metadata, self.plans = builder, {}, {}

    def plan(self, groups, bound):
        """The inputs of a call with this many groups, valid for histories up to `bound` (host, one entry per group)."""
        if groups in self.metadata and (not self.planned or self.covers(groups, bound)):
            return
        most = self.base_table.shape[1] * self.ls.round_plans.page_size()
        lengths = torch.from_numpy(np.clip(bound + SLACK, self.q, most).astype(np.int32))
        rows = groups * self.q
        self.metadata[groups] = self.builder.build(0, CommonAttentionMetadata(
            query_start_loc=self.query_start[: groups + 1], query_start_loc_cpu=torch.arange(groups + 1, dtype=torch.int32) * self.q,
            seq_lens=self.lens[:groups], seq_lens_cpu_upper_bound=lengths, max_seq_len=self.ls.max_model_len, num_reqs=groups, num_actual_tokens=rows,
            max_query_len=self.q, block_table_tensor=self.table[:groups], slot_mapping=self.ls.g_slots[0, :rows], causal=True,
            is_prefilling=torch.zeros(groups, dtype=torch.bool),
        ))
        if self.planned:
            self.plans[groups] = self.read_plan(groups)

    def read_plan(self, groups):
        """(tokens per piece, pieces of every group), or None if no history is cut: see RoundPlans.read_plan."""
        wrapper = self.builder._decode_wrappers_cudagraph[groups, self.q]
        info = wrapper._plan_info
        if not info[14]:
            return None
        buffer = wrapper._pin_memory_int_workspace_buffer.view(torch.uint8).numpy()
        chunk = int(buffer[info[9] : info[9] + 4].view(np.int32)[0])
        return chunk, np.diff(buffer[info[8] : info[8] + 4 * (groups + 1)].view(np.int32)).copy()

    def covers(self, groups, bound):
        plan = self.plans[groups]
        if plan is None:
            return True
        page = self.ls.round_plans.page_size()
        tokens = (bound.astype(np.int64) + page - 1) // page * page
        return bool((-(-tokens // plan[0]) <= plan[1]).all())

    def refresh(self, groups, loop, done):
        """Part of a call: the pages of every group's loop, and its length. loop, done: of the rows of these groups.
        Returns which groups read a history."""
        reading = ~done.view(groups, self.q).all(dim=1)
        self.lens[:groups] = torch.where(reading, self.seq_lens[:groups], self.q)
        self.table[:groups] = self.ls.fold_tables((self.base_table[:groups],), loop.view(groups, self.q)[:, -1])[0]
        if self.planned:
            from vllm.v1.attention.backends.flashinfer import _copy_page_indices_kernel

            b, table = self.builder, self.table[:groups]
            write_lengths(self.lens[:groups], self.ls.round_plans.page_size(), b.paged_kv_indptr.gpu[: groups + 1], b.paged_kv_last_page_len.gpu[:groups])
            _copy_page_indices_kernel[(groups,)](b.paged_kv_indices, table, table.stride(0), b.paged_kv_indptr.gpu, BLOCK_SIZE=1024)
        return reading


class Passes:
    """One loop for P requests with the same arrangement of rows each, on the graph of P.

    Place s of a request is member j of its group a in a part that begins at row r: its row is r + (a * P + i) * q + j for
    request i, so the a-th groups of all requests lie together."""

    def __init__(self, ls, parts, most):
        self.ls, self.parts = ls, parts
        self.places = sum(q * per for q, per in parts)
        self.kinds = [GroupKind(ls, q, per * request_size(most)) for q, per in parts]
        self.graphs, self.maps = {}, {}
        # (write slots, groups per request): the first rows also write their K/V there, see flight.Two.
        self.mirrors = []

    def place_rows(self, P, stored=0):
        """[P, places + stored]: the buffer row of every place. Stored places are no part of the calls; their rows lie
        behind those of the calls."""
        if (P, stored) not in self.maps:
            request, columns, start = torch.arange(P).unsqueeze(1), [], 0
            for q, per in self.parts:
                group = torch.arange(per).repeat_interleave(q)
                member = torch.arange(q).repeat(per)
                columns.append(start + (group * P + request) * q + member)
                start += P * per * q
            columns.append(start + torch.arange(stored) * P + request)
            self.maps[P, stored] = torch.cat(columns, dim=1).to(self.ls.device)
        return self.maps[P, stored]

    def fixed_rows(self, P, stored):
        """place_rows, and flat: of all places, of the places that run. The same tensors every time."""
        key = ("fixed", P, stored)
        if key not in self.maps:
            rows = self.place_rows(P, stored)
            self.maps[key] = (rows, rows.reshape(-1).clone(), rows[:, : self.places].reshape(-1).clone())
        return self.maps[key]

    def group_rows(self, P, kind_index):
        """Groups of a part are numbered a * P + i: [P, groups per request]."""
        key = ("groups", P, kind_index)
        if key not in self.maps:
            per = self.parts[kind_index][1]
            self.maps[key] = (torch.arange(per) * P + torch.arange(P).unsqueeze(1)).to(self.ls.device)
        return self.maps[key]

    def run(self, P, later):
        """The call itself. What it takes from the buffers: the rows' states (with the loops they have done), g_positions,
        g_base_slots, g_ctl, g_last_loop, and every kind's base_table and seq_lens."""
        ls, rows = self.ls, P * self.places
        state = ls.g_state
        done, loop, base = state["done"][:rows], state["depth"][:rows].to(torch.int64), ls.g_base_slots[0, :rows]
        ls.g_slots[0, :rows] = torch.where(done, PAD_SLOT_ID, ls.fold_slots(base, loop))
        pieces, reading, start = [], [], 0
        for kind, (q, per) in zip(self.kinds, self.parts):
            groups, stop = per * P, start + per * P * q
            reading.append(kind.refresh(groups, loop[start:stop], done[start:stop]))
            pieces.append((start, stop, kind.metadata[groups]))
            start = stop
        ls.step_log.count(loop, ~done, groups=torch.cat(reading))
        later_slots = ls.later_slots(rows, loop, base, later, True) + self.mirror_slots(P, loop, done, later)
        ls.model.loop_run_masked(rows, state["hidden"][:rows], state, ls.g_positions[:rows], ls.g_ctl, later_slots, pieces, ls.g_slots[0, :rows])

    def mirror_slots(self, P, loop, done, later):
        out = []
        for buffer, per in self.mirrors:
            m = per * P
            out.append(torch.where(done[:m], PAD_SLOT_ID, self.ls.fold_slots(buffer[:m], loop[:m])))
            out += self.ls.later_slots(m, loop[:m], buffer[:m], later, True)
        return out

    def plan(self, P, bound):
        """bound: upper bounds of the histories of the requests (host)."""
        padded = np.concatenate([bound, np.zeros(P - len(bound), dtype=bound.dtype)])
        for kind, (q, per) in zip(self.kinds, self.parts):
            kind.plan(per * P, np.tile(padded, per))

    def call(self, P, bound, later):
        self.plan(P, bound)
        graph = self.graphs.get((P, later))
        if graph is not None:
            graph.replay()
            return
        # The first call of its kind runs as it is, and is captured afterwards.
        self.run(P, later)
        self.graphs[P, later] = capture(self.ls, lambda: self.run(P, later))
