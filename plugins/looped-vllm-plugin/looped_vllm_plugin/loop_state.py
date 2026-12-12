"""Per-request loop control for looped models, on vLLM 0.35.0's ModelState hook.

vLLM lets a model supply its own ModelState (`get_model_state_cls`). The state
sees every new request (`add_request`) and builds extra keyword arguments for
the model's forward on every step (`prepare_inputs`). This one hands the model a
`loop_ctl` tensor with one row per token of the step:

    loop_ctl[t] = (exit_threshold, min_loops, max_loops)

The rule is the one of vllm-rlt's "ouro" exit mode. After loop d (1-based) of a
token, with `remaining` the product of (1 - sigmoid(gate)) over its loops so far:

    exit at d  if  d >= max_loops
               or  exit_threshold < 1 and d >= min_loops and 1 - remaining >= exit_threshold

Only generated tokens fed back as input may exit early. Prompt tokens always run
all loops, so the first output token comes from full depth, as in vllm-rlt.

That is Ouro's rule. Each model applies its own test to `exit_threshold` (Huginn
exits once the relative change of its state between two loops drops below it,
as in Loop-SGLang) and tells this class, through `model.loop_exit_spec`, which
threshold value means "never exit by the gate" and what the defaults are.

Per-request values come from `SamplingParams.extra_args`:
    {"exit_threshold": 0.5, "min_loops": 2, "max_loops": 3}
Ouro's defaults: exit_threshold 1.0 (never exit early), min_loops 2, max_loops =
the model's number of loops. Huginn's: no early exit, min_loops 1.

Whole-request loop count (what the unmerged vLLM PRs #63150 / #69214 do for
Dory): {"loops": 2} runs every token of the request, prompt included, for
exactly that many loops. The result equals the model loaded with that many
loops. It cannot be combined with the keys above.

Replay (vllm-rlt's "trace" exit mode): {"exit_trace": [4, 3, 3, 2, ...]} gives the
exit depth of every output token of the request, by output index. The gate is
then ignored. Entry 0 belongs to the first output token, which always comes
from full depth, so it is not used.

LOOPED_EXIT_TRACE=<file>: append one JSON line per sampled token with the request
id and the token's exit depth. Needs `enforce_eager` (with CUDA graphs the Python
code that records the depths does not run on every step). With per-loop execution
(`loop_compact`) it also gets one line per step, {"loop_rows": [...], "on_graphs": ...}:
how many tokens were computed in each loop of that step, and whether the step ran
on the per-loop CUDA graphs.

Per-loop execution (hf_overrides {"loop_compact": true}, see
OuroForCausalLM.forward_compact) asks this class, through `loop_attn`, for the
attention metadata of the tokens that are still looping.

Folded KV layout (hf_overrides {"loop_kv_layout": "folded"}, see FoldedAttention
in ouro.py): one KV module per layer holds all loops, and the loop is an offset
in the block ids. `fold_tables` and `fold_slots` apply the offset.

Per-loop CUDA graphs (hf_overrides {"loop_graphs": true}, on top of
loop_compact): a step in which every request has exactly one token (a decode
step) runs each loop as one CUDA graph instead of launching its kernels one by
one. See `run_graph_step`. Steps with prompt chunks keep the path above.
"""
import json
import os

import numpy as np
import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


# Numbers of rows a per-loop CUDA graph is captured for. A loop with n rows runs
# on the smallest graph that holds them; the extra rows are padding.
LOOP_GRAPH_SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


class LoopedModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.total_loops = int(model.loop_count)
        spec = model.loop_exit_spec
        self.no_exit = float(spec["no_exit"])  # threshold value the gate can never satisfy
        self.default_threshold = float(spec["default_threshold"])
        self.default_min_loops = int(spec["default_min_loops"])
        self.threshold_range = spec["threshold_range"]
        # threshold -> can the gate ever fire with it (numpy arrays in, bools out)
        self.gate_active = spec["gate_active"]
        n = self.max_num_reqs
        self.req_threshold = np.full(n, self.default_threshold, dtype=np.float32)
        self.req_min_loops = np.full(n, self.default_min_loops, dtype=np.float32)
        self.req_max_loops = np.full(n, self.total_loops, dtype=np.float32)
        self.req_trace: dict[int, np.ndarray] = {}
        # 0 = not set; otherwise every token of the request runs this many loops.
        self.req_whole_loops = np.zeros(n, dtype=np.float32)
        # One row per token of a step. Rows of prompt tokens and padding hold
        # (no_exit, total, total).
        self.full_depth_row = torch.tensor(
            [self.no_exit, self.total_loops, self.total_loops], dtype=torch.float32, device=device
        )
        self.loop_ctl = self.full_depth_row.repeat(self.max_num_tokens, 1)

        self.trace_path = os.environ.get("LOOPED_EXIT_TRACE")
        if self.trace_path and get_tensor_model_parallel_rank() != 0:
            self.trace_path = None  # with TP every rank sees the same depths: only rank 0 writes
        self.trace_batch = None
        if self.trace_path and not self.model_config.enforce_eager:
            raise ValueError("LOOPED_EXIT_TRACE needs enforce_eager=True")

        # Per-loop execution: the model calls back into loop_attn.
        self.compact = bool(getattr(model, "loop_compact", False))
        if self.compact and not self.model_config.enforce_eager:
            raise ValueError("loop_compact needs enforce_eager=True for now")
        model.loop_state = self
        self.attn_args = None  # what prepare_attn was called with in this step
        # Folded KV layout: number of loops folded into each KV block, else 0.
        self.fold = self.total_loops if getattr(model, "loop_kv_layout", "") == "folded" else 0
        # One KV module per layer: the per-loop graphs do not depend on the loop.
        self.graph_per_loop = getattr(model, "loop_kv_layout", "per_loop") == "per_loop"
        # Per-loop CUDA graphs, captured inside the first decode step.
        self.use_graphs = self.compact and bool(getattr(model, "loop_graphs", False))
        self.graph_sizes = [s for s in LOOP_GRAPH_SIZES if s <= self.max_num_reqs]
        self.loop_graphs = None  # (loop, rows) -> CUDA graph of that loop on that many rows
        self.final_graphs = {}  # loop -> CUDA graph writing exit K/V into the later loops' KV
        self.step_ctl_np = None  # this step's loop_ctl rows, on the host
        self.step_req_id = None  # one request id of the current step; None in dummy runs

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        args = (params.extra_args if params is not None else None) or {}
        threshold = float(args.get("exit_threshold", self.default_threshold))
        min_loops = int(args.get("min_loops", self.default_min_loops))
        max_loops = int(args.get("max_loops", self.total_loops))
        low, high = self.threshold_range
        if "exit_threshold" in args and not low <= threshold <= high:
            raise ValueError(f"exit_threshold must be in [{low}, {high}]")
        if not 1 <= min_loops <= max_loops <= self.total_loops:
            raise ValueError(
                f"need 1 <= min_loops <= max_loops <= {self.total_loops}, "
                f"got min_loops={min_loops}, max_loops={max_loops}"
            )
        self.req_threshold[req_index] = threshold
        self.req_min_loops[req_index] = min_loops
        self.req_max_loops[req_index] = max_loops
        self.req_trace.pop(req_index, None)
        self.req_whole_loops[req_index] = 0
        if "loops" in args:
            loops = int(args["loops"])
            if len(args) > 1 or not 1 <= loops <= self.total_loops:
                raise ValueError(
                    f"loops must be in [1, {self.total_loops}] and cannot be combined with other loop keys"
                )
            self.req_whole_loops[req_index] = loops
        if "exit_trace" in args:
            trace = np.asarray(args["exit_trace"], dtype=np.float32)
            if trace.ndim != 1 or (trace < 1).any() or (trace > self.total_loops).any():
                raise ValueError(f"exit_trace must be a list of depths in [1, {self.total_loops}]")
            self.req_trace[req_index] = trace

    def log_loop_rows(self, loop_rows, on_graphs=False):
        """Called by the model after a per-loop step: tokens computed in each loop,
        and whether the step ran on the per-loop CUDA graphs. The line carries one
        request id of the step, so that warmup steps (which run on made-up
        requests) can be told apart from real ones."""
        if self.trace_path and self.step_req_id is not None:
            line = {"loop_rows": loop_rows, "first_req_id": self.step_req_id, "on_graphs": on_graphs}
            with open(self.trace_path, "a") as f:
                f.write(json.dumps(line) + "\n")

    def prepare_inputs(self, input_batch, req_states):
        self.step_req_id = input_batch.req_ids[0] if input_batch.num_reqs else None
        inputs = super().prepare_inputs(input_batch, req_states)
        n = input_batch.num_reqs
        req_index = input_batch.idx_mapping_np[:n]
        prefilling = input_batch.is_prefilling_np[:n]
        tokens_per_req = np.diff(input_batch.query_start_loc_np[: n + 1])
        per_req = np.stack(
            [
                np.where(prefilling, self.no_exit, self.req_threshold[req_index]),
                np.where(prefilling, self.total_loops, self.req_min_loops[req_index]),
                np.where(prefilling, self.total_loops, self.req_max_loops[req_index]),
            ],
            axis=1,
        ).astype(np.float32)
        whole = self.req_whole_loops[req_index]
        if whole.any():
            per_req = np.where(
                (whole > 0)[:, None], np.stack([np.full(n, self.no_exit), whole, whole], axis=1), per_req
            ).astype(np.float32)
        if self.req_trace:
            # A decode step feeds generated token number g (0-based) and
            # produces output number g + 1.
            generated = input_batch.num_computed_tokens_np[:n] - input_batch.prefill_len_np[:n]
            for i in range(n):
                trace = self.req_trace.get(int(req_index[i]))
                if trace is not None and not prefilling[i]:
                    out_index = int(generated[i]) + 1
                    if out_index < len(trace):
                        per_req[i] = (self.no_exit, trace[out_index], trace[out_index])
        per_token = np.repeat(per_req, tokens_per_req, axis=0)
        self.step_ctl_np = per_token

        num_tokens = per_token.shape[0]
        padded = input_batch.num_tokens_after_padding
        self.loop_ctl[:num_tokens] = torch.from_numpy(per_token)
        self.loop_ctl[num_tokens:padded] = self.full_depth_row
        inputs["loop_ctl"] = self.loop_ctl[:padded]

        if self.trace_path:
            self.trace_batch = (
                list(input_batch.req_ids[:n]),
                input_batch.logits_indices,
                input_batch.cu_num_logits_np[: n + 1].copy(),
            )
        return inputs

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        self.step_req_id = None
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        self.loop_ctl[:num_tokens] = self.full_depth_row
        inputs["loop_ctl"] = self.loop_ctl[:num_tokens]
        return inputs

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        **kwargs,
    ):
        if self.compact:
            self.attn_args = (input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config)
        return super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            **kwargs,
        )

    def fold_tables(self, block_tables, loop):
        """Block tables of the given loop in the folded KV layout: vLLM's block
        b holds this loop's K/V in block b * loops + loop. `loop` is a number,
        or one number per row. Other layouts: unchanged."""
        if not self.fold:
            return block_tables
        if torch.is_tensor(loop):
            loop = loop.unsqueeze(-1)
        return tuple(table * self.fold + loop for table in block_tables)

    def fold_slots(self, slots, loop):
        """Slots (block * block_size + offset) of the given loop in the folded
        KV layout; PAD_SLOT_ID stays. Other layouts: unchanged."""
        if not self.fold:
            return slots
        block_size = self.attn_args[4].kv_cache_groups[0].block_size
        block = torch.div(slots, block_size, rounding_mode="floor")
        return torch.where(slots < 0, slots, (block * self.fold + loop) * block_size + slots % block_size)

    def loop_attn(self, active_tokens, loop):
        """Attention metadata and slot mappings for a subset of this step's
        tokens (a GPU index tensor, ascending) running the given loop. A
        request is either kept whole or dropped: only single-token decode
        requests ever leave the batch. The loop only matters with the folded
        KV layout."""
        input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config = self.attn_args
        n = input_batch.num_reqs
        tokens_per_req = np.diff(input_batch.query_start_loc_np[: n + 1])
        req_of_token = np.repeat(np.arange(n), tokens_per_req)
        kept_reqs = np.unique(req_of_token[active_tokens.cpu().numpy()])
        kept_counts = tokens_per_req[kept_reqs]
        assert int(kept_counts.sum()) == active_tokens.numel()
        query_start_loc = np.concatenate([[0], np.cumsum(kept_counts)]).astype(np.int32)
        reqs_cpu = torch.from_numpy(kept_reqs)
        reqs_gpu = reqs_cpu.to(self.device)
        seq_lens_bound = input_batch.seq_lens_cpu_upper_bound[:n][reqs_cpu]
        kept_slots = self.fold_slots(slot_mappings[:, active_tokens], loop)
        metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=len(kept_reqs),
            num_tokens=int(kept_counts.sum()),
            query_start_loc_gpu=torch.from_numpy(query_start_loc).to(self.device),
            query_start_loc_cpu=torch.from_numpy(query_start_loc),
            max_query_len=int(kept_counts.max()),
            seq_lens=input_batch.seq_lens[:n][reqs_gpu],
            max_seq_len=int(seq_lens_bound.max()),
            block_tables=self.fold_tables(tuple(table[:n][reqs_gpu] for table in block_tables), loop),
            slot_mappings=kept_slots,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_bound,
            positions=input_batch.positions[active_tokens],
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np[:n][kept_reqs]),
            req_idx=input_batch.idx_mapping_np[:n][kept_reqs],
        )
        return metadata, build_slot_mappings_by_layer(kept_slots, kv_cache_config)

    # ---- Per-loop CUDA graphs ------------------------------------------------
    #
    # A graph is captured for every (loop, number of rows); with one KV module
    # per layer (shared and folded layouts) the graph of a row count serves every
    # loop and is stored under loop 0. It runs one loop of the model on the first
    # rows of a set of static buffers and updates them in place:
    #   g_state      the model's per-row state (model.loop_graph_state)
    #   g_positions, g_seq_lens, g_query_start, g_block_table, g_slots
    #                what the attention kernels read for these rows
    #   g_ctl        the rows' (exit_threshold, min_loops, max_loops)
    #   g_exit       written by the graph: which rows exit after this loop
    #   g_kv_stage   written by the graph: the K/V each layer stored in this loop
    # After a loop the host reads g_exit, takes the exited rows out and moves the
    # remaining rows to the front of every buffer. With one KV per loop, a second
    # kind of graph (one per loop) copies the staged K/V of the exited rows into
    # the KV of all later loops; the rows that did not exit are masked out with
    # PAD_SLOT_ID in g_final_slots. With the folded layout there is one such
    # graph, replayed once for every later loop with that loop's slots, and
    # g_block_table / g_slots are refilled before every loop from the rows'
    # unfolded block tables and slots (g_base_table, g_base_slots).

    def graph_step_ok(self, num_tokens):
        """True if this step can run on the per-loop graphs: a real step in
        which every request has exactly one token, with at most as many rows
        as the largest graph."""
        if not self.use_graphs or self.step_req_id is None or self.attn_args is None:
            return False  # step_req_id is None in dummy runs (profiling, warmup without requests)
        input_batch = self.attn_args[0]
        return input_batch.num_reqs == input_batch.num_tokens == num_tokens <= self.graph_sizes[-1]

    def graph_attn(self, num_rows, padded, seq_bound, for_capture=False):
        """Attention metadata over the static buffers: `num_rows` one-token
        requests padded to `padded`. Padding rows follow vLLM's convention for
        its own full graphs: no query tokens, sequence length 0, PAD_SLOT_ID."""
        _, _, _, attn_groups, kv_cache_config = self.attn_args
        self.g_seq_lens[num_rows:padded] = 0
        self.g_slots[:, num_rows:padded] = PAD_SLOT_ID
        torch.clamp(self.g_arange[: padded + 1], max=num_rows, out=self.g_query_start[: padded + 1])
        query_start_cpu = torch.clamp(torch.arange(padded + 1, dtype=torch.int32), max=num_rows)
        bound = torch.zeros(padded, dtype=torch.int32)
        bound[:num_rows] = seq_bound
        slots = self.g_slots[:, :padded]
        metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=padded,
            num_tokens=padded,
            query_start_loc_gpu=self.g_query_start[: padded + 1],
            query_start_loc_cpu=query_start_cpu,
            max_query_len=1,
            seq_lens=self.g_seq_lens[:padded],
            max_seq_len=self.max_model_len if for_capture else int(bound.max()),
            block_tables=(self.g_block_table[:padded],),
            slot_mappings=slots,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=bound,
            positions=self.g_positions[:padded],
            is_prefilling=torch.zeros(padded, dtype=torch.bool),
            for_cudagraph_capture=for_capture,
        )
        return metadata, build_slot_mappings_by_layer(slots, kv_cache_config)

    def capture_graphs(self):
        """Allocate the static buffers and capture all graphs. Called once,
        from inside the first step that can use them."""
        model = self.model
        input_batch, block_tables, slot_mappings, _, _ = self.attn_args
        assert len(block_tables) == 1, "per-loop graphs assume a single KV cache group"
        device = self.device
        rows = self.graph_sizes[-1]
        self.g_state = model.loop_graph_state(rows, device)
        self.g_positions = torch.zeros(rows, dtype=input_batch.positions.dtype, device=device)
        self.g_seq_lens = torch.zeros(rows, dtype=input_batch.seq_lens.dtype, device=device)
        self.g_arange = torch.arange(rows + 1, dtype=input_batch.query_start_loc.dtype, device=device)
        self.g_query_start = torch.zeros_like(self.g_arange)
        self.g_block_table = torch.zeros(
            (rows, block_tables[0].shape[1]), dtype=block_tables[0].dtype, device=device
        )
        self.g_slots = torch.full((1, rows), PAD_SLOT_ID, dtype=slot_mappings.dtype, device=device)
        # What vLLM handed out for the rows. The graphs read g_block_table and
        # g_slots: the same tensors, except with the folded layout.
        self.g_base_table = torch.zeros_like(self.g_block_table) if self.fold else self.g_block_table
        self.g_base_slots = torch.full_like(self.g_slots, PAD_SLOT_ID) if self.fold else self.g_slots
        self.g_final_slots = torch.full((rows,), PAD_SLOT_ID, dtype=slot_mappings.dtype, device=device)
        self.g_ctl = self.full_depth_row.repeat(rows, 1)
        self.g_exit = torch.zeros(rows, dtype=torch.bool, device=device)
        self.g_token = torch.zeros(rows, dtype=torch.int64, device=device)
        # kv_modules[i][loop]: the Attention module holding, for that loop, the
        # KV of the model's i-th looped attention layer. None with a shared KV.
        self.g_kv_modules = model.loop_graph_kv()
        self.g_kv_stage = None
        if self.g_kv_modules is not None:
            dtype = next(model.parameters()).dtype
            self.g_kv_stage = [
                (
                    torch.zeros(rows, m[0].num_kv_heads * m[0].head_size, dtype=dtype, device=device),
                    torch.zeros(rows, m[0].num_kv_heads * m[0].head_size_v, dtype=dtype, device=device),
                )
                for m in self.g_kv_modules
            ]

        def capture(run):
            run()  # once eagerly, so that anything lazy happens outside the graph
            graph = torch.cuda.CUDAGraph()
            with capture_pool(pool, self.vllm_config) as p, torch.cuda.graph(graph, p, stream=stream):
                run()
            return graph

        def write_exit_kv(loop):
            # K/V of the rows that exited after `loop` go into every later loop's
            # KV. Folded layout: into the layer's one module, at g_final_slots.
            for modules, (key, value) in zip(self.g_kv_modules, self.g_kv_stage):
                for later in modules if self.fold else modules[loop + 1 :]:
                    later.impl.do_kv_cache_update(
                        later,
                        key.view(-1, later.num_kv_heads, later.head_size),
                        value.view(-1, later.num_kv_heads, later.head_size_v),
                        later.kv_cache,
                        self.g_final_slots,
                    )

        context = get_forward_context()
        saved = (context.attn_metadata, context.slot_mapping)
        pool = current_platform.get_global_graph_pool()
        loop_graphs = {}
        torch.cuda.synchronize(device)
        try:
            with graph_capture(device) as capture_context:
                stream = capture_context.stream
                for n in reversed(self.graph_sizes):
                    self.g_seq_lens[:n] = 1
                    context.attn_metadata, context.slot_mapping = self.graph_attn(
                        n, n, torch.ones(n, dtype=torch.int32), for_capture=True
                    )
                    for loop in range(self.total_loops if self.graph_per_loop else 1):
                        loop_graphs[loop, n] = capture(
                            lambda: model.loop_graph_run(
                                loop, n, self.g_state, self.g_positions, self.g_ctl, self.g_exit, self.g_kv_stage
                            )
                        )
                if self.g_kv_modules is not None:
                    for loop in range(1 if self.fold else self.total_loops - 1):
                        self.final_graphs[loop] = capture(lambda: write_exit_kv(loop))
        finally:
            context.attn_metadata, context.slot_mapping = saved
        torch.cuda.synchronize(device)
        self.loop_graphs = loop_graphs

    def run_graph_step(self, positions, loop_ctl, fill_state, read_output):
        """Run all loops of a decode step on the per-loop graphs.

        fill_state(state, n): the model writes the rows' initial state into
        the first n rows of its buffers. read_output(state, rows): the model's
        output for the given buffer rows after their exit loop. Returns the
        output of every token of the step, its exit depth, and the number of
        rows computed in each loop.
        """
        if self.loop_graphs is None:
            self.capture_graphs()
        input_batch, block_tables, slot_mappings, _, _ = self.attn_args
        n = positions.shape[0]
        state = self.g_state
        fill_state(state, n)
        self.g_positions[:n] = positions
        self.g_seq_lens[:n] = input_batch.seq_lens[:n]
        self.g_base_table[:n] = block_tables[0][:n]
        self.g_base_slots[0, :n] = slot_mappings[0, :n]
        self.g_ctl[:n] = loop_ctl
        torch.arange(n, out=self.g_token[:n])
        buffers = [*state.values(), self.g_positions, self.g_seq_lens, self.g_base_table, self.g_ctl, self.g_token]

        # Host copies of what decides the exits, for the rows still looping.
        ctl = self.step_ctl_np[:n]
        gate = self.gate_active(ctl[:, 0])
        min_loops, max_loops = ctl[:, 1], ctl[:, 2]
        seq_bound = input_batch.seq_lens_cpu_upper_bound[:n].to(torch.int32)

        output = depth = None
        loop_rows = []
        rows_changed = True  # the buffers hold other rows than at the last metadata build
        for loop in range(self.total_loops):
            loop_rows.append(n)
            padded = next(s for s in self.graph_sizes if s >= n)
            if self.fold:
                self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
                self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loop)
            if rows_changed:
                # The graph does not read this metadata object (it reads the
                # buffers); building it lets backends that plan on the host
                # see the rows, as vLLM does before replaying its own graphs.
                self.graph_attn(n, padded, seq_bound)
                rows_changed = False
            self.loop_graphs[loop if self.graph_per_loop else 0, padded].replay()

            loops_done = loop + 1
            if not (gate & (min_loops <= loops_done)).any():
                # No gate can fire after this loop: the exits are known without asking the GPU.
                exits = max_loops <= loops_done
            else:
                exits = self.g_exit[:n].cpu().numpy()  # host waits for the GPU here
            if not exits.any():
                continue

            exit_rows = torch.from_numpy(np.flatnonzero(exits)).to(self.device)
            exit_tokens = self.g_token[exit_rows]
            exit_output = read_output(state, exit_rows)
            if output is None:
                output = exit_output.new_zeros((positions.shape[0], exit_output.shape[-1]))
                depth = torch.zeros(positions.shape[0], dtype=torch.float32, device=self.device)
            output[exit_tokens] = exit_output
            depth[exit_tokens] = float(loops_done)
            if self.g_kv_modules is not None and loops_done < self.total_loops:
                if self.fold:
                    for later in range(loops_done, self.total_loops):
                        self.g_final_slots.fill_(PAD_SLOT_ID)
                        self.g_final_slots[exit_rows] = self.fold_slots(self.g_base_slots[0, exit_rows], later)
                        self.final_graphs[0].replay()
                else:
                    self.g_final_slots.fill_(PAD_SLOT_ID)
                    self.g_final_slots[exit_rows] = self.g_slots[0, exit_rows]
                    self.final_graphs[loop].replay()

            keep = np.flatnonzero(~exits)
            n = len(keep)
            if n == 0:
                break
            keep_cpu = torch.from_numpy(keep)
            keep_rows = keep_cpu.to(self.device)
            for buffer in buffers:
                buffer[:n] = buffer[keep_rows]
            self.g_base_slots[0, :n] = self.g_base_slots[0, keep_rows]
            gate, min_loops, max_loops, seq_bound = gate[keep], min_loops[keep], max_loops[keep], seq_bound[keep_cpu]
            rows_changed = True
        return output, depth, loop_rows

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
        if not self.trace_path or self.trace_batch is None:
            return
        req_ids, logits_indices, cu_num_logits = self.trace_batch
        self.trace_batch = None
        if not torch.is_tensor(num_sampled):
            return  # a step that sampled nothing
        depths = self.model.last_exit_depth[logits_indices].tolist()
        sampled = num_sampled.tolist()
        with open(self.trace_path, "a") as f:
            for i, req_id in enumerate(req_ids):
                if sampled[i] > 0:
                    f.write(json.dumps({"req_id": req_id, "depth": int(depths[cu_num_logits[i]])}) + "\n")
