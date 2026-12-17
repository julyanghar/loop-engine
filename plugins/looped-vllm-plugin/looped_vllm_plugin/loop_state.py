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
loops. It cannot be combined with the keys above, and a count below the model's
is refused while prefix caching is on (the KV such a request leaves behind is
incomplete, and vLLM would hand it to later requests with the same prompt).

Replay (vllm-rlt's "trace" exit mode): {"exit_trace": [4, 3, 3, 2, ...]} gives the
exit depth of every output token of the request, by output index. The gate is
then ignored. Entry 0 belongs to the first output token, which always comes
from full depth, so it is not used.

LOOPED_EXIT_TRACE=<file>: append one JSON line per sampled token with the request
id and the token's exit depth. Needs `enforce_eager` (with CUDA graphs the Python
code that records the depths does not run on every step). With per-loop execution
(`loop_compact`) it also gets one line per step, {"loop_rows": [...], "on_graphs": ...}:
how many tokens were computed in each loop of that step, and whether the step ran
on the per-loop CUDA graphs. With self-speculation the line also has "kept_rows"
(rows that continued from a state kept by the draft passes), every sampled token's
line has the number of its step, and every round of draft passes writes a line
{"draft_rows": [...]} with the rows of each of its loops.

Per-loop execution (hf_overrides {"loop_compact": true}, see
OuroForCausalLM.forward_compact) asks this class, through `loop_attn`, for the
attention metadata of the tokens that are still looping.

Folded KV layout (hf_overrides {"loop_kv_layout": "folded"}, see FoldedAttention
in ouro.py): one KV module per layer holds all loops, and the loop is an offset
in the block ids. `fold_tables` and `fold_slots` apply the offset.

Self-speculation (speculative_config {"method": "loop_self", ...}, see
self_spec.py): after a step has sampled a token, `draft` runs the first loops of
the model on it to propose the next tokens, and keeps the state it reached. The
next step verifies the proposals at full depth; rows whose token was proposed
start from the kept state instead of from loop 0 (`spec_lookup`).

Pipeline self-speculation (speculator_options {"mode": "pipeline"}): several
consecutive tokens of a request are in flight at different loops; see
`run_pipeline_step`.

Refill (speculator_options {"mode": "refill"}): per-loop execution in which a
request whose token has exited starts its next token at once instead of waiting
for the other requests of the step; see `run_refill_step`. Needs the folded or
the shared KV layout.

Chain mode (speculator_options {"mode": "chain"}): CopyLoop's grouped lookup
chains, a pipeline whose units are a token plus tokens copied from the context;
see `run_chain_step`.

Wavefront chunked prefill (hf_overrides {"loop_wavefront": true}): a prompt
chunk does one loop per engine step instead of all of them, so that one call
holds the newest chunk at loop 0, the one before it at loop 1, and so on; the
decode rows of such a step run on the per-loop graphs. See
`run_wavefront_step`. Of the speculation modes it runs with refill only.

Per-loop CUDA graphs (hf_overrides {"loop_graphs": true}, on top of
loop_compact): a step in which every request has exactly one token (a decode
step) runs each loop as one CUDA graph instead of launching its kernels one by
one. See `run_graph_step`. Steps with prompt chunks keep the path above
(except with wavefront chunked prefill).

Dual batch overlap (vLLM's enable_dbo, on TP): vLLM runs a step as two
microbatches, each a call of the model on its half of the tokens. Loop control
works with it (the models take their own rows of `loop_ctl`); per-loop
execution does not, and the engine refuses to start with both.
"""
import json
import os

import numpy as np
import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .coread import Passes, request_size
from .flight import MODES, make_mode
from .round_plans import write_lengths
from .step_log import StepLog
from .step_profile import make_profile


# Numbers of rows a per-loop CUDA graph is captured for. A loop with n rows runs
# on the smallest graph that holds them; the extra rows are padding.
LOOP_GRAPH_SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


# Finer steps for WaveFront: the rows that have exited leave the batch before every last loop (wave.py), and a smaller
# batch only helps if it runs on a smaller graph.
WAVE_GRAPH_SIZES = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512, 768, 1024)


def graph_sizes_for(most, sizes=LOOP_GRAPH_SIZES):
    """The sizes to capture when a step has at most `most` rows: every size
    below `most` and the first one that holds `most` rows (so that a full step
    runs on a graph too; steps beyond the largest size run eagerly)."""
    below = [s for s in sizes if s < most]
    return below + list(sizes[len(below) : len(below) + 1])


class LoopedModelState(DefaultModelState):
    # The state of this process's model runner, for the self-speculation
    # speculator, which vLLM creates without a handle to the model.
    current = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        LoopedModelState.current = self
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
        # vLLM's dual batch overlap (enable_dbo, or ubatch_size > 1) runs a step
        # as microbatches: one call of the model per microbatch, each in a
        # thread of its own, on its share of the step's tokens. The models take
        # their rows of loop_ctl themselves then (see their forward). Per-loop
        # execution runs the whole step in one call and does not fit that scheme.
        self.ubatching = bool(vllm_config.parallel_config.use_ubatching)
        if self.compact and self.ubatching:
            raise ValueError("loop_compact cannot be combined with enable_dbo or ubatch_size > 1")
        # Exit depth of every token of the step, for the trace under
        # microbatching: each microbatch writes its own rows.
        self.step_depth = torch.zeros(self.max_num_tokens, dtype=torch.float32, device=device)
        model.loop_state = self
        self.attn_args = None  # what prepare_attn was called with in this step
        # Folded KV layout: number of loops folded into each KV block, else 0.
        self.fold = self.total_loops if getattr(model, "loop_kv_layout", "") == "folded" else 0
        # One KV module per layer: the per-loop graphs do not depend on the loop.
        self.graph_per_loop = getattr(model, "loop_kv_layout", "per_loop") in ("per_loop", "first_then_shared")
        # The graph of a loop is keyed by the KV module the loop uses (several
        # loops share one module, and then one graph, with first_then_shared).
        layers = getattr(getattr(model, "model", None), "layers", None)
        attention = getattr(layers[0], "self_attn", None) if layers else None
        self.graph_key = list(getattr(attention, "kv_module_of_loop", range(self.total_loops)))
        # Per-loop CUDA graphs, captured inside the first decode step.
        self.use_graphs = self.compact and bool(getattr(model, "loop_graphs", False))
        self.graph_sizes = graph_sizes_for(self.max_num_reqs)
        self.loop_graphs = None  # (loop, rows) -> CUDA graph of that loop on that many rows
        # FlashInfer's metadata builders, which plan every attention call on the
        # host (found when the graphs are captured, see prepare_host_planners),
        # and whether a graph needs a new plan before every loop.
        self.host_planners = []
        self.profile = make_profile(device)  # LOOPED_STEP_PROFILE: where a by-round step's time goes
        self.replan_every_loop = False
        self.final_graphs = {}  # loop -> CUDA graph writing exit K/V into the later loops' KV
        self.step_ctl_np = None  # this step's loop_ctl rows, on the host
        self.step_count = 0  # sampling steps so far, for the trace

        # Wavefront chunked prefill: per request slot, the prompt chunks that have
        # not done all loops yet, oldest first. A chunk is a dict: "position"
        # (of its tokens, on the GPU), "length", "end" (the position after its
        # last token, on the host), "done" (loops done) and "state" (the model's
        # row state of its tokens).
        self.wavefront = bool(getattr(model, "loop_wavefront", False))
        self.wave = {}
        # Prefix caching reuses KV blocks by token content alone; see the "loops" check in add_request.
        self.prefix_caching = bool(vllm_config.cache_config.enable_prefix_caching)
        if self.wavefront:
            if not (self.use_graphs and self.fold):
                raise ValueError("loop_wavefront needs loop_compact, loop_graphs and the folded KV layout")
            options = getattr(vllm_config.speculative_config, "speculator_options", None) or {}
            if vllm_config.speculative_config is not None and options.get("mode") != "refill":
                # Refill is the one speculation mode it runs with: a step with a
                # prompt chunk runs the first row of every decode request on the
                # graphs, as it does without refill (see run_wavefront_step).
                raise ValueError("loop_wavefront can be combined with refill only, not with the other speculation modes")
            if vllm_config.cache_config.enable_prefix_caching:
                # vLLM lets other requests reuse a prompt block once it counts as
                # computed, which here is before its later loops have run.
                raise ValueError("loop_wavefront needs enable_prefix_caching=False")

        # Self-speculation: number of draft tokens per round (0 = off), and the
        # states kept from drafting, by request slot and draft pass: the token
        # and position the pass ran on, and the model's state after its loops.
        spec = vllm_config.speculative_config
        self.spec_drafts = 0
        if spec is not None and spec.custom_method == "loop_self":
            if not self.use_graphs:
                raise ValueError("self-speculation needs loop_compact and loop_graphs")
            self.spec_drafts = spec.num_speculative_tokens
            # A step then has up to 1 + K rows per request.
            self.graph_sizes = graph_sizes_for(self.max_num_reqs * (self.spec_drafts + 1))
            own_modes = (spec.speculator_options or {}).get("mode") in MODES        # flight.py lays out its rows itself
            if getattr(model, "loop_masked", False) and not own_modes and self.max_num_reqs * (self.spec_drafts + 1) > self.graph_sizes[-1]:
                raise ValueError(f"max_num_seqs * (1 + num_speculative_tokens) = {self.max_num_reqs * (self.spec_drafts + 1)} rows per step, more than loop_exit_mode masked supports ({self.graph_sizes[-1]})")
            self.spec_loops = int((spec.speculator_options or {}).get("draft_loops", 2))
            if not 1 <= self.spec_loops < self.total_loops:
                raise ValueError(f"draft_loops must be in [1, {self.total_loops})")
            n, k = self.max_num_reqs, self.spec_drafts
            self.spec_position = torch.full((n, k), -1, dtype=torch.int64, device=device)
            self.spec_token = torch.zeros((n, k), dtype=torch.int64, device=device)
            self.spec_state = None  # allocated with the graph buffers
        # Pipeline mode: per request slot, the tokens in flight, oldest first
        # (index 0 is the token the request is waiting for). On the host: how
        # many loops each has done, and the position of the oldest. On the GPU:
        # their ids, the token each one proposed after its first `spec_loops`
        # loops (-1: not yet), and their state.
        self.spec_pipeline = bool(self.spec_drafts) and (spec.speculator_options or {}).get("mode") == "pipeline"
        if self.spec_pipeline:
            if not self.fold or self.total_loops % self.spec_loops:
                raise ValueError("pipeline self-speculation needs the folded KV layout and draft_loops dividing the loops")
            n, w = self.max_num_reqs, self.spec_drafts + 1
            self.pipe_depths = {}
            self.pipe_exit_at = {}  # per request slot, parallel to pipe_depths: loops done when a token stopped (0: running)
            self.pipe_position = np.full(n, -2, dtype=np.int64)
            self.pipe_token = torch.full((n, w), -1, dtype=torch.int64, device=device)
            self.pipe_candidate = torch.full((n, w), -1, dtype=torch.int64, device=device)
            self.pipe_state = None  # allocated with the graph buffers
            # LoopCache's dynamic pipeline: re-draft margin in logits (None: off).
            margin = (spec.speculator_options or {}).get("redraft_margin")
            self.pipe_redraft = None if margin is None else float(margin)
        # Refill mode: per request slot, the token that was still looping when
        # the last step ended: loops done (host; -1: none), id, position, state.
        self.spec_refill = bool(self.spec_drafts) and (spec.speculator_options or {}).get("mode") == "refill"
        # With one KV per loop, rows at different loops in one call need the
        # folded layout. With the shared layout there is one KV for all loops,
        # which serves such a call as it is.
        self.refill_shared = self.spec_refill and getattr(model, "loop_kv_layout", "") == "shared"
        if self.spec_refill:
            if not (self.fold or self.refill_shared):
                raise ValueError("refill needs the folded or the shared KV layout")
            n = self.max_num_reqs
            self.refill_done = np.full(n, -1, dtype=np.int64)
            self.refill_token = torch.full((n,), -1, dtype=torch.int64, device=device)
            self.refill_position = torch.full((n,), -1, dtype=torch.int64, device=device)
            self.refill_state = None  # allocated with the graph buffers
            self.req_greedy = np.ones(n, dtype=bool)
            # A step ends once every request has completed this many tokens (or
            # cannot complete more in this step). 1: as soon as every request has
            # a token. More: fewer engine steps per token, later streaming.
            self.refill_min_tokens = int((spec.speculator_options or {}).get("min_tokens_per_step", 1))
        # Chain mode (CopyLoop): per request slot, the prompt, the tokens
        # committed so far, the output budget and the groups in flight.
        self.spec_chain = bool(self.spec_drafts) and (spec.speculator_options or {}).get("mode") == "chain"
        if self.spec_chain:
            options = spec.speculator_options or {}
            if not self.fold or self.total_loops % self.spec_loops:
                raise ValueError("chain mode needs the folded KV layout and draft_loops dividing the loops")
            if getattr(vllm_config.scheduler_config, "async_scheduling", False):
                raise ValueError("chain mode needs async_scheduling=False")
            self.chain_k = int(options.get("chain_k", 6))
            self.chain_screen = bool(options.get("screen", True))
            # Groups in flight span at most (loops / draft_loops) * (chain_k + 1)
            # positions from the token a request waits for, and vLLM reserves KV
            # only for 1 + num_speculative_tokens of them.
            need = (self.total_loops // self.spec_loops) * (self.chain_k + 1) - 1
            if self.spec_drafts < need:
                raise ValueError(f"chain mode with chain_k={self.chain_k} needs num_speculative_tokens >= {need}")
            self.chain = {}
        if self.spec_drafts and getattr(getattr(model, "model", None), "exit_gate_type", "") == "preloop":
            # The speculation modes start tokens inside the forward; their depth
            # would have to come from the preloop gate there too.
            raise ValueError("the preloop exit gate cannot be combined with self-speculation yet")
        if (
            self.spec_drafts
            and getattr(spec, "draft_sample_method", "greedy") == "probabilistic"
            and (self.spec_pipeline or self.spec_refill or self.spec_chain)
        ):
            # Only the block mode hands vLLM draft logits to verify against; the
            # other modes would silently fall back to greedy proposals.
            raise ValueError("draft_sample_method=probabilistic is only for the block mode of loop_self")
        self.step_req_id = None  # one request id of the current step; None in dummy runs
        # Round relay (hf_overrides {"loop_relay": true}): this card also computes some loops of long requests
        # that two cards share, in the same calls as the loops of its own requests. See relay_rounds.py.
        self.guests = None
        if getattr(model, "loop_relay", False):
            if not (self.use_graphs and self.fold and getattr(model, "loop_masked", False)) or self.wavefront:
                raise ValueError("loop_relay needs loop_compact, loop_graphs, loop_exit_mode masked and the folded KV layout, without loop_wavefront")
            from .relay_rounds import Guests

            self.guests = Guests(self)
        # hf_overrides {"loop_exit_mode": "masked"}: exits applied inside the per-loop graphs (see the model's
        # loop_run_masked and relay_rounds.relay_step).
        self.masked = bool(getattr(model, "loop_masked", False))
        # The block mode of self-speculation is the one the masked steps know (relay_rounds.draft_masked).
        # WaveFront for these steps: per request slot and lane, the tokens in flight between two steps (see wave.py).
        self.spec_wave = bool(self.spec_drafts) and (spec.speculator_options or {}).get("mode") == "wave"
        if self.spec_wave:
            if not self.masked or self.total_loops % self.spec_loops or self.spec_drafts != self.total_loops // self.spec_loops - 1:
                raise ValueError(f"wave self-speculation needs loop_exit_mode masked, draft_loops dividing the {self.total_loops} loops, and num_speculative_tokens = loops / draft_loops - 1")
            if getattr(spec, "draft_sample_method", "greedy") == "probabilistic":
                raise ValueError("draft_sample_method=probabilistic is only for the block mode of loop_self")
            n, w = self.max_num_reqs, self.spec_drafts + 1
            self.wave_valid = torch.zeros((n, w), dtype=torch.bool, device=device)
            self.wave_token = torch.zeros((n, w), dtype=torch.int64, device=device)
            self.wave_position = torch.zeros((n, w), dtype=torch.int64, device=device)
            self.req_greedy = np.ones(n, dtype=bool)
            self.graph_sizes = graph_sizes_for(n * w, WAVE_GRAPH_SIZES)
        # Screening, PackLoop and CopyLoop for the masked steps: see flight.py.
        self.flight = None
        if self.spec_drafts and (spec.speculator_options or {}).get("mode") in MODES:
            if not self.masked or not self.fold:
                raise ValueError("this mode of self-speculation needs loop_exit_mode masked")
            self.flight = make_mode(self, spec.speculator_options, self.spec_drafts)
            self.req_greedy = np.ones(self.max_num_reqs, dtype=bool)
        self.spec_block = bool(self.spec_drafts) and not (self.spec_pipeline or self.spec_refill or self.spec_chain or self.spec_wave or self.flight is not None)
        if self.guests is not None and self.spec_drafts and not (self.spec_block or self.spec_wave or self.flight is not None):
            raise ValueError("loop_relay runs with the block and wave modes of loop_self and those of flight.py only")
        # speculator_options {"coread": true} in block mode: the rows of a request in the last loops of the verification
        # go through the attention as one sequence (coread.py).
        self.block_passes, self.block_coread = None, self.spec_block and self.masked and bool((spec.speculator_options or {}).get("coread"))
        self.spec_kept = np.zeros(self.max_num_reqs, dtype=np.int64)  # per request slot: draft passes whose state waits for the next step
        from .round_plans import RoundPlans

        self.round_plans = RoundPlans(self)
        # loop_exit_mode masked: a row that has exited reads no K/V in the calls it stays in the batch for: its history gets
        # the length of one token. Decided on the GPU inside the call, so the shape of the call stays and the host does not
        # wait (moving such rows out of the batch needs that, see drop_exited_rows). hf_overrides {"loop_skip_exited_kv":
        # false} turns it off.
        self.skip_exited = bool(getattr(model, "loop_skip_exited_kv", False))
        self.readouts = []                  # LOOPED_READOUTS=1, see relay_rounds
        self.step_log = StepLog(self)       # rows, rounds and K/V reads per step, for measurements
        self.shrink_steps = 0    # steps run masked so far (LOOPED_SHRINK_EVERY)
        self.masked_plan = None  # what the attention plan in the builders was made for: (rows, padded, guest ids)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        args = (params.extra_args if params is not None else None) or {}
        threshold, min_loops, max_loops = self.request_ctl(args)
        self.req_threshold[req_index] = threshold
        self.req_min_loops[req_index] = min_loops
        self.req_max_loops[req_index] = max_loops
        self.req_trace.pop(req_index, None)
        self.req_whole_loops[req_index] = 0
        self.wave.pop(req_index, None)
        resumed = len(new_req_data.prefill_token_ids) - len(new_req_data.prompt_token_ids or [])
        if resumed > 0 and self.trace_path:
            # The request was preempted after `resumed` output tokens and starts
            # over: vLLM recomputes the prompt and those tokens as one prefill.
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"resumed": new_req_data.req_id, "generated": resumed}) + "\n")
        if self.wavefront and "loops" in args:
            raise ValueError("loop_wavefront does not support a whole-request loop count")
        if self.spec_chain:
            if any(key in args for key in ("exit_threshold", "min_loops", "max_loops", "loops", "exit_trace")):
                raise ValueError("chain mode runs every token for all loops: no per-request loop settings")
            prompt = list(new_req_data.prompt_token_ids or [])
            self.chain[req_index] = {
                "prompt": prompt,
                "history": list(new_req_data.prefill_token_ids[len(prompt):]),  # output tokens committed so far
                "max_tokens": params.max_tokens if params is not None and params.max_tokens is not None else 1 << 30,
                "groups": [],
                # Proposals are greedy: a request that samples gets none (one token per step).
                "greedy": params is not None and params.temperature == 0,
            }
        elif self.spec_refill:
            self.refill_done[req_index] = -1
            # The next token is started from the most likely token; a request
            # that samples would mostly start the wrong one. Nor does a request
            # with a structured output start one: vLLM masks the logits of each
            # of its rows with the grammar state its scheduler worked out before
            # the step, which cannot cover a token started inside the step.
            self.req_greedy[req_index] = (
                params is not None and params.temperature == 0 and params.structured_outputs is None
            )
        elif self.spec_drafts:
            # Pipeline mode: every token in flight may exit early (WaveFront's
            # adaptive depth). Block mode verifies at full depth only.
            # ... unless the step is masked: there the verification applies each token's exit (relay_rounds).
            fixed = ("loops", "exit_trace") if self.spec_pipeline or self.masked else ("exit_threshold", "min_loops", "max_loops", "loops", "exit_trace")
            if any(key in args for key in fixed):
                raise ValueError(f"self-speculation in this mode takes none of the per-request keys {fixed}")
            self.spec_position[req_index] = -1  # nothing kept for the new request in this slot
            self.spec_kept[req_index] = 0
            if self.spec_wave:
                self.wave_valid[req_index] = False
                # Same rule as in refill: the others get one token per step, from the sampler.
                self.req_greedy[req_index] = params is not None and params.temperature == 0 and params.structured_outputs is None
            if self.flight is not None:
                self.flight.add_request(req_index, new_req_data)
                self.req_greedy[req_index] = params is not None and params.temperature == 0 and params.structured_outputs is None
            if self.spec_pipeline:
                self.pipe_depths.pop(req_index, None)
                self.pipe_exit_at.pop(req_index, None)
                self.pipe_position[req_index] = -2
        if "loops" in args:
            loops = int(args["loops"])
            if len(args) > 1 or not 1 <= loops <= self.total_loops:
                raise ValueError(
                    f"loops must be in [1, {self.total_loops}] and cannot be combined with other loop keys"
                )
            if self.prefix_caching and loops < self.total_loops:
                # The blocks such a request leaves in the prefix cache hold no KV for the loops it
                # skipped. vLLM matches cached blocks by token content, so a later request with the
                # same prompt and more loops would read them: its output was silently wrong
                # (2026-12-13: 9 of 64 tokens right, see the README).
                raise ValueError(
                    f"loops below the model's {self.total_loops} needs enable_prefix_caching=False: with prefix "
                    "caching, a later request with the same prompt would reuse KV that was never computed"
                )
            self.req_whole_loops[req_index] = loops
        if "exit_trace" in args:
            trace = np.asarray(args["exit_trace"], dtype=np.float32)
            if trace.ndim != 1 or (trace < 1).any() or (trace > self.total_loops).any():
                raise ValueError(f"exit_trace must be a list of depths in [1, {self.total_loops}]")
            self.req_trace[req_index] = trace

    def log_loop_rows(self, loop_rows, on_graphs=False, kind="loop_rows", **extra):
        """Called by the model after a per-loop step: tokens computed in each loop,
        and whether the step ran on the per-loop CUDA graphs. The line carries one
        request id of the step, so that warmup steps (which run on made-up
        requests) can be told apart from real ones."""
        if self.trace_path and self.step_req_id is not None:
            line = {kind: loop_rows, "first_req_id": self.step_req_id, "on_graphs": on_graphs, **extra}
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
            # produces output number g + 1. g is counted from the end of the
            # user's prompt, not of the prefill: after a preemption vLLM starts
            # the request over with the tokens generated so far in the prefill,
            # and the trace must go on where it was.
            generated = input_batch.num_computed_tokens_np[:n] - req_states.prompt_len.np[req_index]
            for i in range(n):
                trace = self.req_trace.get(int(req_index[i]))
                if trace is not None and not prefilling[i]:
                    out_index = int(generated[i]) + 1
                    if out_index < len(trace):
                        per_req[i] = (self.no_exit, trace[out_index], trace[out_index])
        per_token = np.repeat(per_req, tokens_per_req, axis=0)
        if self.spec_refill and self.req_trace:
            # Refill: the rows after a request's first are its following tokens,
            # which replay the following entries of its trace.
            starts = input_batch.query_start_loc_np[:n]
            for i in range(n):
                trace = self.req_trace.get(int(req_index[i]))
                if trace is not None and not prefilling[i]:
                    for j in range(1, int(tokens_per_req[i])):
                        out_index = int(generated[i]) + 1 + j
                        if out_index < len(trace):
                            per_token[starts[i] + j] = (self.no_exit, trace[out_index], trace[out_index])
        self.step_ctl_np = per_token

        num_tokens = per_token.shape[0]
        padded = input_batch.num_tokens_after_padding
        async_tensor_h2d(per_token, out=self.loop_ctl[:num_tokens])     # a plain assignment would wait for the GPU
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
        if self.masked and not for_capture and input_batch.num_reqs and input_batch.prefill_len_np[0] > 0:
            # A real step (made-up batches have no prompt length): relay_step makes its own metadata and
            # reads none of this. Building it would cost a plan, and with self-speculation a wait for the GPU.
            return {}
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
        return tuple((table * self.fold + loop).to(table.dtype) for table in block_tables)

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
        tokens (a GPU index tensor, ascending) running the given loop. Of a
        request, either all tokens are kept, or its first ones (the pipeline
        and refill modes compute only the first row of a decode request), or
        none. The loop only matters with the folded KV layout."""
        input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config = self.attn_args
        n = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[: n + 1]
        req_of_token = np.repeat(np.arange(n), np.diff(starts))
        tokens = active_tokens.cpu().numpy()
        kept_reqs, kept_counts = np.unique(req_of_token[tokens], return_counts=True)
        query_start_loc = np.concatenate([[0], np.cumsum(kept_counts)]).astype(np.int32)
        assert (tokens == np.concatenate([starts[r] + np.arange(c) for r, c in zip(kept_reqs, kept_counts)])).all()
        reqs_cpu = torch.from_numpy(kept_reqs)
        reqs_gpu = reqs_cpu.to(self.device)
        seq_lens_bound = input_batch.seq_lens_cpu_upper_bound[:n][reqs_cpu]
        # A sequence ends at its last kept token.
        last_kept = torch.from_numpy(query_start_loc[1:].astype(np.int64) - 1).to(self.device)
        seq_lens = (input_batch.positions[active_tokens][last_kept] + 1).to(input_batch.seq_lens.dtype)
        kept_slots = self.fold_slots(slot_mappings[:, active_tokens], loop)
        metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=len(kept_reqs),
            num_tokens=int(kept_counts.sum()),
            query_start_loc_gpu=torch.from_numpy(query_start_loc).to(self.device),
            query_start_loc_cpu=torch.from_numpy(query_start_loc),
            max_query_len=int(kept_counts.max()),
            seq_lens=seq_lens,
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
        """True if this step can run on the per-loop graphs: a real step with
        at most as many tokens as the largest graph has rows, in which every
        request has one token. With the folded KV layout decode requests may
        have several tokens (speculative decoding): every token is then a row
        of its own. Refill with the shared layout has such steps too (vLLM
        schedules the rows; run_refill_step uses one row per request)."""
        if not self.use_graphs or self.step_req_id is None or self.attn_args is None:
            return False  # step_req_id is None in dummy runs (profiling, warmup without requests)
        input_batch = self.attn_args[0]
        if input_batch.num_tokens != num_tokens or num_tokens > self.graph_sizes[-1]:
            return False
        if (self.spec_pipeline or self.spec_chain) and input_batch.num_reqs * (self.spec_drafts + 1) > self.graph_sizes[-1]:
            return False  # the tokens in flight would not fit the buffers
        if self.spec_chain and any(int(slot) not in self.chain for slot in input_batch.idx_mapping_np[: input_batch.num_reqs]):
            # A warmup step of vLLM: its made-up requests never went through
            # add_request, and chain mode keeps a record per request.
            return False
        if input_batch.num_reqs == num_tokens:
            return True
        return (bool(self.fold) or self.refill_shared) and not input_batch.is_prefilling_np[: input_batch.num_reqs].any()

    def graph_attn(self, num_rows, padded, seq_bound, for_capture=False):
        """Attention metadata over the static buffers: `num_rows` one-token
        requests padded to `padded`. Padding rows follow vLLM's convention for
        its own full graphs: no query tokens, sequence length 0, PAD_SLOT_ID."""
        _, _, _, attn_groups, kv_cache_config = self.attn_args
        self.g_seq_lens[num_rows:padded] = 0
        self.g_slots[:, num_rows:padded] = PAD_SLOT_ID
        if self.masked:
            self.g_base_slots[:, num_rows:padded] = PAD_SLOT_ID   # run_round derives g_slots from it
        torch.clamp(self.g_arange[: padded + 1], max=num_rows, out=self.g_query_start[: padded + 1])
        query_start_cpu = torch.clamp(torch.arange(padded + 1, dtype=torch.int32), max=num_rows)
        bound = torch.zeros(padded, dtype=torch.int32)
        bound[:num_rows] = seq_bound
        slots = self.g_slots[:, :padded]
        for builder in self.host_planners:
            builder.enable_cuda_graph = True  # plan into the buffers the graph of this size reads
        try:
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
        finally:
            for builder in self.host_planners:
                builder.enable_cuda_graph = False
        self.round_plans.plans.pop(padded, None)    # FlashInfer keeps one plan per graph size: what RoundPlans knew of it is gone
        return metadata, build_slot_mappings_by_layer(slots, kv_cache_config)

    def round_kind(self, call, first_exit):
        """Kind of the call-th call (from 0) of a masked step in which no own row can exit before it has done
        first_exit loops: (how many later loops also get this call's K/V, can a row have exited before)."""
        return (self.total_loops - 1 - call if call + 1 >= first_exit else 0, call >= first_exit)

    def round_kinds(self):
        if self.spec_wave:      # every call has rows in all lanes, and guests can be in any loop
            return [(0, False)] + [(later, True) for later in range(self.total_loops)]
        # The last kind is for calls with guests that may exit: they can be in any loop, exited or not.
        return sorted({self.round_kind(c, f) for c in range(self.total_loops) for f in range(1, self.total_loops + 1)} | {(self.total_loops - 1, True)})

    def run_round(self, n, later, exited):
        """One round of a masked step on the first n buffer rows, everything it takes: the block table, the
        write slots and FlashInfer's page ids of every row's loop (read from its state), then the loop itself.
        Captured as one CUDA graph, so nothing is launched between two rounds."""
        loop = self.g_state["depth"][:n].to(torch.int64)
        self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
        done = self.g_state["done"][:n]
        if self.skip_exited and exited:
            self.g_seq_lens[:n] = torch.where(done & (self.g_seq_lens[:n] > 0), 1, self.g_seq_lens[:n])
            for builder in self.host_planners:
                write_lengths(self.g_seq_lens[:n], self.round_plans.page_size(), builder.paged_kv_indptr.gpu[: n + 1], builder.paged_kv_last_page_len.gpu[:n])
        self.step_log.count(loop, (self.g_seq_lens[:n] > 1) if self.skip_exited else (self.g_seq_lens[:n] > 0))
        self.repoint_pages(n)
        base = self.g_base_slots[0, :n]
        slots = self.fold_slots(base, loop)
        if exited:
            slots = torch.where(self.g_state["done"][:n], PAD_SLOT_ID, slots)
        self.g_slots[0, :n] = slots
        later_slots = self.later_slots(n, loop, base, later, exited)
        self.model.loop_run_masked(n, self.g_state["hidden"][:n], self.g_state, self.g_positions[:n], self.g_ctl, later_slots)

    def later_slots(self, n, loop, base, later, exited):
        """Where a call also writes the K/V of the first n buffer rows: one tensor of write slots for each of the
        `later` loops after the one a row runs, PAD_SLOT_ID for a row that needs none. Only rows whose request
        may leave early get any, and not behind the last loop this card keeps for the row: the room of the other
        loops in a guest's blocks can belong to another long request."""
        may_exit = (self.g_ctl[:n, 0] < 1.0) | (self.g_ctl[:n, 2] < self.total_loops)
        if exited:
            may_exit = may_exit & ~self.g_state["done"][:n]
        return [torch.where(may_exit & (loop + d <= self.g_last_loop[:n]), self.fold_slots(base, loop + d), PAD_SLOT_ID)
                for d in range(1, later + 1)]

    def request_ctl(self, args):
        """(exit threshold, fewest loops, most loops) of a request with these loop settings."""
        low, high = self.threshold_range
        if "exit_threshold" in args and not low <= float(args["exit_threshold"]) <= high:
            raise ValueError(f"exit_threshold must be in [{low}, {high}]")
        threshold = float(args.get("exit_threshold", self.default_threshold))
        min_loops, max_loops = int(args.get("min_loops", self.default_min_loops)), int(args.get("max_loops", self.total_loops))
        if not 1 <= min_loops <= max_loops <= self.total_loops:
            raise ValueError(f"need 1 <= min_loops <= max_loops <= {self.total_loops}, got min_loops={min_loops}, max_loops={max_loops}")
        return threshold, min_loops, max_loops

    def repoint_pages(self, padded, table=None):
        """Folded layout with FlashInfer, between two loops of the same rows: the plan made for the first loop
        stays valid except for the page ids it copied from the block table, which differ per loop. Copy them
        again from the block table of the next loop, on the GPU (what the builder does inside a plan)."""
        if not self.host_planners:
            return
        from vllm.v1.attention.backends.flashinfer import _copy_page_indices_kernel

        table = self.g_block_table[:padded] if table is None else table
        for builder in self.host_planners:
            _copy_page_indices_kernel[(padded,)](
                builder.paged_kv_indices, table, table.stride(0), builder.paged_kv_indptr.gpu, BLOCK_SIZE=1024
            )

    def prepare_host_planners(self, rows):
        """Get FlashInfer's metadata builders ready for graphs of up to `rows` rows.

        FlashInfer plans every attention call on the host and hands its kernels
        the plan in buffers. A CUDA graph keeps the addresses it was captured
        with, so the buffers must be the same at every replay. vLLM's builder
        does that for vLLM's own graphs: with `enable_cuda_graph` it keeps one
        decode wrapper per batch size, all planning into buffers the builder
        owns. It leaves that off with enforce_eager, which per-loop execution
        needs, so `graph_attn` turns it on for its own builds (the eager calls
        of the same engine keep the wrapper that takes any batch size).

        The builder sizes its buffers for max_num_seqs requests. A step on the
        graphs has one row per token, which with self-speculation is more.

        With the folded KV layout the block ids of a row depend on its loop,
        and the plan holds a copy of them: a new plan before every loop. Other
        backends read the block table itself, which the caller has updated.
        """
        attn_groups = self.attn_args[3]
        for group in (group for groups in attn_groups for group in groups):
            if group.backend.get_name() != "FLASHINFER":
                continue
            for builder in group.metadata_builders:
                if builder.flashinfer_trtllm_api_decode_kernel is not None:
                    continue  # that decode kernel reads the block table and the lengths on the GPU
                self.host_planners.append(builder)
                if self.masked:
                    # With self-speculation the builder reads the lengths back from the GPU before every plan.
                    # The masked steps hand it upper bounds and write the lengths on the GPU (round_plans.py).
                    builder._num_speculative_tokens = 0
                    builder.reorder_batch_threshold = 1     # every row of a masked step is one token, as without speculation
                builder._decode_wrappers_cudagraph = {}
                builder._decode_cudagraph_max_bs = rows
                if rows > builder.max_num_reqs:
                    pages_per_req = builder.paged_kv_indices.shape[0] // builder.max_num_reqs
                    buffer = dict(dtype=torch.int32, device=self.device, pin_memory=False)
                    builder.paged_kv_indptr = CpuGpuBuffer(rows + 1, **buffer)
                    builder.paged_kv_last_page_len = CpuGpuBuffer(rows, **buffer)
                    builder.paged_kv_indices = torch.zeros(rows * pages_per_req, dtype=torch.int32, device=self.device)
        self.replan_every_loop = bool(self.fold) and bool(self.host_planners)

    def allocate_buffers(self, rows):
        """The static buffers of the graphs, for calls of up to this many rows."""
        model = self.model
        input_batch, block_tables, slot_mappings, _, _ = self.attn_args
        assert len(block_tables) == 1, "per-loop graphs assume a single KV cache group"
        device = self.device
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
        self.g_last_loop = torch.full((rows,), self.total_loops - 1, dtype=torch.int64, device=device)  # masked steps: see later_slots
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

    def capture_graphs(self):
        """Allocate the static buffers and capture all graphs. Called once,
        from inside the first step that can use them."""
        model, device = self.model, self.device
        rows = self.graph_sizes[-1]
        self.prepare_host_planners(rows)
        members = self.spec_drafts + 1
        self.allocate_buffers(max(rows, request_size(self.max_num_reqs) * members) if self.block_coread else rows)
        if self.block_coread:
            self.block_passes = Passes(self, [(members, 1)], self.max_num_reqs)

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
                # Every later loop's module once, not the exit loop's own (first_then_shared).
                later_modules = list(modules) if self.fold else [m for m in dict.fromkeys(modules[loop + 1 :]) if m is not modules[loop]]
                for later in later_modules:
                    later.impl.do_kv_cache_update(
                        later,
                        key.view(-1, later.num_kv_heads, later.head_size),
                        value.view(-1, later.num_kv_heads, later.head_size_v),
                        later.kv_cache,
                        self.g_final_slots,
                    )

        if self.spec_drafts:
            self.spec_state = {
                name: buffer.new_zeros((self.max_num_reqs, self.spec_drafts, *buffer.shape[1:]))
                for name, buffer in self.g_state.items()
            }
        if self.spec_pipeline:
            self.pipe_state = {
                name: buffer.new_zeros((self.max_num_reqs, self.spec_drafts + 1, *buffer.shape[1:]))
                for name, buffer in self.g_state.items()
            }
        if self.spec_refill:
            self.refill_state = {
                name: buffer.new_zeros((self.max_num_reqs, *buffer.shape[1:])) for name, buffer in self.g_state.items()
            }
            self.g_row_token = torch.zeros(rows, dtype=torch.int64, device=device)
        pool = current_platform.get_global_graph_pool()
        loop_graphs = {}
        torch.cuda.synchronize(device)
        with graph_capture(device) as capture_context:
            stream = capture_context.stream
            for n in reversed(self.graph_sizes):
                self.g_seq_lens[:n] = 1
                metadata, slots = self.graph_attn(n, n, torch.ones(n, dtype=torch.int32), for_capture=True)
                # The attention layers find their metadata in the forward context.
                with override_forward_context(create_forward_context(metadata, self.vllm_config, slot_mapping=slots)):
                    for loop in range(self.total_loops if self.graph_per_loop else 1):
                        if (self.graph_key[loop], n) in loop_graphs:
                            continue
                        if self.masked:
                            for flags in self.round_kinds():
                                loop_graphs[flags, n] = capture(lambda: self.run_round(n, *flags))
                            loop_graphs[self.graph_key[loop], n] = loop_graphs[(0, False), n]  # so that the next loops are skipped
                        else:
                            loop_graphs[self.graph_key[loop], n] = capture(
                                lambda: model.loop_graph_run(
                                    loop, n, self.g_state, self.g_positions, self.g_ctl, self.g_exit, self.g_kv_stage
                                )
                            )
                        if self.masked:
                            # The capture ran the rows through loops: start the buffers clean.
                            for name in ("done", "pending"):
                                self.g_state[name].fill_(False)
                            self.g_state["depth"].zero_()
                            self.g_state["remaining"].fill_(1.0)
            if self.g_kv_modules is not None and not self.masked:
                for loop in range(1 if self.fold else self.total_loops - 1):
                    self.final_graphs[loop] = capture(lambda: write_exit_kv(loop))
        torch.cuda.synchronize(device)
        self.loop_graphs = loop_graphs

    def run_graph_step(self, positions, loop_ctl, fill_state, read_output, start=None, reqs=None):
        """Run a step on the per-loop graphs, one buffer row per token.

        fill_state(state, n): the model writes the rows' initial state into
        the first n rows of its buffers. read_output(state, rows): the model's
        output for the given buffer rows after their exit loop. start: loops
        each row has already done (host array; None = none), for rows that
        continue from a kept state; rows of one request must then be ordered
        so that an earlier token has never done fewer loops than a later one.
        Returns the output of every token of the step, its exit depth, and the
        number of rows computed in each call.

        reqs (host array of request numbers of the step): run only the first
        row of each of these requests, for a step that also holds prompt
        chunks. positions and loop_ctl are still those of the whole step; the
        returned output and depth have one row per request of reqs.
        """
        if self.loop_graphs is None:
            self.capture_graphs()
        profile = self.profile
        profile.begin("graph")
        input_batch, block_tables, slot_mappings, _, _ = self.attn_args
        n = positions.shape[0]
        num_reqs = input_batch.num_reqs
        state = self.g_state
        ctl = self.step_ctl_np[:n]
        base_slots = slot_mappings[0, :n]
        if reqs is not None:
            rows_np = input_batch.query_start_loc_np[:num_reqs][reqs].astype(np.int64)
            rows = torch.from_numpy(rows_np).to(self.device)
            reqs_cpu = torch.from_numpy(reqs.astype(np.int64))
            n = len(reqs)
            positions, loop_ctl, base_slots = positions[rows], loop_ctl[rows], slot_mappings[0, rows]
            ctl = self.step_ctl_np[rows_np]
            fill_state(state, n)
            self.g_positions[:n] = positions
            self.g_seq_lens[:n] = positions + 1  # one token per request: the sequence ends at it
            self.g_base_table[:n] = block_tables[0][:num_reqs][reqs_cpu.to(self.device)]
            # The exact length on the host: the request's first row is at the
            # position of its computed tokens. (vLLM's upper bound also counts
            # the rows it added for proposals, which are not computed here.)
            seq_bound = torch.from_numpy((input_batch.num_computed_tokens_np[:num_reqs][reqs] + 1).astype(np.int32))
        elif n == num_reqs:
            fill_state(state, n)
            self.g_positions[:n] = positions
            self.g_seq_lens[:n] = input_batch.seq_lens[:n]
            self.g_base_table[:n] = block_tables[0][:n]
            seq_bound = input_batch.seq_lens_cpu_upper_bound[:n].to(torch.int32)
        else:
            # Several tokens per request: every token is a sequence of its own
            # that ends at its position. The K/V of all rows of a call are
            # written before any row attends, so a token sees the earlier
            # tokens of its request that are in the same call.
            fill_state(state, n)
            self.g_positions[:n] = positions
            tokens_per_req = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
            req_of_token = torch.from_numpy(np.repeat(np.arange(num_reqs), tokens_per_req))
            self.g_seq_lens[:n] = positions + 1
            self.g_base_table[:n] = block_tables[0][:num_reqs][req_of_token.to(self.device)]
            seq_bound = input_batch.seq_lens_cpu_upper_bound[:num_reqs][req_of_token].to(torch.int32)
        self.g_base_slots[0, :n] = base_slots
        self.g_ctl[:n] = loop_ctl
        torch.arange(n, out=self.g_token[:n])
        buffers = [*state.values(), self.g_positions, self.g_seq_lens, self.g_base_table, self.g_ctl, self.g_token]

        # Host copies of what decides the exits, for the rows still looping.
        gate = self.gate_active(ctl[:, 0])
        min_loops, max_loops = ctl[:, 1], ctl[:, 2]
        done = np.zeros(n, dtype=np.int64) if start is None else start.astype(np.int64)  # loops done per row

        output = positions.new_zeros(0)
        depth = torch.zeros(n, dtype=torch.float32, device=self.device)
        loop_rows = []
        rows_changed = True  # the buffers hold other rows than at the last metadata build
        profile.mark("fill")
        while n > 0:
            loop_rows.append(n)
            padded = next(s for s in self.graph_sizes if s >= n)
            # The loop this call runs: the same for all rows, or one per row.
            loop = int(done[0]) if (done == done[0]).all() else torch.from_numpy(done).to(self.device)
            if self.fold:
                self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
                self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loop)
            profile.mark("fold")
            if rows_changed or self.replan_every_loop:
                # The graph does not read this metadata object (it reads the
                # buffers); building it lets backends that plan on the host
                # see the rows, as vLLM does before replaying its own graphs.
                self.graph_attn(n, padded, seq_bound)
                rows_changed = False
            profile.mark("plan")
            self.loop_graphs[self.graph_key[loop] if self.graph_per_loop else 0, padded].replay()
            profile.mark("replay")

            done = done + 1
            if not (gate & (min_loops <= done)).any():
                # No gate can fire after this loop: the exits are known without asking the GPU.
                exits = max_loops <= done
            else:
                exits = self.g_exit[:n].cpu().numpy()  # host waits for the GPU here
            profile.mark("read_exit")
            if not exits.any():
                continue

            exit_rows = torch.from_numpy(np.flatnonzero(exits)).to(self.device)
            exit_tokens = self.g_token[exit_rows]
            exit_output = read_output(state, exit_rows)
            if output.numel() == 0:
                output = exit_output.new_zeros((positions.shape[0], exit_output.shape[-1]))
            output[exit_tokens] = exit_output
            exit_done = done[exits]
            depth[exit_tokens] = torch.from_numpy(exit_done).to(self.device, torch.float32)
            self.write_exit_kv(exit_rows, exit_done, loop)
            profile.mark("exit_out")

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
            done = done[keep]
            rows_changed = True
            profile.mark("compact")
        profile.end(rows=loop_rows)
        return output, depth, loop_rows

    # ---- Wavefront chunked prefill -------------------------------------------

    def step_has_prompt(self):
        """True in a real step that contains a prompt chunk."""
        if self.step_req_id is None or self.attn_args is None:
            return False
        input_batch = self.attn_args[0]
        return bool(input_batch.is_prefilling_np[: input_batch.num_reqs].any())

    def run_wavefront_step(self, embeddings, positions, loop_ctl):
        """A step that contains a prompt chunk, with wavefront chunked prefill
        (vllm-rlt's WCPB).

        Without it, a prompt chunk runs all loops in the step that schedules
        it: as many calls as the model has loops, each with the rows of one
        chunk. Here the chunk runs loop 0 in that step and one more loop in
        each following step of its request, so that one call holds the newest
        chunk at loop 0, the chunk before it at loop 1, and so on: the same
        rows x loops in a quarter of the calls (for 4 loops), which is what
        matters when chunks are small. The calls are eager passes
        (`wavefront_call`). A token of a chunk at loop d reads the
        loop-d K/V of everything before it, which the earlier chunks wrote one
        step earlier.

        In the step that ends a request's prompt, its chunks run all remaining
        loops, and the state of the last prompt token is the request's output.

        The rows of the requests past their prompt run on the per-loop graphs
        (`run_graph_step`), as in a step without prompt chunks. With refill,
        vLLM gives such a request 1 + K rows: only the first one (the token the
        request waits for) is computed in a step with a prompt chunk, from loop
        0; a token that was still looping when the last step ended is dropped
        (the next refill step finds no kept token at the request's position).

        vLLM counts a prompt token as computed once it has been scheduled, so
        other requests must not read these blocks in between: prefix caching
        has to be off.

        embeddings, positions, loop_ctl: of all rows of the step. Returns the
        output of every row (zeros for prompt rows that are not the last of
        their prompt), its exit depth, the number of rows of every call, and
        how many of the calls (the last ones) were graph replays.
        """
        input_batch, block_tables, _, _, kv_cache_config = self.attn_args
        model, device = self.model, self.device
        num_reqs = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[: num_reqs + 1]
        tokens_per_req = np.diff(starts)
        prefilling = input_batch.is_prefilling_np[:num_reqs]
        slot_np = input_batch.idx_mapping_np[:num_reqs]
        ends_prompt = prefilling & (
            input_batch.num_computed_prefill_tokens_np[:num_reqs] + tokens_per_req >= input_batch.prefill_len_np[:num_reqs]
        )
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        table = block_tables[0][:num_reqs]
        bound = input_batch.seq_lens_cpu_upper_bound[:num_reqs]
        output = torch.zeros_like(embeddings)
        depth = torch.zeros(embeddings.shape[0], dtype=torch.float32, device=device)

        chunks = []  # (request, chunk) of every prompt chunk in flight, by request, oldest chunk first
        for r in np.flatnonzero(prefilling):
            kept = self.wave.setdefault(int(slot_np[r]), [])
            rows = slice(int(starts[r]), int(starts[r + 1]))
            state = model.loop_graph_state(int(tokens_per_req[r]), device)
            model.loop_graph_begin(state, slice(None), embeddings[rows])
            # A copy: `positions` is a view of a buffer vLLM refills every step.
            position = positions[rows].to(torch.int64).clone()
            # vLLM's host-side bound on the length of a request that is still in
            # its prompt is exact (it has no rows for proposals): it is where this
            # chunk ends.
            end = int(bound[r])
            kept.append({"position": position, "length": int(tokens_per_req[r]), "end": end, "done": 0, "state": state})
            chunks.extend((r, chunk) for chunk in kept)

        calls = []
        first_call = True
        while True:
            # Every chunk does one loop; the chunks of a prompt that ends in this step do all that is left.
            running = [(r, c) for r, c in chunks if c["done"] < self.total_loops and (first_call or ends_prompt[r])]
            if not running:
                break
            calls.append(sum(c["length"] for _, c in running))
            self.wavefront_call(running, table, block_size)
            first_call = False

        for r in np.flatnonzero(prefilling):
            slot = int(slot_np[r])
            if ends_prompt[r]:
                last = self.wave.pop(slot)[-1]
                row = int(starts[r + 1]) - 1
                output[row] = model.loop_graph_output(last["state"], slice(last["length"] - 1, last["length"]))[0]
                depth[row] = float(self.total_loops)
            else:
                self.wave[slot] = [c for c in self.wave[slot] if c["done"] < self.total_loops]

        decode_reqs = np.flatnonzero(~prefilling)
        if len(decode_reqs) == 0:
            return output, depth, calls, 0
        assert self.spec_refill or (tokens_per_req[decode_reqs] == 1).all()
        rows = torch.from_numpy(starts[decode_reqs].astype(np.int64)).to(device)  # the first row of each
        decode_output, decode_depth, graph_calls = self.run_graph_step(
            positions,
            loop_ctl,
            lambda state, n: model.loop_graph_begin(state, slice(0, n), embeddings[rows]),
            model.loop_graph_output,
            reqs=decode_reqs,
        )
        output[rows] = decode_output
        depth[rows] = decode_depth
        return output, depth, calls + graph_calls, len(graph_calls)

    def wavefront_call(self, running, table, block_size):
        """One loop for every token of the given prompt chunks: a list of
        (request, chunk). One eager pass over all their rows, with one
        attention sequence per chunk (its tokens are the queries, everything up
        to its end is the context), at the chunk's own loop.

        Not on the per-loop graphs: those are captured for one-token
        sequences, and as one-token sequences the tokens of a chunk would each
        read the whole context on their own (measured: a 64-row call took about
        15 ms longer than this pass)."""
        _, _, _, attn_groups, kv_cache_config = self.attn_args
        model, device = self.model, self.device
        lengths = [chunk["length"] for _, chunk in running]
        state = {name: torch.cat([chunk["state"][name] for _, chunk in running]) for name in running[0][1]["state"]}
        positions = torch.cat([chunk["position"] for _, chunk in running])
        n = positions.shape[0]
        query_start = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        reqs = torch.tensor([int(r) for r, _ in running], device=device)
        loops = torch.tensor([chunk["done"] for _, chunk in running], device=device)
        lengths_dev = torch.tensor(lengths, device=device)
        row_req, row_loop = reqs.repeat_interleave(lengths_dev), loops.repeat_interleave(lengths_dev)
        block = table[row_req].gather(1, torch.div(positions, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
        slots = self.fold_slots((block * block_size + positions % block_size).unsqueeze(0), row_loop)
        last = torch.from_numpy(query_start[1:].astype(np.int64) - 1).to(device)
        # Each chunk's own end, not its request's: backends that plan on the host
        # (FlashInfer) take the host-side lengths as the lengths.
        seq_bound = torch.tensor([chunk["end"] for _, chunk in running], dtype=torch.int32)
        metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=len(running),
            num_tokens=n,
            query_start_loc_gpu=torch.from_numpy(query_start).to(device),
            query_start_loc_cpu=torch.from_numpy(query_start),
            max_query_len=max(lengths),
            seq_lens=(positions[last] + 1).to(torch.int32),
            max_seq_len=int(seq_bound.max()),
            block_tables=self.fold_tables((table[reqs],), loops),
            slot_mappings=slots,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_bound,
            positions=positions,
            is_prefilling=torch.ones(len(running), dtype=torch.bool),
        )
        context = create_forward_context(
            metadata, self.vllm_config, slot_mapping=build_slot_mappings_by_layer(slots, kv_cache_config)
        )
        ctl = self.full_depth_row.repeat(n, 1)
        with override_forward_context(context):
            model.loop_graph_run(0, n, state, positions, ctl, torch.zeros(n, dtype=torch.bool, device=device), None)
        at = 0
        for _, chunk in running:
            chunk["state"] = {name: rows[at : at + chunk["length"]] for name, rows in state.items()}
            chunk["done"] += 1
            at += chunk["length"]

    def write_exit_kv(self, exit_rows, exit_done, loop):
        """With one KV per loop: the K/V a row stored in its exit loop also goes
        into the KV of the loops it will not run. exit_rows: buffer rows that
        exited in the call just made; exit_done: loops each has done (host);
        loop: the loop that call ran (only read with one KV module per loop,
        where it is the same for all rows)."""
        if self.g_kv_modules is None or not (exit_done < self.total_loops).any():
            return
        if self.fold:
            for later in range(int(exit_done.min()), self.total_loops):
                rows = exit_rows[torch.from_numpy(exit_done <= later).to(self.device)]
                self.g_final_slots.fill_(PAD_SLOT_ID)
                self.g_final_slots[rows] = self.fold_slots(self.g_base_slots[0, rows], later)
                self.final_graphs[0].replay()
        else:
            self.g_final_slots.fill_(PAD_SLOT_ID)
            self.g_final_slots[exit_rows] = self.g_slots[0, exit_rows]
            self.final_graphs[loop].replay()

    # ---- Self-speculation ----------------------------------------------------

    def draft(self, input_batch, num_sampled, last_sampled, num_computed, drafts, sampling=None):
        """Propose `drafts.shape[1]` tokens for every request of the step that
        has just sampled a token (num_sampled > 0); the other requests get -1.

        Pass j runs the first `spec_loops` loops of the model on one token per
        request (the sampled token, then the token proposed by pass j - 1) at
        the position after the previous one, and proposes the most likely next
        token from the state it reaches. The passes write the K/V of those
        loops for their positions, which vLLM has reserved (num_lookahead_tokens
        of the speculator config), and the state is kept for `spec_lookup`.

        sampling: None, or (temperature, seeds, draft logits cache) for
        probabilistic drafting: a request that samples draws the next token at
        its temperature with vLLM's own draft sampler, which also keeps the
        draft logits for the rejection sampler.
        """
        num_reqs = input_batch.num_reqs
        drafts.fill_(-1)
        if num_reqs > self.graph_sizes[-1] or self.attn_args is None:
            return
        if self.loop_graphs is None:
            self.capture_graphs()
        _, block_tables, _, _, kv_cache_config = self.attn_args
        model = self.model
        n = num_reqs
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        slot = input_batch.idx_mapping[:n]  # request slots of the rows
        active = num_sampled[:n] > 0
        tokens = last_sampled.view(-1)[slot].to(torch.int64)
        first = num_computed[slot].to(torch.int64)  # position of the token just sampled
        table = block_tables[0][:n]
        self.g_base_table[:n] = table
        self.g_ctl[:n] = self.full_depth_row
        seq_bound = input_batch.seq_lens_cpu_upper_bound[:n].to(torch.int32) + drafts.shape[1] + 1
        padded = next(s for s in self.graph_sizes if s >= n)
        for j in range(drafts.shape[1]):
            position = first + j
            model.loop_graph_begin(self.g_state, slice(0, n), model.embed_input_ids(tokens))
            # A request at the end of its context has no room for proposals: its
            # row is computed like the others, but writes nothing and proposes -1.
            column = torch.div(position, block_size, rounding_mode="floor")
            active = active & (column < table.shape[1])
            column = column.clamp(max=table.shape[1] - 1)
            self.g_positions[:n] = position
            self.g_seq_lens[:n] = torch.clamp(position + 1, max=table.shape[1] * block_size)
            block = table.gather(1, column.unsqueeze(1)).squeeze(1)
            # Requests without a new token write nothing either.
            self.g_base_slots[0, :n] = torch.where(active, block * block_size + position % block_size, PAD_SLOT_ID)
            for loop in range(self.spec_loops):
                if self.fold:
                    self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
                    self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loop)
                if loop == 0 or self.replan_every_loop:
                    self.graph_attn(n, padded, seq_bound)
                self.loop_graphs[self.graph_key[loop] if self.graph_per_loop else 0, padded].replay()
            for name, buffer in self.g_state.items():
                self.spec_state[name][slot, j] = buffer[:n]
            self.spec_position[slot, j] = torch.where(active, position, -1)
            self.spec_token[slot, j] = tokens
            logits = model.compute_logits(model.loop_graph_output(self.g_state, slice(0, n)))
            if sampling is None:
                tokens = logits.argmax(-1)
            else:
                temperature, seeds, draft_logits = sampling
                tokens = gumbel_sample(
                    logits.to(draft_logits.values.dtype), slot, temperature, seeds, (position + 1).contiguous(),
                    apply_temperature=True, is_drafting=True, logits_cache=draft_logits.values,
                    logits_cache_col=torch.tensor(j, dtype=torch.int64, device=self.device),
                    logits_cache_row_mapping=draft_logits.row_mapping,
                )
            drafts[:n, j] = torch.where(active, tokens, -1)
        self.log_loop_rows([n] * (drafts.shape[1] * self.spec_loops), on_graphs=True, kind="draft_rows")

    def run_refill_step(self, positions, loop_ctl):
        """Per-loop execution with refill, for a step in which every request
        waits for a token: what the public looped engines do by default.

        Every request has one row. A call runs one loop on all rows, each at
        its own depth. When a row's token exits, its output is recorded, and
        the request starts its next token in the same row right away: the most
        likely token after the one that exited, at the next position. The step
        ends when every request has completed at least one token
        (`min_tokens_per_step` of the speculator options, default 1); tokens
        still looping then are kept and continue in the next step.

        vLLM schedules 1 + K rows per request for this (K =
        num_speculative_tokens) and takes the output of row j as the output of
        the request's j-th token of the step. The id of a token started here is
        written into vLLM's input row once the token has completed. That is
        where vLLM's sampler looks for proposals: it accepts a row only if its
        own sample for the previous row is that token, so the output stays
        what vLLM would have produced without refill. A request therefore completes at most 1 + K tokens per
        step, and only greedy requests start tokens early. Requests with a
        structured output do not either: vLLM masks each row's logits with a
        grammar state its scheduler computed before the step (see add_request).

        Returns the output and exit depth of every row of the step (zeros for
        rows without a completed token) and the rows of every call.
        """
        if self.loop_graphs is None:
            self.capture_graphs()
        input_batch, block_tables, _, _, kv_cache_config = self.attn_args
        model, device, state = self.model, self.device, self.g_state
        num_reqs = input_batch.num_reqs
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        table = block_tables[0][:num_reqs]
        max_position = table.shape[1] * block_size
        starts = input_batch.query_start_loc_np[: num_reqs + 1]
        room = np.diff(starts)  # rows vLLM gave each request: the tokens it may complete in this step
        first_row_np = starts[:num_reqs].astype(np.int64)
        first_row = torch.from_numpy(first_row_np).to(device)
        slot_np = input_batch.idx_mapping_np[:num_reqs]
        slot = input_batch.idx_mapping[:num_reqs]
        ids = input_batch.input_ids  # vLLM's buffer; its sampler reads the proposals from it after the forward
        head_token, head_position = ids[first_row].to(torch.int64), positions[first_row].to(torch.int64)

        def slots_of(table_rows, position):
            block = table_rows.gather(1, torch.div(position, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
            return block * block_size + position % block_size

        # Is the token a request waits for the one that was still looping when the last step ended?
        same = (self.refill_token[slot] == head_token) & (self.refill_position[slot] == head_position)
        answer = torch.stack([same.to(torch.int64), head_position]).cpu().numpy()  # host waits for the GPU here
        position_np = answer[1].copy()  # position of each request's current token
        kept = self.refill_done[slot_np]
        done = np.where(answer[0].astype(bool) & (kept > 0), kept, 0)  # loops done by each row's token
        self.refill_done[slot_np] = -1

        n = num_reqs
        model.loop_graph_begin(state, slice(0, n), model.embed_input_ids(head_token))
        continuing = np.flatnonzero(done > 0)
        if len(continuing):
            rows = torch.from_numpy(continuing).to(device)
            for name, buffer in state.items():
                buffer[rows] = self.refill_state[name][slot[rows]]
        self.g_positions[:n] = head_position
        self.g_seq_lens[:n] = (head_position + 1).to(self.g_seq_lens.dtype)
        self.g_base_table[:n] = table
        self.g_base_slots[0, :n] = slots_of(table, head_position)
        self.g_ctl[:n] = loop_ctl[first_row]
        self.g_row_token[:n] = head_token
        buffers = [*state.values(), self.g_positions, self.g_seq_lens, self.g_base_table, self.g_ctl, self.g_row_token]

        row_req = np.arange(n)  # request of each buffer row
        row_ctl = self.step_ctl_np[first_row_np].copy()  # (threshold, min_loops, max_loops) of each row's token
        completed = np.zeros(num_reqs, dtype=np.int64)  # tokens each request has completed in this step
        target = np.minimum(self.refill_min_tokens, room)  # tokens after which a request no longer holds the step open
        output = None
        depth = torch.zeros(positions.shape[0], dtype=torch.float32, device=device)
        loop_rows = []
        rows_changed = True
        while n > 0:
            loop_rows.append(n)
            padded = next(s for s in self.graph_sizes if s >= n)
            loop = int(done[0]) if (done == done[0]).all() else torch.from_numpy(done).to(device)
            self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
            self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loop)
            if rows_changed or self.replan_every_loop:
                self.graph_attn(n, padded, torch.from_numpy((position_np[row_req] + 1).astype(np.int32)))
                rows_changed = False
            self.loop_graphs[0, padded].replay()

            done = done + 1
            if not (self.gate_active(row_ctl[:, 0]) & (row_ctl[:, 1] <= done)).any():
                exits = row_ctl[:, 2] <= done  # no gate can fire: known without asking the GPU
            else:
                exits = self.g_exit[:n].cpu().numpy()  # host waits for the GPU here
            if not exits.any():
                continue

            exit_rows_np = np.flatnonzero(exits)
            exit_rows = torch.from_numpy(exit_rows_np).to(device)
            reqs = row_req[exits]
            hidden = model.loop_graph_output(state, exit_rows)
            if output is None:
                output = hidden.new_zeros((positions.shape[0], hidden.shape[-1]))
            step_rows = torch.from_numpy(first_row_np[reqs] + completed[reqs]).to(device)
            output[step_rows] = hidden
            # Only now does vLLM's input row get the token: its sampler takes a
            # row that holds a token as completed, and reads the row's output.
            ids[step_rows] = self.g_row_token[exit_rows].to(ids.dtype)
            depth[step_rows] = torch.from_numpy(done[exits]).to(device, torch.float32)
            self.write_exit_kv(exit_rows, done[exits], loop)
            completed[reqs] += 1

            # A request with room left, greedy sampling and context left can start its next token.
            go_on = (completed[reqs] < room[reqs]) & self.req_greedy[slot_np[reqs]] & (position_np[reqs] + 1 < max_position)
            target[reqs[~go_on]] = 1  # the others have their token and wait
            if (completed >= target).all():
                # The step is over. Tokens still looping are kept for the next step.
                running = np.flatnonzero(~exits)
                if len(running):
                    rows = torch.from_numpy(running).to(device)
                    slots = slot[torch.from_numpy(row_req[running]).to(device)]
                    for name, buffer in state.items():
                        self.refill_state[name][slots] = buffer[rows]
                    self.refill_token[slots] = self.g_row_token[rows]
                    self.refill_position[slots] = self.g_positions[rows].to(torch.int64)
                    self.refill_done[slot_np[row_req[running]]] = done[running]
                break

            # Those that can go on start their next token in the same row.
            if go_on.any():
                rows_np, r = exit_rows_np[go_on], reqs[go_on]
                rows = torch.from_numpy(rows_np).to(device)
                tokens = model.compute_logits(model.loop_graph_output(state, rows)).argmax(-1)
                new_rows = torch.from_numpy(first_row_np[r] + completed[r]).to(device)
                position_np[r] += 1
                position = torch.from_numpy(position_np[r]).to(device)
                model.loop_graph_begin(state, rows, model.embed_input_ids(tokens))
                self.g_positions[rows] = position.to(self.g_positions.dtype)
                self.g_seq_lens[rows] = (position + 1).to(self.g_seq_lens.dtype)
                self.g_base_slots[0, rows] = slots_of(self.g_base_table[rows], position)
                self.g_ctl[rows] = loop_ctl[new_rows]
                self.g_row_token[rows] = tokens
                done[rows_np] = 0
                row_ctl[rows_np] = self.step_ctl_np[first_row_np[r] + completed[r]]
            # The other requests whose token exited wait for the end of the step.
            leaving = exits.copy()
            leaving[exit_rows_np[go_on]] = False
            keep = np.flatnonzero(~leaving)
            if len(keep) < n:
                n = len(keep)
                keep_rows = torch.from_numpy(keep).to(device)
                for buffer in buffers:
                    buffer[:n] = buffer[keep_rows]
                self.g_base_slots[0, :n] = self.g_base_slots[0, keep_rows]
                row_req, row_ctl, done = row_req[keep], row_ctl[keep], done[keep]
            rows_changed = True
        return output, depth, loop_rows

    def pipeline_mask_rows(self):
        """Pipeline and refill modes, for a step that does not run on the
        graphs: only the first row of every request (the token it waits for)
        may write K/V. The other rows are slots vLLM scheduled for proposals;
        their positions belong to the tokens in flight. Returns the rows to
        compute (the first row of every decode request and all rows of prompt
        chunks), or None in a dummy run."""
        if self.attn_args is None or self.step_req_id is None:
            return None
        input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config = self.attn_args
        num_reqs = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[: num_reqs + 1]
        first = np.zeros(int(starts[-1]), dtype=bool)
        decode = ~input_batch.is_prefilling_np[:num_reqs]
        for r in range(num_reqs):
            first[starts[r] : starts[r + 1]] = not decode[r]  # prompt chunks write all their rows
            first[starts[r]] = True
        masked = slot_mappings.clone()
        masked[:, torch.from_numpy(np.flatnonzero(~first)).to(self.device)] = PAD_SLOT_ID
        if self.spec_chain:
            # vLLM's sampler reads the proposals from these rows after the
            # forward; nothing is computed for them in this step.
            proposal_rows = np.flatnonzero(~first[: int(starts[-1])])
            input_batch.input_ids[torch.from_numpy(proposal_rows).to(self.device)] = -1
        self.attn_args = (input_batch, block_tables, masked, attn_groups, kv_cache_config)
        return torch.from_numpy(np.flatnonzero(first)).to(self.device)

    def run_pipeline_step(self, input_ids, positions):
        """Pipeline self-speculation (vllm-rlt's speculative mode "pipeline"),
        for a step in which every request waits for one token.

        Each request has a few consecutive tokens in flight. One tick runs one
        loop on all of them, each at its own depth (WaveFront's schedule). A
        token that has done its first `spec_loops` loops proposes the next
        token, which joins at the following position in the next tick. The
        step ends when the oldest token of every request has finished; its
        state is the output. With every token at full depth, `spec_loops`
        ticks are one sub-step of vllm-rlt's pipeline mode. vLLM
        then samples the request's next token: if it is the token that was
        proposed, the tokens in flight stay (the next step may need a single
        sub-step); if not, they are dropped. The rows vLLM schedules for
        proposals are not used: this state proposes nothing to vLLM
        (LoopSelfSpeculator returns -1), so that vLLM takes one token per step
        from the first row of each request.

        Early exit (WaveFront's adaptive depth): a token in flight stops at
        the loop where its request's exit rule fires, as it would without
        speculation; its K/V of that loop goes into the later loops' KV at that
        moment, and it waits, finished, until it is the oldest. A token that
        exits at the loop where it would propose does not propose (as in
        WaveFront's scheduler). The output is the same as per-token early exit
        without speculation.

        Returns the output and exit depth of every row of the step (zeros
        except for the first row of each request), the rows of every loop
        call, and the number of ticks.
        """
        if self.loop_graphs is None:
            self.capture_graphs()
        input_batch, block_tables, _, _, kv_cache_config = self.attn_args
        model, device, state = self.model, self.device, self.g_state
        num_reqs = input_batch.num_reqs
        width, per_substep, total = self.spec_drafts + 1, self.spec_loops, self.total_loops
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        table = block_tables[0][:num_reqs]
        max_position = table.shape[1] * block_size
        first_row = torch.from_numpy(input_batch.query_start_loc_np[:num_reqs].astype(np.int64)).to(device)
        slot_np = input_batch.idx_mapping_np[:num_reqs]
        slot = input_batch.idx_mapping[:num_reqs]
        head_token, head_position = input_ids[first_row].to(torch.int64), positions[first_row].to(torch.int64)

        # Does the token the request now waits for continue what is in flight?
        expected = torch.from_numpy(self.pipe_position[slot_np] + 1).to(device)
        same = (self.pipe_token[slot, 1] == head_token) & (expected == head_position)
        answer = torch.stack([same.to(torch.int64), head_position.to(torch.int64)]).cpu().numpy()  # host waits here
        position_np = answer[1]
        continued, fresh = [], []
        for r in range(num_reqs):
            depths = self.pipe_depths.get(int(slot_np[r]))
            if answer[0][r] and depths is not None and len(depths) > 1:
                self.pipe_depths[int(slot_np[r])] = depths[1:]
                self.pipe_exit_at[int(slot_np[r])] = self.pipe_exit_at[int(slot_np[r])][1:]
                continued.append(r)
            else:
                self.pipe_depths[int(slot_np[r])] = [0]
                self.pipe_exit_at[int(slot_np[r])] = [0]
                fresh.append(r)
            self.pipe_position[slot_np[r]] = position_np[r]
        if continued:
            slots = slot[torch.tensor(continued, device=device)]
            for buffer in (self.pipe_token, self.pipe_candidate, *self.pipe_state.values()):
                buffer[slots] = buffer[slots].roll(-1, dims=1)
            self.pipe_token[slots, width - 1] = -1
            self.pipe_candidate[slots, width - 1] = -1
        if fresh:
            rows = torch.tensor(fresh, device=device)
            self.pipe_token[slot[rows]] = -1
            self.pipe_candidate[slot[rows]] = -1
            self.pipe_token[slot[rows], 0] = head_token[rows]

        output = None
        head_depth = np.full(num_reqs, float(total), dtype=np.float32)  # exit depth of each request's oldest token
        # Exit settings of every request (all its tokens share them): (threshold, min_loops, max_loops).
        req_ctl = self.step_ctl_np[input_batch.query_start_loc_np[:num_reqs]].copy()
        req_ctl_dev = torch.from_numpy(req_ctl).to(device)

        def emit(reqs, hidden):
            nonlocal output
            if output is None:
                output = hidden.new_zeros((positions.shape[0], hidden.shape[-1]))
            output[first_row[reqs]] = hidden

        # Buffer rows: the tokens in flight that still have loops to do. Host
        # arrays give each row's request, its index among the request's tokens
        # and the loops it has done.
        row_req = np.array([r for r in range(num_reqs) for d in self.pipe_depths[int(slot_np[r])] if d < total], dtype=np.int64)
        row_index = np.array(
            [i for r in range(num_reqs) for i, d in enumerate(self.pipe_depths[int(slot_np[r])]) if d < total], dtype=np.int64
        )
        done = np.array([d for r in range(num_reqs) for d in self.pipe_depths[int(slot_np[r])] if d < total], dtype=np.int64)
        # Oldest tokens that finished while the request waited for others in an earlier step.
        ready = [r for r in range(num_reqs) if self.pipe_depths[int(slot_np[r])][0] >= total]
        if ready:
            reqs = torch.tensor(ready, device=device)
            emit(reqs, model.loop_graph_output({k: v[slot[reqs], 0] for k, v in self.pipe_state.items()}, slice(None)))
            for r in ready:
                head_depth[r] = self.pipe_exit_at[int(slot_np[r])][0]

        def place(rows, reqs, indexes, new_tokens=None):
            """Fill buffer rows `rows` for the tokens (request, index) given on the host."""
            req_dev = torch.from_numpy(reqs).to(device)
            index_dev = torch.from_numpy(indexes).to(device)
            position = head_position[req_dev] + index_dev
            if new_tokens is None:
                for name, buffer in state.items():
                    buffer[rows] = self.pipe_state[name][slot[req_dev], index_dev]
                starting = torch.from_numpy(np.flatnonzero(self.row_done(reqs, indexes, slot_np) == 0)).to(device)
                if starting.numel():
                    ids = self.pipe_token[slot[req_dev[starting]], index_dev[starting]]
                    model.loop_graph_begin(state, rows[starting], model.embed_input_ids(ids))
            else:
                model.loop_graph_begin(state, rows, model.embed_input_ids(new_tokens))
            self.g_positions[rows] = position
            self.g_seq_lens[rows] = (position + 1).to(self.g_seq_lens.dtype)
            self.g_base_table[rows] = table[req_dev]
            block = table[req_dev].gather(1, torch.div(position, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
            self.g_base_slots[0, rows] = block * block_size + position % block_size

        n = len(row_req)
        if n:
            place(torch.arange(n, device=device), row_req, row_index)
            self.g_ctl[:n] = req_ctl_dev[torch.from_numpy(row_req).to(device)]
        buffers = [*state.values(), self.g_positions, self.g_seq_lens, self.g_base_table, self.g_ctl]

        def finish(finished, loop):
            """Take the rows that stop after the loop just run out of the buffers
            (finished: host bool per row): keep their state, write their K/V
            into the loops they skip, emit the oldest token of a request."""
            nonlocal n, row_req, row_index, done, proposing_mask
            rows = torch.from_numpy(np.flatnonzero(finished)).to(device)
            exit_done = done[finished]
            self.write_exit_kv(rows, exit_done, loop)
            req_dev, index_dev = torch.from_numpy(row_req[finished]).to(device), torch.from_numpy(row_index[finished]).to(device)
            for name, buffer in state.items():
                self.pipe_state[name][slot[req_dev], index_dev] = buffer[rows]
            for r, i, d in zip(row_req[finished], row_index[finished], exit_done):
                self.pipe_depths[int(slot_np[r])][i] = total
                self.pipe_exit_at[int(slot_np[r])][i] = int(d)
            heads = finished & (row_index == 0)
            if heads.any():
                emit(torch.from_numpy(row_req[heads]).to(device), model.loop_graph_output(state, torch.from_numpy(np.flatnonzero(heads)).to(device)))
                head_depth[row_req[heads]] = done[heads]
            keep = np.flatnonzero(~finished)
            keep_rows = torch.from_numpy(keep).to(device)
            n = len(keep)
            for buffer in buffers:
                buffer[:n] = buffer[keep_rows]
            self.g_base_slots[0, :n] = self.g_base_slots[0, keep_rows]
            row_req, row_index, done = row_req[keep], row_index[keep], done[keep]
            proposing_mask = proposing_mask[keep]

        loop_rows, substeps, rows_changed = [], 0, True
        proposing_mask = np.zeros(n, dtype=bool)
        while any(self.pipe_depths[int(slot_np[r])][0] < total for r in range(num_reqs)):
            substeps += 1  # one tick
            for _ in range(1):
                if n == 0:
                    break
                loop_rows.append(n)
                padded = next(s for s in self.graph_sizes if s >= n)
                loop = int(done[0]) if (done == done[0]).all() else torch.from_numpy(done).to(device)
                self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loop)[0]
                self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loop)
                if rows_changed or self.replan_every_loop:
                    bound = torch.from_numpy((position_np[row_req] + row_index + 1).astype(np.int32))
                    self.graph_attn(n, padded, bound)
                    rows_changed = False
                self.loop_graphs[0, padded].replay()
                done = done + 1
                # Rows that stop after this loop: all loops done, or the exit rule fired.
                ctl = req_ctl[row_req]
                if (self.gate_active(ctl[:, 0]) & (ctl[:, 1] <= done)).any():
                    exits = self.g_exit[:n].cpu().numpy().copy()  # host waits for the GPU here
                else:
                    exits = ctl[:, 2] <= done
                # Rows that have just done their first loops propose the next
                # token, unless they stop at that very loop.
                proposing_mask = (done == per_substep) & ~exits
                if exits.any():
                    finish(exits, loop)
                    rows_changed = True
            for r, i, d in zip(row_req, row_index, done):
                self.pipe_depths[int(slot_np[r])][i] = int(d)

            if self.pipe_redraft is not None:
                # LoopCache's dynamic pipeline (its method 1) instead of a proposal
                # at exactly `spec_loops` loops: every token in flight that has
                # done at least `spec_loops` loops reads out in every tick. In a
                # request, the first token whose read-out differs from the token
                # after it by at least the margin (logit of the read-out minus
                # logit of that token), or that has no token after it, drops the
                # tokens after it and starts its read-out after it.
                ready = np.flatnonzero(done >= per_substep)
                events = {}
                if len(ready):
                    rows = torch.from_numpy(ready).to(device)
                    logits = model.compute_logits(model.loop_graph_output(state, rows))
                    best = logits.argmax(-1)
                    req_dev = torch.from_numpy(row_req[ready]).to(device)
                    child_index = torch.from_numpy(np.minimum(row_index[ready] + 1, width - 1)).to(device)
                    child = self.pipe_token[slot[req_dev], child_index]
                    gain = (
                        logits.gather(1, best[:, None])[:, 0].float() - logits.gather(1, child.clamp(min=0)[:, None])[:, 0].float()
                    )
                    best_np, child_np, gain_np = (t.cpu().numpy() for t in (best, child, gain))  # host waits here
                    for k, row in enumerate(ready):
                        r, i = int(row_req[row]), int(row_index[row])
                        if len(self.pipe_depths[int(slot_np[r])]) > i + 1:
                            hit = best_np[k] != child_np[k] and gain_np[k] >= self.pipe_redraft
                        else:
                            hit = i + 1 < width and position_np[r] + i + 1 < max_position
                        if hit and (r not in events or i < events[r][0]):
                            events[r] = (i, int(best_np[k]))
                if events:
                    drop = np.zeros(n, dtype=bool)
                    for r, (i, _) in events.items():
                        key = int(slot_np[r])
                        del self.pipe_depths[key][i + 1 :]
                        del self.pipe_exit_at[key][i + 1 :]
                        self.pipe_token[int(slot_np[r]), i + 1 :] = -1
                        drop |= (row_req == r) & (row_index > i)
                    if drop.any():
                        keep_rows = torch.from_numpy(np.flatnonzero(~drop)).to(device)
                        n = int((~drop).sum())
                        for buffer in buffers:
                            buffer[:n] = buffer[keep_rows]
                        self.g_base_slots[0, :n] = self.g_base_slots[0, keep_rows]
                        row_req, row_index, done = row_req[~drop], row_index[~drop], done[~drop]
                        proposing_mask = proposing_mask[~drop]
                        rows_changed = True
                    starting = [(r, i + 1, token) for r, (i, token) in events.items() if i + 1 < width]
                    if starting:
                        reqs = np.array([r for r, _, _ in starting], dtype=np.int64)
                        indexes = np.array([i for _, i, _ in starting], dtype=np.int64)
                        tokens = torch.tensor([t for _, _, t in starting], dtype=torch.int64, device=device)
                        self.pipe_token[slot[torch.from_numpy(reqs).to(device)], torch.from_numpy(indexes).to(device)] = tokens
                        place(torch.arange(n, n + len(starting), device=device), reqs, indexes, new_tokens=tokens)
                        self.g_ctl[n : n + len(starting)] = req_ctl_dev[torch.from_numpy(reqs).to(device)]
                        for r in reqs:
                            self.pipe_depths[int(slot_np[r])].append(0)
                            self.pipe_exit_at[int(slot_np[r])].append(0)
                        row_req, row_index = np.concatenate([row_req, reqs]), np.concatenate([row_index, indexes])
                        done = np.concatenate([done, np.zeros(len(starting), dtype=np.int64)])
                        proposing_mask = np.concatenate([proposing_mask, np.zeros(len(starting), dtype=bool)])
                        n += len(starting)
                        rows_changed = True
                continue

            proposing = np.flatnonzero(proposing_mask)
            if len(proposing):
                rows = torch.from_numpy(proposing).to(device)
                proposed = model.compute_logits(model.loop_graph_output(state, rows)).argmax(-1)
                req_dev, index_dev = torch.from_numpy(row_req[proposing]).to(device), torch.from_numpy(row_index[proposing]).to(device)
                self.pipe_candidate[slot[req_dev], index_dev] = proposed
            # The proposals join as new tokens, if the request has room for one more.
            joining = [
                (k, row)
                for k, row in enumerate(proposing)
                if len(self.pipe_depths[int(slot_np[row_req[row]])]) == row_index[row] + 1 < width
                and position_np[row_req[row]] + row_index[row] + 1 < max_position
            ]
            if joining:
                picks = torch.tensor([k for k, _ in joining], device=device)
                reqs = np.array([row_req[row] for _, row in joining], dtype=np.int64)
                indexes = np.array([row_index[row] + 1 for _, row in joining], dtype=np.int64)
                tokens = proposed[picks]
                self.pipe_token[slot[torch.from_numpy(reqs).to(device)], torch.from_numpy(indexes).to(device)] = tokens
                place(torch.arange(n, n + len(joining), device=device), reqs, indexes, new_tokens=tokens)
                self.g_ctl[n : n + len(joining)] = req_ctl_dev[torch.from_numpy(reqs).to(device)]
                for r in reqs:
                    self.pipe_depths[int(slot_np[r])].append(0)
                    self.pipe_exit_at[int(slot_np[r])].append(0)
                row_req, row_index = np.concatenate([row_req, reqs]), np.concatenate([row_index, indexes])
                done = np.concatenate([done, np.zeros(len(joining), dtype=np.int64)])
                proposing_mask = np.concatenate([proposing_mask, np.zeros(len(joining), dtype=bool)])
                n += len(joining)
                rows_changed = True

        # Keep the state of the tokens still in flight for the next step.
        if n:
            req_dev, index_dev = torch.from_numpy(row_req).to(device), torch.from_numpy(row_index).to(device)
            for name, buffer in state.items():
                self.pipe_state[name][slot[req_dev], index_dev] = buffer[:n]
        depth = torch.zeros(positions.shape[0], dtype=torch.float32, device=device)
        depth[first_row] = torch.from_numpy(head_depth).to(device)
        return output, depth, loop_rows, substeps

    def row_done(self, reqs, indexes, slot_np):
        """Loops done by the tokens (request, index), from the host record."""
        return np.array([self.pipe_depths[int(slot_np[r])][i] for r, i in zip(reqs, indexes)], dtype=np.int64)

    @staticmethod
    def lookup_chain(context, limit):
        """CopyLoop's proposal from the context: the tokens that followed the
        most recent earlier occurrence of the longest suffix of `context` (4
        tokens down to 1), at most `limit` of them; [] if no suffix occurs
        earlier. An occurrence must be followed by at least one token."""
        values = np.asarray(context, dtype=np.int64)
        n = len(values)
        for width in range(min(4, n), 0, -1):
            if n - 1 < width:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(values[: n - 1], width)
            hits = np.flatnonzero((windows == values[n - width :]).all(axis=1))
            if len(hits):
                start = int(hits[-1])
                return values[start + width : start + width + limit].tolist()
        return []

    def chain_group(self, rec, before, head, start, limit_position):
        """A new group: `head`, then the tokens copied from the context, cut to
        the request's output budget and to the positions vLLM reserved.
        before: output tokens in front of the head."""
        prefix_len = len(before)
        if prefix_len >= rec["max_tokens"]:
            return None
        tokens = [head]
        if rec["greedy"]:
            tokens += self.lookup_chain(rec["prompt"] + before + [head], self.chain_k)
        tokens = tokens[: rec["max_tokens"] - prefix_len]
        tokens = tokens[: max(limit_position - start + 1, 0)]
        if not tokens:
            return None
        return {"tokens": tokens, "start": start, "depth": 0, "state": None}

    def chain_propose(self, input_batch, num_sampled, last_sampled, num_computed, drafts):
        """Chain mode, after vLLM has sampled. For every request that committed
        tokens: record them; keep the next group in flight if vLLM took the
        whole oldest group and the next group starts with the token vLLM
        sampled after it, else start a new group from that token; hand the new
        oldest group's copied tail to vLLM as the proposals of the next step."""
        drafts.fill_(-1)
        n = input_batch.num_reqs
        if n == 0:
            return
        slot_np = input_batch.idx_mapping_np[:n]
        slot = input_batch.idx_mapping[:n]
        sampled = num_sampled[:n].cpu().numpy()  # host waits here
        tokens = last_sampled.view(-1)[slot].cpu().numpy()
        position = num_computed[slot].cpu().numpy()  # position of the token just sampled
        table = np.full((n, drafts.shape[1]), -1, dtype=np.int64)
        decisions = []
        for r in range(n):
            rec = self.chain.get(int(slot_np[r]))
            if sampled[r] <= 0 or rec is None:
                continue
            b, accepted = int(tokens[r]), int(sampled[r]) - 1
            groups = rec["groups"]
            keep = False
            if groups:
                oldest = groups[0]
                rec["history"].extend(oldest["tokens"][1 : 1 + accepted])
                keep = accepted == len(oldest["tokens"]) - 1 and len(groups) > 1 and groups[1]["tokens"][0] == b
            rec["history"].append(b)
            if keep:
                groups.pop(0)
                assert groups[0]["start"] == int(position[r]), (groups[0]["start"], int(position[r]))
            else:
                group = self.chain_group(rec, rec["history"][:-1], b, int(position[r]), int(position[r]) + drafts.shape[1])
                groups[:] = [group] if group is not None else []
            if groups:
                tail = groups[0]["tokens"][1:]
                table[r, : len(tail)] = tail
            decisions.append({"req": r, "accepted": accepted, "continue": keep})
        drafts[:n] = torch.from_numpy(table).to(drafts.device)
        if self.trace_path and self.step_req_id is not None:
            with open(self.trace_path, "a") as f:
                f.write(json.dumps({"chain_decisions": decisions, "first_req_id": self.step_req_id}) + "\n")

    def run_chain_step(self, input_ids, positions):
        """Chain mode (CopyLoop's grouped lookup chains, with every group in
        one call), for a step in which every request waits for one token.

        A request has groups in flight, oldest first. A group is a head token
        followed by up to `chain_k` tokens copied from the context
        (`lookup_chain`), at consecutive positions; every token is a row. One
        tick runs one loop on all rows, each at its group's depth; a row sees
        the K/V the earlier rows of its request wrote in the same call. A group
        that has just done `spec_loops` loops is screened: it is cut after the
        first row whose prediction at that depth differs from the next row's
        token, and the prediction of the last kept row starts the next group,
        with a tail looked up from the context up to it. The oldest group, at
        full depth, is the output: vLLM's rows of the request are its tokens
        (vLLM got its tail as proposals), so vLLM's own sampler commits the
        longest matching prefix plus one token. If screening cut the oldest
        group, its dropped proposals are withdrawn from vLLM's rows. A request
        waits once its oldest group is done; the step ends when all are.

        Returns the output and exit depth of every row of the step, the rows
        of every call, the ticks of every request and some counts.
        """
        if self.loop_graphs is None:
            self.capture_graphs()
        input_batch, block_tables, _, _, kv_cache_config = self.attn_args
        model, device, state = self.model, self.device, self.g_state
        num_reqs = input_batch.num_reqs
        total, screen_depth = self.total_loops, self.spec_loops
        width = self.spec_drafts + 1
        block_size = kv_cache_config.kv_cache_groups[0].block_size
        table = block_tables[0][:num_reqs]
        first_row_np = input_batch.query_start_loc_np[:num_reqs].astype(np.int64)
        first_row = torch.from_numpy(first_row_np).to(device)
        # Rows vLLM scheduled per request (1 + K, or 1 in some warmup steps).
        rows_of = np.diff(input_batch.query_start_loc_np[: num_reqs + 1]).astype(np.int64)
        slot_np = input_batch.idx_mapping_np[:num_reqs]
        head = torch.stack([input_ids[first_row].to(torch.int64), positions[first_row].to(torch.int64)]).cpu().numpy()
        recs = [self.chain[int(slot_np[r])] for r in range(num_reqs)]
        for r, rec in enumerate(recs):
            groups = rec["groups"]
            if not groups or groups[0]["start"] != head[1][r] or groups[0]["tokens"][0] != head[0][r]:
                # Not what chain_propose left (e.g. the first step after a
                # resumption): start over from the token vLLM gives.
                group = self.chain_group(rec, rec["history"][:-1], int(head[0][r]), int(head[1][r]), int(head[1][r]) + width - 1)
                rec["groups"] = [group or {"tokens": [int(head[0][r])], "start": int(head[1][r]), "depth": 0, "state": None}]
                stale = np.arange(first_row_np[r] + 1, first_row_np[r] + rows_of[r])
                if len(stale):
                    input_batch.input_ids[torch.from_numpy(stale).to(device)] = -1
            # Only positions vLLM reserved KV for in this step can be computed
            # (always the case with 1 + K rows; not in some warmup steps).
            limit = int(head[1][r]) + int(rows_of[r]) - 1
            kept = []
            for g in rec["groups"]:
                room = limit - g["start"] + 1
                if room <= 0:
                    break
                if len(g["tokens"]) > room:
                    g["tokens"] = g["tokens"][:room]
                    if g["state"] is not None:
                        g["state"] = {name: rows[:room] for name, rows in g["state"].items()}
                    kept.append(g)
                    break
                kept.append(g)
            rec["groups"] = kept

        output = None
        finished = {}
        ticks = np.zeros(num_reqs, dtype=np.int64)
        loop_rows = []
        counts = {"screened": 0, "cut": 0, "new_groups": 0, "new_group_tokens": 0}
        while len(finished) < num_reqs:
            entries = [(r, gi, g) for r in range(num_reqs) if r not in finished for gi, g in enumerate(recs[r]["groups"])]
            for _, _, g in entries:
                if g["state"] is None:
                    g["state"] = model.loop_graph_state(len(g["tokens"]), device)
                    ids = torch.tensor(g["tokens"], dtype=torch.int64, device=device)
                    model.loop_graph_begin(g["state"], slice(None), model.embed_input_ids(ids))
            lengths = [len(g["tokens"]) for _, _, g in entries]
            n = sum(lengths)
            for name, buffer in state.items():
                buffer[:n] = torch.cat([g["state"][name] for _, _, g in entries])
            position_np = np.concatenate([g["start"] + np.arange(len(g["tokens"])) for _, _, g in entries])
            row_req = torch.from_numpy(np.repeat([r for r, _, _ in entries], lengths)).to(device)
            loops = torch.from_numpy(np.repeat([g["depth"] for _, _, g in entries], lengths)).to(device)
            position = torch.from_numpy(position_np).to(device)
            self.g_positions[:n] = position
            self.g_seq_lens[:n] = (position + 1).to(self.g_seq_lens.dtype)
            self.g_base_table[:n] = table[row_req]
            block = table[row_req].gather(1, torch.div(position, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
            self.g_base_slots[0, :n] = block * block_size + position % block_size
            self.g_ctl[:n] = self.full_depth_row
            self.g_block_table[:n] = self.fold_tables((self.g_base_table[:n],), loops)[0]
            self.g_slots[0, :n] = self.fold_slots(self.g_base_slots[0, :n], loops)
            padded = next(s for s in self.graph_sizes if s >= n)
            self.graph_attn(n, padded, torch.from_numpy((position_np + 1).astype(np.int32)))
            self.loop_graphs[0, padded].replay()
            loop_rows.append(n)
            at = 0
            for (r, gi, g), length in zip(entries, lengths):
                g["state"] = {name: buffer[at : at + length].clone() for name, buffer in state.items()}
                g["depth"] += 1
                at += length
            for r in {r for r, _, _ in entries}:
                ticks[r] += 1

            # Groups that have just done their first loops: screen them and start the next group.
            screening = [(r, gi, g) for r, gi, g in entries if g["depth"] == screen_depth]
            if screening:
                hidden = torch.cat([model.loop_graph_output(g["state"], slice(None)) for _, _, g in screening])
                predicted = model.compute_logits(hidden).argmax(-1).cpu().numpy()  # host waits here
                at = 0
                for r, gi, g in screening:
                    groups = recs[r]["groups"]
                    assert gi == len(groups) - 1, "only the youngest group can be at the screening depth"
                    tokens = g["tokens"]
                    guess = predicted[at : at + len(tokens)].tolist()
                    at += len(tokens)
                    keep = len(tokens) - 1
                    if self.chain_screen and len(tokens) > 1:
                        counts["screened"] += 1
                        keep = next((j for j in range(len(tokens) - 1) if guess[j] != tokens[j + 1]), len(tokens) - 1)
                        if keep < len(tokens) - 1:
                            counts["cut"] += 1
                            if gi == 0:
                                # These proposals are in vLLM's rows: withdraw them.
                                withdrawn = np.arange(first_row_np[r] + keep + 1, first_row_np[r] + min(len(tokens), rows_of[r]))
                                if len(withdrawn):
                                    input_batch.input_ids[torch.from_numpy(withdrawn).to(device)] = -1
                            g["tokens"] = tokens[: keep + 1]
                            g["state"] = {name: rows[: keep + 1] for name, rows in g["state"].items()}
                    rec = recs[r]
                    if not rec["greedy"]:
                        continue
                    before = rec["history"][:-1] + [t for x in groups[: gi + 1] for t in x["tokens"]]
                    # vLLM reserved KV for the positions head .. head + K of this
                    # step. A group started in the tick that finishes the oldest
                    # one computes only from the next step on, whose head is
                    # further on by the oldest group's tokens if that step
                    # continues the chain (otherwise it is dropped).
                    limit = int(head[1][r]) + int(rows_of[r]) - 1
                    if groups[0]["depth"] >= total:
                        limit = int(head[1][r]) + width - 1 + len(groups[0]["tokens"])
                    child = self.chain_group(rec, before, int(guess[keep]), g["start"] + len(g["tokens"]), limit)
                    if child is not None:
                        groups.append(child)
                        counts["new_groups"] += 1
                        counts["new_group_tokens"] += len(child["tokens"])

            # A request whose oldest group has done all loops waits for the others.
            for r in range(num_reqs):
                if r not in finished and recs[r]["groups"][0]["depth"] >= total:
                    finished[r] = recs[r]["groups"][0]
        hidden_size = finished[0]["state"]["hidden"].shape[-1]
        output = torch.zeros((positions.shape[0], hidden_size), dtype=finished[0]["state"]["hidden"].dtype, device=device)
        depth = torch.zeros(positions.shape[0], dtype=torch.float32, device=device)
        for r, g in finished.items():
            # vLLM verifies only the rows it scheduled; tokens past them are not committed.
            count = int(min(len(g["tokens"]), rows_of[r]))
            output[first_row_np[r] : first_row_np[r] + count] = model.loop_graph_output(g["state"], slice(0, count))
            depth[first_row_np[r] : first_row_np[r] + rows_of[r]] = float(total)
        return output, depth, loop_rows, ticks.tolist(), counts

    def spec_lookup(self, input_ids, positions):
        """For a step that verifies proposals: which rows can start from the
        state `draft` kept. A row qualifies if `draft` ran on the same token
        at the same position for its request, and every earlier row of the
        request in this step qualifies too (the kept state was computed with
        exactly those tokens before it). Returns None if no row qualifies,
        else (rows, their request slots, their draft passes, a host array with
        True for every row of the step that qualifies). Needs the folded KV
        layout: such rows start at a later loop than the others.
        """
        if not (self.spec_drafts and self.fold):
            return None
        input_batch = self.attn_args[0]
        num_reqs = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[: num_reqs + 1]
        tokens_per_req = np.diff(starts)
        req_of_token = np.repeat(np.arange(num_reqs), tokens_per_req)
        index_in_req = np.arange(int(starts[-1])) - starts[req_of_token]
        candidate = index_in_req < self.spec_drafts
        rows = torch.from_numpy(np.flatnonzero(candidate)).to(self.device)
        slot = input_batch.idx_mapping[:num_reqs][torch.from_numpy(req_of_token[candidate]).to(self.device)]
        passes = torch.from_numpy(index_in_req[candidate]).to(self.device)
        same = (self.spec_position[slot, passes] == positions[rows]) & (self.spec_token[slot, passes] == input_ids[rows])
        match = np.zeros(len(index_in_req), dtype=bool)
        match[candidate] = same.cpu().numpy()  # host waits for the GPU here
        for r in range(num_reqs):  # within a request, stop at the first row that does not match
            ok = True
            for row in range(starts[r], starts[r + 1]):
                ok = ok and match[row]
                match[row] = ok
        if not match.any():
            return None
        keep = torch.from_numpy(match[candidate]).to(self.device)
        return rows[keep], slot[keep], passes[keep], match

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
        self.step_count += 1
        with open(self.trace_path, "a") as f:
            for i, req_id in enumerate(req_ids):
                # With speculative decoding a request can commit several tokens in a step.
                for k in range(sampled[i]):
                    line = {"req_id": req_id, "depth": int(depths[cu_num_logits[i] + k]), "step": self.step_count}
                    f.write(json.dumps(line) + "\n")
