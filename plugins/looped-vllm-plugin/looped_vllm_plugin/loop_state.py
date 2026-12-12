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
code that records the depths does not run on every step).
"""
import json
import os

import numpy as np
import torch

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class LoopedModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.total_loops = int(model.loop_count)
        spec = model.loop_exit_spec
        self.no_exit = float(spec["no_exit"])  # threshold value the gate can never satisfy
        self.default_threshold = float(spec["default_threshold"])
        self.default_min_loops = int(spec["default_min_loops"])
        self.threshold_range = spec["threshold_range"]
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

    def prepare_inputs(self, input_batch, req_states):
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
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        self.loop_ctl[:num_tokens] = self.full_depth_row
        inputs["loop_ctl"] = self.loop_ctl[:num_tokens]
        return inputs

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
