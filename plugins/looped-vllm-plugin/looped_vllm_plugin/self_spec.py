"""Self-speculation for looped models, as a custom speculative method of vLLM 0.35.0.

The public looped engines (vllm-rlt: SpeculativeConfig(num_speculative_tokens,
draft_loops, target_loops)) speculate with the model itself: the first loops
of the model propose the next K tokens, one after the other, and the remaining
loops verify them; a proposed token is kept if the full-depth model would have
produced it. The output is the same as without speculation.

In vLLM this is a speculative method registered by the plugin (see
`register_speculative_method` in vllm/v1/worker/gpu/spec_decode/speculator_config.py;
vLLM marks the interface as experimental):

    LLM(..., speculative_config={"method": "loop_self", "num_speculative_tokens": 4,
                                 "speculator_options": {"draft_loops": 2}})

vLLM's part: after every step it asks the speculator for K proposals per
request, schedules them next to the token just sampled in the next step, and
accepts the longest prefix its own sampler agrees with. This module's part is
the proposals; the work is done by LoopedModelState.draft, which also keeps
the state each draft pass reached so that the verification can continue from
it instead of starting over (with the folded KV layout).

speculator_options {"mode": "pipeline", "draft_loops": 1} selects vllm-rlt's
other mode instead: a request has several consecutive tokens in flight, one
sub-step apart, and commits one token per step (LoopedModelState.run_pipeline_step).

speculator_options {"mode": "refill"} is not speculation: it is the refill
mode of per-loop execution, which uses the same interface to let a request
complete several tokens in a step (LoopedModelState.run_refill_step). Requests
keep their own exit thresholds and loop limits there.

Needs hf_overrides loop_control, loop_compact and loop_graphs. Greedy
proposals only; with the two speculation modes requests may not set their own
loop limits or exit threshold.
"""
import torch

from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig


class LoopSelfSpeculatorConfig(SpeculatorConfig):
    speculator_class = "looped_vllm_plugin.self_spec.LoopSelfSpeculator"
    supported_options = frozenset({"speculator_options"})  # {"draft_loops": 2}

    @property
    def num_lookahead_tokens(self) -> int:
        # The draft passes write K/V for the K positions after the token just
        # sampled: vLLM must have reserved KV blocks for them.
        return self.num_speculative_tokens


class LoopSelfSpeculator(BaseSpeculator):
    def __init__(self, vllm_config, device, req_states):
        self.req_states = req_states
        num_drafts = vllm_config.speculative_config.num_speculative_tokens
        self.drafts = torch.full(
            (vllm_config.scheduler_config.max_num_seqs, num_drafts), -1, dtype=torch.int64, device=device
        )

    def init_cudagraph_manager(self, cudagraph_mode) -> None:
        return None  # the draft passes run on the per-loop graphs of LoopedModelState

    def capture(self) -> None:
        return None

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ) -> torch.Tensor:
        from .loop_state import LoopedModelState

        drafts = self.drafts[: input_batch.num_reqs]
        if dummy_run:
            return drafts
        state = LoopedModelState.current
        if state.spec_pipeline or state.spec_refill:
            # Pipeline mode keeps its tokens in flight to itself (see
            # LoopedModelState.run_pipeline_step), and refill starts tokens
            # inside the forward (run_refill_step): vLLM gets no proposals
            # here, only the rows and the KV reserved for them.
            drafts.fill_(-1)
            return drafts
        state.draft(input_batch, num_sampled, last_sampled, self.req_states.num_computed_tokens.gpu, drafts)
        return drafts
