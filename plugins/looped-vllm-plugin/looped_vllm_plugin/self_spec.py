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
With num_speculative_tokens = loops / draft_loops this is also WaveFront's
wavefront decoding; as in WaveFront's code, the tokens in flight may exit early
by the request's own exit settings.

speculator_options {"mode": "wave", "draft_loops": 2} is WaveFront for the masked
by-round steps (loop_exit_mode masked): every second call gives a token of every
request, and a step several (wave.py). num_speculative_tokens = loops / draft_loops - 1.

speculator_options {"mode": "refill"} is not speculation: it is the refill
mode of per-loop execution, which uses the same interface to let a request
complete several tokens in a step (LoopedModelState.run_refill_step). Requests
keep their own exit thresholds and loop limits there.

speculator_options {"mode": "chain", "draft_loops": 1, "chain_k": 6} is
CopyLoop: the units in flight are a token plus up to chain_k tokens copied
from the context, screened after draft_loops loops and verified at full depth
by vLLM's sampler as proposals (LoopedModelState.run_chain_step). It needs
num_speculative_tokens >= (loops / draft_loops) * (chain_k + 1) - 1 (27 for
Ouro), for the KV of the positions in flight.

Needs hf_overrides loop_control, loop_compact and loop_graphs. Block mode
proposes the most likely token unless the speculative config sets
draft_sample_method="probabilistic" (then drafts are sampled at the request's
temperature and vLLM's rejection sampler verifies them); in block mode
requests may not set their own loop limits or exit threshold (verification is
at full depth). Pipeline mode accepts exit_threshold, min_loops and max_loops
but not loops or exit_trace; chain mode accepts no loop settings.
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
        from .flight import MODES, lookahead_of

        options = self.spec_config.speculator_options or {}
        if options.get("mode") in MODES:
            return lookahead_of(options, self.num_speculative_tokens)
        return self.num_speculative_tokens


class LoopSelfSpeculator(BaseSpeculator):
    def __init__(self, vllm_config, device, req_states):
        self.req_states = req_states
        spec = vllm_config.speculative_config
        num_drafts = spec.num_speculative_tokens
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.drafts = torch.full((max_num_reqs, num_drafts), -1, dtype=torch.int64, device=device)
        # speculative_config "draft_sample_method": "probabilistic" (vllm-rlt's
        # sampling mode of self-speculation): a request that samples draws its
        # proposals from the draft distribution at its temperature, and vLLM's
        # rejection sampler accepts them with probability min(1, p/q) using the
        # draft logits kept here, so the output is a sample of the full-depth
        # model. Greedy requests still propose the most likely token.
        self.draft_logits = None
        if getattr(spec, "draft_sample_method", "greedy") == "probabilistic":
            from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

            self.draft_logits = DraftLogitsCache(
                max_num_reqs, num_drafts, vllm_config.model_config.get_vocab_size(),
                dtype=vllm_config.model_config.head_dtype, fill=0.0, device=device,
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
        if state.spec_chain:
            # Chain mode: the proposals are the copied tail of the oldest group
            # in flight (LoopedModelState.chain_propose).
            state.chain_propose(input_batch, num_sampled, last_sampled, self.req_states.num_computed_tokens.gpu, drafts)
            return drafts
        if state.spec_pipeline or state.spec_refill:
            # Pipeline mode keeps its tokens in flight to itself (see
            # LoopedModelState.run_pipeline_step), and refill starts tokens
            # inside the forward (run_refill_step): vLLM gets no proposals
            # here, only the rows and the KV reserved for them.
            drafts.fill_(-1)
            return drafts
        if state.spec_wave or state.flight is not None:
            drafts.fill_(-1)        # the tokens are started inside the forward (wave.py); vLLM only gets the rows for them
            return drafts
        if state.masked:
            from .relay_rounds import draft_masked

            wanted = drafts[:, : drafts.shape[1] if num_speculative_tokens is None else num_speculative_tokens]
            drafts.fill_(-1)
            draft_masked(state, input_batch, num_sampled, last_sampled, self.req_states.num_computed_tokens.gpu, wanted)
            return drafts
        # Block mode from here on. draft_sample_method="probabilistic" with another
        # mode is refused when the engine starts (LoopedModelState.__init__).
        sampling = None if self.draft_logits is None else (temperature, seeds, self.draft_logits)
        state.draft(input_batch, num_sampled, last_sampled, self.req_states.num_computed_tokens.gpu, drafts, sampling)
        return drafts
