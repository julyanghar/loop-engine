"""Inference-only Huginn (Raven) model for vLLM 0.34, loading the HF weights of
tomg-group-umd/huginn-0125 unchanged.

Structure (same as raven_modeling_minimal.py):
    embed * sqrt(n_embd) -> 2 prelude blocks -> e
    x = initial state
    repeat mean_recurrence (32) times:  x = adapter(cat[x, e]) -> 4 core blocks
    ln_f(x) -> 2 coda blocks -> ln_f -> lm_head

Like every looped model shipped in vLLM (Ouro in 0.18, IQuest LoopCoder in 0.34),
all tokens run all rounds. Each (block, round) pair owns one vLLM Attention
module, so it owns one KV cache layer: 2 + 4 * 32 + 2 = 132 KV layers.

Two settings are read from the HF config, so they are changed with vLLM's
--hf-overrides (not with environment variables: vLLM's torch.compile cache is
keyed by the config, and an environment variable would silently reuse a graph
compiled for another setting):
    mean_recurrence  number of core rounds (32 in the released config)
    init_scale       scale of the random initial state, default 1.0 as in HF.
                     0 gives an all-zero initial state, which is deterministic
                     and is what the equivalence test against HF uses.
"""

import math
from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

from vllm.model_executor.models.utils import AutoWeightsLoader, PPMissingLayer

from .ouro import LoopExitState


class HuginnRMSNorm(nn.Module):
    """Same arithmetic as the HF RMSNorm: normalise in float32, cast back, scale."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """t: [tokens, heads, head_dim]; cos/sin: [tokens, 1, head_dim / 2].
    Rotates adjacent pairs (t[2i], t[2i+1]) in float32, as HF
    apply_rotary_emb_complex_like does."""
    t2 = t.float().unflatten(-1, (-1, 2))
    a, b = t2[..., 0], t2[..., 1]
    out = torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(-2)
    return out.type_as(t)


class HuginnAttention(nn.Module):
    """One set of attention weights, used once per entry of `kv_layer_ids`.
    A prelude/coda block has one entry; a core block has one entry per round."""

    def __init__(self, config, cache_config, kv_layer_ids: list[int]):
        super().__init__()
        self.n_head = config.n_heads
        self.head_dim = config.n_embd // config.n_heads
        n_embd = config.n_embd

        self.Wqkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.qk_bias = nn.Parameter(torch.zeros(2, 1, self.n_head, self.head_dim))
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

        # vLLM allocates one KV cache layer per Attention module and orders
        # them by the single integer found in `prefix`. A None entry (a round
        # run by another pipeline stage, see huginn_pp.py) gets no module and
        # no KV on this stage.
        self.kv_attn = nn.ModuleList(
            Attention(
                self.n_head,
                self.head_dim,
                self.head_dim**-0.5,
                num_kv_heads=self.n_head,
                cache_config=cache_config,
                prefix=f"transformer.layers.{layer_id}.attn",
            )
            if layer_id is not None
            else PPMissingLayer()
            for layer_id in kv_layer_ids
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use: int,
        exit_state=None,
        exit_slot: int = 0,
    ) -> torch.Tensor:
        q, k, v = self.Wqkv(x).chunk(3, dim=-1)
        q = q.unflatten(-1, (self.n_head, self.head_dim))
        k = k.unflatten(-1, (self.n_head, self.head_dim))
        q = (q + self.qk_bias[0]).to(q.dtype)
        k = (k + self.qk_bias[1]).to(k.dtype)
        q = apply_rope(q, cos, sin).flatten(-2)
        k = apply_rope(k, cos, sin).flatten(-2)
        if exit_state is not None:
            # A token that exited keeps writing the K/V of its exit round into
            # the KV of every later round (see LoopExitState in ouro.py).
            previous = exit_state.kv[exit_slot]
            if previous is not None and exit_state.done is not None:
                done = exit_state.done.unsqueeze(-1)
                k = torch.where(done, previous[0], k)
                v = torch.where(done, previous[1], v)
            exit_state.kv[exit_slot] = (k, v)
        y = self.kv_attn[use](q, k, v)
        return self.proj(y)


class HuginnMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, config.intermediate_size * 2, bias=False)
        self.proj = nn.Linear(config.intermediate_size, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(x).chunk(2, dim=-1)
        return self.proj(torch.nn.functional.silu(a) * b)


class HuginnBlock(nn.Module):
    def __init__(self, config, cache_config, kv_layer_ids: list[int]):
        super().__init__()
        self.norm_1 = HuginnRMSNorm(config.n_embd, config.norm_eps)
        self.attn = HuginnAttention(config, cache_config, kv_layer_ids)
        self.norm_2 = HuginnRMSNorm(config.n_embd, config.norm_eps)
        self.mlp = HuginnMLP(config)
        self.norm_3 = HuginnRMSNorm(config.n_embd, config.norm_eps)
        self.norm_4 = HuginnRMSNorm(config.n_embd, config.norm_eps)

    def forward(self, x, cos, sin, use: int, exit_state=None, exit_slot: int = 0):
        x = self.norm_2(
            self.attn(self.norm_1(x), cos, sin, use, exit_state, exit_slot) + x
        )
        x = self.norm_4(self.mlp(self.norm_3(x)) + x)
        return x


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "loop_ctl": 0,
    }
)
class HuginnModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        self.config = config

        self.num_steps = int(config.mean_recurrence)
        self.init_scale = float(getattr(config, "init_scale", 1.0))
        # hf_overrides {"loop_exit_delay": true}: an exit decision made after
        # round d takes effect after round d + 1 (Loop-SGLang's default
        # scheduling). Default: it takes effect in the same round.
        self.exit_delay = bool(getattr(config, "loop_exit_delay", False))
        self.emb_scale = math.sqrt(config.n_embd)
        self.init_std = math.sqrt(2 / (5 * config.n_embd))

        n_pre = config.n_layers_in_prelude
        n_core = config.n_layers_in_recurrent_block
        n_coda = config.n_layers_in_coda
        R = self.num_steps

        self.wte = nn.Embedding(config.padded_vocab_size, config.n_embd)
        self.prelude = nn.ModuleList(
            HuginnBlock(config, cache_config, [i]) for i in range(n_pre)
        )
        self.adapter = nn.Linear(config.n_embd * 2, config.n_embd, bias=False)
        # core block j in round r uses KV layer n_pre + r * n_core + j
        self.core_block = nn.ModuleList(
            HuginnBlock(
                config, cache_config, [n_pre + r * n_core + j for r in range(R)]
            )
            for j in range(n_core)
        )
        self.coda = nn.ModuleList(
            HuginnBlock(config, cache_config, [n_pre + R * n_core + i])
            for i in range(n_coda)
        )
        self.ln_f = HuginnRMSNorm(config.n_embd, config.norm_eps)

        # RoPE table, same formula as HF precompute_freqs_cis
        head_dim = config.n_embd // config.n_heads
        inv_freq = 1.0 / (
            config.rope_base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        freqs = torch.outer(
            torch.arange(config.block_size, dtype=torch.float32), inv_freq
        )
        self.register_buffer("rope_cos", torch.cos(freqs), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs), persistent=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.wte(input_ids)

    def initial_state(self, e: torch.Tensor) -> torch.Tensor:
        if self.init_scale == 0:
            return torch.zeros_like(e)
        # normal(0, std) truncated to +-3 std, then * emb_scale, as HF initialize_state
        std = self.init_std * self.init_scale
        x = torch.randn_like(e, dtype=torch.float32) * std
        x = x.clamp(-3 * std, 3 * std)
        return (x * self.emb_scale).type_as(e)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_ctl: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        e = inputs_embeds * self.emb_scale

        cos = self.rope_cos[positions].unsqueeze(1)
        sin = self.rope_sin[positions].unsqueeze(1)

        for block in self.prelude:
            e = block(e, cos, sin, 0)

        x = self.initial_state(e)
        depth = None
        if loop_ctl is None:
            for r in range(self.num_steps):
                x = self.adapter(torch.cat([x, e], dim=-1))
                for block in self.core_block:
                    x = block(x, cos, sin, r)
        else:
            x, depth = self.core_with_exit(x, e, cos, sin, loop_ctl)
        x = self.ln_f(x)

        for block in self.coda:
            x = block(x, cos, sin, 0)
        x = self.ln_f(x)
        return x if depth is None else (x, depth)

    def core_with_exit(self, x, e, cos, sin, loop_ctl):
        """Run all rounds for every token, but take each token's state from the
        round where it exits, and store that round's K/V for the later rounds.
        A token exits after round d (1-based) if d >= max_loops, or if
        d >= min_loops and the relative change of its state in round d,
        ||x_d - x_(d-1)|| / ||x_d||, is below its exit_threshold (the rule of
        Loop-SGLang; x_0 is the initial state). No compute is saved here.
        Returns the selected states and each token's exit depth.
        """
        threshold, min_loops, max_loops = loop_ctl.unbind(-1)
        num_tokens = x.shape[0]
        done = torch.zeros(num_tokens, dtype=torch.bool, device=x.device)
        pending = torch.zeros(num_tokens, dtype=torch.bool, device=x.device)
        depth = torch.zeros_like(threshold)
        output = torch.zeros_like(x)
        exit_state = LoopExitState(done, len(self.core_block))

        for r in range(self.num_steps):
            previous = x
            x = self.adapter(torch.cat([x, e], dim=-1))
            for j, block in enumerate(self.core_block):
                x = block(x, cos, sin, r, exit_state, j)
            current = x.float()
            change = (current - previous.float()).norm(dim=-1) / current.norm(
                dim=-1
            ).clamp_min(1e-9)
            loops_done = r + 1
            reached = (change < threshold) & (min_loops <= loops_done)
            if self.exit_delay:
                by_gate = pending
                pending = reached
            else:
                by_gate = reached
            exit_now = ~done & ((max_loops <= loops_done) | by_gate)
            output = torch.where(exit_now.unsqueeze(-1), x, output)
            depth = torch.where(exit_now, float(loops_done), depth)
            done = done | exit_now
            exit_state.done = done
        return output, depth


class HuginnForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.transformer = HuginnModel(vllm_config=vllm_config, prefix="transformer")
        # The checkpoint stores lm_head.weight and transformer.wte.weight
        # separately (they are tied in HF); both are loaded as stored.
        self.lm_head = nn.Linear(config.n_embd, config.padded_vocab_size, bias=False)

        # Loop control (per-token early exit, per-request round limits) is off
        # unless the engine is started with hf_overrides {"loop_control": true}.
        self.loop_control = bool(getattr(config, "loop_control", False))
        self.loop_count = self.transformer.num_steps
        # For LoopedModelState: a relative change is never below -1; a request
        # without settings does not exit early.
        self.loop_exit_spec = {
            "no_exit": -1.0,
            "default_threshold": -1.0,
            "default_min_loops": 1,
            "threshold_range": (0.0, float("inf")),
            # a relative change is never negative
            "gate_active": lambda threshold: threshold > 0.0,
        }
        self.last_exit_depth: torch.Tensor | None = None
        # hf_overrides {"loop_compact": true}: run the rounds one at a time and
        # drop tokens that have exited from the later rounds, so early exit
        # saves compute (see forward_compact). Eager mode only for now.
        self.loop_compact = bool(getattr(config, "loop_compact", False))
        self.loop_state = None  # set by LoopedModelState
        # Number of tokens computed in each round of the last step.
        self.last_loop_rows: list[int] = []
        # hf_overrides {"loop_graphs": true} (with loop_compact): steps made of
        # one-token requests run every core round as a CUDA graph (see
        # LoopedModelState.run_graph_step and loop_graph_run below). The
        # prelude and the coda still run eagerly on the whole step.
        self.loop_graphs = bool(getattr(config, "loop_graphs", False))

    def loop_graph_state(self, num_rows: int, device) -> dict[str, torch.Tensor]:
        """Static per-row buffers the per-round CUDA graphs read and update."""
        dtype = next(self.parameters()).dtype
        width = self.config.n_embd
        return {
            "x": torch.zeros(num_rows, width, dtype=dtype, device=device),
            "e": torch.zeros(num_rows, width, dtype=dtype, device=device),
            "pending": torch.zeros(num_rows, dtype=torch.bool, device=device),
        }

    def loop_graph_kv(self):
        """[core block][round] -> the Attention module holding that round's KV."""
        return [list(block.attn.kv_attn) for block in self.transformer.core_block]

    def loop_graph_run(self, r, n, state, positions, ctl, exit_out, kv_stage) -> None:
        """One core round on the first n rows of the static buffers, the same
        arithmetic as one iteration of forward_compact. Captured as a CUDA
        graph for every (round, n)."""
        model = self.transformer
        cos = model.rope_cos[positions[:n]].unsqueeze(1)
        sin = model.rope_sin[positions[:n]].unsqueeze(1)
        recorder = LoopExitState(None, len(model.core_block))
        previous = state["x"][:n]
        x = model.adapter(torch.cat([previous, state["e"][:n]], dim=-1))
        for j, block in enumerate(model.core_block):
            x = block(x, cos, sin, r, recorder, j)
        current = x.float()
        change = (current - previous.float()).norm(dim=-1) / current.norm(dim=-1).clamp_min(1e-9)
        threshold, min_loops, max_loops = ctl[:n].unbind(-1)
        loops_done = r + 1
        reached = (change < threshold) & (min_loops <= loops_done)
        if model.exit_delay:
            pending = state["pending"][:n]
            exit_out[:n].copy_((max_loops <= loops_done) | pending)
            pending.copy_(reached)
        else:
            exit_out[:n].copy_((max_loops <= loops_done) | reached)
        state["x"][:n].copy_(x)
        for (key_stage, value_stage), (key, value) in zip(kv_stage, recorder.kv):
            key_stage[:n].copy_(key)
            value_stage[:n].copy_(value)

    def get_model_state_cls(self):
        if self.loop_control:
            from .loop_state import LoopedModelState

            return LoopedModelState
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        return DefaultModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.transformer.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_ctl: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if loop_ctl is None:
            return self.transformer(input_ids, positions, intermediate_tensors, inputs_embeds)
        state = self.loop_state
        if state.ubatching:
            # vLLM's dual batch overlap: this call is one microbatch of the step
            # and loop_ctl still has the rows of the whole step (see ouro.py).
            offset = dbo_current_ubatch_token_offset()
            loop_ctl = loop_ctl[offset : offset + positions.shape[-1]]
        if self.loop_compact:
            return self.forward_compact(input_ids, positions, inputs_embeds, loop_ctl)
        hidden_states, depth = self.transformer(input_ids, positions, intermediate_tensors, inputs_embeds, loop_ctl)
        if state.ubatching and state.trace_path:
            state.step_depth[offset : offset + depth.shape[0]] = depth
            depth = state.step_depth
        self.last_exit_depth = depth
        return hidden_states

    def forward_compact(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        loop_ctl: torch.Tensor,
    ) -> torch.Tensor:
        """Per-round execution without refill (same idea as
        OuroForCausalLM.forward_compact). Same result as
        HuginnModel.core_with_exit, but a token that has exited is not computed
        in the later rounds. The prelude and the coda run on every token; only
        the core rounds run on the tokens that are still looping. When a token
        exits, the K/V of its exit round is written into the KV of all later
        rounds.
        """
        model = self.transformer
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        e = inputs_embeds * model.emb_scale
        all_cos = model.rope_cos[positions].unsqueeze(1)
        all_sin = model.rope_sin[positions].unsqueeze(1)
        for block in model.prelude:
            e = block(e, all_cos, all_sin, 0)

        num_tokens = e.shape[0]
        if self.loop_state.graph_step_ok(num_tokens):

            def fill_state(state, n):
                state["e"][:n] = e
                state["x"][:n] = model.initial_state(e)
                state["pending"][:n] = False

            x, self.last_exit_depth, self.last_loop_rows = self.loop_state.run_graph_step(
                positions, loop_ctl, fill_state, lambda state, rows: state["x"][rows]
            )
            self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True)
            x = model.ln_f(x)
            for block in model.coda:
                x = block(x, all_cos, all_sin, 0)
            return model.ln_f(x)

        threshold, min_loops, max_loops = loop_ctl.unbind(-1)
        total_loops = model.num_steps
        # x, e, cos, sin below hold the rows of `active` only.
        active = torch.arange(num_tokens, device=e.device)  # tokens still looping
        x = model.initial_state(e)
        cos, sin = all_cos, all_sin
        pending = torch.zeros(num_tokens, dtype=torch.bool, device=e.device)
        depth = torch.zeros_like(threshold)
        output = torch.zeros_like(x)
        self.last_loop_rows = []

        context = get_forward_context()
        full_metadata, full_slots = context.attn_metadata, context.slot_mapping
        try:
            for r in range(total_loops):
                self.last_loop_rows.append(int(active.numel()))
                recorder = LoopExitState(None, len(model.core_block))
                previous = x
                x = model.adapter(torch.cat([x, e], dim=-1))
                for j, block in enumerate(model.core_block):
                    x = block(x, cos, sin, r, recorder, j)
                current = x.float()
                change = (current - previous.float()).norm(dim=-1) / current.norm(dim=-1).clamp_min(1e-9)
                loops_done = r + 1
                reached = (change < threshold[active]) & (min_loops[active] <= loops_done)
                if model.exit_delay:
                    by_gate = pending[active]
                    pending[active] = reached
                else:
                    by_gate = reached
                exit_now = (max_loops[active] <= loops_done) | by_gate
                exit_rows = exit_now.nonzero().squeeze(-1)  # host waits for the GPU here
                if exit_rows.numel() == 0:
                    continue

                exit_tokens = active[exit_rows]
                output[exit_tokens] = x[exit_rows]
                depth[exit_tokens] = float(loops_done)
                for j, block in enumerate(model.core_block):
                    key, value = recorder.kv[j]
                    key, value = key[exit_rows], value[exit_rows]
                    for later_r in range(loops_done, total_loops):
                        later = block.attn.kv_attn[later_r]
                        later.impl.do_kv_cache_update(
                            later,
                            key.view(-1, later.num_kv_heads, later.head_size),
                            value.view(-1, later.num_kv_heads, later.head_size_v),
                            later.kv_cache,
                            full_slots[later.layer_name][exit_tokens],
                        )
                keep = ~exit_now
                active = active[keep]
                x, e, cos, sin = x[keep], e[keep], cos[keep], sin[keep]
                if active.numel() == 0:
                    break
                context.attn_metadata, context.slot_mapping = self.loop_state.loop_attn(active, 0)
        finally:
            context.attn_metadata, context.slot_mapping = full_metadata, full_slots

        self.last_exit_depth = depth
        self.loop_state.log_loop_rows(self.last_loop_rows)
        x = model.ln_f(output)
        for block in model.coda:
            x = block(x, all_cos, all_sin, 0)
        return model.ln_f(x)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # "freqs_cis" is the HF RoPE table; this file rebuilds it (rope_cos/rope_sin).
        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["freqs_cis"])
        return loader.load_weights(weights)
