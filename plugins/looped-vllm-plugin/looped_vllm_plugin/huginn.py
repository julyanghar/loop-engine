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
from vllm.model_executor.layers.attention import Attention
from vllm.sequence import IntermediateTensors

from vllm.model_executor.models.utils import AutoWeightsLoader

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
        # them by the single integer found in `prefix`.
        self.kv_attn = nn.ModuleList(
            Attention(
                self.n_head,
                self.head_dim,
                self.head_dim**-0.5,
                num_kv_heads=self.n_head,
                cache_config=cache_config,
                prefix=f"transformer.layers.{layer_id}.attn",
            )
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
            if previous is not None:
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
        }
        self.last_exit_depth: torch.Tensor | None = None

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
        hidden_states, self.last_exit_depth = self.transformer(
            input_ids, positions, intermediate_tensors, inputs_embeds, loop_ctl
        )
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # "freqs_cis" is the HF RoPE table; this file rebuilds it (rope_cos/rope_sin).
        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["freqs_cis"])
        return loader.load_weights(weights)
