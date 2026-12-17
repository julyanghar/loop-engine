# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/qwen2/modeling_qwen2.py
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Ouro model compatible with HuggingFace weights."""

import dataclasses
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.forward_context import get_forward_context
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)


class LoopExitState:
    """Per-step early-exit state, only used when loop control is on.

    done[t]: token t has already exited in an earlier loop of this step.
    kv[l]:   the K and V that layer l wrote for each token in the previous loop.
    A token that has exited keeps writing the K/V of its exit loop into the KV
    of every later loop ("last_exited" layout: a loop a token skipped reads the
    KV of the last loop it ran).
    """

    def __init__(self, done: torch.Tensor | None, num_layers: int) -> None:
        # done=None: only record each layer's K/V (per-loop execution drops
        # exited tokens from the batch instead of substituting their K/V).
        self.done = done
        self.kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * num_layers
        # Write slots that get this loop's K/V of the first rows too, as many as a tensor has slots: those of later loops
        # (loop_run_masked), and the copies of a history that several candidates share (flight.py).
        self.later_slots: list[torch.Tensor] = []
        # Rows in co-read groups (coread.py): (first row, row behind the last, attention metadata) of every part of the
        # batch, and the write slots of all rows. Empty: the metadata is in the forward context, as vLLM has it.
        self.pieces: list[tuple] = []
        self.slots = None


class FoldedAttention(Attention):
    """vLLM's Attention, with room in every KV block for the K/V of all loops.

    vLLM gives each Attention module one KV tensor and addresses all of them
    with the same block ids. With one module per (layer, loop), one attention
    call can only serve rows that are in the same loop. This module holds all
    loops of one layer: it asks vLLM for `num_loops` times the bytes per block
    (as that many times the head slots per block, `num_head_slots` of the KV
    spec) and views what it gets as `num_loops` times as many blocks, so that
    vLLM's block b is this module's blocks b * num_loops + d for the loops
    d = 0, 1, ... . The loop a row is in is then an offset in its block table
    and in its slot mapping (LoopedModelState.fold_tables / fold_slots), not a
    choice of tensor.

    Needs a KV layout in which a layer's blocks lie one after the other with
    the head axis outermost inside a block: VLLM_KV_CACHE_LAYOUT=LBHNC.
    """

    def __init__(self, *args, num_loops: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_loops = num_loops

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        config = super().get_kv_cache_config(vllm_config)
        if config.spec.num_head_slots is not None:
            raise NotImplementedError("loop_kv_layout=folded does not support a KV cache that packs its head slots")
        # More head slots per block, not more KV heads: the backends read the
        # head count of the spec (FlashInfer plans its kernels with it, Triton
        # picks its decode kernel by it) and must find the real one there.
        spec = dataclasses.replace(config.spec, num_head_slots=config.spec.num_kv_heads * self.num_loops)
        return dataclasses.replace(config, spec=spec)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if kv_cache.dim() != 4:
            self.kv_cache = kv_cache  # not allocated yet
            return
        blocks, heads, block_size, width = kv_cache.shape  # vLLM's view: [B, H, N, C]
        if not kv_cache.is_contiguous():
            raise ValueError(
                "loop_kv_layout=folded needs each layer's KV blocks to be contiguous "
                "with heads outermost in a block: set VLLM_KV_CACHE_LAYOUT=LBHNC"
            )
        self.kv_cache = kv_cache.view(blocks * self.num_loops, heads // self.num_loops, block_size, width)


class OuroMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class OuroAttention(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        dual_chunk_attention_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = dual_chunk_attention_config
        self.layer_idx = extract_layer_index(prefix)

        # Get total_ut_steps from config, default to 4 if not specified
        total_ut_steps = getattr(config, "total_ut_steps", 4)

        # Use total number of hidden layers instead of hardcoded 24
        total_layers = config.num_hidden_layers

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            rope_parameters=config.rope_parameters,
        )
        # KV layout, set with hf_overrides {"loop_kv_layout": ...}:
        #   "per_loop" (default): every loop has its own KV for each layer.
        #   "shared": all loops read and overwrite one KV per layer, so a token
        #             attends to the KV of the last loop each earlier token ran.
        #   "folded": the same contents as "per_loop", stored in one module per
        #             layer (FoldedAttention). Only with per-loop execution.
        #   "first_then_shared": the CDB paper engine's layout; loop d (from 0)
        #             writes KV slot min(d, slots - 1) (hf_overrides
        #             "loop_kv_slots", default 2): the first loops keep their
        #             own KV, the later ones share the last slot.
        kv_layout = getattr(config, "loop_kv_layout", "per_loop")
        if kv_layout not in ("per_loop", "shared", "folded", "first_then_shared"):
            raise ValueError(
                f"loop_kv_layout must be per_loop, shared, folded or first_then_shared, got {kv_layout!r}"
            )
        self.shared_kv = kv_layout == "shared"
        self.folded_kv = kv_layout == "folded"
        self.one_kv_module = self.shared_kv or self.folded_kv
        # Index into self.attn of the KV module every loop uses.
        if kv_layout == "first_then_shared":
            slots = int(getattr(config, "loop_kv_slots", 2))
            if not 2 <= slots <= total_ut_steps:
                raise ValueError(f"loop_kv_slots must be in [2, {total_ut_steps}]")
            self.kv_module_of_loop = [min(d, slots - 1) for d in range(total_ut_steps)]
        elif self.one_kv_module:
            self.kv_module_of_loop = [0] * total_ut_steps
        else:
            self.kv_module_of_loop = list(range(total_ut_steps))
        attention_cls, extra = Attention, {}
        if self.folded_kv:
            attention_cls, extra = FoldedAttention, {"num_loops": total_ut_steps}
        self.attn = nn.ModuleList()
        for ut_step in range(max(self.kv_module_of_loop) + 1):
            base_layer_idx = extract_layer_index(prefix)
            unique_layer_idx = ut_step * total_layers + base_layer_idx

            unique_prefix = prefix.replace(
                f"layers.{base_layer_idx}", f"layers.{unique_layer_idx}"
            )

            self.attn.append(
                attention_cls(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    attn_type=attn_type,
                    prefix=f"{unique_prefix}.attn",
                    **{
                        "layer_idx": unique_layer_idx,
                        "dual_chunk_attention_config": dual_chunk_attention_config,
                    }
                    if dual_chunk_attention_config
                    else {},
                    **extra,
                )
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        current_ut: int,
        exit_state: LoopExitState | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if exit_state is not None:
            previous = exit_state.kv[self.layer_idx]
            if previous is not None and exit_state.done is not None:
                done = exit_state.done.unsqueeze(-1)
                k = torch.where(done, previous[0], k)
                v = torch.where(done, previous[1], v)
            exit_state.kv[self.layer_idx] = (k, v)
        attn = self.attn[self.kv_module_of_loop[current_ut]]
        if exit_state is not None:
            for slots in exit_state.later_slots:
                n = slots.shape[0]          # these slots are for the first n rows
                attn.impl.do_kv_cache_update(
                    attn, k[:n].view(-1, attn.num_kv_heads, attn.head_size), v[:n].view(-1, attn.num_kv_heads, attn.head_size_v), attn.kv_cache, slots
                )
        if exit_state is not None and exit_state.pieces:
            key, value = k.view(-1, attn.num_kv_heads, attn.head_size), v.view(-1, attn.num_kv_heads, attn.head_size_v)
            attn.impl.do_kv_cache_update(attn, key, value, attn.kv_cache, exit_state.slots)
            query = q.view(-1, attn.num_heads, attn.head_size)
            attn_output = torch.empty_like(query)
            for start, stop, metadata in exit_state.pieces:
                attn.impl.forward(attn, query[start:stop], key[start:stop], value[start:stop], attn.kv_cache, metadata, attn_output[start:stop])
            attn_output = attn_output.view(-1, attn.num_heads * attn.head_size_v)
        else:
            attn_output = attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class OuroDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if dual_chunk_attention_config:
            # vLLM 0.35.0 removed dual chunk attention (get_rope no longer takes it).
            raise NotImplementedError(
                "dual_chunk_attention_config is not supported on vLLM 0.35.0"
            )

        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        self.self_attn = OuroAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        self.mlp = OuroMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm_2 = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        current_ut: int,
        residual: torch.Tensor | None = None,
        exit_state: LoopExitState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            current_ut=current_ut,
            exit_state=exit_state,
        )
        hidden_states = self.input_layernorm_2(hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm_2(hidden_states)

        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "loop_ctl": 0,
    }
)
class OuroModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = OuroDecoderLayer,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        # TODO (@robertgshaw2): see if this can be moved out
        if cache_config.sliding_window is not None and hasattr(
            config, "max_window_layers"
        ):
            assert config.max_window_layers == config.num_hidden_layers, (
                "Sliding window for some but all layers is not supported. "
                "This model uses sliding window but `max_window_layers` = {} "
                "is less than `num_hidden_layers` = {}. Please open an issue "
                "to discuss this feature.".format(
                    config.max_window_layers,
                    config.num_hidden_layers,
                )
            )

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        # Use the provided decoder layer type or default to OuroDecoderLayer
        decoder_layer_type = decoder_layer_type or OuroDecoderLayer
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # The gate reads the full hidden state, which every TP rank holds, so
        # its weight is replicated on every rank (a row-parallel layer would
        # expect an input already split across ranks).
        self.early_exit_gate = ReplicatedLinear(config.hidden_size, 1, bias=True)
        # "early_exit": Ouro's own gate. Its score after loop d decides about
        #               exiting at loop d.
        # "lookahead":  the gate trained for the CDB paper (in the Loop-SGLang
        #               forks of the checkpoints, as model.lookahead_exit_gate).
        #               Its score after loop d decides about exiting at loop
        #               d + 1, so the decision is known one loop early. The
        #               weights are loaded in place of the original gate.
        # "preloop":    the other gate of those forks (model.preloop_exit_gate):
        #               a distribution over exit depths read from the token's
        #               embedding before any loop, so the depth is known up
        #               front (see OuroForCausalLM.preloop_ctl).
        self.exit_gate_type = getattr(config, "exit_gate_type", "early_exit")
        if self.exit_gate_type not in ("early_exit", "lookahead", "preloop"):
            raise ValueError("exit_gate_type must be early_exit, lookahead or preloop")
        if self.exit_gate_type == "preloop":
            self.preloop_exit_gate = ReplicatedLinear(config.hidden_size, getattr(config, "total_ut_steps", 4), bias=True)
        # hf_overrides {"loop_exit_delay": true}: with the original gate, a
        # decision made after loop d takes effect after loop d + 1 (vllm-rlt's
        # "ouro_delayed" mode; Loop-SGLang's default scheduling with the
        # original gate). The token runs one more loop than the gate asked for.
        self.exit_delay = bool(getattr(config, "loop_exit_delay", False))
        if self.exit_delay and self.exit_gate_type == "lookahead":
            raise ValueError("loop_exit_delay is for the early_exit gate only")

        self.total_ut_steps = getattr(self.config, "total_ut_steps", 4)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_ctl: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)

        if loop_ctl is not None:
            return self.forward_with_exit(positions, hidden_states, loop_ctl)

        for current_ut in range(self.total_ut_steps):
            residual = None
            for layer in self.layers[self.start_layer : self.end_layer]:
                hidden_states, residual = layer(
                    positions, hidden_states, current_ut, residual
                )
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def forward_with_exit(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        loop_ctl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All loops are still computed for every token (no compute is saved
        here). What changes is which loop's hidden state becomes the output of
        each token, and which K/V the later loops store for it. The rule is in
        loop_state.py. Returns the output hidden states and each token's exit
        depth.
        """
        threshold, min_loops, max_loops = loop_ctl.unbind(-1)
        num_tokens = hidden_states.shape[0]
        done = torch.zeros(num_tokens, dtype=torch.bool, device=hidden_states.device)
        # Lookahead gate or delayed exit: an exit was asked for at the next loop.
        pending = torch.zeros(num_tokens, dtype=torch.bool, device=hidden_states.device)
        lookahead = self.exit_gate_type == "lookahead"
        remaining = torch.ones_like(threshold)
        depth = torch.zeros_like(threshold)
        output = torch.zeros_like(hidden_states)
        exit_state = LoopExitState(done, len(self.layers))

        for current_ut in range(self.total_ut_steps):
            residual = None
            for layer in self.layers[self.start_layer : self.end_layer]:
                hidden_states, residual = layer(
                    positions, hidden_states, current_ut, residual, exit_state
                )
            hidden_states, _ = self.norm(hidden_states, residual)

            gate, _ = self.early_exit_gate(hidden_states)
            remaining = remaining * (1.0 - torch.sigmoid(gate.squeeze(-1).float()))
            loops_done = current_ut + 1
            reached = (threshold < 1.0) & (1.0 - remaining >= threshold)
            if lookahead:
                by_gate = pending
                pending = reached & (min_loops <= loops_done + 1)
            elif self.exit_delay:
                by_gate = pending
                pending = reached & (min_loops <= loops_done)
            else:
                by_gate = reached & (min_loops <= loops_done)
            exit_now = ~done & ((max_loops <= loops_done) | by_gate)
            output = torch.where(exit_now.unsqueeze(-1), hidden_states, output)
            depth = torch.where(exit_now, float(loops_done), depth)
            done = done | exit_now
            exit_state.done = done

        return output, depth

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            # Gates that only the Loop-SGLang forks of the checkpoints carry.
            if "preloop_exit_gate" in name and self.exit_gate_type != "preloop":
                continue
            if "lookahead_exit_gate" in name:
                if self.exit_gate_type != "lookahead":
                    continue
                name = name.replace("lookahead_exit_gate", "early_exit_gate")
            elif "early_exit_gate" in name and self.exit_gate_type == "lookahead":
                continue
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                # Loading kv cache quantization scales
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name.endswith("scale"):
                    # Remapping the name of FP8 kv-scale.
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Remapping the name of FP8 kv-scale.
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class OuroForCausalLM(nn.Module, SupportsLoRA):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config

        self.quant_config = quant_config
        self.model = OuroModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Loop control (per-token early exit, per-request loop limits) is off
        # unless the engine is started with hf_overrides {"loop_control": true}.
        self.loop_control = bool(getattr(config, "loop_control", False))
        self.loop_count = self.model.total_ut_steps
        # For LoopedModelState: the gate can never reach a threshold of 2; a
        # request without settings uses threshold 1.0 (no early exit) and at
        # least 2 loops, as in vllm-rlt.
        self.loop_exit_spec = {
            "no_exit": 2.0,
            "default_threshold": 1.0,
            "default_min_loops": 2,
            "threshold_range": (0.0, 1.0),
            "gate_active": lambda threshold: threshold < 1.0,
        }
        # Exit depth of every token of the last step; read by LoopedModelState.
        self.last_exit_depth: torch.Tensor | None = None
        # hf_overrides {"loop_compact": true}: run the loops one at a time and
        # drop tokens that have exited from the later loops, so early exit
        # saves compute (see forward_compact). Eager mode only for now.
        self.loop_compact = bool(getattr(config, "loop_compact", False))
        self.loop_state = None  # set by LoopedModelState
        # Number of tokens computed in each loop of the last step.
        self.last_loop_rows: list[int] = []
        # hf_overrides {"loop_graphs": true} (with loop_compact): steps made of
        # one-token requests run every loop as a CUDA graph (see
        # LoopedModelState.run_graph_step and loop_graph_run below).
        self.loop_graphs = bool(getattr(config, "loop_graphs", False))
        # hf_overrides {"loop_wavefront": true}: wavefront chunked prefill (see
        # LoopedModelState.run_wavefront_step).
        self.loop_wavefront = bool(getattr(config, "loop_wavefront", False))
        # hf_overrides {"loop_relay": true}: the calls of this card also hold loops of long requests that two
        # cards compute together (see relay_rounds.py).
        self.loop_relay = bool(getattr(config, "loop_relay", False))
        # "per_loop", "shared" or "folded" (see OuroAttention).
        self.loop_kv_layout = getattr(config, "loop_kv_layout", "per_loop")
        if self.loop_kv_layout == "folded" and not self.loop_compact:
            raise ValueError("loop_kv_layout=folded needs loop_compact=true")
        # hf_overrides {"loop_exit_mode": "masked"} (with loop_relay): a step still runs one loop per call, but
        # a row that has exited stays in the batch and the exit is applied inside the call, as in
        # OuroModel.forward. The host reads no exit flags back, so the calls of a step are launched without
        # waiting for the GPU. Early exit then saves no compute; the outputs are the same as with "compact"
        # (the default: exited rows are dropped from the later calls).
        self.loop_masked = getattr(config, "loop_exit_mode", "compact") == "masked"
        if getattr(config, "loop_exit_mode", "compact") not in ("compact", "masked"):
            raise ValueError("loop_exit_mode must be compact or masked")
        # hf_overrides {"loop_shrink_rows": N, "loop_shrink_after": k} (with loop_exit_mode=masked): in a step
        # with at least N own decode rows and nothing else in it, the host reads the exit flags once, after
        # loop k, and only the rows that go on run the remaining loops. 0: never (exited rows stay in the batch).
        # hf_overrides {"loop_skip_exited_kv": false}: a row that has exited goes on reading its K/V history in the calls it
        # stays in the batch for (the default until 2026-12-17). See LoopedModelState.skip_exited.
        self.loop_skip_exited_kv = bool(getattr(config, "loop_skip_exited_kv", self.loop_masked))
        self.loop_shrink_rows = int(getattr(config, "loop_shrink_rows", 0))
        self.loop_shrink_after = int(getattr(config, "loop_shrink_after", 3))
        if self.loop_shrink_rows and not (self.loop_masked and 1 <= self.loop_shrink_after < getattr(config, "total_ut_steps", 4)):
            raise ValueError("loop_shrink_rows needs loop_exit_mode=masked and 1 <= loop_shrink_after < total_ut_steps")
        if self.loop_masked and not (self.loop_relay and self.loop_kv_layout == "folded"):
            raise ValueError("loop_exit_mode=masked needs loop_relay=true and loop_kv_layout=folded")

    def get_model_state_cls(self):
        if self.loop_control:
            from .loop_state import LoopedModelState

            return LoopedModelState
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        return DefaultModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def loop_graph_state(self, num_rows: int, device) -> dict[str, torch.Tensor]:
        """Static per-row buffers the per-loop CUDA graphs read and update."""
        dtype = next(self.parameters()).dtype
        state = {
            "hidden": torch.zeros(num_rows, self.config.hidden_size, dtype=dtype, device=device),
            "remaining": torch.ones(num_rows, dtype=torch.float32, device=device),
            "pending": torch.zeros(num_rows, dtype=torch.bool, device=device),
            "depth": torch.zeros(num_rows, dtype=torch.float32, device=device),  # loops done so far
        }
        if self.loop_masked:
            # Exits applied inside the call: has the row exited, the hidden state at its exit loop, that loop.
            state["done"] = torch.zeros(num_rows, dtype=torch.bool, device=device)
            state["out"] = torch.zeros(num_rows, self.config.hidden_size, dtype=dtype, device=device)
            state["exit_depth"] = torch.zeros(num_rows, dtype=torch.float32, device=device)
        return state

    def loop_graph_begin(self, state, rows, hidden: torch.Tensor) -> None:
        """The given buffer rows (a slice or an index tensor) start a new token
        from its embedding."""
        state["hidden"][rows] = hidden
        state["remaining"][rows] = 1.0
        state["pending"][rows] = False
        state["depth"][rows] = 0.0
        if "done" in state:
            state["done"][rows] = False
            state["exit_depth"][rows] = 0.0

    def loop_graph_output(self, state, rows) -> torch.Tensor:
        """The hidden state the LM head reads, for the given buffer rows."""
        return state["hidden"][rows]

    def loop_graph_kv(self):
        """[layer][loop] -> the Attention module holding that loop's KV of the
        layer (one module per layer with the folded layout; with
        first_then_shared the later loops name the same module); None when
        all loops share one KV."""
        layers = self.model.layers[self.model.start_layer : self.model.end_layer]
        if layers[0].self_attn.shared_kv:
            return None
        if layers[0].self_attn.folded_kv:
            return [list(layer.self_attn.attn) for layer in layers]
        return [[layer.self_attn.attn[m] for m in layer.self_attn.kv_module_of_loop] for layer in layers]

    def loop_graph_run(self, current_ut, n, state, positions, ctl, exit_out, kv_stage) -> None:
        """One loop on the first n rows of the static buffers, the same
        arithmetic as one iteration of forward_compact. Captured as a CUDA
        graph for every (loop, n), so nothing here may depend on the data:
        the state is updated in place, the exit decisions go to exit_out and
        each layer's K/V to kv_stage (None with a shared KV). How many loops a
        row has done is read from the state, not from current_ut, which only
        selects the KV module: with one KV module per layer the same graph
        serves every loop."""
        model = self.model
        layers = model.layers[model.start_layer : model.end_layer]
        recorder = LoopExitState(None, len(model.layers))
        hidden = state["hidden"][:n]
        residual = None
        for layer in layers:
            hidden, residual = layer(positions[:n], hidden, current_ut, residual, recorder)
        hidden, _ = model.norm(hidden, residual)

        threshold, min_loops, max_loops = ctl[:n].unbind(-1)
        gate, _ = model.early_exit_gate(hidden)
        left = state["remaining"][:n] * (1.0 - torch.sigmoid(gate.squeeze(-1).float()))
        loops_done = state["depth"][:n] + 1.0
        reached = (threshold < 1.0) & (1.0 - left >= threshold)
        pending = state["pending"][:n]
        if model.exit_gate_type == "lookahead":
            exit_out[:n].copy_((max_loops <= loops_done) | pending)
            pending.copy_(reached & (min_loops <= loops_done + 1))
        elif model.exit_delay:
            exit_out[:n].copy_((max_loops <= loops_done) | pending)
            pending.copy_(reached & (min_loops <= loops_done))
        else:
            exit_out[:n].copy_((max_loops <= loops_done) | (reached & (min_loops <= loops_done)))
        state["remaining"][:n].copy_(left)
        state["depth"][:n].copy_(loops_done)
        state["hidden"][:n].copy_(hidden)
        if kv_stage is not None:
            for layer, (key_stage, value_stage) in zip(layers, kv_stage):
                key, value = recorder.kv[layer.self_attn.layer_idx]
                key_stage[:n].copy_(key)
                value_stage[:n].copy_(value)

    def apply_exits(self, n, hidden, state, ctl) -> None:
        """What OuroModel.forward does after a loop, for the first n buffer rows: `hidden` is their output of
        the loop just run. A row that exits now keeps that output in state["out"]."""
        model = self.model
        threshold, min_loops, max_loops = ctl[:n].unbind(-1)
        done = state["done"][:n]
        gate, _ = model.early_exit_gate(hidden)
        left = state["remaining"][:n] * (1.0 - torch.sigmoid(gate.squeeze(-1).float()))
        loops_done = state["depth"][:n] + 1.0
        reached = (threshold < 1.0) & (1.0 - left >= threshold)
        pending = state["pending"][:n]
        if model.exit_gate_type == "lookahead":
            by_gate = pending.clone()
            pending.copy_(reached & (min_loops <= loops_done + 1))
        elif model.exit_delay:
            by_gate = pending.clone()
            pending.copy_(reached & (min_loops <= loops_done))
        else:
            by_gate = reached & (min_loops <= loops_done)
        exit_now = ~done & ((max_loops <= loops_done) | by_gate)
        state["out"][:n].copy_(torch.where(exit_now.unsqueeze(-1), hidden, state["out"][:n]))
        state["exit_depth"][:n].copy_(torch.where(exit_now, loops_done, state["exit_depth"][:n]))
        done.copy_(done | exit_now)
        state["remaining"][:n].copy_(left)
        state["depth"][:n].copy_(loops_done)
        state["hidden"][:n].copy_(hidden)

    def loop_run_masked(self, n, hidden, state, positions, ctl, later_slots, pieces=(), slots=None):
        """One loop for all rows of `hidden`, with the exits applied inside the call. The first n rows are the
        unit's own one-token rows (first n rows of the buffers in `state`); rows behind them (prompt chunks,
        guests) never exit. A row that exited in an earlier call stays in the batch with its output frozen.

        What the later loops must find as the K/V of a token that exited is the K/V of its exit loop. So in a
        call in which a row may exit, every layer writes the K/V of the first n rows also into the KV of the
        loops still to come: later_slots, one tensor of write slots per such loop. A row that goes on
        overwrites them when it runs those loops; a row that has exited writes nothing any more (the caller
        gives it PAD_SLOT_ID). Nothing is copied aside and nothing is read back by the host."""
        model = self.model
        recorder = LoopExitState(None, len(model.layers))
        recorder.later_slots = later_slots
        recorder.pieces, recorder.slots = pieces, slots      # rows in co-read groups: see coread.py
        residual = None
        for layer in model.layers[model.start_layer : model.end_layer]:
            hidden, residual = layer(positions, hidden, 0, residual, recorder)
        hidden, _ = model.norm(hidden, residual)
        if n:
            self.apply_exits(n, hidden[:n], state, ctl)
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_ctl: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if loop_ctl is None:
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        state = self.loop_state
        if state.ubatching:
            # vLLM's dual batch overlap: this call is one microbatch of the step
            # (or the whole step, at offset 0, when vLLM did not split it). vLLM
            # hands each microbatch its own ids and positions, but loop_ctl
            # still has the rows of the whole step.
            offset = dbo_current_ubatch_token_offset()
            loop_ctl = loop_ctl[offset : offset + positions.shape[-1]]
        if self.model.exit_gate_type == "preloop":
            loop_ctl = self.preloop_ctl(input_ids, inputs_embeds, loop_ctl)
        if self.loop_compact:
            return self.forward_compact(input_ids, positions, inputs_embeds, loop_ctl)
        hidden_states, depth = self.model(input_ids, positions, intermediate_tensors, inputs_embeds, loop_ctl)
        if state.ubatching and state.trace_path:
            # The microbatches run in threads of their own: each records its rows.
            state.step_depth[offset : offset + depth.shape[0]] = depth
            depth = state.step_depth
        self.last_exit_depth = depth
        return hidden_states

    def preloop_ctl(self, input_ids, inputs_embeds, loop_ctl):
        """The preloop gate (exit_gate_type "preloop"): every token whose
        request sets an exit threshold runs exactly the first depth at which
        the cumulative probability of the gate's distribution over depths
        reaches the threshold (the last depth if none does), kept within the
        request's min_loops and max_loops. That is the rule of the CDB paper's
        engine (exit_policy.py, select_preloop_steps); the HF code of these
        forks also keeps at least 2 loops, which is Ouro's default min_loops
        here. The gate reads the token's embedding. Returned as the token's
        max_loops, with the per-loop gate turned off."""
        model = self.model
        embeds = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids.clamp(min=0))
        logits, _ = model.preloop_exit_gate(embeds)
        cdf = torch.softmax(logits.float(), dim=-1).cumsum(dim=-1)
        threshold, min_loops, max_loops = loop_ctl.unbind(-1)
        reached = cdf >= threshold.unsqueeze(-1)
        last = torch.full_like(threshold, cdf.shape[-1] - 1)
        steps = torch.where(reached.any(dim=-1), reached.float().argmax(dim=-1).float(), last)
        depth = torch.minimum(torch.maximum(steps + 1, min_loops), max_loops)
        active = threshold < 1.0
        ctl = loop_ctl.clone()
        ctl[:, 0] = torch.where(active, torch.full_like(threshold, 2.0), threshold)
        ctl[:, 1] = torch.where(active, torch.minimum(min_loops, depth), min_loops)
        ctl[:, 2] = torch.where(active, depth, max_loops)
        return ctl

    def forward_compact(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        loop_ctl: torch.Tensor,
    ) -> torch.Tensor:
        """Per-loop execution without refill. Same result as
        OuroModel.forward_with_exit, but a token that has exited is not
        computed in the later loops:

        - after each loop the exit decisions are read back to the host and the
          exited tokens are removed from the batch;
        - the attention metadata is rebuilt for the tokens that remain;
        - with one KV per loop, the K/V of the exit loop is written into the
          KV of the later loops at the moment a token exits (what the later
          loops would have stored for it).

        Every decode request still advances by one token per engine step; the
        step ends when its last token has exited.
        """
        model = self.model
        wanted = None  # rows to compute; None: all
        if input_ids is not None and self.loop_state.spec_drafts:
            # vLLM fills the rows of proposals it has none for with -1; whatever
            # they compute is rejected, but the id must be a valid one.
            input_ids = input_ids.clamp(min=0)
        hidden = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
        num_tokens = hidden.shape[0]
        if self.loop_state.guests is not None and self.loop_state.step_req_id is not None and self.loop_state.attn_args is not None:
            # Round relay: the step's calls also hold the guests of this card.
            from .relay_rounds import relay_step

            output, self.last_exit_depth, self.last_loop_rows = relay_step(self.loop_state, hidden, positions, loop_ctl)
            self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True)
            return output
        if self.loop_state.wavefront and self.loop_state.step_has_prompt():
            # Wavefront chunked prefill: a step with a prompt chunk in it.
            output, self.last_exit_depth, self.last_loop_rows, graph_calls = self.loop_state.run_wavefront_step(
                hidden, positions, loop_ctl
            )
            self.loop_state.log_loop_rows(self.last_loop_rows, graph_calls=graph_calls)
            return output
        if self.loop_state.spec_pipeline or self.loop_state.spec_refill or self.loop_state.spec_chain:
            if self.loop_state.graph_step_ok(num_tokens):
                if self.loop_state.spec_chain:
                    output, self.last_exit_depth, self.last_loop_rows, ticks, counts = self.loop_state.run_chain_step(
                        input_ids, positions
                    )
                    self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True, ticks=max(ticks), req_ticks=ticks, chain=counts)
                    return output
                if self.loop_state.spec_refill:
                    output, self.last_exit_depth, self.last_loop_rows = self.loop_state.run_refill_step(
                        positions, loop_ctl
                    )
                    self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True)
                    return output
                output, self.last_exit_depth, self.last_loop_rows, ticks = self.loop_state.run_pipeline_step(
                    input_ids, positions
                )
                self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True, ticks=ticks)
                return output
            # A step with a prompt chunk in it runs below, without the rows vLLM
            # added for proposals: their positions belong to the tokens in flight.
            wanted = self.loop_state.pipeline_mask_rows()
        elif self.loop_state.graph_step_ok(num_tokens):
            # Self-speculation: rows whose token was proposed by the draft
            # passes continue from the state those passes reached.
            kept = self.loop_state.spec_lookup(input_ids, positions)

            def fill_state(state, n):
                self.loop_graph_begin(state, slice(0, n), hidden)
                if kept is not None:
                    rows, slot, passes, _ = kept
                    for name, buffer in state.items():
                        buffer[rows] = self.loop_state.spec_state[name][slot, passes]

            start = None if kept is None else kept[3] * self.loop_state.spec_loops
            output, self.last_exit_depth, self.last_loop_rows = self.loop_state.run_graph_step(
                positions, loop_ctl, fill_state, self.loop_graph_output, start
            )
            kept_rows = 0 if kept is None else int(kept[3].sum())
            self.loop_state.log_loop_rows(self.last_loop_rows, on_graphs=True, kept_rows=kept_rows)
            return output

        threshold, min_loops, max_loops = loop_ctl.unbind(-1)
        layers = model.layers[model.start_layer : model.end_layer]
        total_loops = model.total_ut_steps
        lookahead = model.exit_gate_type == "lookahead"
        shared_kv = layers[0].self_attn.shared_kv
        folded_kv = layers[0].self_attn.folded_kv

        active = torch.arange(num_tokens, device=hidden.device)  # tokens still looping
        remaining = torch.ones_like(threshold)
        pending = torch.zeros(num_tokens, dtype=torch.bool, device=hidden.device)
        depth = torch.zeros_like(threshold)
        output = torch.zeros_like(hidden)
        self.last_loop_rows = []
        if wanted is not None:
            active, hidden = wanted, hidden[wanted]

        context = get_forward_context()
        full_metadata, full_slots = context.attn_metadata, context.slot_mapping
        try:
            if wanted is not None and not folded_kv and full_metadata is not None and active.numel():
                # Only some rows of the step are computed (refill with the shared
                # layout): the metadata vLLM built for all rows does not fit them.
                context.attn_metadata, context.slot_mapping = self.loop_state.loop_attn(active, 0)
            for current_ut in range(total_loops if active.numel() else 0):
                self.last_loop_rows.append(int(active.numel()))
                if folded_kv and full_metadata is not None:
                    # The loop is an offset in the block tables: new metadata for every loop.
                    context.attn_metadata, context.slot_mapping = self.loop_state.loop_attn(active, current_ut)
                recorder = LoopExitState(None, len(model.layers))
                active_positions = positions[active]
                residual = None
                for layer in layers:
                    hidden, residual = layer(active_positions, hidden, current_ut, residual, recorder)
                hidden, _ = model.norm(hidden, residual)

                gate, _ = model.early_exit_gate(hidden)
                left = remaining[active] * (1.0 - torch.sigmoid(gate.squeeze(-1).float()))
                remaining[active] = left
                loops_done = current_ut + 1
                reached = (threshold[active] < 1.0) & (1.0 - left >= threshold[active])
                if lookahead:
                    by_gate = pending[active]
                    pending[active] = reached & (min_loops[active] <= loops_done + 1)
                elif model.exit_delay:
                    by_gate = pending[active]
                    pending[active] = reached & (min_loops[active] <= loops_done)
                else:
                    by_gate = reached & (min_loops[active] <= loops_done)
                exit_now = (max_loops[active] <= loops_done) | by_gate
                exit_rows = exit_now.nonzero().squeeze(-1)  # host waits for the GPU here
                if exit_rows.numel() == 0:
                    continue

                exit_tokens = active[exit_rows]
                output[exit_tokens] = hidden[exit_rows]
                depth[exit_tokens] = float(loops_done)
                if not shared_kv:
                    for layer in layers:
                        attention = layer.self_attn
                        key, value = recorder.kv[attention.layer_idx]
                        key, value = key[exit_rows], value[exit_rows]
                        written = {attention.kv_module_of_loop[loops_done - 1]}  # the exit loop's KV holds it already
                        for later_ut in range(loops_done, total_loops):
                            module = attention.kv_module_of_loop[later_ut]
                            if not folded_kv:
                                if module in written:
                                    continue
                                written.add(module)
                            later = attention.attn[module]
                            later.impl.do_kv_cache_update(
                                later,
                                key.view(-1, later.num_kv_heads, later.head_size),
                                value.view(-1, later.num_kv_heads, later.head_size_v),
                                later.kv_cache,
                                self.loop_state.fold_slots(full_slots[later.layer_name][exit_tokens], later_ut),
                            )
                keep = ~exit_now
                active = active[keep]
                hidden = hidden[keep]
                if active.numel() == 0:
                    break
                if not folded_kv:
                    context.attn_metadata, context.slot_mapping = self.loop_state.loop_attn(active, 0)
        finally:
            context.attn_metadata, context.slot_mapping = full_metadata, full_slots

        self.last_exit_depth = depth
        self.loop_state.log_loop_rows(self.last_loop_rows)
        return output

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # vLLM 0.34: AutoWeightsLoader no longer takes skip_prefixes; tied
        # weights are skipped automatically (Ouro-1.4B does not tie them).
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
