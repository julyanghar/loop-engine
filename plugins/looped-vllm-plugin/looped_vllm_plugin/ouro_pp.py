# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# Adapted from ouro.py in this package (which is adapted from vLLM's qwen2.py).
"""Ouro 的流水并行（PP）版本，架构名 OuroPPForCausalLM（11/29 第五猜想加：长请求池要拿“固定 PP”当对手）。

为什么另写一个文件、另起一个架构名：本插件是 vllm-0.34 环境里的可编辑安装，ouro.py 的 OuroForCausalLM 别的任务都在用，不能动。
用的时候通过 hf_overrides={"architectures": ["OuroPPForCausalLM"]} 切到这里，不传就还是原来的类。

原来的类为什么跑不了 PP：OuroModel.forward 先按轮（4 轮）、再按 self.layers[start_layer:end_layer] 循环，开 PP 时每轮只走本卡那几层，
算出来的东西不对；类也没声明 SupportsPP。

这里的切法：把 4 轮 × 24 层看成 96 个虚拟层，虚拟层号 v = 轮号 ut × 24 + 层号 l，用 vLLM 的 get_pp_indices(96, pp_rank, pp_size) 分段。
  - PP=2 每段两轮、PP=4 每段一轮，段边界都在轮边界上。每轮最后一层之后做一次 norm，下一轮从 residual=None 开始，
    所以两段交接只传 hidden_states（IntermediateTensors 里只有这一个键）。段边界不在轮边界上（例如 PP=3）时直接报错，不支持。
  - 每张卡都建 24 个物理层、权重全放（每一轮都要用全部 24 层，Ouro-1.4B 约 2.8 GB），但只为本段那几轮建 Attention，
    所以每张卡只给自己那几轮分 KV（Attention 的名字和原来一样是 model.layers.{ut*24+l}.self_attn.attn）。
  - embedding 只在第一段建，lm_head 只在最后一段建；norm 每轮末尾都要用，每段都建。
  - pp_size == 1 时建出来的模块、名字和 forward 的运算顺序都和 OuroForCausalLM 一样，输出应逐位相同（数值验收：
    ~/tmp/fifth-problem-check/normal/ouropp-check-num*）。

12/11 加（第五猜想“混合负载下固定 PP 对按轮 PP”第 1 步）：段边界允许落在一轮的中间，用来做按层切的固定 PP。
  - 例：PP=8 每段 12 个虚拟层，也就是半轮；配合插件的 OURO_PP_DEVICE_MAP=0,1,0,1,0,1,0,1（见 devmap.py），
    第 1、3、5、7 段在卡 A（只用第 0–11 层），第 2、4、6、8 段在卡 B（只用第 12–23 层），就是“每张卡负责特定的层”。
  - 只要有一个段边界落在一轮中间，所有段之间都传 hidden_states 和 residual 两个张量（vLLM 里普通模型的 PP 也是这样传）；
    边界都在轮边界上时（PP=1、2、4）照旧只传 hidden_states，行为和 12/11 之前完全一样。
  - 本段用不到的物理层不建（换成 PPMissingLayer，权重也不加载）。段覆盖整轮时 24 层都用得到，和之前一样。
"""

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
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
from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from looped_vllm_plugin.ouro import OuroMLP   # MLP 和原来完全一样，直接用


class OuroPPAttention(nn.Module):
    """同 ouro.py 的 OuroAttention，只多两个参数 start_v、end_v：本段负责的虚拟层 [start_v, end_v)。
    第 ut 轮的 Attention 只在 start_v <= ut*24+l < end_v 时建（建了才会注册进 vLLM、才会分 KV），不在本段的轮放一个空的 PPMissingLayer。"""

    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        start_v: int,
        end_v: int,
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
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = dual_chunk_attention_config

        total_ut_steps = getattr(config, "total_ut_steps", 4)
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
        self.attn = nn.ModuleList()
        base_layer_idx = extract_layer_index(prefix)
        for ut_step in range(total_ut_steps):
            unique_layer_idx = ut_step * total_layers + base_layer_idx
            if not (start_v <= unique_layer_idx < end_v):
                self.attn.append(PPMissingLayer())   # 这一轮不在本段：不建 Attention，本卡也就不存这一轮的 KV
                continue
            unique_prefix = prefix.replace(
                f"layers.{base_layer_idx}", f"layers.{unique_layer_idx}"
            )
            self.attn.append(
                Attention(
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
                )
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        current_ut: int,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[current_ut](q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class OuroPPDecoderLayer(nn.Module):
    """同 ouro.py 的 OuroDecoderLayer，只是注意力换成 OuroPPAttention（多传 start_v、end_v）。"""

    def __init__(
        self,
        config: PretrainedConfig,
        start_v: int,
        end_v: int,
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

        self.self_attn = OuroPPAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            start_v=start_v,
            end_v=end_v,
            max_position=config.max_position_embeddings,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions, hidden_states=hidden_states, current_ut=current_ut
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
    }
)
class OuroPPModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        assert cache_config.sliding_window is None, "Ouro 不用滑动窗口"

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.num_layers = config.num_hidden_layers                    # 24 个物理层
        self.total_ut_steps = getattr(config, "total_ut_steps", 4)    # 4 轮

        # 按 96 个虚拟层分段；本段负责虚拟层 [start_v, end_v)
        pp = get_pp_group()
        n_virtual = self.num_layers * self.total_ut_steps
        self.start_v, self.end_v = get_pp_indices(n_virtual, pp.rank_in_group, pp.world_size)
        # 12/11：有段边界落在一轮中间时，段之间要多传 residual（所有段统一，IntermediateTensors 的键要一致）
        bounds = [get_pp_indices(n_virtual, r, pp.world_size)[0] for r in range(1, pp.world_size)]
        self.pass_residual = any(b % self.num_layers != 0 for b in bounds)
        used_layers = {v % self.num_layers for v in range(self.start_v, self.end_v)}
        self.is_first_rank = pp.is_first_rank
        self.is_last_rank = pp.is_last_rank

        if self.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # 本段用得到的物理层才建（段覆盖整轮时 24 层都建）；不用 make_layers：它按 24 层切段，和按轮切对不上
        self.layers = nn.ModuleList(
            [
                OuroPPDecoderLayer(
                    config=config,
                    start_v=self.start_v,
                    end_v=self.end_v,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{l}",
                )
                if l in used_layers
                else PPMissingLayer()
                for l in range(self.num_layers)
            ]
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"] if self.pass_residual else ["hidden_states"],
            config.hidden_size,
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 原来的类也有这个门（forward 里不用）；留着是为了权重文件里的 early_exit_gate.* 有地方装
        self.early_exit_gate = RowParallelLinear(config.hidden_size, 1, bias=True)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        # 按虚拟层号走：每轮第一层从 residual=None 开始，每轮最后一层之后做 norm（和原来的“外层轮、内层 24 层”同一个顺序）
        residual = None
        if not self.is_first_rank and self.start_v % self.num_layers != 0:
            residual = intermediate_tensors["residual"]   # 12/11：本段从一轮中间开始，接上一段的 residual
        for v in range(self.start_v, self.end_v):
            current_ut, l = divmod(v, self.num_layers)
            if l == 0:
                residual = None
            hidden_states, residual = self.layers[l](
                positions, hidden_states, current_ut, residual
            )
            if l == self.num_layers - 1:
                hidden_states, _ = self.norm(hidden_states, residual)

        if not self.is_last_rank:
            if self.pass_residual:
                # 本段在轮末结束时下一段用不到 residual（下一轮从 residual=None 开始），传一个全零的，只是为了键一致。
                # 不能传轮末 norm 之前的 residual：torch.compile 把它交给了原地运算的 fused_add_rms_norm，之后不许再用。
                if self.end_v % self.num_layers != 0:
                    res_out = residual
                else:
                    res_out = torch.zeros_like(hidden_states)
                return IntermediateTensors({"hidden_states": hidden_states, "residual": res_out})
            return IntermediateTensors({"hidden_states": hidden_states})
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # 同 OuroModel.load_weights，只多了“本段没有的参数（第一段以外的 embed_tokens）跳过”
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
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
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
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name.endswith("scale"):
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class OuroPPForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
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

        # 三段以上的 PP 要求开着异步调度（vLLM 的默认）。vLLM 0.35.0 的 PP 把最后一段采样出的 token 晚 pp_size 步才交给
        # 前面几段（v1/worker/gpu/pp_utils.py 的 PPHandler），按这个节拍排同一条请求的代码只在异步调度的调度器里
        # （v1/core/sched/async_scheduler.py 的 decode_stagger）。关着异步调度时，单独在跑的一条请求每 2 步 decode 一次：
        # 两段时正好对上，三段以上前面几段拿到的是旧 token，输出悄悄算错（12/13 实测，见 README）。
        if vllm_config.parallel_config.pipeline_parallel_size > 2 and not vllm_config.scheduler_config.async_scheduling:
            raise NotImplementedError(
                "pipeline_parallel_size > 2 needs async scheduling (vLLM's default): with async_scheduling=False "
                "vLLM 0.35.0 feeds stale tokens to a request that runs alone, and its output is silently wrong"
            )

        # 轮数控制、按轮执行、别的 KV 布局、跨轮次分块 prefill 只在 OuroForCausalLM 里实现。
        # 这里不拦的话，这些 hf_overrides 会被悄悄忽略：每个 token 跑满轮数，请求带的退出设置不起作用。
        ignored = [
            key
            for key in ("loop_control", "loop_compact", "loop_graphs", "loop_wavefront", "loop_exit_delay")
            if getattr(config, key, False)
        ]
        if getattr(config, "loop_kv_layout", "per_loop") != "per_loop":
            ignored.append("loop_kv_layout")
        if ignored:
            raise NotImplementedError(
                f"OuroPPForCausalLM does not support {', '.join(ignored)}: "
                "every token runs all loops and per-request exit settings would be ignored"
            )

        self.config = config
        self.quant_config = quant_config
        self.model = OuroPPModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                # 共享词表时最后一段也要有 embed_tokens；Ouro-1.4B 不共享，没实现
                assert get_pp_group().is_first_rank, "tie_word_embeddings + PP>1 没实现"
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # 同 OuroForCausalLM：AutoWeightsLoader 遇到 PPMissingLayer（非最后一段的 lm_head）会跳过
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
