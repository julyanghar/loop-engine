"""Huginn with pipeline parallelism (PP), architecture name HuginnPPForCausalLM.

Selected with hf_overrides={"architectures": ["HuginnPPForCausalLM"]}; without it the
model is the single-stage HuginnForCausalLM in huginn.py, unchanged.

Why a second class: HuginnForCausalLM builds every block on every GPU and has no
SupportsPP, so vLLM refuses pipeline_parallel_size > 1. Same approach as
OuroPPForCausalLM (ouro_pp.py): the stages are cut at round boundaries.

How the model is cut (R = mean_recurrence, 32 in the released config):
  - The R core rounds are split with vLLM's get_pp_indices(R, rank, size); with PP=2
    stage 0 runs rounds 0-15 and stage 1 runs rounds 16-31.
  - Stage 0 also runs the embedding, the 2 prelude blocks and the initial state; the
    last stage also runs ln_f, the 2 coda blocks, ln_f again and lm_head.
  - Every stage holds the 4 core blocks and the adapter (every round uses all of
    them), but builds the Attention modules (so allocates KV) only for its own rounds;
    prelude and coda Attention live only on the first and last stage.
  - Between stages two tensors are passed: the state x ("hidden_states") and the
    prelude output e ("inject"), which every round reads.
  - pp_size == 1 builds the same modules, KV layer names and arithmetic as
    HuginnForCausalLM's plain path (no loop control).

Not supported here: loop control (early exit, per-request rounds), the per-loop
execution and its CUDA graphs. Starting with hf_overrides {"loop_control": true}
raises.
"""

import math
from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
)
from vllm.sequence import IntermediateTensors

from .huginn import HuginnBlock, HuginnRMSNorm


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class HuginnPPModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        self.config = config

        self.num_steps = int(config.mean_recurrence)
        self.init_scale = float(getattr(config, "init_scale", 1.0))
        self.emb_scale = math.sqrt(config.n_embd)
        self.init_std = math.sqrt(2 / (5 * config.n_embd))

        n_pre = config.n_layers_in_prelude
        n_core = config.n_layers_in_recurrent_block
        n_coda = config.n_layers_in_coda
        R = self.num_steps

        pp = get_pp_group()
        self.is_first_rank = pp.is_first_rank
        self.is_last_rank = pp.is_last_rank
        # this stage runs rounds [start_round, end_round)
        self.start_round, self.end_round = get_pp_indices(R, pp.rank_in_group, pp.world_size)

        if self.is_first_rank:
            self.wte = nn.Embedding(config.padded_vocab_size, config.n_embd)
            self.prelude = nn.ModuleList(HuginnBlock(config, cache_config, [i]) for i in range(n_pre))
        else:
            self.wte = PPMissingLayer()
            self.prelude = nn.ModuleList(PPMissingLayer() for _ in range(n_pre))
        self.adapter = nn.Linear(config.n_embd * 2, config.n_embd, bias=False)
        # core block j in round r uses KV layer n_pre + r * n_core + j, as in huginn.py;
        # rounds of other stages get no Attention module here (None -> PPMissingLayer)
        self.core_block = nn.ModuleList(
            HuginnBlock(
                config,
                cache_config,
                [
                    n_pre + r * n_core + j if self.start_round <= r < self.end_round else None
                    for r in range(R)
                ],
            )
            for j in range(n_core)
        )
        if self.is_last_rank:
            self.coda = nn.ModuleList(
                HuginnBlock(config, cache_config, [n_pre + R * n_core + i]) for i in range(n_coda)
            )
        else:
            self.coda = nn.ModuleList(PPMissingLayer() for _ in range(n_coda))
        self.ln_f = HuginnRMSNorm(config.n_embd, config.norm_eps)

        # RoPE table, same as HuginnModel
        head_dim = config.n_embd // config.n_heads
        inv_freq = 1.0 / (
            config.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        freqs = torch.outer(torch.arange(config.block_size, dtype=torch.float32), inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs), persistent=False)

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "inject"], config.n_embd
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.wte(input_ids)

    def initial_state(self, e: torch.Tensor) -> torch.Tensor:
        # same as HuginnModel.initial_state
        if self.init_scale == 0:
            return torch.zeros_like(e)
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
    ) -> torch.Tensor | IntermediateTensors:
        cos = self.rope_cos[positions].unsqueeze(1)
        sin = self.rope_sin[positions].unsqueeze(1)

        if self.is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            e = inputs_embeds * self.emb_scale
            for block in self.prelude:
                e = block(e, cos, sin, 0)
            x = self.initial_state(e)
        else:
            assert intermediate_tensors is not None
            x = intermediate_tensors["hidden_states"]
            e = intermediate_tensors["inject"]

        for r in range(self.start_round, self.end_round):
            x = self.adapter(torch.cat([x, e], dim=-1))
            for block in self.core_block:
                x = block(x, cos, sin, r)

        if not self.is_last_rank:
            return IntermediateTensors({"hidden_states": x, "inject": e})
        x = self.ln_f(x)
        for block in self.coda:
            x = block(x, cos, sin, 0)
        return self.ln_f(x)


class HuginnPPForCausalLM(nn.Module, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        if getattr(config, "loop_control", False):
            raise NotImplementedError("HuginnPPForCausalLM does not support loop_control")
        # 三段以上的 PP 要求开着异步调度（vLLM 的默认）。vLLM 0.35.0 的 PP 把最后一段采样出的 token 晚 pp_size 步才交给
        # 前面几段（v1/worker/gpu/pp_utils.py 的 PPHandler），按这个节拍排同一条请求的代码只在异步调度的调度器里
        # （v1/core/sched/async_scheduler.py 的 decode_stagger）。关着异步调度时，单独在跑的一条请求每 2 步 decode 一次：
        # 两段时正好对上，三段以上前面几段拿到的是旧 token，输出悄悄算错（12/13 实测，见 README）。
        if vllm_config.parallel_config.pipeline_parallel_size > 2 and not vllm_config.scheduler_config.async_scheduling:
            raise NotImplementedError(
                "pipeline_parallel_size > 2 needs async scheduling (vLLM's default): with async_scheduling=False "
                "vLLM 0.35.0 feeds stale tokens to a request that runs alone, and its output is silently wrong"
            )
        self.transformer = HuginnPPModel(vllm_config=vllm_config, prefix="transformer")
        # lm_head.weight is stored separately in the checkpoint (see huginn.py)
        if get_pp_group().is_last_rank:
            self.lm_head = nn.Linear(config.n_embd, config.padded_vocab_size, bias=False)
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = self.transformer.make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.transformer.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.transformer(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Weights of modules this stage does not have (PPMissingLayer) are skipped by
        # AutoWeightsLoader; "freqs_cis" is the HF RoPE table, rebuilt above.
        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["freqs_cis"])
        return loader.load_weights(weights)
