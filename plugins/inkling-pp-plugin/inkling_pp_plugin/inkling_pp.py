# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini 的流水并行（PP）版本，类 Inkling2LoopPPForConditionalGeneration（E11，11/29）。
用法：环境变量 INKLING_PP=1（见 __init__.py：保留原架构名 Inkling2LoopForConditionalGeneration，只把它指到这个类，
这样 vLLM 里按架构名判断的量化方法、tokenizer 模式、breakable CUDA graph 都和原类一样）。

为什么另写：vLLM nightly 的 Inkling2LoopForConditionalGeneration 没实现 SupportsPP，__init__ 里还写死了
assert pipeline_parallel_size == 1。原生代码一行不改，这里继承原类，只换三处：__init__（去掉那个 assert、换成下面的
Inkling2LoopPPModel）、forward（非首段从 IntermediateTensors 接状态）、make_empty_intermediate_tensors。

切法（同 Ouro 的 ouro_pp.py：把各遍展开成虚拟层）：
  原模型一个 token 的前向是 48 次“层次访问”（visit）：前段 6 层（L0–L5）、核心 12 层（L6–L17）走 3 遍、后段 6 层（L18–L23）。
  用 vLLM 的 get_pp_indices(48, pp_rank, pp_size) 按访问次数均分：
    PP=2：第 0 段 = 访问 [0, 24) = 前段 + 第 0 遍 + 第 1 遍的 L6–L11；第 1 段 = [24, 48) = 第 1 遍的 L12–L17 + 第 2 遍 + 后段。
    PP=4：边界在访问 12、24、36，都是某一遍的 L12。
  只支持边界落在“某一遍的 L12”上（L12 是 attention-residual 块的第一层，边界前正好有 3 个块张量），所以只支持 PP=1、2、4。
  两段各自的全局 attention 访问都是 4 次（L5、L11、L17、L23 是全局层），计算量基本均衡。

段间要传的状态（不只是 hidden）：原模型没有单一的残差流，而是 attention-residual 块栈 stack[0..]：
  stack[0] = 嵌入，stack[1] = 前段的部分块（每遍开始都从它重新出发，遍内不改），stack[2] = 本遍 L6–L11 的块；
  inputs = 下一次访问（L12）的 attention 输入（第 0 遍是归一化后的 bf16；第 1、2 遍是还没混消息的 fp32 混合）；
  bank = 上一遍的两个块（第 1、2 遍里每个核心子层都要从它读“上一遍的消息”）。
  所以 IntermediateTensors 里放 6 个张量，每个形状都是 (token 数, 2304)：
    s0、s1、s2（bf16）、inputs（fp32；第 0 遍的边界把 bf16 无损放大成 fp32，接收端再无损缩回 bf16）、bank0、bank1（bf16；第 0 遍的边界没有 bank，传零）。
  一条 2,048 token 的块每步要传 2,048 × (5×2 + 4) × 2304 字节 ≈ 66 MB。
  前段结束时的 prelude_partial 就是 stack[1]、prelude_dests 可以用同一个 attn_res 从 stack[0]、stack[1] 重算（输入相同、核相同，结果逐位相同），不用传。

KV 和卷积状态：每张卡都按原样建全部 24 层（权重整份放，NVFP4 约 18 GB，单卡放得下；load_weights 原样继承），
  但建完以后把本段不跑的 (层, 遍) 的 KV 缓存和卷积状态从 vLLM 的 static_forward_context 里删掉：
  vLLM 只给 static_forward_context 里登记的层分配 KV，所以每张卡只存自己那 24 次访问的 KV（和卷积状态）。
pp_size == 1 时访问顺序、每次访问调用的核都和原类一样，输出应逐位相同（数值验收见 ~/tmp/fifth-problem-check/e11/）。
"""

from collections.abc import Sequence

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.models.inkling2.nvidia import loop as _loop
from vllm.models.inkling2.nvidia.loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModel,
)
from vllm.models.inkling2.nvidia.model import Inkling2LogitsProcessor
from vllm.models.inkling2.nvidia.sconv import conv_metadata
from vllm.models.inkling2.nvidia.vision import Inkling2VisionEncoder
from vllm.models.inkling2.quant_config import Inkling2QuantConfig
from vllm.sequence import IntermediateTensors

logger = init_logger("vllm.inkling_pp_plugin")   # 挂在 vllm 的 logger 下面，日志才会和 vLLM 自己的一起打出来

# 段间张量的名字；"inputs" 是 fp32，其余 bf16，形状都是 (token 数, hidden)
STATE_KEYS = ("s0", "s1", "s2", "inputs", "bank0", "bank1")
NUM_SENT_BLOCKS = 3   # 边界（某一遍的 L12）之前块栈里有 3 个张量：stack[0..2]


def full_visits(config) -> list[tuple[int, int]]:
    """原模型一次前向的 (层号, 遍号) 访问顺序，和 Inkling2LoopModel.forward 里的 visits 一样。"""
    core = config.loop_core_layers
    passes = config.num_loop_passes
    visits = [(i, 0) for i in range(core.start)]
    visits += [(i, p) for p in range(passes) for i in core]
    visits += [(i, 0) for i in range(core.stop, config.num_hidden_layers)]
    return visits


def blocks_before(config, visits: Sequence[tuple[int, int]], target: int) -> int:
    """按原模型的规则推算：访问 visits[target] 开始前块栈里已完成的块数 num_blocks。
    规则（照抄 Inkling2LoopModel.forward / _run_layer）：块的第一层（i % block_size == 0）跑完 num_blocks 加 1；
    第 1 遍起每遍开始时 num_blocks 退回前段结束时的值。"""
    core = config.loop_core_layers
    block = config.n_layers_per_attn_res_block
    num_blocks, prelude_blocks = 0, None
    for v, (i, p) in enumerate(visits):
        if i == core.start and p == 0:
            prelude_blocks = num_blocks
        elif i == core.start:
            num_blocks = prelude_blocks
        if v == target:
            return num_blocks
        if i % block == 0:
            num_blocks += 1
    raise ValueError(target)


class Inkling2LoopPPModel(Inkling2LoopModel):
    """Inkling2LoopModel 加 PP：本段只跑访问 [start_v, end_v)，段间传块栈、下一次访问的输入和 bank。"""

    def __init__(
        self,
        config,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> None:
        super().__init__(config, quant_config, prefix)   # 24 层全建（权重整份），所有 KV / 卷积状态都先登记
        assert not config.loop_share_cache, "loop_share_cache（各遍共用 KV）没实现"
        self.visits = full_visits(config)
        pp = get_pp_group()
        self.is_first = pp.is_first_rank
        self.is_last = pp.is_last_rank
        self.start_v, self.end_v = get_pp_indices(len(self.visits), pp.rank_in_group, pp.world_size)
        core = self.loop_core
        # 前段结束（第 0 遍的 L6 开始前）时的块数，非首段重建 prelude 状态时用
        self.prelude_blocks = blocks_before(config, self.visits, self.visits.index((core.start, 0)))
        for v in ([self.start_v] if not self.is_first else []) + ([self.end_v] if not self.is_last else []):
            i, p = self.visits[v]
            assert i == core.start + self.block_size and blocks_before(config, self.visits, v) == NUM_SENT_BLOCKS - 1, (
                f"PP 段边界要落在某一遍的 L{core.start + self.block_size} 上；pp_size={pp.world_size} 时边界是访问 {v} = (L{i}, 第 {p} 遍)，"
                "不支持（只支持 pp_size 1、2、4）"
            )
        # 本段不跑的 (层, 遍)：把它们的 KV 缓存和卷积状态从 static_forward_context 里删掉，vLLM 就不给它们分配显存
        used = set(self.visits[self.start_v : self.end_v])
        ctx = get_current_vllm_config().compilation_config.static_forward_context
        self.pruned_cache_names = []
        for i, layer in enumerate(self.layers):
            for p in range(len(layer.conv_states)):
                if (i, p) in used:
                    continue
                attn_name = layer.attn.prefix if p == 0 else layer.attn.pass_caches[p - 1].prefix
                for name in (layer.conv_states[p].prefix, attn_name):
                    del ctx[name]
                    self.pruned_cache_names.append(name)
        logger.info(
            "INKLING_PP: Inkling2LoopPPModel pp_rank=%d/%d runs visits [%d, %d) (%s .. %s), dropped %d cache layers",
            pp.rank_in_group, pp.world_size, self.start_v, self.end_v,
            self.visits[self.start_v], self.visits[self.end_v - 1], len(self.pruned_cache_names),
        )

    def forward(
        self,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """同 Inkling2LoopModel.forward，只跑本段的访问。每次访问的 _run_layer 调用、next_query / next_norm 的选法都照抄原类。"""
        assert not self.aux_hidden_state_layers, "DSpark 投机解码的辅助隐状态没实现"
        core = self.loop_core
        visits = self.visits
        attn_res = _loop.attn_res        # 原类用的同一个 attn_res
        if self.is_first:
            assert inputs_embeds is not None
            num_tokens, hidden = inputs_embeds.shape
            stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
            stack[0].copy_(inputs_embeds)
            num_blocks = 0
            inputs = bank = prelude_blocks = prelude_partial = None
        else:
            # 接上一段的状态：块栈前 3 个张量、下一次访问的输入、本遍的 bank
            assert intermediate_tensors is not None
            t = intermediate_tensors
            num_tokens, hidden = t["s0"].shape
            stack = t["s0"].new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
            for b in range(NUM_SENT_BLOCKS):
                stack[b].copy_(t[f"s{b}"])
            num_blocks = NUM_SENT_BLOCKS - 1
            _, p0 = visits[self.start_v]
            inputs = t["inputs"].unsqueeze(0)               # (1, T, H) fp32
            if p0 == 0:
                inputs = inputs.to(torch.bfloat16)          # 第 0 遍的输入本来是 bf16（发送端无损放大成了 fp32）
                bank = None
            else:
                bank = torch.stack((t["bank0"], t["bank1"]))
            # 前段结束时的状态：块数是 1（stack[0] 嵌入 + stack[1] 前段部分块），前段部分块就是 stack[1]（每遍内不改）
            prelude_blocks = self.prelude_blocks
            prelude_partial = stack[prelude_blocks].clone()
        prelude_dests = None
        tau = self._log_scaling_tau(positions)
        workspace = self.allreduce_workspace
        plan = [(False, False)] * 2
        if workspace is not None:
            i0, p0 = visits[self.start_v]
            if conv_metadata(self.layers[i0].conv_states[p0]) is not None:
                plan = workspace.plan(num_tokens)
        for visit in range(self.start_v, self.end_v):
            i, pass_idx = visits[visit]
            looped = pass_idx > 0
            if i == core.start and not looped:
                prelude_blocks = num_blocks
                prelude_partial = stack[num_blocks].clone()
            elif i == core.start:
                # 每遍都从前段的状态重新出发；上一遍的块（前段之后的）和部分块做这一遍消息的 bank
                assert prelude_blocks is not None and prelude_partial is not None
                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                num_blocks = prelude_blocks
                stack[num_blocks].copy_(prelude_partial)
                if prelude_dests is None:
                    query = self.attn_res.attn_queries[i - 1]
                    prelude_dests = attn_res(stack[:num_blocks], prelude_partial, None, query, None, 0.0, True)
                inputs = prelude_dests
            if visit + 1 == len(visits):
                next_query, next_norm = self.attn_res.output_query, self.norm
            else:
                next_i, next_pass = visits[visit + 1]
                next_query = self.attn_res.attn_queries[next_i - 1]
                next_norm = None if next_pass else self.layers[next_i].attn_norm
            num_blocks, inputs = self._run_layer(
                i, pass_idx, stack, num_blocks, inputs, bank if looped else None,
                next_query, next_norm, positions, tau, plan,
            )
        assert inputs is not None
        if self.is_last:
            return inputs[0]
        # 发给下一段：边界前块栈里正好 3 个张量
        assert num_blocks == NUM_SENT_BLOCKS - 1 and inputs.shape[0] == 1
        x = inputs[0]
        if x.dtype != torch.float32:
            x = x.float()                                   # bf16 -> fp32 无损
        if bank is None or not visits[self.end_v][1]:
            zeros = torch.zeros_like(stack[0])
            bank0 = bank1 = zeros
        else:
            bank0, bank1 = bank[0], bank[1]
        return IntermediateTensors(
            {"s0": stack[0], "s1": stack[1], "s2": stack[2], "inputs": x, "bank0": bank0, "bank1": bank1}
        )


class Inkling2LoopPPForConditionalGeneration(Inkling2LoopForConditionalGeneration, SupportsPP):
    """原类加 PP。权重名、load_weights、多模态处理器都原样继承（每段都建全部模块，所以加载逻辑不用改）。"""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # 照抄 Inkling2ForConditionalGeneration.__init__，只去掉 assert pipeline_parallel_size == 1、模型换成 Inkling2LoopPPModel
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        assert quant_config is None or isinstance(quant_config, Inkling2QuantConfig)
        if vllm_config.model_config.enable_prompt_embeds:
            raise ValueError("Inkling2 does not support prompt embeddings")
        self.config = config
        self.text_config = text_config = config.text_config
        assert text_config.loop_config is not None, "只给带 loop_config 的 Inkling 2 Mini 用"
        self.visual = (
            Inkling2VisionEncoder(config.vision_config, text_config.hidden_size)
            if config.vision_config is not None
            and vllm_config.model_config.multimodal_config is not None
            and vllm_config.model_config.multimodal_config.get_limit_per_prompt("image")
            else None
        )
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            assert self.visual is None, "PP 下只测了纯文本（limit_mm_per_prompt image=0）"
        self.model = Inkling2LoopPPModel(text_config, quant_config, f"{prefix}model")
        self.lm_head = ParallelLMHead(text_config.padded_vocab_size, text_config.hidden_size)
        processor = Inkling2LogitsProcessor if vllm_config.lora_config is None else LogitsProcessor
        self.logits_processor = processor(
            text_config.padded_vocab_size,
            org_vocab_size=text_config.vocab_size,
            soft_cap=text_config.final_logit_softcapping,
        )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        hidden = self.text_config.hidden_size
        return IntermediateTensors(
            {
                k: torch.zeros(
                    (batch_size, hidden),
                    dtype=torch.float32 if k == "inputs" else torch.bfloat16,
                    device=device,
                )
                for k in STATE_KEYS
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if self.model.is_first:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.model.embed_input_ids(input_ids)
            return self.model(positions, inputs_embeds, None)
        return self.model(positions, None, intermediate_tensors)
