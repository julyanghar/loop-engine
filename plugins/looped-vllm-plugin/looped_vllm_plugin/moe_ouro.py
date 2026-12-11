# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM's qwen3_moe.py and this package's ouro_pp.py.
"""IFM MoE-Ouro（xLLM 原生格式的 looped MoE）的 vLLM 0.34 实现，架构名 MoEOuroForCausalLM（11/29 第五猜想加）。

用法：模型目录要用 HF 格式的配置。原目录 /data/yilin/huggingface/local-models/IFM-LoopedLM-P1-moe-ouro-500b 是 xLLM 自己的格式，
所以另建了 ~/tmp/fifth-problem-check/moe/check/hf-moe-ouro-500b/（config.json 改写成 HF 格式，权重和 tokenizer 是软链接）。

结构（按 xLLM 源码核对：xllm/models/looped.py、transformer.py、modules/multihead_attention.py、modules/moe/{moe,router,expert}.py、
modules/rotary_positional_embedding.py，github.com/ifm-ai/xllm-loop commit 755c7b3）：
  - 28 个物理层按 [0..27] × 4 的顺序执行（loop_times = 4）。轮与轮之间没有 norm，也没有输入注入；最后是 final_norm + 输出层。
  - 每层：x = x + attn(norm1(x))；x = x + moe(norm2(x))。norm 是 RMSNorm（eps 1e-6），但乘的是 (weight + 1.0)
    （xLLM 的 GroupRMSNorm 参数从 0 初始化，权重文件里存的是相对 1 的偏移；load_weights 里给三种 norm 的权重加 1）。
  - attention：24 个 query 头 × 64，6 个 KV 头；wq / wk / wv / wo 都没有 bias；没有 qk-norm；缩放 1/sqrt(64)。
    RoPE 基数 1e6，整个 head 都转，相邻两维一组（xLLM 是 view_as_complex(x.reshape(..., -1, 2))，对应 vLLM 的 is_neox_style=False）。
  - MoE：25 个专家选 2 个，没有常开专家。router：bf16 线性层 → 转 fp32 → sigmoid → 取前 2 名 → 两个分数除以它们的和；
    没有 router bias，没有缩放系数。专家是 SwiGLU：silu(x·w1ᵀ) ⊙ (x·w3ᵀ) 再乘 w2ᵀ，中间层 2,432。
  - config 里的 apply_bias_term=true 对这个结构不起作用：xLLM 里只有 Gekko 的门控投影和 Huginn 的线性输入注入用它，
    MultiheadAttention 和 MoE 都不看它；权重文件里也没有任何 bias 张量。
vLLM 里的写法：
  - 每个虚拟层一个 Attention（虚拟层号 v = 轮号 × 28 + 层号，共 112 个），名字 model.layers.{v}.self_attn.attn，各轮的 KV 分开存。
  - MoE 用 vLLM 的 GateLinear + FusedMoEFactory（scoring_func="sigmoid"，renormalize=True），所以 TP 和 enable_expert_parallel（EP）都能开。
    TP 时专家的中间层按卡切；EP 时专家按卡分（25 个专家两张卡分成 13 + 12）。6 个 KV 头决定了 TP 只能是 1、2、3、6（TP=4 不行）。
  - PP：112 个虚拟层用 get_pp_indices(112, pp_rank, pp_size) 分段。轮间没有 norm，所以段边界可以落在任何虚拟层上，
    两段交接传 hidden_states 和 residual。每段只建本段用到的物理层；pp ≤ 4 时每段都覆盖整轮，28 层全建，权重每张卡各放一份
    （这是 looped 模型做 PP 的固有代价：每一轮都要用全部层）。
  - 权重：load_weights 先把 xLLM 的参数名换成 Qwen3-MoE 的名字（专家张量按专家切开），再交给 vLLM 通用的加载器。
  - EPLB（11/29 夜 第五猜想补证实验 E12 加，照 vLLM 的 qwen3_moe.py）：MoEOuroForCausalLM 实现 MixtureOfExperts 接口，
    FusedMoEFactory 多传 enable_eplb、num_redundant_experts（取自 parallel_config）。不开 EPLB 时这两个值是 False、0，
    等于 FusedMoEFactory 的默认值，vLLM 也只在 enable_eplb 时才读这个接口，所以原有用法（单卡、TP、EP、DP+EP、PP）的计算不变。
    “4 轮共用一个专家池”：EPLB 按 FusedMoE 实例统计负载、决定放置，这里一个物理层一个实例（moe_layers 共 28 个，不是 112 个）。
    router 的 kernel 每调一次就把每个物理专家收到的 token 数原子加到这一层的计数上，一次前向里每层调 4 次，
    所以一层的负载 = 4 轮之和；放置也是 4 轮共用一份（权重本来就共用，不复制就没法每轮各放各的）。
    开法：enable_expert_parallel=True、enable_eplb=True，eplb_config 的 num_redundant_experts 取奇数（25 + 冗余数要能被 2 整除）。
数值验收：~/tmp/fifth-problem-check/moe/check/num/；EPLB 的验证和校准：~/tmp/fifth-problem-check/e12/。
"""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_ep_group, get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors


class MoEOuroAttention(nn.Module):
    """一个物理层的 attention：投影、RoPE 只有一份，Attention（存 KV 的那部分）每个虚拟层一个，只建本段 [start_v, end_v) 里的。"""

    def __init__(self, config, layer_id: int, start_v: int, end_v: int,
                 cache_config: CacheConfig | None, quant_config: QuantizationConfig | None, prefix: str) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0, (
                f"{self.total_num_kv_heads} 个 KV 头分不到 {tp_size} 张卡上（MoE-Ouro 只能 TP=1、2、3、6）")
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(config.hidden_size, self.head_dim, self.total_num_heads, self.total_num_kv_heads,
                                          bias=False, quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
        self.o_proj = RowParallelLinear(self.total_num_heads * self.head_dim, config.hidden_size, bias=False,
                                        quant_config=quant_config, prefix=f"{prefix}.o_proj")
        # xLLM 的 RoPE 是相邻两维一组（GPT-J 式），不是前后两半一组
        self.rotary_emb = get_rope(self.head_dim, max_position=config.max_position_embeddings, is_neox_style=False,
                                   rope_parameters=config.rope_parameters)
        self.attn = nn.ModuleList()
        for ut in range(config.loop_times):
            v = ut * config.num_hidden_layers + layer_id
            if not (start_v <= v < end_v):
                self.attn.append(PPMissingLayer())   # 这一轮不在本段：不建 Attention，本卡不存这一轮的 KV
                continue
            self.attn.append(Attention(self.num_heads, self.head_dim, self.scaling, num_kv_heads=self.num_kv_heads,
                                       cache_config=cache_config, quant_config=quant_config,
                                       prefix=prefix.replace(f"layers.{layer_id}.", f"layers.{v}.") + ".attn"))

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, current_ut: int) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[current_ut](q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MoEOuroSparseMoeBlock(nn.Module):
    """25 选 2 的 MoE：router 是 bf16 线性层，FusedMoE 里做 sigmoid → 前 2 名 → 再归一化。"""

    def __init__(self, config, quant_config: QuantizationConfig | None, prefix: str,
                 enable_eplb: bool = False, num_redundant_experts: int = 0) -> None:
        super().__init__()
        if get_tensor_model_parallel_world_size() > config.num_experts:
            raise ValueError("TP 的卡数比专家数还多")
        assert config.router_score_func == "sigmoid" and config.norm_topk_prob
        # E12 加：EPLB 要的专家数（同 qwen3_moe）。逻辑专家 = 权重文件里的 25 个；物理专家 = 逻辑 + 冗余（热专家多放的副本）；
        # 本卡物理专家 = 物理 ÷ EP 卡数（开 EPLB 时 vLLM 要求整除）。不开 EPLB 时冗余数是 0，这几个数只给 MixtureOfExperts 接口用，不参与计算。
        self.n_routed_experts = config.num_experts
        self.n_logical_experts = config.num_experts
        self.n_redundant_experts = num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // get_ep_group().world_size
        self.gate = GateLinear(config.hidden_size, config.num_experts, quant_config=quant_config, prefix=f"{prefix}.gate")
        self.experts = FusedMoEFactory(
            gate=self.gate,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            scoring_func="sigmoid",
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=enable_eplb,                      # E12 加；不开 EPLB 时是 False、0，等于默认值
            num_redundant_experts=num_redundant_experts,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # 和 vLLM 的 qwen3_moe 一样：gate 交给了 FusedMoE，router_logits 这里传 hidden_states，由它内部算 gate
        return self.experts(hidden_states=hidden_states, router_logits=hidden_states)


class MoEOuroDecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int, start_v: int, end_v: int,
                 cache_config: CacheConfig | None, quant_config: QuantizationConfig | None, prefix: str,
                 enable_eplb: bool = False, num_redundant_experts: int = 0) -> None:
        super().__init__()
        self.self_attn = MoEOuroAttention(config, layer_id, start_v, end_v, cache_config, quant_config, prefix=f"{prefix}.self_attn")
        self.mlp = MoEOuroSparseMoeBlock(config, quant_config, prefix=f"{prefix}.mlp",
                                         enable_eplb=enable_eplb, num_redundant_experts=num_redundant_experts)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)            # xLLM 的 attention.norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)   # xLLM 的 moe.norm

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, current_ut: int,
                residual: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # residual 记“残差流”：残差流 = hidden_states + residual（第一层之前 residual 是 None，残差流就是 hidden_states）
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, current_ut)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class MoEOuroModel(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.num_layers = config.num_hidden_layers     # 28 个物理层
        self.loop_times = config.loop_times            # 4 轮
        # E12 加：EPLB 开关和冗余专家数。vLLM 的配置校验在不开 EPLB 时把 num_redundant_experts 设成 0；
        # 开 EPLB 而没给时按“25 + 冗余数能被 EP 卡数整除”取最小值（两张卡是 1）。
        parallel_config = vllm_config.parallel_config
        enable_eplb = parallel_config.enable_eplb
        num_redundant_experts = parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        assert num_redundant_experts is not None

        # 按 112 个虚拟层分段；本段负责虚拟层 [start_v, end_v)
        pp = get_pp_group()
        self.start_v, self.end_v = get_pp_indices(self.num_layers * self.loop_times, pp.rank_in_group, pp.world_size)
        self.is_first_rank = pp.is_first_rank
        self.is_last_rank = pp.is_last_rank

        if self.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                                       prefix=f"{prefix}.embed_tokens")
        else:
            self.embed_tokens = PPMissingLayer()
        used = {v % self.num_layers for v in range(self.start_v, self.end_v)}
        self.layers = nn.ModuleList([
            MoEOuroDecoderLayer(config, l, self.start_v, self.end_v, cache_config, quant_config, prefix=f"{prefix}.layers.{l}",
                                enable_eplb=enable_eplb, num_redundant_experts=num_redundant_experts)
            if l in used else PPMissingLayer()
            for l in range(self.num_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if self.is_last_rank else PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size)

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
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        # 按虚拟层号走：v = 轮号 × 28 + 层号，执行顺序就是 xLLM 的 [0..27] × 4
        for v in range(self.start_v, self.end_v):
            current_ut, l = divmod(v, self.num_layers)
            hidden_states, residual = self.layers[l](positions, hidden_states, current_ut, residual)
        if not self.is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class MoEOuroForCausalLM(nn.Module, SupportsPP, MixtureOfExperts):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = MoEOuroModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            assert not config.tie_word_embeddings
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                          prefix=maybe_prefix(prefix, "lm_head"))
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

        # E12 加：MixtureOfExperts 接口要的属性（同 qwen3_moe）。moe_layers 是本卡建了的物理层的 FusedMoE（一层一个，4 轮共用），
        # 不按虚拟层重复：EPLB 的负载计数和放置都是一层一份。set_eplb_state 用接口里的默认实现。
        self.moe_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            example_moe = layer.mlp
            self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        if example_moe is not None:
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(self, num_physical_experts: int, num_local_physical_experts: int) -> None:
        """E12 加，同 qwen3_moe：弹性 EP 改物理专家数时调；本实验不用弹性 EP。"""
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            moe = layer.mlp
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _xllm_to_hf_names(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """xLLM 的参数名 → Qwen3-MoE 的参数名。专家张量在 xLLM 里是按专家叠起来的二维张量：
        weight1 / weight3 是 [专家数 × 2432, 1536]（第 e 段是专家 e 的 w1 / w3），weight2 是 [专家数 × 1536, 2432]（第 e 段是专家 e 的 w2），
        这里按专家切开，名字换成 experts.{e}.gate_proj / up_proj / down_proj，交给 FusedMoE 自己的加载器（EP 时它只装本卡的专家）。"""
        c = self.config
        n_exp, inter, hidden = c.num_experts, c.moe_intermediate_size, c.hidden_size
        simple = {
            "attention.wq.weight": "self_attn.q_proj.weight",
            "attention.wk.weight": "self_attn.k_proj.weight",
            "attention.wv.weight": "self_attn.v_proj.weight",
            "attention.wo.weight": "self_attn.o_proj.weight",
            "moe.router.weight": "mlp.gate.weight",
        }
        # xLLM 的 GroupRMSNorm 实际乘的是 (weight + 1.0)：参数初始化为 0，存的是相对 1 的偏移（xllm/modules/rms_norm.py 的 forward）。
        # vLLM 的 RMSNorm 直接乘 weight，所以加载时先加 1。bf16 张量加 1.0 结果仍是 bf16，和 xLLM 运行时的 self.weight + 1.0 一样。
        norms = {
            "attention.norm.weight": "input_layernorm.weight",
            "moe.norm.weight": "post_attention_layernorm.weight",
        }
        for name, w in weights:
            if name == "embed.weight":
                yield "model.embed_tokens.weight", w
            elif name == "output.final_norm.weight":
                yield "model.norm.weight", w + 1.0
            elif name == "output.output.weight":
                yield "lm_head.weight", w
            elif name.startswith("layers."):
                _, layer, part = name.split(".", 2)
                p = f"model.layers.{layer}."
                if part in simple:
                    yield p + simple[part], w
                elif part in norms:
                    yield p + norms[part], w + 1.0
                elif part in ("moe.experts.weight1", "moe.experts.weight3"):
                    proj = "gate_proj" if part.endswith("1") else "up_proj"
                    for e, we in enumerate(w.view(n_exp, inter, hidden)):
                        yield p + f"mlp.experts.{e}.{proj}.weight", we
                elif part == "moe.experts.weight2":
                    for e, we in enumerate(w.view(n_exp, hidden, inter)):
                        yield p + f"mlp.experts.{e}.down_proj.weight", we
                else:
                    raise ValueError(f"不认识的权重名 {name}")
            else:
                raise ValueError(f"不认识的权重名 {name}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(self._xllm_to_hf_names(weights))
