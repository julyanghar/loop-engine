"""CPU 上验段间状态的记账（E11，不上卡）。

为什么要这个测试：PP 版 forward 的正确性分两半——(1) 每次访问调用的核和原类一样；(2) 段间传的状态（块栈、下一次访问的输入、bank、
前段状态）一样不缺、一样不错。(1) 靠照抄原类代码，(2) 最容易出错，而且不用上卡就能验：把真 _run_layer 换成一个
“读写同样位置”的 CPU 假函数（读 stack[:num_blocks+first]、partial、inputs、bank；块的第一层把输出写到新块、其余层原地累加；
next_norm 给了就输出归一化的 bf16、没给就输出 fp32），再把 attn_res 换成假的，比较“一段跑完 48 次访问”和
“切成 2 段 / 4 段、段间只通过 IntermediateTensors 传”的输出是否逐位相同。
用法: CUDA_VISIBLE_DEVICES="" PYTHONPATH=<插件目录> python toy_state_test.py
"""
import types

import torch
from torch import nn

from inkling_pp_plugin import inkling_pp as m
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.distributed.utils import get_pp_indices

import json

CFG = json.load(open('/data/yilin/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/'
                     'c9d028302cd0f035fdf8e7e91f089a4ce94d2195/config.json'))['text_config']
T, H = 37, 64           # 小尺寸：37 个 token、hidden 64
BF = torch.bfloat16


def fake_attn_res(stack, last, addend, query, norm_weight, eps, normalize):
    # 形状和 dtype 同真 attn_res（无 norm 时）：(1, T, H) fp32
    mix = stack.float().mean(0) * query.float().mean() if stack.shape[0] else torch.zeros_like(last, dtype=torch.float32)
    return (mix + last.float()).unsqueeze(0)


def make_stage(config, start_v, end_v, is_first, is_last, queries):
    obj = m.Inkling2LoopPPModel.__new__(m.Inkling2LoopPPModel)
    nn.Module.__init__(obj)
    obj.config = config
    obj.loop_core = config.loop_core_layers
    obj.block_size = config.n_layers_per_attn_res_block
    obj.visits = m.full_visits(config)
    obj.start_v, obj.end_v, obj.is_first, obj.is_last = start_v, end_v, is_first, is_last
    obj.prelude_blocks = m.blocks_before(config, obj.visits, obj.visits.index((obj.loop_core.start, 0)))
    obj.allreduce_workspace = None
    obj.aux_hidden_state_layers = ()
    obj.layers = [types.SimpleNamespace(attn_norm=f'norm{i}') for i in range(config.num_hidden_layers)]
    obj.attn_res = types.SimpleNamespace(attn_queries=queries['attn'], output_query=queries['out'])
    obj.norm = 'final_norm'
    obj._log_scaling_tau = lambda positions: positions.float().unsqueeze(-1) * 1e-3
    obj._run_layer = types.MethodType(fake_run_layer, obj)
    obj.mq = queries['msg']
    return obj


def fake_run_layer(self, i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan):
    partial = stack[num_blocks]
    w = 0.013 * (i + 1) + 0.071 * pass_idx                  # 每次访问不同的“权重”
    messages = None
    if bank is not None:
        assert inputs is not None and inputs.dtype == torch.float32 and inputs.shape[0] == 1
        messages = fake_attn_res(bank[:1], bank[1], None, self.mq[i - self.loop_core.start], None, 0.0, True)
        attn_in = (inputs * 0.9 + messages * 0.1).to(BF)
    elif inputs is None:
        assert num_blocks == 0
        attn_in = (partial.float() * 1.01).to(BF).unsqueeze(0)
    else:
        assert inputs.dtype == BF, f'visit ({i},{pass_idx}): 没有 bank 时输入应是归一化的 bf16，拿到 {inputs.dtype}'
        attn_in = inputs
    attn = torch.tanh(attn_in[0].float() * w + tau)
    first = i % self.block_size == 0
    blocks = stack[: num_blocks + first]
    mix = blocks.float().mean(0) + (0 if first else partial.float()) + attn
    if messages is not None:
        mix = mix + messages[0] * 0.05
    mlp = torch.sin(mix * w)
    residual = None if first else partial
    if first:
        num_blocks += 1
    new = (attn + mlp) if residual is None else (residual.float() + attn + mlp)
    stack[num_blocks].copy_(new.to(BF))
    nxt = stack[:num_blocks].float().mean(0) * next_query.float().mean() + stack[num_blocks].float()
    if next_norm is None:
        return num_blocks, nxt.unsqueeze(0)
    return num_blocks, (nxt / (nxt.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)).to(BF).unsqueeze(0)


def run(config, pp, queries, embeds, positions):
    out = None
    it = None
    for r in range(pp):
        s, e = get_pp_indices(48, r, pp)
        st = make_stage(config, s, e, r == 0, r == pp - 1, queries)
        if r == 0:
            res = st.forward(positions, embeds.clone(), None)
        else:
            # 模拟 vLLM 的 PP 传输：接收端的持久缓冲区按 make_empty_intermediate_tensors 的 dtype 建，收到的数据拷进去
            recv = {k: torch.zeros((T, H), dtype=torch.float32 if k == 'inputs' else BF) for k in m.STATE_KEYS}
            for k in m.STATE_KEYS:
                assert it[k].dtype == recv[k].dtype and it[k].shape == recv[k].shape, (k, it[k].dtype, it[k].shape)
                recv[k].copy_(it[k])
            res = st.forward(positions, None, m.IntermediateTensors(recv))
        if r < pp - 1:
            assert isinstance(res, m.IntermediateTensors)
            it = {k: v.clone() for k, v in res.tensors.items()}   # 发送端之后会覆盖自己的缓冲区，这里先拷走
        else:
            out = res
    return out


def main():
    config = Inkling2ModelConfig(**CFG)
    m._loop.attn_res = fake_attn_res          # forward 里的 attn_res 走模块属性，换成假的
    g = torch.Generator().manual_seed(0)
    queries = {'attn': [torch.randn(1, H, generator=g) for _ in range(23)],
               'out': torch.randn(1, H, generator=g),
               'msg': [torch.randn(4, H, generator=g) for _ in range(12)]}
    embeds = torch.randn(T, H, generator=g).to(BF)
    positions = torch.arange(T)
    ref = run(config, 1, queries, embeds, positions)
    ok = True
    for pp in (2, 4):
        out = run(config, pp, queries, embeds, positions)
        same = torch.equal(out, ref)
        ok &= same
        print(f'PP={pp}: 输出 dtype {out.dtype} 形状 {tuple(out.shape)}，与一段跑完逐位相同={same}，最大差 {(out.float() - ref.float()).abs().max().item():.3e}')
    # 反例：故意不传 bank（接收端拿到零），应该对不上——证明测试能抓到漏传
    orig = m.Inkling2LoopPPModel.forward

    def broken_forward(self, positions, inputs_embeds=None, intermediate_tensors=None):
        res = orig(self, positions, inputs_embeds, intermediate_tensors)
        if isinstance(res, m.IntermediateTensors):
            res.tensors['bank0'] = torch.zeros_like(res.tensors['bank0'])
        return res
    m.Inkling2LoopPPModel.forward = broken_forward
    bad = run(config, 2, queries, embeds, positions)
    m.Inkling2LoopPPModel.forward = orig
    print(f'反例（PP=2 故意把 bank0 置零）：与一段跑完相同={torch.equal(bad, ref)}（应为 False）')
    print('TOY TEST', 'PASS' if ok and not torch.equal(bad, ref) else 'FAIL')


if __name__ == '__main__':
    main()
