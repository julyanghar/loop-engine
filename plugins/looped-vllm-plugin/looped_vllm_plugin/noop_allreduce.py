"""第五猜想补证实验 E3（11/29 晚）：把 TP 组的 all-reduce 换成空操作，量“通信免费时的 TP”。只计时，输出的数值作废。

两个环境变量都不设时，install() 直接返回，什么都不改（其它实验不受影响）。

SCAN_NOOP_ALLREDUCE
  1       从启动起，组名（unique_name）以 'tp:' 开头的组，all-reduce 直接返回 input_.clone()。
          CUDA Graph 捕获时也走这里，graph 里录进去的是一次拷贝，不是 NCCL / custom all-reduce 的 kernel。
  toggle  补丁装上，但启动时照常合并。scan.py 在两个 job 之间调
          AsyncLLM.collective_rpc('scan_noop_allreduce', args=(True 或 False,)) 切换。
          这个调用是 utility 请求，引擎在两步之间处理；executor 经同一个消息队列按顺序发给所有 worker，
          所以两张卡在同一个步边界上一起切，不会一张合并、一张不合并而卡死。
          CUDA Graph 是在“照常合并”时捕获的。vLLM 0.34 只给不超过 512 token 的批录 graph（max_cudagraph_capture_size=512），
          所以 prefill 的 2,048 token 块不走 graph，跟着开关走；decode（走 graph）照常合并。首 token 只含 prefill 步。

  2        （11/29 22:0x 加）同 1，但每一步（每次 WorkerWrapperBase.execute_model）的第一次 TP all-reduce 照常做、其余跳过。
          第一次是嵌入层（VocabParallelEmbedding 按词表切，靠这一次把各卡的嵌入拼起来）。原因：随机 token 的 id 全落在词表前半段，
          跳过这次后 rank 1 的嵌入输出全是 0，数值退化（功耗低、不降频，MoE 路由塌到同一组专家）；保留这一次两张卡的数据就对称了。
          计数核对：每个 prefill 步照常 1 次、跳过（每 forward 次数 − 1）次。CUDA Graph 捕获不经过 execute_model，捕获时只有最早那一次照常，
          其余都跳过（只影响走 graph 的 decode，不影响首 token）。
  toggle2  同 toggle，但切到“不合并”时用 2 的规则（每步第一次照常）。

SCAN_EXPERT_COUNT=1（只给 MoE 模型用；另起一组，不计时）
  每次超过 512 token 的路由（即 prefill 块），把每个专家收到的 token 数加到每层一个计数里。
  不超过 512 token 的批（decode、CUDA Graph 捕获）不计，所以计数只含 prefill。RPC 时取回并清零。

为什么只换 GroupCoordinator._all_reduce_out_place：GroupCoordinator.all_reduce 在 CUDA 上走 torch.ops.vllm.all_reduce
（torch.compile 里不透明的 custom op），它运行时按组名找到 GroupCoordinator 再调这个方法；不走 custom op 时 all_reduce 也直接调它。
两条路都经过这里，换这一个方法就够了。别的集合通信（每步 logits 的 all_gather、EP 的 dispatch / combine）不动。

每个装了补丁的进程打一行 “SCAN_NOOP_ALLREDUCE installed ... pid=...”；worker 第一次跳过合并时再打一行（带组名、张量形状）。
vLLM nightly 里的同一份代码在 ~/tmp/fifth-problem-check/e3/scan_noop_plugin/（Inkling 用），两份要保持一样。
"""
import os

_STATE = {'noop': False, 'keep_first': False, 'step_calls': 0, 'patched': False, 'n_noop': 0, 'n_real_tp': 0, 'n_other': 0, 'logged': False}
_COUNTS = {}          # id(router) -> [第几个被调到的路由（= 层序号）, 每个专家的 token 计数（256 个格子）]


def _marker(msg):
    print(f'SCAN_NOOP_ALLREDUCE {msg} pid={os.getpid()}', flush=True)


def install():
    mode = os.environ.get('SCAN_NOOP_ALLREDUCE', '')
    count = os.environ.get('SCAN_EXPERT_COUNT', '') == '1'
    if mode in ('', '0') and not count:
        return
    if _STATE.get('installed'):
        return
    _STATE['installed'] = True
    if mode not in ('', '0', '1', 'toggle', '2', 'toggle2'):
        raise ValueError(f'SCAN_NOOP_ALLREDUCE={mode!r}：只认 1 / toggle / 2 / toggle2')

    if mode in ('1', 'toggle', '2', 'toggle2'):
        from vllm.distributed.parallel_state import GroupCoordinator
        orig = GroupCoordinator._all_reduce_out_place
        _STATE['keep_first'] = mode in ('2', 'toggle2')

        def _all_reduce_out_place(self, input_):
            if self.unique_name.startswith('tp:'):
                first = _STATE['step_calls'] == 0
                _STATE['step_calls'] += 1
                if _STATE['noop'] and not (_STATE['keep_first'] and first):
                    _STATE['n_noop'] += 1
                    if not _STATE['logged']:
                        _STATE['logged'] = True
                        _marker(f'first skipped all-reduce group={self.unique_name} shape={tuple(input_.shape)}')
                    return input_.clone()
                _STATE['n_real_tp'] += 1
            else:
                _STATE['n_other'] += 1
            return orig(self, input_)

        GroupCoordinator._all_reduce_out_place = _all_reduce_out_place
        _STATE['patched'] = True
        _STATE['noop'] = mode in ('1', '2')
        if _STATE['keep_first']:      # 每一步开头把“这一步第几次 TP all-reduce”清零；execute_model 是普通 Python，不进 torch.compile
            from vllm.v1.worker.worker_base import WorkerWrapperBase as _W
            orig_exec = _W.execute_model

            def execute_model(self, scheduler_output):
                _STATE['step_calls'] = 0
                return orig_exec(self, scheduler_output)

            _W.execute_model = execute_model

    if count:
        try:
            import torch
            from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
        except ImportError as e:          # 这个 vLLM 没有 FusedMoERouter（例如模型自带 MoE 实现）：不计
            _marker(f'expert count unavailable: {e!r}')
        else:
            orig_sel = FusedMoERouter.select_experts

            def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
                w, ids = orig_sel(self, hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)
                if ids.shape[0] > 512:
                    ent = _COUNTS.get(id(self))
                    if ent is None:
                        ent = _COUNTS[id(self)] = [len(_COUNTS), torch.zeros(256, dtype=torch.int64, device=ids.device)]
                    flat = ids.reshape(-1).long()
                    ent[1].index_add_(0, flat, torch.ones_like(flat))      # 不用 bincount：它要同步主机取最大值
                return w, ids

            FusedMoERouter.select_experts = select_experts
        # 11/29 21:5x 加（补证实验 2a，真实文本测路由）：Inkling 2 Mini（vLLM nightly 自带实现）的专家不走 FusedMoERouter，
        # 路由在 vllm/models/inkling2/nvidia/moe.py 的模块级函数 select_experts（SM89 走这条；返回值第 0 个是每个 token 的本卡专家号，
        # 不是本卡的专家记 -1）。Inkling2MoE.forward 运行时按名字找这个函数，所以换掉模块里的名字就行（这个模型不进 torch.compile）。
        # 每层按 gate 权重的地址区分；-1 记进第 255 格（不用布尔下标，免得和主机同步）。vllm-0.34 没有这个模块，跳过。
        try:
            import torch
            import vllm.models.inkling2.nvidia.moe as ink_moe
        except Exception as e:
            _marker(f'inkling expert count not installed: {type(e).__name__}')
        else:
            orig_ink = ink_moe.select_experts

            def ink_select_experts(x, gate_weight, *args, **kwargs):
                out = orig_ink(x, gate_weight, *args, **kwargs)
                ids = out[0]
                if ids.shape[0] > 512:
                    key = ('inkling', gate_weight.data_ptr())
                    ent = _COUNTS.get(key)
                    if ent is None:
                        ent = _COUNTS[key] = [len(_COUNTS), torch.zeros(256, dtype=torch.int64, device=ids.device)]
                    flat = ids.reshape(-1).long()
                    flat = torch.where(flat >= 0, flat, torch.full_like(flat, 255))
                    ent[1].index_add_(0, flat, torch.ones_like(flat))
                return out

            ink_moe.select_experts = ink_select_experts
            _marker('inkling expert count installed')

    from vllm.v1.worker.worker_base import WorkerWrapperBase

    def scan_noop_allreduce(self, on=None):
        """on = True / False：切到空操作 / 照常合并；None：只读。返回上次调用以来这个 worker 的计数，然后清零。"""
        out = dict(pid=os.getpid(), mode_before='noop' if _STATE['noop'] else 'real', keep_first=_STATE['keep_first'], n_noop=_STATE['n_noop'],
                   n_real_tp=_STATE['n_real_tp'], n_other=_STATE['n_other'])
        try:
            from vllm.distributed import get_tensor_model_parallel_rank
            out['tp_rank'] = get_tensor_model_parallel_rank()
        except Exception:
            pass
        if _COUNTS:
            import torch
            ents = sorted(_COUNTS.values(), key=lambda e: e[0])
            out['experts'] = [e[1].tolist() for e in ents]
            with torch.inference_mode():     # 计数张量是在 forward（inference mode）里建的，出了 inference mode 不能原地改（11/29 21:30 第一次跑时报错）
                for e in ents:
                    e[1].zero_()
        _STATE.update(n_noop=0, n_real_tp=0, n_other=0)
        if on is not None:
            if not _STATE['patched']:
                raise RuntimeError('SCAN_NOOP_ALLREDUCE 没设成 1 / toggle / 2 / toggle2，补丁没装，不能切换')
            _STATE['noop'] = bool(on)
        out['mode'] = 'noop' if _STATE['noop'] else 'real'
        return out

    WorkerWrapperBase.scan_noop_allreduce = scan_noop_allreduce
    _marker(f'installed mode={mode or "-"} keep_first={_STATE["keep_first"]} expert_count={count} noop_now={_STATE["noop"]}')
