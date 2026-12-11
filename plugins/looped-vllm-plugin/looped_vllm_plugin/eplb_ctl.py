"""第五猜想补证实验 E12（11/29 夜）：MoE-Ouro 开 EPLB 的单条请求校准要用的控制和记录钩子。

环境变量 E12_EPLB_CTL=1 才装（__init__.register() 里调 install()），不设时什么都不改，别的实验不受影响。
装上以后只在开服建 EPLB 状态时、每次重排时、主进程发 RPC 时运行，不碰每一步的计算；
E12_EPLB_COUNT=1 时另外在 router 外面包一层计数（默认关，RPC 'count_on' 才开，开着的那次运行不计时）。

E12_EPLB_ARM=N（N > 0，配合 enable_eplb）
  EPLB 状态建好以后（EplbState.add_model 之后），把“距上次重排的步数”设成 step_interval − N：
  开服后前 N 个真实步的负载进窗口，第 N 步结束时做第一次重排（同步重排要 eplb_config.use_async=False）。
  单条 16,000 token 的请求在每步预算 2,048 下正好 8 个 prefill 步，所以 N = 8 时窗口里恰好是预热那次的整个 prefill。
  step_interval 设得远大于整组的步数（例如 100000），之后就不会再重排；window_size 要 ≥ N。
  为什么能这样数步：开服时的编译预热、CUDA Graph 捕获在 eplb.suppress() 里，不走 step；profile_run 只调 rearrange(is_profile=True)，
  不动计数；DP 组里空闲的 DP 引擎每陪跑一个空批也走一次 step(is_dummy=True)，各卡计数同步，所以各卡在同一步一起重排。

每次真重排（非 profile）前后各记一份到 E12_EPLB_DUMP_DIR/rearrange-<pid>-<k>.json：
  本卡窗口里每层每个物理专家的 token 数（窗口各行加起来）、重排前后的物理 → 逻辑映射、EP rank、重排耗时（含同步）。

worker 方法 e12_eplb(cmd)，主进程用 AsyncLLM.collective_rpc('e12_eplb', args=(cmd,)) 调（DP 组要每个 DP 引擎都调到）：
  'read'        返回本卡的 EPLB 状态（物理 → 逻辑映射、EPLB 自己累计的负载 expert_load_pass、步数计数）和逐轮计数，读完把两种计数清零。
  'record_on'   打开 EPLB 自己的负载记录：只把各层共用的 should_record 张量置 1，不改步数，所以不会触发重排。
                之后 step() 算出来“不该记”，既不把 expert_load_pass 抄进窗口，也不清零，于是它一直累加，'read' 时取走。
  'record_off'  关掉。
  'count_on' / 'count_off'（要 E12_EPLB_COUNT=1）
                逐轮计数：每次路由（超过 512 token 的批，即 prefill 块；CUDA Graph 回放时不走 Python，不计）把每个物理专家收到的 token 数
                按（物理层，第几轮）累加。第几轮 = 这一层自打开计数以来第几次被调 mod 4：不开 PP 时一次前向每层恰好调 4 次，
                同一次前向里各次路由的批大小相同，要么 4 次都计、要么都不计。DP 组只计 DP rank 0 的那几行（请求要钉在 rank 0）。
"""
import json
import os
import time

_CNT = {'on': False, 'by': {}}        # id(router) -> [层序号（第一次被调到的先后）, 已计的调用次数, 计数张量 (4, 64)]
_N_DUMP = [0]


def _marker(msg):
    print(f'E12_EPLB {msg} pid={os.getpid()}', flush=True)


def install():
    if os.environ.get('E12_EPLB_CTL', '') != '1':
        return
    import torch
    from vllm.distributed.eplb.eplb_state import EplbState
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    arm = int(os.environ.get('E12_EPLB_ARM', '0') or 0)
    dump_dir = os.environ.get('E12_EPLB_DUMP_DIR', '')

    orig_add = EplbState.add_model

    def add_model(self, model, model_config, model_name=None):
        orig_add(self, model, model_config, model_name)
        if arm > 0:
            assert arm <= self.expert_load_window_size, f'window_size {self.expert_load_window_size} 要 ≥ E12_EPLB_ARM={arm}'
            self.expert_rearrangement_step = self.expert_rearrangement_step_interval - arm
            self._update_layer_should_record()
            _marker(f'armed: first rearrange after {arm} steps (interval {self.expert_rearrangement_step_interval}, '
                    f'window {self.expert_load_window_size}, async {self.is_async})')

    EplbState.add_model = add_model

    orig_re = EplbState.rearrange

    def rearrange(self, is_profile=False, rank_mapping=None, use_last_expert_load=False):
        if is_profile:
            return orig_re(self, is_profile, rank_mapping, use_last_expert_load)
        from vllm.distributed import get_ep_group
        ms = next(iter(self.model_states.values()))
        rec = dict(pid=os.getpid(), ep_rank=get_ep_group().rank_in_group, ep_size=get_ep_group().world_size,
                   is_async=self.is_async, window_size=self.expert_load_window_size,
                   window_step=self.expert_load_window_step,
                   p2l_before=ms.physical_to_logical_map.tolist(),
                   window_sum=ms.expert_load_window.sum(0).tolist(),       # (层, 物理专家)：本卡窗口里各步加起来
                   window_rows_nonzero=int((ms.expert_load_window.sum((1, 2)) > 0).sum()))
        torch.cuda.synchronize()
        t0 = time.monotonic()
        out = orig_re(self, is_profile, rank_mapping, use_last_expert_load)
        torch.cuda.synchronize()
        rec.update(t_start=t0, seconds=time.monotonic() - t0, p2l_after=ms.physical_to_logical_map.tolist(),
                   last_expert_load=ms.last_expert_load.tolist())     # 全部 EP rank 加起来的逻辑专家负载（重排用的就是它）
        if dump_dir:
            k = _N_DUMP[0]
            _N_DUMP[0] += 1
            with open(os.path.join(dump_dir, f'rearrange-{os.getpid()}-{k}.json'), 'w') as f:
                json.dump(rec, f)
        _marker(f'rearranged ep_rank={rec["ep_rank"]} in {rec["seconds"]:.3f}s')
        return out

    EplbState.rearrange = rearrange

    if os.environ.get('E12_EPLB_COUNT', '') == '1':
        from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
        orig_sel = FusedMoERouter.select_experts

        def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
            w, ids = orig_sel(self, hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)
            if _CNT['on'] and ids.shape[0] > 512:
                ent = _CNT['by'].get(id(self))
                if ent is None:
                    ent = _CNT['by'][id(self)] = [len(_CNT['by']), 0, torch.zeros(4, 64, dtype=torch.int64, device=ids.device)]
                r = ent[1] % 4
                ent[1] += 1
                rows = ids
                try:
                    from vllm.forward_context import get_forward_context
                    dpm = get_forward_context().dp_metadata
                    if dpm is not None:                  # DP+EP：收齐两张卡的行以后才路由，只取 DP rank 0 的行
                        rows = ids[:int(dpm.num_tokens_across_dp_cpu[0])]
                except Exception:
                    pass
                flat = rows.reshape(-1).long()
                ent[2][r].index_add_(0, flat.clamp(min=0), (flat >= 0).long())   # 不用 bincount / 布尔下标：它们要同步主机
            return w, ids

        FusedMoERouter.select_experts = select_experts

    def e12_eplb(self, cmd='read'):
        st = getattr(self.worker.model_runner, 'eplb', None)
        st = st.state if st is not None else None
        out = dict(pid=os.getpid(), cmd=cmd, eplb=st is not None)
        try:
            from vllm.distributed import get_ep_group
            out.update(ep_rank=get_ep_group().rank_in_group, ep_size=get_ep_group().world_size)
        except Exception:
            pass
        with torch.inference_mode():
            if cmd == 'read':
                if st is not None and st.model_states:
                    ms = next(iter(st.model_states.values()))
                    out.update(p2l=ms.physical_to_logical_map.tolist(), load_pass=ms.expert_load_pass.tolist(),
                               step=st.expert_rearrangement_step, interval=st.expert_rearrangement_step_interval,
                               record=bool(st.should_record_tensor.item()) if st.should_record_tensor is not None else None)
                    ms.expert_load_pass.zero_()
                if _CNT['by']:
                    ents = sorted(_CNT['by'].values(), key=lambda e: e[0])
                    out['count_calls'] = [e[1] for e in ents]
                    out['count'] = [e[2].tolist() for e in ents]      # [层][轮][物理专家]
                    for e in ents:
                        e[2].zero_()
                        e[1] = 0
            elif cmd in ('record_on', 'record_off'):
                assert st is not None and st.should_record_tensor is not None, '没开 EPLB'
                st.should_record_tensor.fill_(cmd == 'record_on')
            elif cmd in ('count_on', 'count_off'):
                _CNT['on'] = cmd == 'count_on'
                for e in _CNT['by'].values():           # 开关时清零，保证“第几轮”从一次前向的开头数起
                    e[2].zero_()
                    e[1] = 0
            else:
                raise ValueError(cmd)
        return out

    WorkerWrapperBase.e12_eplb = e12_eplb
    _marker(f'installed arm={arm} count={os.environ.get("E12_EPLB_COUNT", "")} dump_dir={dump_dir or "-"}')
