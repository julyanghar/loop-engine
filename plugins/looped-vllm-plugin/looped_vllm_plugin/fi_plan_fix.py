"""vLLM 0.34.0 的 PP 加 FlashInfer 在同时在飞 3 批以上时非法访存（上游 PR #64165 没进 0.34.0）的 6 行修复。
从委托包 ~/loop-serving-polaris 的同名文件拷来（12/11），区别只有一处：本机插件里默认不装，设 LSP_FI_PLAN_FIX=1 才装，
免得改变别的任务的行为。根因和验证见第五猜想 problem-check-results/18-vllm-pp-flashinfer-crash-diagnosis.md。
装上以后每个进程打一行 LSP_FI_PLAN_FIX applied。
"""
import os
import sys
_TARGET = 'vllm.v1.attention.backends.flashinfer'
_STATE = {'installed': False}

def _patch(module):
    import inspect
    import torch
    cls = module.FlashInferMetadataBuilder
    if getattr(cls, '_lsp_plan_fix', False):
        return
    try:
        upstream = '_plan_copied' in inspect.getsource(module)
    except (OSError, TypeError):
        upstream = False
    if upstream:
        print(f'LSP_FI_PLAN_FIX not needed (vLLM already has it) pid={os.getpid()}', flush=True)
        return
    orig_kv = cls._compute_flashinfer_kv_metadata
    orig_build = cls.build

    def _event(self):
        ev = getattr(self, '_lsp_plan_copied', None)
        if ev is None:
            ev = self._lsp_plan_copied = torch.cuda.Event(blocking=True)
        return ev

    def _compute_flashinfer_kv_metadata(self, *args, **kwargs):
        out = orig_kv(self, *args, **kwargs)
        _event(self).synchronize()
        return out

    def build(self, *args, **kwargs):
        out = orig_build(self, *args, **kwargs)
        _event(self).record()
        return out
    cls._compute_flashinfer_kv_metadata = _compute_flashinfer_kv_metadata
    cls.build = build
    cls._lsp_plan_fix = True
    print(f'LSP_FI_PLAN_FIX applied pid={os.getpid()}', flush=True)

def install():
    if os.environ.get('LSP_FI_PLAN_FIX', '0') != '1':   # 本机插件里默认关，设 LSP_FI_PLAN_FIX=1 才装
        return
    if _STATE['installed']:
        return
    _STATE['installed'] = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
        return
    import importlib.abc
    import importlib.util

    class _Finder(importlib.abc.MetaPathFinder):

        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                _patch(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, _Finder())
