"""Probe for vLLM 0.35.0's dual batch overlap (`enable_dbo`): shows which steps were really split.

With `enable_dbo` on a pure TP engine, vLLM splits the tokens of one step into two
microbatches and runs one microbatch's all-reduce while the other computes. It
only does so above a token threshold and prints nothing per step, so a timing run
cannot tell whether the split happened. With LOOPED_DBO_PROBE=1 each worker prints

    LOOPED_DBO_PROBE pid=<pid> split step #<n>: microbatch tokens [a, b]

for split steps number 1, 2, 4, 8, ... Without the variable nothing is installed.
Do not set it in timing runs.
"""
import os
import sys

_TARGET = "vllm.v1.worker.gpu.ubatch_utils"
_STATE = {"installed": False, "steps": 0}


def _patch(module):
    cls = module.UBatchRunner
    orig_run = cls.run

    def run(self, model, model_inputs, ubatch_state):
        _STATE["steps"] += 1
        n = _STATE["steps"]
        if n & (n - 1) == 0:
            sizes = [s.token_slice.stop - s.token_slice.start for s in ubatch_state.slices]
            print(f"LOOPED_DBO_PROBE pid={os.getpid()} split step #{n}: microbatch tokens {sizes}", flush=True)
        return orig_run(self, model, model_inputs, ubatch_state)

    cls.run = run
    print(f"LOOPED_DBO_PROBE installed pid={os.getpid()}", flush=True)


def install():
    if os.environ.get("LOOPED_DBO_PROBE", "0") != "1" or _STATE["installed"]:
        return
    _STATE["installed"] = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
        return
    # The module is not imported yet when plugins are registered: patch it right after its import.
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
