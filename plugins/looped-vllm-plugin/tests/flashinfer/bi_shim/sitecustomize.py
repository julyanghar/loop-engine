"""只给测试用：让 FlashInfer 后端在 VLLM_BATCH_INVARIANT=1 下能被选中。

vLLM 0.35.0 的 FlashInfer 构建器里有这个模式的设置（不切分 KV：disable_split_kv、固定的 split 大小），
但后端类没有声明 supports_batch_invariance，所以设了环境变量以后选 FlashInfer 会被拒绝。
这里在 vllm.v1.attention.backends.flashinfer 被导入时把这个声明改成 True。
它是不是真的做到“结果不依赖批的组成”要另外验：先拿不开任何按轮功能的模型，一次交一条和 10 条一起交逐位比。
放在 PYTHONPATH 指到的目录里，Python 启动时会自动导入 sitecustomize（引擎进程也继承这个环境变量）。
"""
import importlib.abc
import importlib.util
import sys

_TARGET = "vllm.v1.attention.backends.flashinfer"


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
            module.FlashInferBackend.supports_batch_invariance = classmethod(lambda cls: True)
            print("BI_SHIM: FlashInferBackend.supports_batch_invariance -> True", flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
