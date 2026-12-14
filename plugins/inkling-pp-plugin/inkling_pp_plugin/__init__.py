"""vLLM general plugin（E11，11/29）：给 vLLM nightly 加 Inkling 2 Mini 的流水并行版本。

vLLM 在每个进程（前端、EngineCore、worker）里通过 pyproject.toml 声明的 vllm.general_plugins 入口调 register()。

用法：环境变量 INKLING_PP=1 时，把原架构名 Inkling2LoopForConditionalGeneration 指到本插件的类
（inkling_pp.py 的 Inkling2LoopPPForConditionalGeneration，懒加载）；不设这个变量就什么都不做，原类照常用，别的任务不受影响。

为什么不另起一个架构名再用 hf_overrides 切换（11/29 21:36 第一次上卡就踩到）：vLLM nightly 里有几处按架构名判断，
换了名字就全变了——量化方法（Inkling2QuantConfig.override_quantization_method 只认原名，换名后退回 modelopt，类里的
assert 直接失败）、tokenizer 模式（原名才用 "inkling"）、breakable CUDA graph（DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES 只列原名）。
保留原名、只换类，这几处行为和原类完全一样。
卸载：/home/yilin/anaconda3/envs/vllm-nightly/bin/pip uninstall -y inkling-pp-plugin

2026-12-13：在 vLLM 0.35.0 上原样可用，代码没有改。0.35.0 自带的类仍然写死了 pipeline_parallel_size == 1，
按架构名判断的那几处也还在，所以用法不变（INKLING_PP=1）。验收见 tests/results_035/（compare.md 是 0.35.0 内部的比较，cross.md 是对 nightly 的比较），
重跑用 tests/run_numcheck_035.sh。
"""
import os


def register():
    if os.environ.get("INKLING_PP") != "1":
        return
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "inkling_pp_plugin.inkling_pp:Inkling2LoopPPForConditionalGeneration",
    )
