"""vLLM general plugin: registers looped language models that vLLM 0.35.0
does not ship (Ouro was removed after 0.26; Huginn was never in vLLM).

vLLM calls `register()` in every process (API server, engine core, workers)
through the `vllm.general_plugins` entry point declared in pyproject.toml.
"""


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "OuroForCausalLM", "looped_vllm_plugin.ouro:OuroForCausalLM"
    )
    # 11/29 第五猜想加：Ouro 的流水并行版本，用 hf_overrides={"architectures": ["OuroPPForCausalLM"]} 切换；不传就还是上面那个类
    ModelRegistry.register_model(
        "OuroPPForCausalLM", "looped_vllm_plugin.ouro_pp:OuroPPForCausalLM"
    )
    ModelRegistry.register_model(
        "RavenForCausalLM", "looped_vllm_plugin.huginn:HuginnForCausalLM"
    )
    # 12/12: Huginn with pipeline parallelism, selected with hf_overrides={"architectures": ["HuginnPPForCausalLM"]}
    ModelRegistry.register_model(
        "HuginnPPForCausalLM", "looped_vllm_plugin.huginn_pp:HuginnPPForCausalLM"
    )
    # 11/29 第五猜想加：两个 looped MoE 模型（模型目录的 config.json 里 architectures 直接写这两个名字，
    # 见 ~/tmp/fifth-problem-check/moe/check/hf-moe-ouro-500b、hf-loopie-6b）
    ModelRegistry.register_model(
        "MoEOuroForCausalLM", "looped_vllm_plugin.moe_ouro:MoEOuroForCausalLM"
    )
    ModelRegistry.register_model(
        "LoopieForCausalLM", "looped_vllm_plugin.loopie:LoopieForCausalLM"
    )
    # 11/29 晚 第五猜想补证实验 E3：环境变量 SCAN_NOOP_ALLREDUCE（1 / toggle）或 SCAN_EXPERT_COUNT=1 设了才装补丁，
    # 把 TP 组的 all-reduce 换成空操作（只计时）、记每个专家收到的 token 数；都不设时什么都不做。说明见 noop_allreduce.py。
    from .noop_allreduce import install

    install()
    # 11/29 夜 第五猜想补证实验 E12：环境变量 E12_EPLB_CTL=1 才装 MoE-Ouro 开 EPLB 校准用的钩子（定时重排、重排前后的记录、读负载的 RPC）；
    # 不设时什么都不做。说明见 eplb_ctl.py。
    from .eplb_ctl import install as install_eplb_ctl

    install_eplb_ctl()
    # 12/11 第五猜想“混合负载下固定 PP 对按轮 PP”：两个都要设环境变量才装，不设时什么都不做。
    # OURO_PP_DEVICE_MAP：几个 PP 段放在同一张卡上（见 devmap.py）；LSP_FI_PLAN_FIX=1：PP 加 FlashInfer 的修复（见 fi_plan_fix.py）。
    from .devmap import install as install_devmap

    install_devmap()
    from .fi_plan_fix import install as install_fi_plan_fix

    install_fi_plan_fix()
    # Self-speculation for looped models: speculative_config {"method": "loop_self", ...} (see self_spec.py).
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    register_speculative_method("loop_self", "looped_vllm_plugin.self_spec.LoopSelfSpeculatorConfig")
    # LOOPED_DBO_PROBE=1: print which steps vLLM 0.35.0's dual batch overlap really split (see dbo_probe.py).
    from .dbo_probe import install as install_dbo_probe

    install_dbo_probe()
    # LOOPED_UNITS=<N>: one engine-core process that owns N stock single-GPU units (see multi_unit.py).
    from .multi_unit import install as install_multi_unit

    install_multi_unit()
    # LOOPED_COOP=1 (with LOOPED_UNITS=2): long requests are computed by the two units in a round relay (see coop.py).
    from .coop import install as install_coop

    install_coop()
    # LOOPED_FS=wait|recompute (with LOOPED_UNITS=2 and LOOPED_TP_UNIT): comparison arm in the style of Flying Serving,
    # the cards regroup into one TP instance while a long request is being served (see fs_style.py).
    from .fs_style import install as install_fs_style

    install_fs_style()
    # llm.collective_rpc("looped_log"): rows, loops and K/V reads of every step since the last call (see step_log.py).
    from vllm.v1.worker.gpu_worker import Worker

    from .step_log import looped_log

    Worker.looped_log = looped_log
    from .relay_rounds import looped_readouts

    Worker.looped_readouts = looped_readouts
    # LOOPED_SCRATCH_BLOCKS=<N>: KV blocks the scheduler does not know of, for the two-candidate mode (see flight.Two).
    from .flight import install_scratch_blocks

    install_scratch_blocks()
