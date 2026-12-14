#!/bin/bash
# PP 起服务：按轮切段，每张卡负责几轮。卡数就是段数。
# 用法：launch/serve_pp.sh <权重目录> <卡号，逗号分隔> [端口，默认 8000] [其它 vllm serve 参数...]
# 例：  launch/serve_pp.sh $M/Ouro-1.4B 6,7
#       HF_OVERRIDES='{"architectures": ["HuginnPPForCausalLM"], "init_scale": 0.0}' launch/serve_pp.sh $M/huginn-0125 6,7
# 环境变量：DTYPE（默认 bfloat16）、MAXLEN（默认 8192）、HF_OVERRIDES（默认换成 Ouro 的 PP 版本的类）。
# PP 版本的类不支持轮数控制（loop_control 等），带了会在启动时报错。
# 三段以上不要关异步调度（--no-async-scheduling）：vLLM 0.35.0 在那种配置下会把单独在跑的请求算错，插件在启动时报错。
# 同一份配置以前在“几段放在同一张卡上”（OURO_PP_DEVICE_MAP）的方式下编译过的话，先换一个 VLLM_CACHE_ROOT：
# 编译缓存里每一段的代码写死了当时的卡号，换到别的卡上一加载就报 CUDA driver error。
M=$1; CARDS=$2; PORT=${3:-8000}; shift $(( $# < 3 ? $# : 3 ))
N=$(( $(echo "$CARDS" | tr -cd ',' | wc -c) + 1 ))
cd "$(dirname "$0")/.."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS exec ./run035.sh -m vllm.entrypoints.cli.main serve "$M" \
  --trust-remote-code --dtype ${DTYPE:-bfloat16} --max-model-len ${MAXLEN:-8192} --port $PORT \
  --served-model-name "$(basename "$M")" --pipeline-parallel-size $N \
  --hf-overrides "${HF_OVERRIDES:-{\"architectures\": [\"OuroPPForCausalLM\"]\}}" "$@"
