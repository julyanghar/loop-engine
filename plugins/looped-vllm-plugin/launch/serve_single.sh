#!/bin/bash
# 单卡起服务（OpenAI 兼容接口）。
# 用法：launch/serve_single.sh <权重目录> <卡号> [端口，默认 8000] [其它 vllm serve 参数...]
# 例：  launch/serve_single.sh $M/Ouro-1.4B 6 8000 --enforce-eager --hf-overrides '{"loop_control": true}'
# 环境变量：DTYPE（默认 bfloat16）、MAXLEN（默认 8192）。服务里的模型名是权重目录的最后一段。
M=$1; CARDS=$2; PORT=${3:-8000}; shift $(( $# < 3 ? $# : 3 ))
cd "$(dirname "$0")/.."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS exec ./run035.sh -m vllm.entrypoints.cli.main serve "$M" \
  --trust-remote-code --dtype ${DTYPE:-bfloat16} --max-model-len ${MAXLEN:-8192} --port $PORT \
  --served-model-name "$(basename "$M")" "$@"
