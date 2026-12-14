#!/bin/bash
# 独立副本起服务：每张卡一份完整的模型，前端把请求分给各个副本。卡数就是副本数。
# 用法：launch/serve_dp.sh <权重目录> <卡号，逗号分隔> [端口，默认 8000] [其它 vllm serve 参数...]
# 例：  launch/serve_dp.sh $M/Ouro-1.4B 6,7
# 环境变量：DTYPE（默认 bfloat16）、MAXLEN（默认 8192）。
# 0.35.0 的离线 LLM 类不支持 data_parallel_size，独立副本只能这样起服务。
M=$1; CARDS=$2; PORT=${3:-8000}; shift $(( $# < 3 ? $# : 3 ))
N=$(( $(echo "$CARDS" | tr -cd ',' | wc -c) + 1 ))
cd "$(dirname "$0")/.."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS exec ./run035.sh -m vllm.entrypoints.cli.main serve "$M" \
  --trust-remote-code --dtype ${DTYPE:-bfloat16} --max-model-len ${MAXLEN:-8192} --port $PORT \
  --served-model-name "$(basename "$M")" --data-parallel-size $N "$@"
