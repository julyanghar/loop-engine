#!/bin/bash
# TP 起服务：一个模型的每一层切到几张卡上。卡数就是 TP 的大小。
# 用法：launch/serve_tp.sh <权重目录> <卡号，逗号分隔> [端口，默认 8000] [其它 vllm serve 参数...]
# 例：  launch/serve_tp.sh $M/Ouro-1.4B 6,7
# 环境变量：DTYPE（默认 bfloat16）、MAXLEN（默认 8192）。
# Huginn 不能用：它有 55 个注意力头，卡数要能整除头数。
M=$1; CARDS=$2; PORT=${3:-8000}; shift $(( $# < 3 ? $# : 3 ))
N=$(( $(echo "$CARDS" | tr -cd ',' | wc -c) + 1 ))
cd "$(dirname "$0")/.."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS exec ./run035.sh -m vllm.entrypoints.cli.main serve "$M" \
  --trust-remote-code --dtype ${DTYPE:-bfloat16} --max-model-len ${MAXLEN:-8192} --port $PORT \
  --served-model-name "$(basename "$M")" --tensor-parallel-size $N "$@"
