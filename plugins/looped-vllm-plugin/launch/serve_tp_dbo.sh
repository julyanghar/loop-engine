#!/bin/bash
# TP 加 DBO 起服务。DBO 是 vLLM 0.35.0 新加的：纯 TP 下把一步的 token 切成两半，一半做跨卡求和时另一半在算。
# 用法：launch/serve_tp_dbo.sh <权重目录> <卡号，逗号分隔> [端口，默认 8000] [其它 vllm serve 参数...]
# 例：  launch/serve_tp_dbo.sh $M/Ouro-1.4B 6,7 8000 --max-num-batched-tokens 8192
# 环境变量：DTYPE（默认 bfloat16）、MAXLEN（默认 8192）。
# DBO 只在一步的 token 够多时才切（阈值 --dbo-prefill-token-threshold、--dbo-decode-token-threshold）；
# 每步预算（--max-num-batched-tokens）小于 8,192 时在 prefill 上看不到好处。DBO 不能和 PP 一起开。
M=$1; CARDS=$2; PORT=${3:-8000}; shift $(( $# < 3 ? $# : 3 ))
N=$(( $(echo "$CARDS" | tr -cd ',' | wc -c) + 1 ))
cd "$(dirname "$0")/.."
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS exec ./run035.sh -m vllm.entrypoints.cli.main serve "$M" \
  --trust-remote-code --dtype ${DTYPE:-bfloat16} --max-model-len ${MAXLEN:-8192} --port $PORT \
  --served-model-name "$(basename "$M")" --tensor-parallel-size $N --enable-dbo "$@"
