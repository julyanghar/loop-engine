#!/bin/bash
# 小测试 2 第 1、2 部分：t2_relay.py 在一张卡上跑四次（float32、bfloat16 × 默认排列、LBHNC），每次一个新进程。
# 另有两个要点名才跑的标签 bf16_fi、bf16_fi_lbhnc：bfloat16 下把 attention 后端换成 FlashInfer（12/13 晚定第一版 decode 用它）。
# 用法：t2_relay.sh <卡号> <输出目录> [只跑哪几个标签，默认全跑]
G=$1
OUT=$2
shift 2
P=/home/yilin/loop-engine/plugins/looped-vllm-plugin
M=/data/yilin/huggingface/local-models/Ouro-1.4B
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader)
cd $P
one() {  # one <标签> <float32|bfloat16> <排列，空=默认> [attention 后端，空=引擎默认]
  tag=$1; dtype=$2; layout=$3; backend=$4
  # 卡上有别人的进程就停，不换卡
  if nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "$tag SKIPPED: GPU $G 上有别的进程 $(date +%H:%M:%S)" >> $OUT/status.txt
    return 1
  fi
  ENVB=(HOME=/home/yilin PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/data/yilin/huggingface HF_HUB_OFFLINE=1
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G VLLM_ENABLE_V1_MULTIPROCESSING=0)
  [[ $dtype == float32 ]] && ENVB+=(TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=/home/yilin/tmp/step8-tests/triton-cache-ieee)
  [[ -n $layout ]] && ENVB+=(VLLM_KV_CACHE_LAYOUT=$layout)
  [[ -n $backend ]] && ENVB+=(COOP_ATTN_BACKEND=$backend)
  rm -f $OUT/result_$tag.json
  env -i "${ENVB[@]}" timeout 1800 ./run035.sh tests/coop_probe/t2_relay.py $M $OUT $dtype $tag > $OUT/run_$tag.log 2>&1
  rc=$?
  if [[ -s $OUT/result_$tag.json ]]; then echo "$tag ok rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "$tag FAILED rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
run() {
  case $1 in
    fp32_default) one fp32_default float32 "" ;;
    bf16_default) one bf16_default bfloat16 "" ;;
    fp32_lbhnc)   one fp32_lbhnc float32 LBHNC ;;
    bf16_lbhnc)   one bf16_lbhnc bfloat16 LBHNC ;;
    bf16_fi)        one bf16_fi bfloat16 "" FLASHINFER ;;
    bf16_fi_lbhnc)  one bf16_fi_lbhnc bfloat16 LBHNC FLASHINFER ;;
  esac
}
echo "RELAY_START gpu=$G $(date +%H:%M:%S) ${*:-all}" >> $OUT/status.txt
for t in ${*:-fp32_default bf16_default fp32_lbhnc bf16_lbhnc}; do run $t || break; done
echo "RELAY_DONE $(date +%H:%M:%S)" >> $OUT/status.txt
