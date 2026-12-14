#!/bin/bash
# 小测试 2 第 4 部分的补跑：KV 定死 32 GiB 时 32、128 行的 decode 每步时间（默认排列、LBHNC 各 2 次，顺序 a b b a）。
# 为什么补：定死 8 GiB 只有 170 块（10,880 个 token），128 条请求各约 280 个 token 要 640 块，放不下，
# 那一格量到的不是“一步的时间”。32 GiB 是 682 块，放得下。
# 用法：t2_layout_speed_fix32.sh <卡号> <输出目录>
G=$1
OUT=$2
P=/home/yilin/loop-engine/plugins/looped-vllm-plugin
M=/data/yilin/huggingface/local-models/Ouro-1.4B
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader)
cd $P
one() {  # one <名字> <排列，空=默认>
  name=$1; layout=$2
  if nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "$name SKIPPED: GPU $G 上有别的进程 $(date +%H:%M:%S)" >> $OUT/status.txt
    return 1
  fi
  nvidia-smi -i $G --query-gpu=timestamp,clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader -lms 1000 > $OUT/nvml_$name.csv &
  sampler=$!
  ENVB=(HOME=/home/yilin PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/data/yilin/huggingface HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G)
  [[ -n $layout ]] && ENVB+=(VLLM_KV_CACHE_LAYOUT=$layout)
  rm -f $OUT/$name.json
  env -i "${ENVB[@]}" timeout 1200 ./run035.sh tests/time_decode_steps.py $M tests/prompts_ouro.json $OUT/$name.json bfloat16 '{}' '{"kv_cache_memory_bytes": 34359738368}' '{}' 32,128 > $OUT/$name.log 2>&1
  rc=$?
  kill $sampler
  if [[ -s $OUT/$name.json ]]; then echo "$name ok rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "$name FAILED rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
echo "FIX32_START gpu=$G $(date +%H:%M:%S)" >> $OUT/status.txt
one default_fix32_1 "" || exit 1
one lbhnc_fix32_1 LBHNC || exit 1
one lbhnc_fix32_2 LBHNC || exit 1
one default_fix32_2 "" || exit 1
echo "FIX32_DONE $(date +%H:%M:%S)" >> $OUT/status.txt
