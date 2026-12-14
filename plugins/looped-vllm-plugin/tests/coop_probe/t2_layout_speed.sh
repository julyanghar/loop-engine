#!/bin/bash
# 小测试 2 第 4 部分：KV 的物理排列 LBHNC 对原样路径的 decode 速度有没有影响。
# 用现成的 tests/time_decode_steps.py，原样模型（不带 hf_overrides），bfloat16，1、8、32、128 行。
# 四种组合：排列（默认、LBHNC）× KV 显存（默认按需扩、定死 8 GiB）。顺序 a b c d d c b a，每种 2 次。
# 每次运行同时每秒采一次这张卡的频率、功耗、温度、显存，存 nvml_<名字>.csv。
# 用法：t2_layout_speed.sh <卡号> <输出目录>
G=$1
OUT=$2
P=/home/yilin/loop-engine/plugins/looped-vllm-plugin
M=/data/yilin/huggingface/local-models/Ouro-1.4B
UUID=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader)
cd $P
one() {  # one <名字> <排列，空=默认> <LLM 参数 JSON>
  name=$1; layout=$2; llm=$3
  # 卡上有别人的进程就停，不换卡
  if nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
    echo "$name SKIPPED: GPU $G 上有别的进程 $(date +%H:%M:%S)" >> $OUT/status.txt
    return 1
  fi
  nvidia-smi -i $G --query-gpu=timestamp,clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader -lms 1000 > $OUT/nvml_$name.csv &
  sampler=$!
  ENVB=(HOME=/home/yilin PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/data/yilin/huggingface HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G)
  [[ -n $layout ]] && ENVB+=(VLLM_KV_CACHE_LAYOUT=$layout)
  rm -f $OUT/$name.json
  env -i "${ENVB[@]}" timeout 1200 ./run035.sh tests/time_decode_steps.py $M tests/prompts_ouro.json $OUT/$name.json bfloat16 '{}' "$llm" '{}' 1,8,32,128 > $OUT/$name.log 2>&1
  rc=$?
  kill $sampler
  if [[ -s $OUT/$name.json ]]; then echo "$name ok rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "$name FAILED rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
FIX='{"kv_cache_memory_bytes": 8589934592}'
echo "LAYOUT_SPEED_START gpu=$G $(date +%H:%M:%S)" >> $OUT/status.txt
one default_ext_1 "" '{}' || exit 1
one lbhnc_ext_1 LBHNC '{}' || exit 1
one default_fix_1 "" "$FIX" || exit 1
one lbhnc_fix_1 LBHNC "$FIX" || exit 1
one lbhnc_fix_2 LBHNC "$FIX" || exit 1
one default_fix_2 "" "$FIX" || exit 1
one lbhnc_ext_2 LBHNC '{}' || exit 1
one default_ext_2 "" '{}' || exit 1
echo "LAYOUT_SPEED_DONE $(date +%H:%M:%S)" >> $OUT/status.txt
