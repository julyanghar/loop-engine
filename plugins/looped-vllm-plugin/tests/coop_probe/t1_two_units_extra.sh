#!/bin/bash
# 小测试 1 第 1 部分的补充运行：把“同一个进程里有另一套”和“编译产物不是同一份”分开。
#   Zdev1   Z 那一组在第 1 张卡上单独跑（H2 里 Z 是单元 B 在第 1 张卡上跑的，这才是它的同卡对照）
#   Ydev0   Y 在第 0 张卡上单独跑（用的编译产物和 R0、R1 是同一份）
#   Xdev1   X 在第 1 张卡上单独跑
#   Xfresh  X 在第 0 张卡上、换一个空的编译缓存目录重新编译以后跑（同一张卡、同一份配置，只是重新编译了一遍）
# 用法：t1_two_units_extra.sh <输出目录>
OUT=$1
source "$(dirname "$0")/common.sh"
cd $P
T=tests/coop_probe/t1_two_units.py
h1() {  # h1 <精度> <X|Y|Z> <第几张可见卡> <名字> [额外的环境变量]
  local dtype=$1 set=$2 dev=$3 name=$4 extra=$5
  local envs=("${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$CA,$CB VLLM_WORKER_MULTIPROC_METHOD=spawn)
  [[ $dtype == float32 ]] && envs+=("${IEEE_ENV[@]}")
  [[ -n $extra ]] && envs+=($extra)
  rm -f $OUT/h1_${dtype}_$name.json
  env -i "${envs[@]}" timeout 900 ./run035.sh $T h1 $OUT $dtype $set $dev $name > $OUT/run_h1_${dtype}_$name.log 2>&1
  local rc=$?
  if [[ -s $OUT/h1_${dtype}_$name.json ]]; then echo "h1_${dtype}_$name ok rc=$rc dev=$dev $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "h1_${dtype}_$name FAILED rc=$rc dev=$dev $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
pick_cards 1800 || { echo "extra: 凑不齐两张卡，没跑" >> $OUT/status.txt; exit 1; }
echo "EXTRA cards=$CA,$CB $(date +%H:%M:%S)" >> $OUT/status.txt
start_watch $OUT extra $CA $CB
( h1 bfloat16 Z 1 Zdev1; h1 float32 Z 1 Zdev1; h1 bfloat16 X 1 Xdev1 ) &
sb=$!
( h1 bfloat16 Y 0 Ydev0; h1 bfloat16 X 0 Xfresh COOP_CACHE_ROOT_BASE=/home/yilin/tmp/step8-tests/compile-cache-fresh; h1 float32 Y 0 Ydev0 ) &
sa=$!
wait $sa $sb
stop_watch
foreign_in_watch $OUT extra && echo "EXTRA VOID: 卡上出现过别人的进程" >> $OUT/status.txt
for d in bfloat16 float32; do env -i "${BASE_ENV[@]}" ./run035.sh $T check $OUT $d > $OUT/check_$d.txt 2>&1; done
echo "EXTRA done $(date +%H:%M:%S)" >> $OUT/status.txt
