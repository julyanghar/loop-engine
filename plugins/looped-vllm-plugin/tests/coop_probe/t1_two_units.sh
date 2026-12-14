#!/bin/bash
# 小测试 1 第 1 部分：参照（R0、R1、H1）加两单元同进程（H2），每种精度一轮；最后是 fork 的区分实验。
# 用法：t1_two_units.sh <输出目录> [bfloat16 float32 fork ...]   （不给就三样都跑）
# 卡：默认 GPU 4、7；被别人占了就换 5、6 里空闲的（common.sh 的 pick_cards）。卡上出现别人的进程，那一轮作废、要重跑。
OUT=$1; shift
source "$(dirname "$0")/common.sh"
cd $P
T=tests/coop_probe/t1_two_units.py

ref() {  # ref <卡> <名字 r0|r1> <精度> <X|Y|Z>
  local g=$1 kind=$2 dtype=$3 set=$4
  local file; case $set in X) file=prompts_ouro.json;; Y) file=prompts_ouro_long.json;; Z) file=prompts_ouro_repeat.json;; esac
  local kv=$([[ $dtype == float32 ]] && echo 17179869184 || echo 8589934592)
  local llm="{\"kv_cache_memory_bytes\": $kv}"
  [[ $kind == r1 ]] && llm="{\"distributed_executor_backend\": \"mp\", \"kv_cache_memory_bytes\": $kv}"
  # 引擎核心放在本进程（VLLM_ENABLE_V1_MULTIPROCESSING=0）：LLM.generate 先把请求全部加进去再开始走步，
  # 和 harness 的交法一样。默认的多进程前端是请求陆续送到一个已经在转的引擎循环里，第一步里有哪几条不固定，
  # bfloat16 下同一个参照跑两次都不一样（12/13 第一轮：R0 对 R1 只有 395/512 个 token 在第一次分叉前相同）。
  local envs=("${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$g VLLM_ENABLE_V1_MULTIPROCESSING=0)
  [[ $dtype == float32 ]] && envs+=("${IEEE_ENV[@]}")
  [[ ${SKIP_DONE:-0} == 1 && -s $OUT/${kind}_${dtype}_$set.json ]] && return 0   # SKIP_DONE=1：已有结果的参照不重跑
  rm -f $OUT/${kind}_${dtype}_$set.json
  env -i "${envs[@]}" timeout 900 ./run035.sh tests/gen_vllm.py $M tests/$file $OUT/${kind}_${dtype}_$set.json $dtype 8192 '{}' "$llm" > $OUT/run_${kind}_${dtype}_$set.log 2>&1
  local rc=$?
  if [[ -s $OUT/${kind}_${dtype}_$set.json ]]; then echo "${kind}_${dtype}_$set ok rc=$rc gpu=$g $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "${kind}_${dtype}_$set FAILED rc=$rc gpu=$g $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
h1() {  # h1 <精度> <X|Y|Z> <第几张可见卡>
  local dtype=$1 set=$2 dev=$3
  local envs=("${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$CA,$CB VLLM_WORKER_MULTIPROC_METHOD=spawn)
  [[ $dtype == float32 ]] && envs+=("${IEEE_ENV[@]}")
  [[ ${SKIP_DONE:-0} == 1 && -s $OUT/h1_${dtype}_$set.json ]] && return 0
  rm -f $OUT/h1_${dtype}_$set.json
  env -i "${envs[@]}" timeout 900 ./run035.sh $T h1 $OUT $dtype $set $dev > $OUT/run_h1_${dtype}_$set.log 2>&1
  local rc=$?
  if [[ -s $OUT/h1_${dtype}_$set.json ]]; then echo "h1_${dtype}_$set ok rc=$rc dev=$dev $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "h1_${dtype}_$set FAILED rc=$rc dev=$dev $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
h2() {  # h2 <精度> <启动方式 spawn|fork> [标签] [--only-phase2]
  local dtype=$1 method=$2 tag=$3 flag=$4
  local envs=("${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$CA,$CB VLLM_WORKER_MULTIPROC_METHOD=$method)
  [[ $dtype == float32 ]] && envs+=("${IEEE_ENV[@]}")
  local name=h2_$dtype${tag:+_$tag}
  rm -f $OUT/$name.json
  echo "$name before: psm=$(ls /dev/shm | grep -c psm_) vllm_dist=$(ls /tmp | grep -c vllm_dist_)" >> $OUT/status.txt
  env -i "${envs[@]}" timeout 1500 ./run035.sh $T h2 $OUT $dtype $tag $flag > $OUT/run_$name.log 2>&1
  local rc=$?
  echo "$name after: psm=$(ls /dev/shm | grep -c psm_) vllm_dist=$(ls /tmp | grep -c vllm_dist_)" >> $OUT/status.txt
  if [[ -s $OUT/$name.json ]]; then echo "$name ok rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; else echo "$name FAILED rc=$rc $(date +%H:%M:%S)" >> $OUT/status.txt; fi
}
round() {  # round <精度>
  local dtype=$1
  pick_cards 1800 || { echo "$dtype: 等了 30 分钟也凑不齐两张空闲的卡，没跑" >> $OUT/status.txt; return 1; }
  echo "ROUND $dtype cards=$CA,$CB $(date +%H:%M:%S)" >> $OUT/status.txt
  start_watch $OUT $dtype $CA $CB
  # 先单独跑一次，把这种精度的编译缓存写好，再两张卡各跑一串参照
  ref $CA r0 $dtype X
  ( ref $CA r1 $dtype X; h1 $dtype X 0; ref $CA r0 $dtype Z; ref $CA r1 $dtype Z; h1 $dtype Z 0 ) &
  local sa=$!
  ( ref $CB r0 $dtype Y; ref $CB r1 $dtype Y; h1 $dtype Y 1 ) &
  local sb=$!
  wait $sa $sb
  h2 $dtype spawn
  stop_watch
  if foreign_in_watch $OUT $dtype; then echo "ROUND $dtype VOID: 卡上出现过别人的进程" >> $OUT/status.txt; return 2; fi
  env -i "${BASE_ENV[@]}" ./run035.sh $T check $OUT $dtype > $OUT/check_$dtype.txt 2>&1
  echo "ROUND $dtype done $(date +%H:%M:%S)" >> $OUT/status.txt
}
forkrun() {
  pick_cards 1800 || { echo "fork: 凑不齐两张卡，没跑" >> $OUT/status.txt; return 1; }
  echo "FORK cards=$CA,$CB $(date +%H:%M:%S)" >> $OUT/status.txt
  start_watch $OUT fork $CA $CB
  h2 bfloat16 fork fork --only-phase2
  h2 bfloat16 spawn spawn2 --only-phase2     # 同样只跑阶段二的 spawn，当对照
  stop_watch
  foreign_in_watch $OUT fork && echo "FORK VOID: 卡上出现过别人的进程" >> $OUT/status.txt
  echo "FORK done $(date +%H:%M:%S)" >> $OUT/status.txt
}
echo "T1_TWO_UNITS_START $(date +%H:%M:%S) ${*:-bfloat16 float32 fork}" >> $OUT/status.txt
for what in ${*:-bfloat16 float32 fork}; do
  case $what in
    bfloat16|float32) round $what ;;
    fork) forkrun ;;
  esac
done
echo "T1_TWO_UNITS_DONE $(date +%H:%M:%S)" >> $OUT/status.txt
