#!/bin/bash
# 小测试 1 第 2 部分：主机开销。每次运行一个新进程（跑法 D 是两个进程同时跑）。
# 顺序照计划：A1 C D 再 D C A1（负载 1）；负载 3 是 C D D C；负载 2 是 C、B 单独、B 单独、C。
# 看到结果以后补的两组（预言都写在跑之前，见 t1_host_overhead.py 开头）：
#   l3x  加强的正对照 P3b：负载 3，每处理完单元 A 的一步让引擎线程再空转 8 ms，顺序 C D D C
#   l2b  负载 2 的正对照：两个单元一个进程，但轮流调会阻塞的原样 step_fn（跑法 B）
# l1a、l1b 只是 12/13 那一轮补跑用的（起早了一秒，头两次没跑成），平时不用。
# 用法：t1_host_overhead.sh <输出目录> [只跑哪几组：l1 l3 l2 l3x l2b]   （不给就跑 l1 l3 l2）
OUT=$1; shift
source "$(dirname "$0")/common.sh"
cd $P
T=tests/coop_probe/t1_host_overhead.py

one() {  # one <名字> <A1|C|D> <负载> <第几张可见卡>
  local name=$1 mode=$2 load=$3 dev=$4
  pick_cards 1800 || { echo "$name: 凑不齐两张空闲的卡，没跑" >> $OUT/status.txt; return 1; }
  local envs=("${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$CA,$CB VLLM_WORKER_MULTIPROC_METHOD=spawn)
  [[ -n ${EXTRA_ENV:-} ]] && envs+=($EXTRA_ENV)
  echo "$name start cards=$CA,$CB $(date +%H:%M:%S)" >> $OUT/status.txt
  start_watch $OUT $name $CA $CB
  if [[ $mode == D ]]; then
    local go=$OUT/go_$name
    rm -f $go $go.ready0 $go.ready1 $OUT/result_${name}_0.json $OUT/result_${name}_1.json
    env -i "${envs[@]}" timeout 1500 ./run035.sh $T $OUT ${name}_0 D $load 0 $go > $OUT/run_${name}_0.log 2>&1 &
    local p0=$!
    env -i "${envs[@]}" timeout 1500 ./run035.sh $T $OUT ${name}_1 D $load 1 $go > $OUT/run_${name}_1.log 2>&1 &
    local p1=$!
    local waited=0
    until [[ -f $go.ready0 && -f $go.ready1 ]] || (( waited > 900 )); do sleep 1; waited=$((waited + 1)); done
    touch $go
    wait $p0 $p1
    local ok=FAILED; [[ -s $OUT/result_${name}_0.json && -s $OUT/result_${name}_1.json ]] && ok=ok
  else
    rm -f $OUT/result_$name.json
    env -i "${envs[@]}" timeout 1500 ./run035.sh $T $OUT $name $mode $load $dev > $OUT/run_$name.log 2>&1
    local ok=FAILED; [[ -s $OUT/result_$name.json ]] && ok=ok
  fi
  stop_watch
  local void=""
  foreign_in_watch $OUT $name && void=" VOID(卡上出现过别人的进程)"
  echo "$name $ok$void $(date +%H:%M:%S)" >> $OUT/status.txt
}
echo "HOST_OVERHEAD_START $(date +%H:%M:%S) ${*:-l1 l3 l2}" >> $OUT/status.txt
for group in ${*:-l1 l3 l2}; do
  case $group in
    l1) one l1_A1_1 A1 1 0; one l1_C_1 C 1 0; one l1_D_1 D 1 0; one l1_D_2 D 1 0; one l1_C_2 C 1 0; one l1_A1_2 A1 1 0 ;;
    l3) one l3_C_1 C 3 0; one l3_D_1 D 3 0; one l3_D_2 D 3 0; one l3_C_2 C 3 0 ;;
    l2) one l2_C_1 C 2 0; one l2_ref_1 A1 2ref 1; one l2_ref_2 A1 2ref 1; one l2_C_2 C 2 0 ;;
    l3x) export EXTRA_ENV=COOP_INJECT_HOST_MS=A:8; one l3x_C_1 C 3 0; one l3x_D_1 D 3 0; one l3x_D_2 D 3 0; one l3x_C_2 C 3 0; unset EXTRA_ENV ;;
    l2b) one l2_B_1 B 2 0 ;;
    l1a) one l1_C_1 C 1 0; one l1_A1_1 A1 1 0 ;;
    l1b) one l1_C_3 C 1 0; one l1_D_3 D 1 0 ;;
  esac
done
echo "HOST_OVERHEAD_DONE $(date +%H:%M:%S)" >> $OUT/status.txt
