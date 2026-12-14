#!/bin/bash
# 第 8 步两张卡的小测试共用的 shell 函数。用 source 引入。
P=/home/yilin/loop-engine/plugins/looped-vllm-plugin
M=/data/yilin/huggingface/local-models/Ouro-1.4B
BASE_ENV=(HOME=/home/yilin PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=/data/yilin/huggingface HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID)
IEEE_ENV=(TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=/home/yilin/tmp/step8-tests/triton-cache-ieee)

uuid_of() { nvidia-smi -i $1 --query-gpu=uuid --format=csv,noheader; }

# card_users <卡号>：这张卡上每个计算进程的 "pid 用户"，一行一个
card_users() {
  local u; u=$(uuid_of $1)
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$u" | while IFS=', ' read -r pid _; do
    echo "$pid $(ps -o user= -p $pid 2>/dev/null | tr -d ' ')"
  done
}

# card_free <卡号>：卡上没有任何计算进程
card_free() { [[ -z "$(card_users $1)" ]]; }

# card_foreign <卡号>：卡上有别人（不是 yilin）的进程
# （进程刚退出时 ps 查不到用户，那一行用户是空的，不算别人）
card_foreign() { card_users $1 | awk '$2 != "" && $2 != "yilin" {found=1} END {exit !found}'; }

# pick_cards：定下这次用哪两张卡，写进 CA、CB。默认 4 和 7。
#   某一张上有别人（不是 yilin）的进程：换成 5、6 里完全空闲的一张。
#   某一张上有 yilin 自己别的进程（主会话的任务）：不换卡，等它结束（免得我们一共占到三张卡）。
# 凑不齐就每 20 秒再看一次，最多等 $1 秒（默认 1800）。成功返回 0。
pick_cards() {
  local deadline=$(( $(date +%s) + ${1:-1800} ))
  while :; do
    local got=() need=0 wait=0
    for g in 4 7; do
      if card_free $g; then got+=($g)
      elif card_foreign $g; then need=$((need + 1))
      else wait=1
      fi
    done
    if [[ $wait == 0 ]]; then
      for g in 5 6; do
        (( need == 0 )) && break
        if card_free $g; then got+=($g); need=$((need - 1)); fi
      done
      if [[ ${#got[@]} == 2 ]]; then
        if (( got[0] < got[1] )); then CA=${got[0]}; CB=${got[1]}; else CA=${got[1]}; CB=${got[0]}; fi
        return 0
      fi
    fi
    (( $(date +%s) >= deadline )) && return 1
    sleep 20
  done
}

# start_watch <输出目录> <名字> <卡 A> <卡 B>：后台每秒记两张卡的频率、功耗、温度、利用率、显存，每 5 秒记卡上的进程和用户。
start_watch() {
  local out=$1 name=$2 a=$3 b=$4
  nvidia-smi -i $a,$b --query-gpu=timestamp,index,clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader -lms 1000 > $out/nvml_$name.csv &
  WATCH_NVML=$!
  ( while :; do
      for g in $a $b; do
        card_users $g | while read -r pid user; do echo "$(date +%H:%M:%S) gpu=$g pid=$pid user=$user"; done
      done
      sleep 5
    done ) > $out/apps_$name.txt &
  WATCH_APPS=$!
}
stop_watch() {
  kill $WATCH_NVML 2>/dev/null
  kill $WATCH_APPS 2>/dev/null
  wait $WATCH_NVML $WATCH_APPS 2>/dev/null
}
# foreign_in_watch <输出目录> <名字>：这次运行期间卡上出现过别人的进程吗（出现过返回 0）
foreign_in_watch() { grep -v 'user=yilin' $1/apps_$2.txt 2>/dev/null | grep -q 'user=[^ ]'; }
