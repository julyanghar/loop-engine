#!/bin/bash
# 小测试 3（两张卡）的各部分，每部分一个或几个新进程。
# 用法：t3_run.sh <输出根目录> <部分...>
#   ipc_ext ipc_fixed ipc_fixed_lbhnc   第 1 部分：KV 池跨进程共享（按需扩 / 定死）和拷法（默认排列 / LBHNC）
#   allreduce                           第 2 部分：合作组的求和
#   tp_correct tp_correct_pynccl        第 3 部分：TP 半份的层，正确性（float32）
#   tp_speed tp_speed_pynccl tp_ref     第 3 部分：快慢（bfloat16）和原样 TP=2 对照
#   tp_ref_fi_single tp_ref_fi_tp2 tp_correct_fi   第 3 部分：bfloat16、FlashInfer 下的正确性（先两个参照，再合作的 TP 步）
# 卡：默认 GPU 4、7；被别人占了就换 5、6 里空闲的。运行期间卡上出现别人的进程，那一次作废。
BASE=$1; shift
source "$(dirname "$0")/common.sh"
cd $P
C=tests/coop_probe

run() {  # run <子目录> <名字> <超时秒> <额外的环境变量...> -- <脚本和参数...>
  local sub=$1 name=$2 limit=$3; shift 3
  local extra=()
  while [[ $1 != -- ]]; do extra+=("$1"); shift; done
  shift
  local out=$BASE/$sub
  mkdir -p $out
  pick_cards 1800 || { echo "$name: 等了 30 分钟也凑不齐两张空闲的卡，没跑" >> $out/status.txt; return 1; }
  echo "$name start cards=$CA,$CB $(date +%H:%M:%S)" >> $out/status.txt
  start_watch $out $name $CA $CB
  env -i "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES=$CA,$CB VLLM_WORKER_MULTIPROC_METHOD=spawn "${extra[@]}" timeout $limit ./run035.sh "$@" > $out/run_$name.log 2>&1
  local rc=$?
  stop_watch
  local void=""
  foreign_in_watch $out $name && void=" VOID(卡上出现过别人的进程)"
  echo "$name end rc=$rc$void $(date +%H:%M:%S)" >> $out/status.txt
}

for part in "$@"; do
  case $part in
    ipc_ext)          run t3_ipc_copy ext 1500 -- $C/t3_ipc_copy.py $BASE/t3_ipc_copy ext ext ;;
    ipc_fixed)        run t3_ipc_copy fixed_default 2400 -- $C/t3_ipc_copy.py $BASE/t3_ipc_copy fixed_default fixed ;;
    ipc_fixed_lbhnc)  run t3_ipc_copy fixed_lbhnc 2400 VLLM_KV_CACHE_LAYOUT=LBHNC -- $C/t3_ipc_copy.py $BASE/t3_ipc_copy fixed_lbhnc fixed ;;
    allreduce)        run t3_allreduce allreduce 2400 -- $C/t3_allreduce.py $BASE/t3_allreduce ;;
    tp_correct)       run t3_tp_step correct_small 2400 "${IEEE_ENV[@]}" -- $C/t3_tp_step.py $BASE/t3_tp_step correct small ;;
    tp_correct_pynccl) run t3_tp_step correct_pynccl 2400 "${IEEE_ENV[@]}" -- $C/t3_tp_step.py $BASE/t3_tp_step correct pynccl ;;
    tp_speed)         run t3_tp_step speed_small 2400 -- $C/t3_tp_step.py $BASE/t3_tp_step speed small ;;
    tp_speed_pynccl)  run t3_tp_step speed_pynccl 2400 -- $C/t3_tp_step.py $BASE/t3_tp_step speed pynccl ;;
    tp_ref)           run t3_tp_step ref_tp2 2400 -- $C/t3_tp_ref.py $BASE/t3_tp_step 2 ;;
    tp_ref2)          run t3_tp_step ref_tp2_b 2400 -- $C/t3_tp_ref.py $BASE/t3_tp_step 2 tp2_b ;;
    tp_speed_ck)      run t3_tp_step speed_small_ck 2400 -- $C/t3_tp_step.py $BASE/t3_tp_step speed small ck ;;
    tp_speed_ck2)     run t3_tp_step speed_small_ck_b 2400 -- $C/t3_tp_step.py $BASE/t3_tp_step speed small ck speed_small_ck_b ;;
    tp_speed_pynccl_ck) run t3_tp_step speed_pynccl_ck 2400 -- $C/t3_tp_step.py $BASE/t3_tp_step speed pynccl ck ;;
    tp_correct_ck)    run t3_tp_step correct_small_ck 2400 "${IEEE_ENV[@]}" -- $C/t3_tp_step.py $BASE/t3_tp_step correct small ck ;;
    tp_diag)          run t3_tp_step diag 2400 -- $C/t3_tp_diag.py $BASE/t3_tp_step diag ;;
    # 补充：单卡原样（LLM 类）和 FlashInfer 后端下的对照
    tp_ref1)          run t3_tp_step ref_tp1 2400 -- $C/t3_tp_ref.py $BASE/t3_tp_step 1 ;;
    tp_ref1_fi)       run t3_tp_step ref_tp1_fi 2400 COOP_ATTN_BACKEND=FLASHINFER -- $C/t3_tp_ref.py $BASE/t3_tp_step 1 tp1_fi ;;
    tp_ref_fi)        run t3_tp_step ref_tp2_fi 2400 COOP_ATTN_BACKEND=FLASHINFER -- $C/t3_tp_ref.py $BASE/t3_tp_step 2 tp2_fi ;;
    tp_speed_ck_fi)   run t3_tp_step speed_small_ck_fi 2400 COOP_ATTN_BACKEND=FLASHINFER -- $C/t3_tp_step.py $BASE/t3_tp_step speed small ck speed_small_ck_fi ;;
    # 12/13 晚定第一版 decode 用 FlashInfer 以后补的：bfloat16、FlashInfer 下多比一些 token。先跑两个原样的参照（一次交一条），再跑合作的 TP 步。
    tp_ref_fi_single) run t3_tp_step ref_fi_single 2400 -- tests/gen_vllm.py $M tests/prompts_ouro_long.json $BASE/t3_tp_step/ref_fi_single.json bfloat16 8192 '{}' '{"one_by_one": true, "attention_backend": "FLASHINFER", "kv_cache_memory_bytes": 17179869184}' ;;
    tp_ref_fi_tp2)    run t3_tp_step ref_fi_tp2 2400 -- tests/gen_vllm.py $M tests/prompts_ouro_long.json $BASE/t3_tp_step/ref_fi_tp2.json bfloat16 8192 '{}' '{"one_by_one": true, "attention_backend": "FLASHINFER", "tensor_parallel_size": 2, "kv_cache_memory_bytes": 17179869184}' ;;
    tp_correct_fi)    run t3_tp_step correct_bf16_fi 2400 COOP_ATTN_BACKEND=FLASHINFER COOP_REF_SINGLE=$BASE/t3_tp_step/ref_fi_single.json COOP_REF_TP2=$BASE/t3_tp_step/ref_fi_tp2.json -- $C/t3_tp_step.py $BASE/t3_tp_step correct_bf16 small ck correct_bf16_fi ;;
    *) echo "unknown part $part" ;;
  esac
done
