#!/bin/bash
# Modes of by-round self-speculation against the same engine without speculation, one card, Ouro-1.4B.
# usage: run.sh <card> <absolute output dir> <names...>      names: config.py; more suffixes:
#   _mix  four exit settings mixed over the prompts
#   _fis  FlashInfer in batch-invariant mode (tests/flashinfer/bi_shim), 8 short prompts at once
#   _fio  FlashInfer as in production, one prompt at a time: may differ, but only where the two best tokens nearly tie
# The others: FlashAttention 2 in batch-invariant mode, the 10 prompts of prompts_ouro_long.json at once, 64 tokens each.
# Compare with: check.py <output dir> <reference, e.g. none or none_mix> <names...>
# PLUGIN_PATH=<dir>: take looped_vllm_plugin from there instead of this checkout.
G=$1; O=$(realpath -m "$2"); shift 2
HERE=$(cd "$(dirname "$0")" && pwd); P=$(cd "$HERE/../.." && pwd); PLUGIN=${PLUGIN_PATH:-$P}
M=${MODEL_DIR:-/data/yilin/huggingface/local-models/Ouro-1.4B}
mkdir -p "$O"; cd "$P" || exit 1
python3 - "$P/tests/prompts_ouro_long.json" "$O" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["prompt_token_ids"]
json.dump({"prompt_token_ids": [p for p in d if len(p) < 2048][:8]}, open(f"{sys.argv[2]}/short8.json", "w"))
PY
for name in "$@"; do
  base=${name%_fio}; base=${base%_fis}; config=${base%_mix}; prompts=tests/prompts_ouro_long.json; path=$PLUGIN; env_bi=(VLLM_BATCH_INVARIANT=1)
  read -r HF KW EX < <(python3 "$HERE/config.py" "$config") || exit 2
  [[ $base == *_mix ]] && EX='[{"exit_threshold":0.2,"min_loops":1},{"max_loops":3},{},{"exit_threshold":0.5,"min_loops":2}]'
  [[ $EX == "{}" ]] && EX=null
  kv=12884901888; [[ $name == two* ]] && kv=25769803776        # room for the scratch blocks
  KW="${KW%\}},\"max_num_batched_tokens\":2048,\"max_num_seqs\":32,\"kv_cache_memory_bytes\":$kv}"
  if [[ $name == *_fio ]]; then env_bi=(); KW="${KW%\}},\"one_by_one\":true}"
  elif [[ $name == *_fis ]]; then env_bi+=(VLLM_ENABLE_V1_MULTIPROCESSING=0); path=$PLUGIN:$P/tests/flashinfer/bi_shim; prompts=$O/short8.json
  else KW=${KW/\"attention_backend\":\"FLASHINFER\",/}; fi
  [[ $name == two* ]] && env_bi+=(LOOPED_SCRATCH_BLOCKS=128)
  rm -f "$O/$name.json" "$O/$name.trace"
  env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin HF_HOME=${HF_HOME:-/data/yilin/huggingface} HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
    VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_KV_CACHE_LAYOUT=LBHNC PYTHONPATH=$path LOOPED_EXIT_TRACE="$O/$name.trace" "${env_bi[@]}" \
    timeout ${LIMIT:-300} ./run035.sh tests/gen_vllm.py "$M" "$prompts" "$O/$name.json" bfloat16 8192 "$HF" "$KW" "$EX" > "$O/$name.log" 2>&1
  [[ -s $O/$name.json ]] && echo "$name ok $(date +%T)" || { echo "$name FAILED $(date +%T)"; grep -E "Error|error|assert" "$O/$name.log" | tail -3 | cut -c1-300; }
done
