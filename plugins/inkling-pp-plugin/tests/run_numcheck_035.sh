#!/bin/bash
# Inkling 2 Mini 在 vLLM 0.35.0 上的数值验收（numcheck_035.py）：五个臂一个接一个，约 6 分钟（2026-12-13 实测）。
# 用法：tests/run_numcheck_035.sh <输出目录> <卡A,卡B>
# 插件没有装进环境也能跑：这里在 <输出目录>/site/ 下放一个指向插件包的软链和手写的 dist-info（只有 entry_points.txt），
# 再把它放进 PYTHONPATH，vLLM 找插件时一样能找到。已经 `pip install -e` 过的话这一步是多余的，但没有坏处。
# 环境变量 VLLM_ENV：vllm-0.35 环境的位置（默认 /home/yilin/anaconda3/envs/vllm-0.35）。
OUT=$1; CARDS=$2
HERE=$(cd "$(dirname "$0")" && pwd)
E=${VLLM_ENV:-/home/yilin/anaconda3/envs/vllm-0.35}
mkdir -p $OUT/site/inkling_pp_plugin-0.1.0.dist-info
ln -sfn $HERE/../inkling_pp_plugin $OUT/site/inkling_pp_plugin
printf 'Metadata-Version: 2.1\nName: inkling-pp-plugin\nVersion: 0.1.0\n' > $OUT/site/inkling_pp_plugin-0.1.0.dist-info/METADATA
printf '[vllm.general_plugins]\ninkling_pp = inkling_pp_plugin:register\n' > $OUT/site/inkling_pp_plugin-0.1.0.dist-info/entry_points.txt
env -i HOME=$HOME PATH=$E/lib/python3.12/site-packages/nvidia/cu13/bin:$E/bin:/usr/local/bin:/usr/bin:/bin \
  CUDA_HOME=$E/lib/python3.12/site-packages/nvidia/cu13 HF_HOME=${HF_HOME:-/data/yilin/huggingface} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=$OUT/site \
  $E/bin/python $HERE/numcheck_035.py run $OUT orig1,ppimpl1,pp2,orig1g,pp2g $CARDS
