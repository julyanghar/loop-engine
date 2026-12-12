#!/bin/bash
# Run a python script in the vllm-0.35 env without `conda activate`.
# CUDA_HOME must point at the env's own CUDA 13.2 toolkit, otherwise flashinfer's
# JIT picks /usr/bin/nvcc (CUDA 12.4) and fails with "Unknown option --compress-mode".
# Override the env location with VLLM_ENV if it lives elsewhere.
E=${VLLM_ENV:-/home/yilin/anaconda3/envs/vllm-0.35}
export CUDA_HOME=$E/lib/python3.12/site-packages/nvidia/cu13
export PATH=$E/bin:$CUDA_HOME/bin:$PATH
exec $E/bin/python "$@"
