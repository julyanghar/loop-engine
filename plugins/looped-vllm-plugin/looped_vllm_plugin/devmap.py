"""12/11 第五猜想“混合负载下固定 PP 对按轮 PP”第 1 步：让 vLLM 的几个 PP 段放在同一张卡上。

环境变量 OURO_PP_DEVICE_MAP 设了才装，不设时什么都不做。
值是逗号分隔的卡号（CUDA_VISIBLE_DEVICES 里的序号），第 i 个数是第 i 个 worker 用哪张卡。例：
  OURO_PP_DEVICE_MAP=0,1,0,1,0,1,0,1   PP=8，段 0、2、4、6 在卡 0，段 1、3、5、7 在卡 1（按层切的固定 PP）
  OURO_PP_DEVICE_MAP=0,0,1,1           PP=4，段 0、1 在卡 0，段 2、3 在卡 1（按轮切，两张卡各两个进程，陪跑的对照）

做法：vLLM 的 worker 在 init_device 里用 ParallelConfig.get_local_gpu_index(local_rank) 算自己用哪张卡，
之后建通信组也用这个数，所以只包这一个方法。另外要满足三件事（都在启动脚本里做，不在这里）：
  - distributed_executor_backend="mp"（否则 vLLM 会因为“进程数多于卡数”直接报错）；
  - NCCL_MULTI_RANK_GPU_ENABLE=1（NCCL 2.30 默认不许两个 rank 在同一张卡上）；
  - 每个进程的显存用 kv_cache_memory_bytes 定死（几个进程同时测显存会互相算错）。
"""
import os
import sys


def install():
    spec = os.environ.get("OURO_PP_DEVICE_MAP")
    if not spec:
        return
    mapping = [int(x) for x in spec.split(",")]
    from vllm.config.parallel import ParallelConfig

    if getattr(ParallelConfig, "_ouro_devmap", None) is not None:
        return
    orig = ParallelConfig.get_local_gpu_index

    def get_local_gpu_index(self, local_rank, dp_local_rank=None):
        idx = orig(self, local_rank, dp_local_rank)
        return mapping[idx]

    ParallelConfig.get_local_gpu_index = get_local_gpu_index
    ParallelConfig._ouro_devmap = mapping
    print(f"OURO_PP_DEVICE_MAP applied {mapping} pid={os.getpid()}", file=sys.stderr, flush=True)
