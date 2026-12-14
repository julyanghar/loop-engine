"""合作组用的 custom all-reduce 小类（第 8 步小测试 3 第 2、3 部分）。

为什么要自己写：vLLM 的 CustomAllreduce 只给名字是 "tp" 的组建，而且要一个登记在 torch.distributed 里的进程组来交换
IPC 句柄；合作组是两个互不相干的 worker 进程临时拼的，没有共同的 torch 分布式世界。这个小类直接调 vLLM 编译好的
同一套 kernel（vllm._custom_ops 的 init_custom_ar / register_buffer / all_reduce / get_graph_buffer_ipc_meta /
register_graph_buffers），IPC 句柄经无状态组（StatelessProcessGroup，底下是一个 TCPStore）的 all_gather_obj 交换。
四段写法照 vllm/distributed/device_communicators/custom_all_reduce.py 的 CustomAllreduce：
  1. 建缓冲：一块同步用的元数据加中转区、一块预先登记的输入缓冲，两边互相打开对方的句柄；
  2. 大小门槛：字节数是 16 的倍数、小于 max_size、dtype 是 float32 / float16 / bfloat16、内存连续；
  3. 不录图时：输入先拷进登记过的缓冲再算；
  4. 录图时：直接用图里的输入缓冲，录完以后两边一起把这些缓冲的 IPC 句柄登记进去。
接口和 CustomAllreduce 对得上（disabled、should_custom_ar、custom_all_reduce、capture、close），所以可以直接挂到
CudaCommunicator.ca_comm 上，GroupCoordinator.graph_capture() 也会进它的 capture()。
"""
from contextlib import contextmanager

import torch


class CoopAllreduce:
    def __init__(self, store_group, device, max_size=8192 * 1024, fully_connected=False):
        from vllm import _custom_ops as ops

        self.ops = ops
        self.store_group = store_group  # StatelessProcessGroup：rank、world_size、all_gather_obj
        self.rank = store_group.rank
        self.world_size = store_group.world_size
        assert self.world_size == 2, "只写了两张卡的情况"
        self.device = torch.device(device)
        self.max_size = max_size
        self.fully_connected = fully_connected
        self.disabled = False
        self._IS_CAPTURING = False
        # 1. 建缓冲
        self.meta_ptrs = self._shared_buffer(ops.meta_size() + max_size)
        self.buffer_ptrs = self._shared_buffer(max_size)
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        self._ptr = ops.init_custom_ar(self.meta_ptrs, self.rank_data, self.rank, fully_connected)
        ops.register_buffer(self._ptr, self.buffer_ptrs)

    def _shared_buffer(self, size_in_bytes):
        pointer, handle = self.ops.allocate_shared_buffer_and_handle(size_in_bytes)
        handles = self.store_group.all_gather_obj(handle)
        return [pointer if i == self.rank else self.ops.open_mem_handle(h) for i, h in enumerate(handles)]

    # 2. 大小门槛
    def should_custom_ar(self, inp):
        if self.disabled or inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        size = inp.numel() * inp.element_size()
        return size % 16 == 0 and size < self.max_size and inp.is_contiguous()

    # 3、4. 不录图 / 录图
    def custom_all_reduce(self, inp):
        if self.disabled or not self.should_custom_ar(inp):
            return None
        out = torch.empty_like(inp)
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                self.ops.all_reduce(self._ptr, inp, out, 0, 0)
            return out  # 预热那一遍只照样分配
        self.ops.all_reduce(self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size)
        return out

    @contextmanager
    def capture(self):
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        handle, offset = self.ops.get_graph_buffer_ipc_meta(self._ptr)
        all_data = self.store_group.all_gather_obj((handle, offset))
        self.ops.register_graph_buffers(self._ptr, [d[0] for d in all_data], [d[1] for d in all_data])

    def close(self):
        if not self.disabled and self._ptr:
            self.ops.dispose(self._ptr)
            self._ptr = 0
            self.ops.free_shared_buffer(self.meta_ptrs[self.rank])
            self.ops.free_shared_buffer(self.buffer_ptrs[self.rank])
        self.disabled = True
