"""FlashInfer 0.7.6: wrong results for several queries per sequence when the history is cut into pieces and a piece lies
entirely behind the end of the real one. That is why co-read groups keep their history whole (coread.py, disable_split_kv).
One query per sequence (q = 1) is fine. usage: ./run035.sh tests/selfspec_modes/flashinfer_split_history.py  (one card)

Does a FlashInfer plan (fa2 decode, CUDA graph, history cut into pieces) stay right for groups of q rows when the real history is
shorter than the one planned for, or after planning again? The reference plans every row on its own with the exact lengths."""
import numpy as np
import torch
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

HEADS, DIM, PAGE, DEV = 16, 128, 16, torch.device("cuda:0")
workspace = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)


def wrappers(tables, lengths, q, layers, workspace):
    """One planned wrapper per layer. tables: [layer][sequence] -> page ids; lengths: per sequence."""
    out = []
    n = len(lengths)
    pages = [-(-l // PAGE) for l in lengths]
    indptr = torch.tensor([0] + list(np.cumsum(pages)), dtype=torch.int32)
    last = torch.tensor([l - (p - 1) * PAGE for l, p in zip(lengths, pages)], dtype=torch.int32)
    for layer in range(layers):
        w = BatchDecodeWithPagedKVCacheWrapper(
            workspace, "HND", use_cuda_graph=True, paged_kv_indptr_buffer=torch.zeros(n + 1, dtype=torch.int32, device=DEV),
            paged_kv_indices_buffer=torch.zeros(int(indptr[-1]), dtype=torch.int32, device=DEV),
            paged_kv_last_page_len_buffer=torch.zeros(n, dtype=torch.int32, device=DEV), use_tensor_cores=True, backend="fa2")
        w.plan(indptr, torch.from_numpy(np.concatenate([tables[layer][s] for s in range(n)]).astype(np.int32)), last, HEADS, HEADS, DIM, PAGE,
               q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=q)
        out.append(w)
    return out


def check(groups, q, planned, real, replanned=None):
    most = max(planned, real, replanned or 0)
    pages = -(-most // PAGE)
    kv = torch.randn(groups * pages, HEADS, PAGE, 2 * DIM, device=DEV, dtype=torch.bfloat16)
    keys, values = kv.split(DIM, dim=-1)
    ids = np.arange(groups * pages).reshape(groups, pages)
    queries = torch.randn(groups * q, HEADS, DIM, device=DEV, dtype=torch.bfloat16)
    table = [[ids[g, : -(-(real - q + 1 + j) // PAGE)] for g in range(groups) for j in range(q)]]
    (ref,) = wrappers(table, [real - q + 1 + j for g in range(groups) for j in range(q)], 1, 1, workspace)
    want = ref.run(queries, (keys, values)).float()
    # the group wrapper: buffers of its own, planned for `planned` tokens
    indptr = torch.zeros(groups + 1, dtype=torch.int32, device=DEV)
    indices = torch.zeros(groups * pages, dtype=torch.int32, device=DEV)
    last = torch.zeros(groups, dtype=torch.int32, device=DEV)
    w = BatchDecodeWithPagedKVCacheWrapper(workspace, "HND", use_cuda_graph=True, paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last,
                                           use_tensor_cores=True, backend="fa2")

    def plan(length):
        p = -(-length // PAGE)
        w.plan(torch.arange(groups + 1, dtype=torch.int32) * p, torch.from_numpy(ids[:, :p].reshape(-1).astype(np.int32)), torch.full((groups,), length - (p - 1) * PAGE, dtype=torch.int32),
               HEADS, HEADS, DIM, PAGE, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=q)

    def lengths(length):        # what the engine does on the GPU: the real lengths and pages
        p = -(-length // PAGE)
        indptr.copy_(torch.arange(groups + 1, dtype=torch.int32, device=DEV) * p)
        indices[: groups * p] = torch.from_numpy(ids[:, :p].reshape(-1).astype(np.int32)).to(DEV)
        last.fill_(length - (p - 1) * PAGE)

    plan(planned)
    out = torch.empty_like(queries)
    w.run(queries, (keys, values), out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(queries, (keys, values), out=out)
    if replanned:
        plan(replanned)
    lengths(real)
    graph.replay()
    diff = (out.float() - want).abs().amax(dim=(1, 2)).view(groups, q)
    info = w._plan_info
    print(f"groups {groups} q {q} planned {planned}{f' then {replanned}' if replanned else ''} real {real}: split {bool(info[14])}  largest error of each row of group 0: "
          + " ".join(f"{x:.3f}" for x in diff[0].tolist()) + f"   scale {want.abs().max():.2f}")


for q in (1, 3, 5):
    check(1, q, 2112, 2112)
    check(1, q, 2112, 520)
    check(1, q, 2112, 2060)
    check(1, q, 576, 2100, 2112)
    check(2, q, 2112, 520)
    check(1, q, 2112, 2049)
