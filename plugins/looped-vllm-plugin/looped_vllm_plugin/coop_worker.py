"""Worker-side half of the round relay.

A long request is computed by two cards: the home card runs the first loops of every
token, the helper card the remaining loops. These functions run inside a unit's GPU
worker (sent with `collective_rpc`), between that unit's own steps. They call the
layers of the worker's own model directly, so no second copy of the weights exists;
the K/V of each loop goes to the KV tensors the unit already owns, in blocks the engine
process borrowed from that unit's block pool.

Two ways a half is executed:
  * several tokens (a prompt chunk): the layers are called one by one. For chunks of
    several hundred tokens the GPU is the limit and this costs about what the compiled
    path costs.
  * one token (an output token): launching the kernels one by one would take several
    times longer than computing them, so the half is a CUDA graph over static buffers,
    captured once per set of loops (LOOPED_COOP_DECODE_GRAPH=0 turns this off).

Only what the two halves need is here; which half runs when is decided in coop.py.
"""
import contextlib
import os
import time

import torch


@contextlib.contextmanager
def _c_kernels():
    """RMSNorm and RoPE through vLLM's C kernels while the relay calls the layers.

    With compilation on, vLLM's choice for these ops is a plain PyTorch version that the
    compiler fuses into one kernel. Called without the compiler that version is many small
    kernels. LOOPED_COOP_KERNELS=native keeps vLLM's choice.
    """
    if os.environ.get("LOOPED_COOP_KERNELS") == "native":
        yield
        return
    from vllm.ir.op import IrOp
    from vllm.platforms import current_platform

    current_platform.import_ir_kernels()
    with contextlib.ExitStack() as stack:
        for op in IrOp.registry.values():
            impl = op.impls.get("vllm_c")
            if impl is not None and impl.supported:
                stack.enter_context(op.set_priority(["vllm_c", "native"] if "native" in op.impls else ["vllm_c"]))
        yield


def _run_loops(inner, positions, h, loops):
    for d in loops:
        residual = None
        for layer in inner.layers[inner.start_layer : inner.end_layer]:
            h, residual = layer(positions, h, d, residual)
        h, _ = inner.norm(h, residual)
    return h


def _forward_context(worker, block_ids, positions, seq_len, prefilling):
    """Forward context for one sequence: queries at `positions`, context up to `seq_len`, KV in `block_ids`."""
    from vllm.forward_context import create_forward_context
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer

    runner = worker.model_runner
    device = runner.device
    kv_cache_config = runner.kv_cache_config
    block_size = kv_cache_config.kv_cache_groups[0].block_size
    width = max(len(block_ids), runner.max_model_len // block_size + 1)
    table = torch.zeros((1, width), dtype=torch.int32, device=device)
    table[0, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32, device=device)
    block = table[0].to(torch.int64)[torch.div(positions, block_size, rounding_mode="floor")]
    slots = (block * block_size + positions % block_size).unsqueeze(0)
    n = positions.shape[0]
    query_start = torch.tensor([0, n], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    metadata = build_attn_metadata(
        attn_groups=runner.attn_groups,
        num_reqs=1,
        num_tokens=n,
        query_start_loc_gpu=query_start.to(device),
        query_start_loc_cpu=query_start,
        max_query_len=n,
        seq_lens=seq_lens.to(device),
        max_seq_len=seq_len,
        block_tables=(table,),
        slot_mappings=slots,
        kv_cache_config=kv_cache_config,
        seq_lens_cpu_upper_bound=seq_lens,
        positions=positions,
        is_prefilling=torch.tensor([prefilling]),
    )
    slot_mapping = build_slot_mappings_by_layer(slots, kv_cache_config)
    return create_forward_context(metadata, worker.vllm_config, slot_mapping=slot_mapping)


@torch.inference_mode()
def relay_half(worker, block_ids, start, end, loops, token_ids=None, hidden=None, sample=False, keep_hidden=True):
    """Run positions [start, end) of one request through `loops` on this card.

    token_ids: the tokens at these positions (first half; they are embedded here).
    hidden:    CPU tensor with the hidden states left by the other card (second half).
    Returns a dict: "ms" (GPU time of this half), "hidden" (CPU tensor, when keep_hidden),
    "token" (greedy next token after the last position, when sample).
    """
    from vllm.forward_context import override_forward_context

    if end - start == 1 and os.environ.get("LOOPED_COOP_DECODE_GRAPH") != "0":
        return _one_token_half(worker, block_ids, start, tuple(loops), token_ids, hidden, sample, keep_hidden)
    runner = worker.model_runner
    model = runner.model
    device = runner.device
    torch.cuda.synchronize(device)  # the unit's previous step may still be running; do not count it
    t0 = time.perf_counter()
    positions = torch.arange(start, end, dtype=torch.int64, device=device)
    if token_ids is not None:
        h = model.embed_input_ids(torch.tensor(token_ids, dtype=torch.int64, device=device))
    else:
        h = hidden.to(device)
    context = _forward_context(worker, block_ids, positions, end, prefilling=end - start > 1)
    with override_forward_context(context), _c_kernels():
        h = _run_loops(model.model, positions, h, loops)
    out = {}
    if sample:
        out["token"] = int(model.compute_logits(h[-1:]).argmax(dim=-1))
    if keep_hidden:
        out["hidden"] = h.cpu()
    torch.cuda.synchronize(device)
    out["ms"] = (time.perf_counter() - t0) * 1e3
    return out


# ---- one-token halves on CUDA graphs


class _OneToken:
    """Static buffers the one-token graphs read and write, and the graphs captured so far."""


def _one_token_state(worker):
    st = getattr(worker, "_looped_relay_one_token", None)
    if st is not None:
        return st
    runner = worker.model_runner
    device = runner.device
    block_size = runner.kv_cache_config.kv_cache_groups[0].block_size
    weight = next(runner.model.parameters())
    st = _OneToken()
    st.block_size = block_size
    st.token = torch.zeros(1, dtype=torch.int64, device=device)
    st.hidden_in = torch.zeros(1, runner.model.config.hidden_size, dtype=weight.dtype, device=device)
    st.hidden_out = torch.zeros_like(st.hidden_in)
    st.token_out = torch.zeros(1, dtype=torch.int64, device=device)
    st.positions = torch.zeros(1, dtype=torch.int64, device=device)
    st.seq_lens = torch.ones(1, dtype=torch.int32, device=device)
    st.query_start_cpu = torch.tensor([0, 1], dtype=torch.int32)
    st.query_start = st.query_start_cpu.to(device)
    st.table = torch.zeros((1, runner.max_model_len // block_size + 1), dtype=torch.int32, device=device)
    st.slots = torch.zeros((1, 1), dtype=torch.int64, device=device)
    st.pool = torch.cuda.graph_pool_handle()  # the unit's own graphs keep vLLM's pool to themselves
    st.graphs = {}
    # FlashInfer plans every attention call on the host, into buffers its kernels read. A graph keeps the
    # addresses it was captured with. vLLM's builder plans into fixed buffers only when `enable_cuda_graph`
    # is set, which it is when vLLM runs its own full graphs; for engines without them the flag is turned
    # on around our builds (same remedy as loop_state.prepare_host_planners).
    st.planners = []
    for group in (g for groups in runner.attn_groups for g in groups):
        if group.backend.get_name() != "FLASHINFER":
            continue
        for builder in group.metadata_builders:
            if builder.flashinfer_trtllm_api_decode_kernel is not None:
                continue  # that decode kernel reads the block table and the lengths on the GPU
            if not hasattr(builder, "_decode_wrappers_cudagraph"):
                builder._decode_wrappers_cudagraph = {}
                builder._decode_cudagraph_max_bs = 1
            st.planners.append(builder)
    worker._looped_relay_one_token = st
    return st


def _one_token_context(worker, st, seq_len, for_capture):
    """Attention metadata over the static buffers. For FlashInfer this is also what plans the call,
    so it runs before every replay."""
    from vllm.forward_context import create_forward_context
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer

    runner = worker.model_runner
    kv_cache_config = runner.kv_cache_config
    before = [b.enable_cuda_graph for b in st.planners]
    for b in st.planners:
        b.enable_cuda_graph = True
    try:
        metadata = build_attn_metadata(
            attn_groups=runner.attn_groups,
            num_reqs=1,
            num_tokens=1,
            query_start_loc_gpu=st.query_start,
            query_start_loc_cpu=st.query_start_cpu,
            max_query_len=1,
            seq_lens=st.seq_lens,
            max_seq_len=runner.max_model_len if for_capture else seq_len,
            block_tables=(st.table,),
            slot_mappings=st.slots,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=torch.tensor([seq_len], dtype=torch.int32),
            positions=st.positions,
            is_prefilling=torch.zeros(1, dtype=torch.bool),
            for_cudagraph_capture=for_capture,
        )
    finally:
        for b, flag in zip(st.planners, before):
            b.enable_cuda_graph = flag
    return create_forward_context(metadata, worker.vllm_config, slot_mapping=build_slot_mappings_by_layer(st.slots, kv_cache_config))


def _capture_one_token(worker, st, key, seq_len):
    """Capture the graph of one kind of one-token half. The buffers hold a real token, so running the
    half more than once here stores the same K/V again."""
    from vllm.compilation.cudagraph_pool import capture_pool
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context

    loops, from_token, sample = key
    runner = worker.model_runner
    model = runner.model
    device = runner.device

    def run():
        h = model.embed_input_ids(st.token) if from_token else st.hidden_in
        h = _run_loops(model.model, st.positions, h, loops)
        st.hidden_out.copy_(h)
        if sample:
            st.token_out.copy_(model.compute_logits(h).argmax(dim=-1))

    torch.cuda.synchronize(device)
    with graph_capture(device) as capture, _c_kernels():
        context = _one_token_context(worker, st, seq_len, for_capture=True)
        with override_forward_context(context):
            run()  # once without the graph, so that anything lazy happens outside it
            graph = torch.cuda.CUDAGraph()
            with capture_pool(st.pool, worker.vllm_config) as pool, torch.cuda.graph(graph, pool, stream=capture.stream):
                run()
    torch.cuda.synchronize(device)
    st.graphs[key] = graph


def _one_token_half(worker, block_ids, position, loops, token_ids, hidden, sample, keep_hidden):
    runner = worker.model_runner
    device = runner.device
    st = _one_token_state(worker)
    torch.cuda.synchronize(device)  # the unit's previous step may still be running; do not count it
    t0 = time.perf_counter()
    st.table[0, : len(block_ids)] = torch.tensor(block_ids, dtype=torch.int32, device=device)
    st.positions[0] = position
    st.seq_lens[0] = position + 1
    st.slots[0, 0] = block_ids[position // st.block_size] * st.block_size + position % st.block_size
    if token_ids is not None:
        st.token[0] = token_ids[0]
    else:
        st.hidden_in.copy_(hidden)
    key = (loops, token_ids is not None, sample)
    if key not in st.graphs:
        _capture_one_token(worker, st, key, position + 1)
    _one_token_context(worker, st, position + 1, for_capture=False)
    st.graphs[key].replay()
    out = {}
    if sample:
        out["token"] = int(st.token_out)
    if keep_hidden:
        out["hidden"] = st.hidden_out.cpu()
    torch.cuda.synchronize(device)
    out["ms"] = (time.perf_counter() - t0) * 1e3
    return out


# ---- moving the K/V of some loops to the other card (to decode on the home card)
#
# The helper card collects the pages to send in a staging buffer (one copy inside the card), the home card
# copies the buffer across in one piece and puts the pages into its own blocks. One piece instead of one
# copy per page: submitting twelve thousand small copies costs more host time than the data takes to move
# (tests/coop_probe, part 3.1).


def _loop_kv(worker, loops):
    """The KV tensors of these loops, one per layer; the first dimension is the block."""
    runner = worker.model_runner
    inner = runner.model.model
    out = []
    for d in loops:
        for layer in inner.layers[inner.start_layer : inner.end_layer]:
            attn = layer.self_attn
            out.append(runner.kv_caches_by_layer[attn.attn[attn.kv_module_of_loop[d]].layer_name])
    return out


@torch.inference_mode()
def kv_stage(worker, batch_blocks, loops):
    """Sender, once: allocate the staging buffer for `batch_blocks` blocks of `loops`. Returns what the
    other card's worker needs to map it (CUDA IPC)."""
    from torch.multiprocessing.reductions import reduce_tensor

    kv = _loop_kv(worker, loops)
    stage = torch.empty((len(kv), batch_blocks) + tuple(kv[0].shape[1:]), dtype=kv[0].dtype, device=kv[0].device)
    worker._looped_kv_stage = stage
    return reduce_tensor(stage)[1], stage.device.index


@torch.inference_mode()
def kv_map(worker, args, device_index):
    """Receiver, once: map the sender's staging buffer into this process."""
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    # Both cards need a context in this process before the first large copy between them.
    torch.empty(1, device=worker.model_runner.device).copy_(torch.ones(1, device=f"cuda:{device_index}"))
    args = list(args)
    args[6] = device_index
    worker._looped_kv_peer = rebuild_cuda_tensor(*args)
    return str(worker._looped_kv_peer.device)


@torch.inference_mode()
def kv_gather(worker, block_ids, loops):
    """Sender: put the pages of these blocks, for every layer of `loops`, into the staging buffer."""
    device = worker.model_runner.device
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    ids = torch.tensor(block_ids, dtype=torch.int64, device=device)
    stage = worker._looped_kv_stage
    for i, kv in enumerate(_loop_kv(worker, loops)):
        stage[i, : len(block_ids)] = kv.index_select(0, ids)
    torch.cuda.synchronize(device)
    return {"ms": (time.perf_counter() - t0) * 1e3}


@torch.inference_mode()
def kv_pull(worker, block_ids, loops):
    """Receiver: copy the staged pages across and put them into these blocks."""
    device = worker.model_runner.device
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    local = worker._looped_kv_peer[:, : len(block_ids)].to(device)
    ids = torch.tensor(block_ids, dtype=torch.int64, device=device)
    for i, kv in enumerate(_loop_kv(worker, loops)):
        kv.index_copy_(0, ids, local[i])
    torch.cuda.synchronize(device)
    return {"ms": (time.perf_counter() - t0) * 1e3}


# ---- start-up


@torch.inference_mode()
def relay_warmup(worker, block_ids, first, second, sizes):
    """Run every kind of half before requests arrive: the first call of a kind sets up things that take
    up to a second, and the one-token halves capture their graphs. Returns the times of the calls of
    each kind, in order, ms."""
    hidden_size = worker.model_runner.model.config.hidden_size
    dtype = next(worker.model_runner.model.parameters()).dtype
    times = {}
    for name, loops, from_token in (("first", first, True), ("second", second, False)):

        def half(start, n):
            kwargs = dict(token_ids=[0] * n) if from_token else dict(hidden=torch.zeros(n, hidden_size, dtype=dtype))
            return round(relay_half(worker, block_ids, start, start + n, loops, sample=not from_token, keep_hidden=from_token, **kwargs)["ms"], 2)

        for n in sizes:
            times[f"{name} {n}"] = [half(0, n) for _ in range(2)]
        times[f"{name} one token"] = [half(sizes[-1], 1) for _ in range(3)]
    return times


@torch.inference_mode()
def relay_bench(worker, block_ids, first, second, cases):
    """Timing only (LOOPED_COOP_BENCH): each case is [kind, tokens, prefix, pause before it in ms], kind
    "first" or "second". The tokens are random; a "second" case continues from the hidden states of the
    last "first" case of the same size (all-zero inputs draw less power, and on a power-capped card that
    alone makes a half faster). The K/V of the prefix is whatever the blocks hold. Returns the ms of each case."""
    config = worker.model_runner.model.config
    dtype = next(worker.model_runner.model.parameters()).dtype
    generator = torch.Generator().manual_seed(0)
    hidden, out = {}, []
    for kind, n, h, pause in cases:
        if pause:
            time.sleep(pause / 1e3)
        if kind == "first":
            tokens = torch.randint(0, config.vocab_size, (n,), generator=generator).tolist()
            res = relay_half(worker, block_ids, h, h + n, first, token_ids=tokens)
            hidden[n] = res["hidden"]
        else:
            state = hidden.get(n)
            if state is None:
                state = torch.zeros(n, config.hidden_size, dtype=dtype)
            res = relay_half(worker, block_ids, h, h + n, second, hidden=state, sample=True, keep_hidden=False)
        out.append(round(res["ms"], 2))
    return out


def model_info(worker):
    """What the engine process needs to know about the model before it can plan a relay."""
    runner = worker.model_runner
    inner = runner.model.model
    cfg = runner.kv_cache_config
    return {
        "loops": int(inner.total_ut_steps),
        "block_size": int(cfg.kv_cache_groups[0].block_size),
        "kv_groups": len(cfg.kv_cache_groups),
        "max_model_len": int(runner.max_model_len),
    }
