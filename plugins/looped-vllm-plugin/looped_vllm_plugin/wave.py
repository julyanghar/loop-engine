"""WaveFront self-speculation in the masked by-round engine (speculator_options {"mode": "wave", "draft_loops": d}).

A request has up to W = loops / d consecutive tokens in flight, d loops apart. Every call runs one loop on all of
them. After its first d loops a token proposes the next one, which starts in the next call; a token that has done
all loops gives the real next token. If that is the token in flight behind it, everything goes on; if not, the
tokens behind it are dropped and the right one starts. (WaveFront Decoding, arXiv 2609.23033.)

With W = 2 (Ouro, d = 2) a request has two rows: one in loops 2-3, one in loops 0-1, and every second call gives
a token, against eight calls for 1 + K tokens in the block mode (relay_rounds.draft_masked).

A step of the engine is as many calls as the model has loops, as without speculation. Within them every request
completes at least one token, also if nothing was in flight or everything was dropped in the last call of the step
before, so no request waits for another one. It completes at most W. vLLM schedules 1 + K rows per request for
this (num_speculative_tokens K = W - 1) and reads the j-th token a request completes from its row j, the same way
as in refill (LoopedModelState.run_refill_step): the id of a token started in here is written into vLLM's input
row when it completes, and vLLM's sampler accepts the row only if its own sample for the row before is that token.

Right or wrong is decided on the GPU. The host launches the same calls in either case and waits for nothing: the
rows of a dropped token stay in the batch until a new token takes them, marked as exited, so that they write no K/V.
"""
import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d


def wave_calls(ls, chunks, positions, loop_ctl, output, depth):
    """The calls of a step with own decode requests. Fills their rows of `output` and `depth` and returns the
    numbers of rows computed. `chunks`: the own prompt chunks of the step, which run one loop in every call."""
    from .relay_rounds import first_exit_of, masked_call

    model, device, state, total = ls.model, ls.device, ls.g_state, ls.total_loops
    input_batch, block_tables, _, _, kv_cache_config = ls.attn_args
    block_size = kv_cache_config.kv_cache_groups[0].block_size
    num_reqs = input_batch.num_reqs
    starts = input_batch.query_start_loc_np[: num_reqs + 1]
    reqs = np.flatnonzero(~input_batch.is_prefilling_np[:num_reqs])
    n, d, lanes = len(reqs), ls.spec_loops, ls.spec_drafts + 1
    rows = lanes * n
    reqs_dev = slice(0, n) if n == num_reqs else async_tensor_h2d(reqs, device, torch.int64)
    first_np = starts[reqs].astype(np.int64)
    first_row = async_tensor_h2d(first_np, device)
    room = async_tensor_h2d(np.diff(starts)[reqs], device, torch.int64)     # rows vLLM gave the request
    slot_np = input_batch.idx_mapping_np[:num_reqs][reqs]
    slot = input_batch.idx_mapping[:num_reqs][reqs_dev].to(torch.int64)
    go_on = async_tensor_h2d(ls.req_greedy[slot_np], device)                # may start tokens on its own
    table = block_tables[0][:num_reqs][reqs_dev]
    capacity = table.shape[1] * block_size
    ids = input_batch.input_ids                                             # vLLM's buffer
    head_token, head_position = ids[first_row].to(torch.int64), positions[first_row].to(torch.int64)
    # vLLM has reserved KV blocks for the rows it gave the request and K more positions (num_lookahead_tokens).
    last_position = torch.clamp(head_position + room + lanes - 2, max=capacity - 1)

    # What the last step left in flight, oldest = highest lane (lane l has done l * d loops). It counts if its
    # oldest token is the one vLLM now waits for; else the request starts over from that one.
    valid, token, position = ls.wave_valid[slot], ls.wave_token[slot], ls.wave_position[slot]      # [request, lane]
    oldest = (valid.to(torch.int64) * torch.arange(1, lanes + 1, device=device)).argmax(dim=1, keepdim=True)
    same = (valid.gather(1, oldest) & (token.gather(1, oldest) == head_token.unsqueeze(1))
            & (position.gather(1, oldest) == head_position.unsqueeze(1))).squeeze(1)
    valid = valid & same.unsqueeze(1)
    valid[:, 0] |= ~same
    token[:, 0] = torch.where(same, token[:, 0], head_token)
    position[:, 0] = torch.where(same, position[:, 0], head_position)
    # From here on one entry per buffer row: lane l is the rows l * n .. (l + 1) * n - 1, the oldest lane last.
    valid, token, position = valid.t().reshape(-1), token.t().reshape(-1), position.t().reshape(-1)
    lane = [slice(l * n, (l + 1) * n) for l in range(lanes)]
    oldest, behind = lane[-1], lane[-2]
    tables, ctl = table.repeat(lanes, 1), loop_ctl[first_row].repeat(lanes, 1)

    def place():
        """All tokens in flight into the buffers the calls read, the ones in lane 0 at their first loop."""
        at = torch.where(valid, position, 0)
        block = tables.gather(1, torch.div(at, block_size, rounding_mode="floor").unsqueeze(1)).squeeze(1)
        model.loop_graph_begin(state, lane[0], model.embed_input_ids(torch.where(valid[lane[0]], token[lane[0]], 0)))
        state["done"][:rows] |= ~valid
        ls.g_base_table[:rows], ls.g_ctl[:rows] = tables, ctl
        ls.g_positions[:rows] = at.to(ls.g_positions.dtype)
        ls.g_seq_lens[:rows] = (at + 1).to(ls.g_seq_lens.dtype)
        ls.g_base_slots[0, :rows] = (block.to(torch.int64) * block_size + at % block_size).to(ls.g_base_slots.dtype)
        # Every beat: when exited rows were dropped, borrowed rows (guests) may have used the places behind the rest,
        # and their last loop is their card's share.
        ls.g_last_loop[:rows] = total - 1
        ls.masked_plan = None

    for l in range(1, lanes):
        for name, buffer in state.items():
            buffer[lane[l]] = ls.spec_state[name][slot, l - 1]
        state["depth"][lane[l]] = float(l * d)
    place()
    first_exit = first_exit_of(ls, ls.step_ctl_np[first_np])
    # Upper bound of every length in this step: a request starts at most 2 * W - 1 positions, from the one it waits for.
    bound = np.minimum(input_batch.num_computed_tokens_np[:num_reqs][reqs] + 2 * lanes - 1, capacity)
    seq_bound = torch.from_numpy(np.tile(bound, lanes).astype(np.int32))
    # Leave the rows that have exited out of the last loop? As in the other modes: only in a step of decode rows and
    # nothing else. The host reads the exit flags once every d calls for it.
    may_drop = 0 < model.loop_shrink_rows <= n and not chunks and d > 1 and first_exit < total
    ls.profile.mark("fill")

    # Completed tokens go to these; the last row takes what must not go anywhere.
    count = output.shape[0]
    outputs, depths = output.new_zeros((count + 1, output.shape[1])), depth.new_zeros(count + 1)
    out_ids = torch.cat([ids[:count], ids.new_zeros(1)])
    completed = torch.zeros(n, dtype=torch.int64, device=device)
    calls, mixed = [], dict(context=None)
    for beat in range(lanes):
        left, dropped_rows, lengths = rows, None, seq_bound
        for c in range(d):
            if c == d - 1 and may_drop and not ls.guests.tasks:
                ls.guests.poll()
                if not ls.guests.tasks:
                    dropped_rows = drop_exited(ls, rows - n, n)
                    if dropped_rows is not None:
                        left = rows - n + len(dropped_rows[0])
                        lengths = torch.from_numpy(np.concatenate([bound] * (lanes - 1) + [bound[dropped_rows[0]]]).astype(np.int32))
                ls.profile.mark("shrink")
            loops = np.repeat([l * d + c for l in range(lanes)], n)[:left]
            later = max((total - 1 - l * d - c for l in range(lanes) if l * d + c + 1 >= first_exit), default=0)
            calls.append(masked_call(ls, left, lengths, chunks, torch.from_numpy(loops.astype(np.int64)), (later, True), mixed))
        done, hidden, out, exit_depth = state["done"], state["hidden"], state["out"][oldest], state["exit_depth"][oldest]
        if dropped_rows is not None:
            keep, places, kept_out, kept_depth = dropped_rows
            kept_out[places], kept_depth[places] = out[: len(keep)], exit_depth[: len(keep)]
            out, exit_depth = kept_out, kept_depth
        # A token that exited proposes from its exit loop.
        young = lane[0]
        read = torch.cat([out, torch.where(done[young].unsqueeze(-1), state["out"][young], hidden[young])])
        real, proposed = model.compute_logits(read).argmax(-1).view(2, n)

        deliver = valid[oldest] & (completed < room)
        row = torch.where(deliver, first_row + completed, count)
        outputs[row], depths[row], out_ids[row] = out.to(outputs.dtype), exit_depth, token[oldest].to(out_ids.dtype)
        completed = completed + deliver
        right = deliver & go_on & valid[behind] & (token[behind] == real)
        restart = deliver & go_on & ~right
        wrong = (valid[oldest] & ~right).repeat(lanes - 1)      # also: no row left for this token, or the request may not go on
        valid[: rows - n] &= ~wrong
        # Every token moves up one lane, and the next one starts in lane 0.
        # A token started by the last beat runs in the next step only, which has reserved its own blocks by then.
        next_position = torch.where(restart, position[oldest] + 1, position[young] + 1)
        next_valid = (restart | valid[young]) & (next_position <= (last_position if beat < lanes - 1 else capacity - 1))
        token = torch.cat([torch.where(restart, real, proposed), token[: rows - n]])
        position = torch.cat([next_position, position[: rows - n]])
        valid = torch.cat([next_valid, valid[: rows - n]])
        if beat < lanes - 1:
            for buffer in state.values():
                buffer[n:rows] = buffer[: rows - n].clone()
            place()
            mixed["context"] = None
        ls.profile.mark("verify")

    ls.wave_valid[slot], ls.wave_token[slot], ls.wave_position[slot] = valid.view(lanes, n).t(), token.view(lanes, n).t(), position.view(lanes, n).t()
    for l in range(1, lanes):
        for name, buffer in state.items():
            ls.spec_state[name][slot, l - 1] = buffer[lane[l - 1]]
    output.copy_(outputs[:count])
    depth.copy_(depths[:count])
    ids[:count] = out_ids[:count]
    ls.profile.mark("output")
    return calls


def drop_exited(ls, first, n):
    """Read which of the n buffer rows from row `first` on (the last ones in use) have exited, and move the others to
    their front. None if that does not lead to a smaller graph, else (old places of the rows left, on the host and on
    the GPU, copies of the outputs and exit loops of all n rows)."""
    state = ls.g_state
    tail = slice(first, first + n)
    keep = np.flatnonzero(~state["done"][tail].cpu().numpy())       # the host waits for the GPU here
    m = len(keep)
    size = lambda k: next(s for s in ls.graph_sizes if s >= k)
    if size(first + m) == size(first + n):
        return None
    out, exit_depth = state["out"][tail].clone(), state["exit_depth"][tail].clone()
    places = async_tensor_h2d(keep, ls.device)
    if m:
        for buffer in (*state.values(), ls.g_positions, ls.g_seq_lens, ls.g_base_table, ls.g_ctl):
            buffer[first : first + m] = buffer[tail][places]
        ls.g_base_slots[0, first : first + m] = ls.g_base_slots[0, tail][places]
    ls.masked_plan = None
    return keep, places, out, exit_depth
