"""FlashInfer plans for the masked by-round graphs, made without asking the GPU for the sequence lengths.

FlashInfer plans every attention call on the host. With self-speculation the host does not know how long a
request is (how many proposals were kept is decided on the GPU), so vLLM's builder reads the lengths back
before every plan, and the host waits for all the work it has launched. A by-round step with self-speculation
has several such plans (one per draft pass, two for the verification).

The plan only decides into how many pieces each row's history is cut. The kernel takes the length itself from
two small GPU buffers (page counts and the fill of the last page) and clamps every piece to it: a piece behind
the end of the history has no tokens. A plan made for longer histories than the real ones is therefore valid.
So the host plans with upper bounds, keeps the plan of every graph size as long as it has enough pieces for
every row, and the real lengths are written into the two buffers on the GPU.

For graphs of more rows than FlashInfer ever cuts (2 * SMs / heads: 17 rows on this GPU for Ouro) a plan does
not depend on the lengths at all, so one plan serves the whole run.
"""
import os

import numpy as np
import torch

from vllm.v1.attention.backends.utils import PAD_SLOT_ID

# A plan is made for histories this many tokens longer than the bounds given, so that it lasts as they grow.
SLACK = int(os.environ.get("LOOPED_PLAN_SLACK", 64))
# Tests only: LOOPED_PLAN_ALWAYS=1 makes a new plan whenever the rows of a call change.
ALWAYS = os.environ.get("LOOPED_PLAN_ALWAYS") == "1"


def write_lengths(seq_lens, page_size, indptr, last_page_len):
    """The two buffers the kernel reads the lengths from, out of `seq_lens` (GPU, one entry per row).
    indptr[0] is always 0."""
    pages = torch.div(seq_lens + page_size - 1, page_size, rounding_mode="floor")
    indptr[1:].copy_(torch.cumsum(pages, dim=0))
    last_page_len.copy_(torch.where(pages > 0, seq_lens - (pages - 1) * page_size, 0))


class RoundPlans:
    def __init__(self, loop_state):
        self.ls = loop_state
        self.plans = {}      # rows of the graph -> (tokens per piece, pieces planned per row), None if rows are never cut
        self.made = 0        # plans made so far, and row sets that needed none
        self.reused = 0

    def set_rows(self, n, padded, bound):
        """The next graph calls run the first n buffer rows on the graph of `padded` rows. g_seq_lens holds
        the real lengths on the GPU; bound (host) holds upper bounds of them."""
        ls = self.ls
        if not ls.host_planners:
            ls.graph_attn(n, padded, bound)
            return
        table_tokens = ls.g_block_table.shape[1] * self.page_size()
        if ALWAYS or padded not in self.plans or not self.covers(padded, bound):
            ls.graph_attn(n, padded, torch.clamp(bound + SLACK, max=table_tokens))
            self.read_plan(padded)
            self.made += 1
        else:
            ls.g_seq_lens[n:padded] = 0
            ls.g_slots[:, n:padded] = PAD_SLOT_ID
            ls.g_base_slots[:, n:padded] = PAD_SLOT_ID
            self.reused += 1
        for builder in ls.host_planners:
            write_lengths(ls.g_seq_lens[:padded], self.page_size(), builder.paged_kv_indptr.gpu[: padded + 1],
                          builder.paged_kv_last_page_len.gpu[:padded])

    def page_size(self):
        return self.ls.attn_args[4].kv_cache_groups[0].block_size

    def read_plan(self, padded):
        """What FlashInfer has just planned for the graph of `padded` rows, from its own host buffer (the
        layout is PrefillPlanInfo in flashinfer's scheduler.cuh)."""
        wrapper = self.ls.host_planners[0]._decode_wrappers_cudagraph[padded, 1]
        info = wrapper._plan_info
        if not info[14]:           # split_kv
            self.plans[padded] = None
            return
        buffer = wrapper._pin_memory_int_workspace_buffer.view(torch.uint8).numpy()
        chunk = int(buffer[info[9] : info[9] + 4].view(np.int32)[0])
        pieces = np.diff(buffer[info[8] : info[8] + 4 * (padded + 1)].view(np.int32)).copy()
        self.plans[padded] = (chunk, pieces)

    def covers(self, padded, bound):
        plan = self.plans[padded]
        if plan is None:
            return True
        chunk, pieces = plan
        page = self.page_size()
        tokens = (bound.numpy().astype(np.int64) + page - 1) // page * page
        return bool((-(-tokens // chunk) <= pieces[: len(tokens)]).all())

    def patch_prompt_call(self, metadata, seq_lens, folded):
        """After the metadata of an eager call was built from upper bounds: the real lengths (GPU) into the buffers
        the kernels read, and the page ids packed to them. The builder plans two kernels: one for the one-token rows
        at the front, one for the rest."""
        count, rows = seq_lens.shape[0], next(iter(metadata.values()))
        for builder in self.ls.host_planners:
            indptr, last_page_len = builder.paged_kv_indptr.gpu[: count + 1], builder.paged_kv_last_page_len.gpu[:count]
            write_lengths(seq_lens, self.page_size(), indptr, last_page_len)
            d = rows.num_decodes
            for part, first, end in ((rows.decode, 0, d), (rows.prefill, d, count)):
                if end > first:
                    part.wrapper._paged_kv_indptr_buf.copy_(indptr[first : end + 1])
                    part.wrapper._paged_kv_last_page_len_buf.copy_(last_page_len[first:end])
        self.ls.repoint_pages(folded.shape[0], folded)
