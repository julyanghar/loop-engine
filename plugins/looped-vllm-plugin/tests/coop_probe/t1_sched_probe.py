"""小测试 1 第 0 部分（不用卡）：合作调度器在第一版配置下怎么排；借块对单卡单元有什么影响。

只建 vLLM 0.35.0 的调度器和块池，不加载权重、不起 worker。写法照 vLLM 自己的调度器单元测试
（tests/v1/core/utils.py 的 create_scheduler / create_requests、test_async_scheduler.py 的 PipelinedEngine），
没有 import 它们。

0a. 合作调度器（AsyncScheduler，max_num_seqs=1，每步预算 2,048 个 token，开分块 prefill）排一条 16,000 token 的
    长请求 R（max_tokens=8），后面跟一条 R2。引擎一侧用一个“在途队列”模拟：队列没满就再排一步，满了就把最老的
    一步的结果交回去。队列深度 1、2、3 各跑一遍。看六件事（见文末打印）。
0b. 另建一个调度器当单卡单元 A（开前缀缓存，64 块），从它的块池直接取 20 块（“借”），看空闲块数、被借走的带哈希的块、
    需要块数超过剩余空闲块的新请求、把借来的块交给另一个池释放时回到哪里。

用法：CUDA_VISIBLE_DEVICES= python t1_sched_probe.py <Ouro-1.4B 目录> <结果 json>
"""
import json
import sys
from collections import deque

import torch

BLOCK = 64
EOS = 2


def make_scheduler(model_dir, *, max_num_seqs, num_blocks, max_num_batched_tokens=2048, prefix_caching=False, pp_size=0):
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.structured_output import StructuredOutputManager

    model_config = ModelConfig(model=model_dir, trust_remote_code=True, dtype="float16", max_model_len=20000)
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens, max_model_len=20000,
        enable_chunked_prefill=True, long_prefill_token_threshold=0, async_scheduling=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    cache_config = CacheConfig(block_size=BLOCK, enable_prefix_caching=prefix_caching)
    vllm_config = VllmConfig(scheduler_config=scheduler_config, model_config=model_config, cache_config=cache_config)
    layer = FullAttentionManager.layer_config(AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32))
    group = KVCacheGroup(dict.fromkeys(["layer"], layer.spec), layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)
    kv_cache_config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[group])
    cache_config.num_gpu_blocks = num_blocks
    scheduler = AsyncScheduler(
        vllm_config=vllm_config, kv_cache_config=kv_cache_config, block_size=BLOCK,
        collect_stats=True, structured_output_manager=StructuredOutputManager(vllm_config),
    )
    if pp_size:
        # 照 vLLM 测试里 _create_async_pp_scheduler 的写法，在调度器这一层模拟 PP（真建 PP 要那么多张看得见的卡）
        from vllm.v1.core.sched.pp_utils import PPMicrobatchCap

        scheduler.decode_stagger = pp_size
        scheduler.use_pp = scheduler.skip_idle_steps = pp_size > 1
        scheduler.pp_microbatch_cap = PPMicrobatchCap.create(scheduler, pp_size)
    return scheduler


_hash_ready = False


def make_request(req_id, num_tokens, max_tokens, fill):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    global _hash_ready
    if not _hash_ready:
        init_none_hash(sha256)
        _hash_ready = True
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, EOS)
    return Request(
        request_id=req_id, prompt_token_ids=[fill] * num_tokens, sampling_params=params, pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


class Driver:
    """引擎一侧的模拟：在途队列没满就 schedule()，满了就处理最老的一步。worker 一侧只按调度器交给它的东西记账：
    一步排到了序列末尾就“采样”出一个 token，否则（prompt 的中间分块）不出 token。"""

    def __init__(self, scheduler, depth):
        self.scheduler, self.depth = scheduler, depth
        self.queue = deque()
        self.view = {}  # worker 眼里的请求：[序列长度, 已算的 token 数]
        self.log = []
        self.step = 0
        self.next_token = 1000

    def schedule(self):
        out = self.scheduler.schedule()
        self.step += 1
        new = [(r.req_id, len(r.prefill_token_ids), r.num_computed_tokens) for r in out.scheduled_new_reqs]
        self.log.append({
            "step": self.step,
            "scheduled": dict(out.num_scheduled_tokens),
            "new": [n[0] for n in new],
            "finished": sorted(out.finished_req_ids or ()),
            "preempted": sorted(out.preempted_req_ids or ()),
            "in_flight_steps": [s for _, _, s in self.queue],  # 排这一步的时候还没处理的步
        })
        self.queue.appendleft((out, new, self.step))

    def process(self):
        from vllm.v1.outputs import ModelRunnerOutput

        out, new, _ = self.queue.pop()
        for req_id in list(out.preempted_req_ids or ()) + list(out.finished_req_ids or ()):
            self.view.pop(req_id, None)
        for req_id, seq_len, computed in new:
            self.view[req_id] = [seq_len, computed]
        req_ids = list(out.num_scheduled_tokens.keys())
        sampled = []
        for req_id in req_ids:
            view = self.view.get(req_id)
            if view is None:
                sampled.append([])
                continue
            end = view[1] + out.num_scheduled_tokens[req_id]
            if end < view[0]:
                view[1] = end
                sampled.append([])
                continue
            sampled.append([self.next_token])
            self.next_token += 1
            view[1] = end
            view[0] = end + 1
        self.scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={}, pooler_output=[])
        )

    def run(self, max_steps=400, stop=None):
        for _ in range(max_steps):
            if not self.scheduler.has_requests() and not self.queue:
                return True
            if stop is not None and stop(self):
                return False
            scheduled = False
            if self.scheduler.has_requests() and len(self.queue) < self.depth:
                self.schedule()
                scheduled = True
            if scheduled and len(self.queue) < self.depth:
                continue
            if self.queue:
                self.process()
        return False


def part_0a(model_dir):
    prompt, out_tokens = 16000, 8
    prompt_blocks = prompt // BLOCK  # 250
    res = {"depths": {}}
    for depth in (1, 2, 3):
        scheduler = make_scheduler(model_dir, max_num_seqs=1, num_blocks=2 * (prompt_blocks + 2) + 1)
        scheduler.add_request(make_request("R", prompt, out_tokens, 7))
        scheduler.add_request(make_request("R2", prompt, out_tokens, 8))
        driver = Driver(scheduler, depth)
        finished = driver.run()
        log = driver.log
        # R 的 prompt 分块：按排出的先后累加
        chunks, done = [], 0
        for row in log:
            n = row["scheduled"].get("R", 0)
            if n and done < prompt:
                chunks.append({"step": row["step"], "range": [done, done + n], "in_flight_steps": row["in_flight_steps"]})
                done += n
        chunk_steps = [c["step"] for c in chunks]
        overlap = sum(1 for prev, c in zip(chunks, chunks[1:]) if prev["step"] in c["in_flight_steps"])
        last_chunk_step = chunk_steps[-1]
        after_last = next((row for row in log if row["step"] == last_chunk_step + 1), None)
        first_decode_while_last_chunk_in_flight = bool(
            after_last and after_last["scheduled"] == {"R": 1} and last_chunk_step in after_last["in_flight_steps"]
        )
        r_finished_step = next(row["step"] for row in log if "R" in row["finished"])
        r2_new_step = next(row["step"] for row in log if "R2" in row["new"])
        res["depths"][depth] = {
            "converged": finished,
            "schedule_calls": len(log),
            "1_max_requests_per_step": max(len(row["scheduled"]) for row in log),
            "2_R_chunk_ranges": [c["range"] for c in chunks],
            "2_chunks_scheduled_while_previous_in_flight": f"{overlap}/{len(chunks) - 1}",
            "3_next_schedule_after_last_chunk": after_last["scheduled"] if after_last else None,
            "3_first_decode_token_scheduled_while_last_chunk_in_flight": first_decode_while_last_chunk_in_flight,
            "4_R_in_finished_req_ids_at_step": r_finished_step,
            "4_R2_in_scheduled_new_reqs_at_step": r2_new_step,
            "4_R2_admitted_not_before_R_finished": r2_new_step >= r_finished_step,
            "R_decode_steps": [row["step"] for row in log if row["scheduled"].get("R") == 1 and row["step"] > last_chunk_step],
            "empty_schedule_calls": sum(1 for row in log if not row["scheduled"]),
        }

    # 5. 池子放得下 R 的 prompt、放不下它的 decode
    scheduler = make_scheduler(model_dir, max_num_seqs=1, num_blocks=prompt_blocks + 1)  # 另有一块是 vLLM 的空块
    scheduler.add_request(make_request("R", prompt, out_tokens, 7))
    driver = Driver(scheduler, 2)
    seen = {}

    def stop(d):
        for row in d.log:
            if "R" in row["preempted"] and "step" not in seen:
                seen["step"] = row["step"]
                seen["num_computed_tokens_after"] = scheduler.requests["R"].num_computed_tokens
                seen["status_after"] = scheduler.requests["R"].status.name
                seen["num_preemptions"] = scheduler.requests["R"].num_preemptions
        return "step" in seen and d.step >= seen["step"] + 6

    driver.run(max_steps=200, stop=stop)
    res["5_pool_fits_prompt_not_decode"] = {
        "pool_blocks_usable": prompt_blocks,
        "free_blocks_at_start": prompt_blocks,
        "R_preempted": "step" in seen,
        **seen,
        "schedule_calls_made": driver.step,
        "scheduled_after_preemption": [row["scheduled"] for row in driver.log if "step" in seen and row["step"] > seen["step"]],
        "tokens_delivered_to_R": len(scheduler.requests["R"].output_token_ids) if "R" in scheduler.requests else None,
    }

    # 6. 对照：把合作调度器配成 PP（每步预算 16,384，decode_stagger=2，PP 的小批上限）
    scheduler = make_scheduler(model_dir, max_num_seqs=1, num_blocks=2 * (prompt_blocks + 2) + 1, max_num_batched_tokens=16384, pp_size=2)
    scheduler.add_request(make_request("R", prompt, out_tokens, 7))
    driver = Driver(scheduler, 3)
    finished = driver.run()
    sizes = [row["scheduled"]["R"] for row in driver.log if row["scheduled"].get("R", 0) > 1]
    decode_steps = [row["step"] for row in driver.log if row["scheduled"].get("R") == 1]
    res["6_configured_as_pp"] = {
        "converged": finished,
        "prefill_chunk_sizes": sizes,
        "decode_scheduled_at_schedule_calls": decode_steps,
        "gaps_between_decode_schedule_calls": [b - a for a, b in zip(decode_steps, decode_steps[1:])],
        "empty_schedule_calls": sum(1 for row in driver.log if not row["scheduled"]),
        "schedule_calls": len(driver.log),
    }
    d = res["depths"]
    res["pass_1_to_4"] = bool(
        all(v["converged"] and v["1_max_requests_per_step"] <= 1 and v["4_R2_admitted_not_before_R_finished"] for v in d.values())
        and d[1]["2_chunks_scheduled_while_previous_in_flight"].startswith("0/")
        and all(d[k]["2_chunks_scheduled_while_previous_in_flight"].split("/")[0] == d[k]["2_chunks_scheduled_while_previous_in_flight"].split("/")[1] for k in (2, 3))
        and all(d[k]["3_first_decode_token_scheduled_while_last_chunk_in_flight"] for k in (2, 3))
    )
    return res


def part_0b(model_dir):
    from vllm.v1.core.block_pool import BlockPool

    scheduler = make_scheduler(model_dir, max_num_seqs=16, num_blocks=64, prefix_caching=True)
    pool = scheduler.kv_cache_manager.block_pool
    res = {"free_at_start": pool.get_num_free_blocks()}
    # 1. 两条假请求各 1,500 token、只出 1 个 token：跑完以后它们的整块带着前缀哈希回到空闲链表
    scheduler.add_request(make_request("a0", 1500, 1, 11))
    scheduler.add_request(make_request("a1", 1500, 1, 12))
    Driver(scheduler, 1).run()
    hashed = {b.block_id: b.block_hash for b in pool.blocks if b.block_hash is not None}
    res["after_two_requests"] = {
        "free": pool.get_num_free_blocks(),
        "free_blocks_with_hash": len(hashed),
        "leading_uncached_free_blocks": pool.get_num_uncached_free_blocks(64),
        "all_hashes_found_in_cache": all(pool.cached_block_hash_to_block.get_one_block(k) is not None for k in hashed.values()),
    }
    # 2. 借 20 块
    free_before = pool.get_num_free_blocks()
    borrowed = pool.get_new_blocks(20)
    borrowed_hashed = [b.block_id for b in borrowed if b.block_id in hashed]
    res["borrow_20"] = {
        "free_before": free_before,
        "free_after": pool.get_num_free_blocks(),
        "all_ref_cnt_1": all(b.ref_cnt == 1 for b in borrowed),
        "borrowed_blocks_that_had_a_hash": len(borrowed_hashed),
        "their_hash_now_misses": all(pool.cached_block_hash_to_block.get_one_block(hashed[i]) is None for i in borrowed_hashed),
        "their_block_hash_field_cleared": all(pool.blocks[i].block_hash is None for i in borrowed_hashed),
        "hashes_of_blocks_not_borrowed_still_hit": all(
            pool.cached_block_hash_to_block.get_one_block(k) is not None for i, k in hashed.items() if i not in borrowed_hashed
        ),
    }
    # 3. 一条需要块数多于剩余空闲块的新请求
    free_now = pool.get_num_free_blocks()
    need_tokens = (free_now + 4) * BLOCK
    scheduler.add_request(make_request("big", need_tokens, 1, 13))
    out = scheduler.schedule()
    res["request_larger_than_free"] = {
        "free_blocks": free_now,
        "request_blocks": need_tokens // BLOCK,
        "in_scheduled_new_reqs": "big" in [r.req_id for r in out.scheduled_new_reqs],
        "num_scheduled_tokens": dict(out.num_scheduled_tokens),
        "free_blocks_after_schedule": pool.get_num_free_blocks(),
        "status": scheduler.requests["big"].status.name,
    }
    # 另一条放得下的请求（比剩余空闲块少 4 块）排在它后面：会不会被队头挡住
    scheduler.add_request(make_request("small", (free_now - 4) * BLOCK, 1, 14))
    out2 = scheduler.schedule()
    res["request_that_fits_behind_it"] = {
        "request_blocks": free_now - 4,
        "in_scheduled_new_reqs": "small" in [r.req_id for r in out2.scheduled_new_reqs],
        "num_scheduled_tokens": dict(out2.num_scheduled_tokens),
    }
    # 4. 把借来的块交给另一个池的 free_blocks
    other = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=BLOCK)
    a_free, b_free = pool.get_num_free_blocks(), other.get_num_free_blocks()
    other.free_blocks(borrowed)
    res["free_borrowed_through_other_pool"] = {
        "A_free_before": a_free, "A_free_after": pool.get_num_free_blocks(),
        "B_free_before": b_free, "B_free_after": other.get_num_free_blocks(),
        "borrowed_ref_cnt_all_0": all(b.ref_cnt == 0 for b in borrowed),
    }
    b = res["borrow_20"]
    f = res["free_borrowed_through_other_pool"]
    res["pass"] = bool(
        b["free_after"] == b["free_before"] - 20 and b["all_ref_cnt_1"] and b["their_hash_now_misses"]
        and not res["request_larger_than_free"]["in_scheduled_new_reqs"]
        and f["A_free_after"] == f["A_free_before"] + 20 and f["B_free_after"] == f["B_free_before"]
    )
    return res


if __name__ == "__main__":
    model_dir, out_json = sys.argv[1:3]
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    result = {"0a": part_0a(model_dir), "0b": part_0b(model_dir)}
    json.dump(result, open(out_json, "w"), indent=1)
    print(json.dumps(result, indent=1))
