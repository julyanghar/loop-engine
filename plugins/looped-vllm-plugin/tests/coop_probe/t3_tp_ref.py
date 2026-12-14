"""小测试 3 第 3 部分的对照：原样 TP=2 的 decode 每个 token 多少毫秒（两张卡，同一条 16,000 token 的 prompt）。

LLM(tensor_parallel_size=2, dtype="bfloat16")，默认异步调度、不开 DBO、默认 attention 后端。
同一条 prompt，max_tokens=1 和 max_tokens=65 各跑 3 次（先各跑 1 次不计），每 token 毫秒数 = 两者中位数之差 ÷ 64。
另加一组单卡（tensor_parallel_size=1）当参考。

用法：python t3_tp_ref.py <输出目录> <tp 大小 1|2> [标签]
环境：CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<两张卡或一张卡>
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if __name__ == "__main__":
    from coop_harness import M_DEFAULT, load_prompts
    from vllm import LLM, SamplingParams

    out_dir, tp = sys.argv[1], int(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else f"tp{tp}"
    long_prompts = load_prompts("Y")
    prompt = ((long_prompts[8] + long_prompts[9]) * 3)[:16000]
    extra = {}
    if os.environ.get("COOP_ATTN_BACKEND"):  # 例如 FLASHINFER；不设就是引擎默认（这台机器上是 FLASH_ATTN）
        extra["attention_backend"] = os.environ["COOP_ATTN_BACKEND"]
    llm = LLM(
        model=M_DEFAULT, trust_remote_code=True, dtype="bfloat16", max_model_len=20000, seed=0,
        tensor_parallel_size=tp, gpu_memory_utilization=0.9, **extra,
    )

    def run(max_tokens):
        t = time.perf_counter()
        out = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, detokenize=False), use_tqdm=False,
        )[0].outputs[0]
        return time.perf_counter() - t, list(out.token_ids)

    run(1)
    run(65)
    t1, t65, tokens = [], [], None
    for _ in range(3):
        a, _ = run(1)
        b, tokens = run(65)
        t1.append(a)
        t65.append(b)
    result = {
        "tp": tp, "attention_backend": os.environ.get("COOP_ATTN_BACKEND", "default"),
        "seconds_max_tokens_1": t1, "seconds_max_tokens_65": t65,
        "ms_per_token": 1000 * (statistics.median(t65) - statistics.median(t1)) / 64,
        "ms_per_token_each": [1000 * (b - a) / 64 for a, b in zip(t1, t65)],
        "first_tokens": tokens[:8],
    }
    json.dump(result, open(os.path.join(out_dir, f"result_ref_{tag}.json"), "w"), indent=1)
    print("RESULT_WRITTEN", json.dumps(result), flush=True)
