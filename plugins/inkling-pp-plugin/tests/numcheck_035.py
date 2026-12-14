"""Inkling 2 Mini 在 vLLM 0.35.0 上的数值验收：0.35.0 自带的类单卡，和 inkling-pp-plugin 的 PP 版（PP=1 单卡、PP=2 两卡）。
从 11/29 在 vLLM nightly 上用的 e11_numcheck.py 改来（~/tmp/fifth-problem-check/e11/），请求、引擎设置、比较方法都没动，
只把环境换成 vllm-0.35。当时的结果：五个臂全部和原类逐位相同（e11-numcheck-1129-2139/compare.md）。
臂（每个臂一个子进程，跑完关掉再起下一个）：
  orig1    0.35.0 自带的 Inkling2LoopForConditionalGeneration，单卡，不编译（参照）
  ppimpl1  插件的 Inkling2LoopPPForConditionalGeneration，PP=1 单卡，不编译（应和 orig1 逐位相同）
  pp2      插件类 PP=2 两卡，不编译（应和 orig1 逐位相同）
  orig1g / pp2g  同上，但用引擎默认的编译加 CUDA Graph（pp2g 对 orig1g 比）
五条请求一条一条交，贪心、ignore_eos、每个位置记前 5 名 log 概率。关异步调度、关前缀缓存、不建视觉塔、每步预算 2,048、max_model_len 40,960。
请求里两条长文本是从 vllm-nightly 环境的包说明文件拼出来的（下面的 SITE），那个环境不在了就拼不出同样的请求。
用法（环境变量见同目录的 run_numcheck_035.sh，它不要求插件装进环境）:
  python numcheck_035.py run <输出目录> <臂,臂,...> <物理卡号,逗号分隔>
  python numcheck_035.py compare <输出目录>
  python numcheck_035.py cross <输出目录> <11/29 的输出目录>     # 0.35.0 的每个臂对 nightly 的同名臂
2026-12-13 的结果在 results_035/，11/29 nightly 上的在 results_nightly_1129/。
"""
import glob
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

SNAP = '/data/yilin/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195'
SITE = '/home/yilin/anaconda3/envs/vllm-nightly/lib/python3.12/site-packages'
# plugin=True 的臂给子进程设环境变量 INKLING_PP=1：插件把原架构名指到 PP 版的类（不换架构名，量化、tokenizer、CUDA graph 设置都和原类一样）
ARMS = {
    'orig1': dict(ncards=1, pp=1, plugin=False, eager=True),
    'ppimpl1': dict(ncards=1, pp=1, plugin=True, eager=True),
    'pp2': dict(ncards=2, pp=2, plugin=True, eager=True),
    # 附加两臂：引擎默认的编译 + CUDA graph 模式（第 (2)、(3) 步用的就是这个模式），先确认 PP=2 在这个模式下也能跑，
    # 并和同模式的原类单卡比（这两臂不要求逐位相同，只记录）
    'orig1g': dict(ncards=1, pp=1, plugin=False, eager=False),
    'pp2g': dict(ncards=2, pp=2, plugin=True, eager=False),
}
ARM_TIMEOUT = 900
NEEDLE = 'Important notice: the secret access code for the Lighthouse archive is 48213.'
QUESTION = 'What is the secret access code for the Lighthouse archive? Reply with the number only.'


def rand_ids(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(300, 30000) for _ in range(n)]


def build_requests(tok):
    def chat(text):
        ids = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True, add_generation_prompt=True,
                                      reasoning_effort='none')
        return ids if isinstance(ids, list) else list(ids['input_ids'])

    texts = []
    for p in sorted(glob.glob(f'{SITE}/*.dist-info/METADATA'), key=lambda p: -os.path.getsize(p)):
        texts.append(Path(p).read_text(errors='ignore').split('\n\n', 1)[-1])
    hay = tok.encode('\n\n'.join(texts), add_special_tokens=False)
    n = 16000 - len(chat('x\n\n' + NEEDLE + '\n\n' + QUESTION))
    body = tok.decode(hay[:n // 10]) + '\n\n' + NEEDLE + '\n\n' + tok.decode(hay[n // 10:n])
    readme = tok.encode(Path(f'{SNAP}/README.md').read_text(), add_special_tokens=False)[:3000]
    return [
        ('chat-short', chat('What is the capital of France? Answer in one sentence.'), 48),
        ('rand-512', rand_ids(300001, 512), 48),
        ('readme-3k', chat(tok.decode(readme) + '\n\nSummarize the text above in three sentences.'), 48),
        ('rand-16k', rand_ids(9151 + 8, 16000), 32),
        ('needle-16k', chat(body + '\n\n' + QUESTION), 48),
    ]


# ---------------------------------------------------------------- 子进程：一个臂
def child(out, arm):
    from vllm import LLM, SamplingParams
    a = ARMS[arm]
    t0 = time.time()
    llm = LLM(model=SNAP, tensor_parallel_size=1, pipeline_parallel_size=a['pp'], enforce_eager=a['eager'],
              max_model_len=40960, max_num_batched_tokens=2048, max_num_seqs=256, enable_prefix_caching=False,
              async_scheduling=False, limit_mm_per_prompt={'image': 0}, gpu_memory_utilization=0.9, seed=0)
    vc = llm.llm_engine.vllm_config
    meta = dict(arm=arm, gpus=os.environ['CUDA_VISIBLE_DEVICES'], t_up=round(time.time() - t0, 1),
                inkling_pp_env=os.environ.get('INKLING_PP'),
                arch=vc.model_config.architecture, pp=vc.parallel_config.pipeline_parallel_size,
                eager=vc.model_config.enforce_eager, blocks=vc.cache_config.num_gpu_blocks,
                block_size=vc.cache_config.block_size, async_sched=vc.scheduler_config.async_scheduling)
    print('RUNMETA', meta, flush=True)
    tok = llm.get_tokenizer()
    res = []
    for name, ids, n in build_requests(tok):
        sp = SamplingParams(temperature=0., max_tokens=n, ignore_eos=True, logprobs=5)
        t1 = time.time()
        o = llm.generate([{'prompt_token_ids': ids}], sp, use_tqdm=False)[0].outputs[0]
        toks = list(o.token_ids)
        lp = [o.logprobs[k][toks[k]].logprob for k in range(len(toks))]
        top = [{str(t): v.logprob for t, v in o.logprobs[k].items()} for k in range(len(toks))]
        res.append(dict(name=name, prompt_tokens=len(ids), tokens=toks, logprobs=lp, top=top, text=o.text,
                        seconds=round(time.time() - t1, 2)))
        print('DONE', arm, name, len(ids), len(toks), round(time.time() - t1, 2), repr(o.text[:80]), flush=True)
    (out / f'{arm}.json').write_text(json.dumps(dict(meta=meta, requests=res), ensure_ascii=False))


# ---------------------------------------------------------------- 父进程：按顺序起各臂，清残留只发 SIGTERM
CURRENT = {'pg': None}


def group_alive(pg):
    try:
        os.killpg(pg, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_gone(pg, seconds):
    t = time.time()
    while time.time() - t < seconds:
        if not group_alive(pg):
            return True
        time.sleep(1)
    return not group_alive(pg)


def on_term(signum, frame):
    if CURRENT['pg']:
        try:
            os.killpg(CURRENT['pg'], signal.SIGTERM)
        except ProcessLookupError:
            pass
        wait_gone(CURRENT['pg'], 60)
    raise SystemExit(143)


def parent(out, arms, gpus):
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, on_term)
    with (out / 'summary.txt').open('a') as s:
        s.write(f'{time.strftime("%F %T")} start arms={arms} gpus={gpus}\n')
    for arm in arms:
        vis = ','.join(gpus[:ARMS[arm]['ncards']])
        t0 = time.time()
        with (out / f'{arm}.log').open('w') as log:
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'child', str(out), arm],
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=vis, INKLING_PP='1' if ARMS[arm]['plugin'] else '0'),
                                 stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            CURRENT['pg'] = p.pid
            try:
                status = f'rc={p.wait(timeout=ARM_TIMEOUT)}'
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    status = f'timeout {ARM_TIMEOUT}s, after SIGTERM rc={p.wait(timeout=60)}'
                except subprocess.TimeoutExpired:
                    status = f'timeout {ARM_TIMEOUT}s, still alive after SIGTERM'
        gone = wait_gone(p.pid, 90)
        if not gone:
            os.killpg(p.pid, signal.SIGTERM)
            gone = wait_gone(p.pid, 60)
        CURRENT['pg'] = None if gone else p.pid
        line = f'{time.strftime("%F %T")} {arm} gpus={vis} {status} {time.time() - t0:.0f}s group_gone={gone}'
        print(line, flush=True)
        with (out / 'summary.txt').open('a') as s:
            s.write(line + '\n')
        if not gone:
            with (out / 'summary.txt').open('a') as s:
                s.write(f'进程组 {p.pid} 两次 SIGTERM 后仍有残留，停下：\n'
                        + subprocess.run(['ps', '-o', 'pid,pgid,args', '-g', str(p.pid)], capture_output=True, text=True).stdout)
            break


# ---------------------------------------------------------------- 比较
def compare(out):
    arms = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob('*.json'))}
    lines = ['# 和原类单卡逐位比（eager 臂和 orig1 比，编译 + CUDA graph 臂和 orig1g 比）：每条请求先比 token id，'
             '第一次不同之前的位置再比所选 token 的 logprob 和 top-5（字典完全相等）']
    for arm, d in arms.items():
        lines.append(f'## {arm}: {d["meta"]}')
        ref_name = 'orig1g' if arm.endswith('g') else 'orig1'
        if arm == ref_name:
            continue
        if ref_name not in arms:
            lines.append(f'  没有 {ref_name}.json（参照臂没跑出来），不比')
            continue
        ref = arms[ref_name]
        all_ok = True
        for r0, r1 in zip(ref['requests'], d['requests']):
            assert r0['name'] == r1['name']
            t0, t1 = r0['tokens'], r1['tokens']
            div = next((k for k, (a, b) in enumerate(zip(t0, t1)) if a != b), min(len(t0), len(t1)))
            same_lp = sum(r0['logprobs'][k] == r1['logprobs'][k] for k in range(div))
            same_top = sum(r0['top'][k] == r1['top'][k] for k in range(div))
            maxd = max((abs(r0['logprobs'][k] - r1['logprobs'][k]) for k in range(div)), default=0.0)
            ok = div == len(t0) == len(t1) and same_lp == div and same_top == div
            all_ok &= ok
            tie = ''
            if div < min(len(t0), len(t1)):
                # 分叉位置上参照臂的前两名差多少（几乎打平的话，切分不同带来的加法顺序差异就能翻转贪心选择）
                vals = sorted(r0['top'][div].values(), reverse=True)
                gap = vals[0] - vals[1] if len(vals) > 1 else float('nan')
                tie = f'；第 {div} 个位置分叉：参照臂选 {t0[div]}、本臂选 {t1[div]}，参照臂前两名 logprob 差 {gap:.3e}'
            lines.append(f'  {r0["name"]:<11} 输入 {r0["prompt_tokens"]:>6}：token 前 {div}/{len(t0)} 个相同；其中 logprob 逐位相同 {same_lp}、'
                         f'top-5 完全相同 {same_top}；最大 |Δlogprob| {maxd:.3e}；{"逐位相同" if ok else "有差别"}{tie}')
        # MoE-Ouro 的验收口径：前 4 条 prompt × 前 32 个 token，token 和 logprob 逐位相同
        moeouro = all(r0['tokens'][:32] == r1['tokens'][:32] and r0['logprobs'][:32] == r1['logprobs'][:32]
                      for r0, r1 in list(zip(ref['requests'], d['requests']))[:4])
        lines.append(f'  => {arm} 对 {ref_name}：{"全部逐位相同" if all_ok else "有差别"}；'
                     f'按 MoE-Ouro 口径（前 4 条 × 前 32 个 token 的 token 和 logprob）{"逐位相同" if moeouro else "有差别"}')
    text = '\n'.join(lines)
    (out / 'compare.md').write_text(text + '\n')
    print(text)


def cross(out, old):
    """0.35.0 的每个臂对 11/29 nightly 上同名臂：输入长度是否相同、token 到第一次分叉为止相同多少、分叉处 nightly 一侧前两名的 log 概率差。
    两个版本的 kernel 可能不同，所以这里不要求逐位相同。"""
    lines = ['# vLLM 0.35.0 对 11/29 的 nightly（同名臂）']
    for p in sorted(out.glob('*.json')):
        q = old / p.name
        if not q.exists():
            continue
        new, ref = json.loads(p.read_text()), json.loads(q.read_text())
        lines.append(f'## {p.stem}')
        for r0, r1 in zip(ref['requests'], new['requests']):
            t0, t1 = r0['tokens'], r1['tokens']
            div = next((k for k, (a, b) in enumerate(zip(t0, t1)) if a != b), min(len(t0), len(t1)))
            same_lp = sum(r0['logprobs'][k] == r1['logprobs'][k] for k in range(div))
            maxd = max((abs(r0['logprobs'][k] - r1['logprobs'][k]) for k in range(div)), default=0.0)
            tie = ''
            if div < min(len(t0), len(t1)):
                vals = sorted(r0['top'][div].values(), reverse=True)
                tie = f'；第 {div} 个位置分叉，nightly 一侧前两名 logprob 差 {vals[0] - vals[1]:.3e}'
            lines.append(f'  {r0["name"]:<11} 输入 {r0["prompt_tokens"]} / {r1["prompt_tokens"]}：token 前 {div}/{len(t0)} 个相同，'
                         f'其中 logprob 逐位相同 {same_lp}，最大 |Δlogprob| {maxd:.3e}{tie}')
    text = '\n'.join(lines)
    (out / 'cross.md').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'child':
        child(Path(sys.argv[2]), sys.argv[3])
    elif mode == 'run':
        parent(Path(sys.argv[2]), sys.argv[3].split(','), sys.argv[4].split(','))
        compare(Path(sys.argv[2]))
    elif mode == 'compare':
        compare(Path(sys.argv[2]))
    elif mode == 'cross':
        cross(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
