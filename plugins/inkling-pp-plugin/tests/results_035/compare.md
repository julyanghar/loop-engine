# 和原类单卡逐位比（eager 臂和 orig1 比，编译 + CUDA graph 臂和 orig1g 比）：每条请求先比 token id，第一次不同之前的位置再比所选 token 的 logprob 和 top-5（字典完全相等）
## orig1: {'arm': 'orig1', 'gpus': '1', 't_up': 68.6, 'inkling_pp_env': '0', 'arch': 'Inkling2LoopForConditionalGeneration', 'pp': 1, 'eager': True, 'blocks': 11512, 'block_size': 16, 'async_sched': False}
## orig1g: {'arm': 'orig1g', 'gpus': '1', 't_up': 39.5, 'inkling_pp_env': '0', 'arch': 'Inkling2LoopForConditionalGeneration', 'pp': 1, 'eager': False, 'blocks': 10960, 'block_size': 16, 'async_sched': False}
## pp2: {'arm': 'pp2', 'gpus': '1,2', 't_up': 32.5, 'inkling_pp_env': '1', 'arch': 'Inkling2LoopForConditionalGeneration', 'pp': 2, 'eager': True, 'blocks': 22656, 'block_size': 16, 'async_sched': False}
  chat-short  输入     25：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-512    输入    512：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  readme-3k   输入   3023：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-16k    输入  16000：token 前 32/32 个相同；其中 logprob 逐位相同 32、top-5 完全相同 32；最大 |Δlogprob| 0.000e+00；逐位相同
  needle-16k  输入  16000：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  => pp2 对 orig1：全部逐位相同；按 MoE-Ouro 口径（前 4 条 × 前 32 个 token 的 token 和 logprob）逐位相同
## pp2g: {'arm': 'pp2g', 'gpus': '1,2', 't_up': 38.6, 'inkling_pp_env': '1', 'arch': 'Inkling2LoopForConditionalGeneration', 'pp': 2, 'eager': False, 'blocks': 21928, 'block_size': 16, 'async_sched': False}
  chat-short  输入     25：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-512    输入    512：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  readme-3k   输入   3023：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-16k    输入  16000：token 前 32/32 个相同；其中 logprob 逐位相同 32、top-5 完全相同 32；最大 |Δlogprob| 0.000e+00；逐位相同
  needle-16k  输入  16000：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  => pp2g 对 orig1g：全部逐位相同；按 MoE-Ouro 口径（前 4 条 × 前 32 个 token 的 token 和 logprob）逐位相同
## ppimpl1: {'arm': 'ppimpl1', 'gpus': '1', 't_up': 23.6, 'inkling_pp_env': '1', 'arch': 'Inkling2LoopForConditionalGeneration', 'pp': 1, 'eager': True, 'blocks': 11512, 'block_size': 16, 'async_sched': False}
  chat-short  输入     25：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-512    输入    512：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  readme-3k   输入   3023：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  rand-16k    输入  16000：token 前 32/32 个相同；其中 logprob 逐位相同 32、top-5 完全相同 32；最大 |Δlogprob| 0.000e+00；逐位相同
  needle-16k  输入  16000：token 前 48/48 个相同；其中 logprob 逐位相同 48、top-5 完全相同 48；最大 |Δlogprob| 0.000e+00；逐位相同
  => ppimpl1 对 orig1：全部逐位相同；按 MoE-Ouro 口径（前 4 条 × 前 32 个 token 的 token 和 logprob）逐位相同
