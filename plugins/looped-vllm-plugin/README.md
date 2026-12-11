# engine-port：把 Ouro 和 Huginn 接进 vLLM 0.34

这个目录是一个 vLLM 插件（`looped_vllm_plugin/`）加上它的等价性测试（`tests/`）和 decode 计时脚本（`bench/`）。结果和读数写在上一级的 [engine-profiling-results.md](../engine-profiling-results.md)，这里只写怎么用。

## 为什么是插件，不改 vLLM 本体

vLLM 0.34 不带这两个模型：Ouro 的实现只在 0.18.0 里有（0.26.0 之后被移除），Huginn 从来没进过任何引擎。把模型文件直接放进 `site-packages/vllm/` 也能跑，但那样环境就和官方发行版不一样了，以后升级或者别人复现都要重放补丁。vLLM 自带插件入口（`vllm.general_plugins`），每个进程启动时都会调用一次注册函数，所以用插件可以让 `vllm-0.34` 环境里的 vLLM 一个字节都不改。

## 文件

| 文件 | 内容 |
|---|---|
| [looped_vllm_plugin/\_\_init\_\_.py](looped_vllm_plugin/__init__.py) | 注册两个架构名：`OuroForCausalLM`、`RavenForCausalLM`（Huginn 的 HF 架构名） |
| [looped_vllm_plugin/ouro.py](looped_vllm_plugin/ouro.py) | vLLM 0.18.0 的 `ouro.py` 原样搬过来，只改了 3 处（见下） |
| [looped_vllm_plugin/huginn.py](looped_vllm_plugin/huginn.py) | 新写的，对照 HF 的 `raven_modeling_minimal.py` |
| [run034.sh](run034.sh) | 不 `conda activate` 直接用 `vllm-0.34` 环境跑脚本，并把 `CUDA_HOME` 指到环境自带的 CUDA 13.0 |
| [tests/](tests/) | 等价性测试：同一批 prompt 的 token id 喂给 HF 官方实现和 vLLM，比贪心生成的 token 和 log 概率 |
| [bench/bench_decode.py](bench/bench_decode.py) | 并发 B × 历史长度 T 的 decode 每步时间、NVML 利用率、功耗 |
| [bench/profile_step.py](bench/profile_step.py) | 用 vLLM 自带的 torch profiler 抓 kernel 区间，核对 NVML 利用率 |
| [bench/fit.py](bench/fit.py) | 把每步时间拟合成“固定部分 + 随并发增长的部分” |
| [bench/exit_upper_bound.py](bench/exit_upper_bound.py) | 只做算术：用实测的每步时间和已有的退出轮数分布，算提前退出最多能省多少时间 |

## Ouro 相对 0.18.0 原文件改了什么

一共 3 处，`diff` 原文件可以核对：

1. 两处相对导入（`.interfaces`、`.utils`）改成绝对导入，因为文件不在 vLLM 包里了。
2. 一处权重加载：`AutoWeightsLoader(self, skip_prefixes=...)` 改成 `AutoWeightsLoader(self)`，因为 0.34 删掉了 `skip_prefixes` 参数，权重共享的情况它自己会跳过。

模型计算部分一行没动。

## 两个模型在引擎里的执行方式

和 vLLM、SGLang 自带的 IQuest LoopCoder 一样：**所有 token 跑满全部轮次**，每个“层 × 轮”占一个独立的 KV 层。

| | 每轮的层 | 轮数 | KV 层数 | 轮数怎么改 |
|---|---|---|---|---|
| Ouro-1.4B | 24 | 4 | 96 | `--hf-overrides '{"total_ut_steps": R}'` |
| Huginn-0125 | 2 层 prelude + 4 层 core × R 轮 + 2 层 coda | 32 | 132 | `--hf-overrides '{"mean_recurrence": R}'` |

Huginn 另有一个设置 `init_scale`（core 循环初始状态的随机幅度，默认 1.0，和 HF 一致；设成 0 是全零初始状态，结果确定，等价性测试用它）。

**轮数和 `init_scale` 必须走 `--hf-overrides`，不要用环境变量。** vLLM 把 `torch.compile` 的结果缓存在 `~/.cache/vllm/torch_compile_cache/`，缓存的键里有模型配置但没有环境变量。第一版 Huginn 用环境变量控制轮数，把轮数从 32 改成 16 后引擎直接加载了 32 轮的编译结果，启动时报 `KeyError: '16'`（日志 `logs/bench_huginn_R16.log` 的第一次运行）。报错是运气好；如果是从 16 改成 32，会静默地只跑 16 轮。

## 安装和卸载

```bash
cd engine-port
/home/yilin/anaconda3/envs/vllm-0.34/bin/python -m pip install -e . --no-deps --no-build-isolation
# 卸载：
/home/yilin/anaconda3/envs/vllm-0.34/bin/python -m pip uninstall looped-vllm-plugin
```

`-e` 是可编辑安装：环境里只多一个指向本目录的链接，改这里的代码立即生效。

## 起服务

```bash
CUDA_VISIBLE_DEVICES=2 ./run034.sh -m vllm.entrypoints.openai.api_server \
    --model /data/yilin/huggingface/local-models/Ouro-1.4B --trust-remote-code \
    --dtype bfloat16 --max-model-len 4096
```

Huginn 把 `--model` 换成 `/data/yilin/huggingface/local-models/huginn-0125`。Huginn 的权重存的是 float32，不写 `--dtype bfloat16` 的话 vLLM 会自动选 float16。

## 重跑等价性测试

HF 参考在 `lmcache` 环境跑（Huginn 的 HF 代码只能在 transformers 4.57 下加载），vLLM 在 `vllm-0.34` 环境跑：

```bash
L=/home/yilin/anaconda3/envs/lmcache/bin/python
M=/data/yilin/huggingface/local-models
CUDA_VISIBLE_DEVICES=2 $L tests/gen_hf.py ouro   tests/prompts_ouro.json   tests/out_ouro_hf_fp32.json   float32
CUDA_VISIBLE_DEVICES=2 $L tests/gen_hf.py huginn tests/prompts_huginn.json tests/out_huginn_hf_fp32.json float32
CUDA_VISIBLE_DEVICES=2 ./run034.sh tests/gen_vllm.py $M/Ouro-1.4B   tests/prompts_ouro.json   tests/out_ouro_vllm034_fp32.json   float32
CUDA_VISIBLE_DEVICES=2 ./run034.sh tests/gen_vllm.py $M/huginn-0125 tests/prompts_huginn.json tests/out_huginn_vllm034_fp32.json float32 1024 '{"init_scale": 0.0}'
$L tests/compare.py tests/out_ouro_hf_fp32.json   tests/out_ouro_vllm034_fp32.json
$L tests/compare.py tests/out_huginn_hf_fp32.json tests/out_huginn_vllm034_fp32.json
```

## 重跑计时

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 ./run034.sh bench/bench_decode.py ouro 4 results/ouro_R4.jsonl
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 ./run034.sh bench/bench_decode.py huginn 32 results/huginn_R32.jsonl
/home/yilin/anaconda3/envs/lmcache/bin/python bench/fit.py results/*.jsonl
/home/yilin/anaconda3/envs/lmcache/bin/python bench/exit_upper_bound.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 ./run034.sh bench/profile_step.py ouro 4 1 300 /home/yilin/tmp/looped-engine-profiler-traces/ouro-R4-B1-T300
```

`fit.py` 和 `exit_upper_bound.py` 用到 numpy，所以用 `lmcache` 环境的 python 跑；它们不碰 GPU。`profile_step.py` 的五个参数依次是模型、轮数、并发、prompt 长度、trace 输出目录。

`bench_decode.py` 往结果文件里**追加**，重跑同一个配置前先把旧文件挪走。`CUDA_DEVICE_ORDER=PCI_BUS_ID` 不能省：脚本用 `CUDA_VISIBLE_DEVICES` 的数字去查 NVML，只有按总线编号时两边的卡号才保证一致。
