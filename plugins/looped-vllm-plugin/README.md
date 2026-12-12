# looped-vllm-plugin：把 Ouro、Huginn 等 looped 模型接进 vLLM 0.35.0

这个目录是一个 vLLM 插件（`looped_vllm_plugin/`）加上它的等价性测试（`tests/`）和 decode 计时脚本（`bench/`）。代码最初是为 vLLM 0.34.0 写的，2026-12-11 搬到 0.35.0。

**在 0.35.0 上验收过的范围见[下面一节](#在-0350-上的验收2026-12-11)。没列在里面的（MoE-Ouro、Loopie、Ouro 的 PP 在两段以上、TP、计时脚本）在 0.35.0 上还没有跑过。**

## 为什么是插件，不改 vLLM 本体

vLLM 0.35.0 不带这些模型：Ouro 的实现在 0.26.0 之后被移除，Huginn 从来没进过 vLLM。把模型文件直接放进 `site-packages/vllm/` 也能跑，但那样环境就和官方发行版不一样了，以后升级或者别人复现都要重放补丁。vLLM 自带插件入口（`vllm.general_plugins`），每个进程启动时都会调用一次注册函数，所以用插件可以让环境里的 vLLM 一个字节都不改。

## 文件

| 文件 | 内容 |
|---|---|
| [looped_vllm_plugin/\_\_init\_\_.py](looped_vllm_plugin/__init__.py) | 注册架构名：`OuroForCausalLM`、`OuroPPForCausalLM`、`RavenForCausalLM`（Huginn 的 HF 架构名）、`MoEOuroForCausalLM`、`LoopieForCausalLM`；另外按环境变量装几个实验用的钩子，不设环境变量时什么都不做 |
| [looped_vllm_plugin/ouro.py](looped_vllm_plugin/ouro.py) | vLLM 0.18.0 的 `ouro.py` 搬过来，改动见下 |
| [looped_vllm_plugin/ouro_pp.py](looped_vllm_plugin/ouro_pp.py) | Ouro 的流水并行（PP）版本，用 `hf_overrides={"architectures": ["OuroPPForCausalLM"]}` 切换 |
| [looped_vllm_plugin/huginn.py](looped_vllm_plugin/huginn.py) | 对照 HF 的 `raven_modeling_minimal.py` 新写的。用的是普通线性层，开 TP 时不切权重，也没有 PP 支持 |
| [looped_vllm_plugin/moe_ouro.py](looped_vllm_plugin/moe_ouro.py)、[loopie.py](looped_vllm_plugin/loopie.py) | 两个 looped MoE 模型 |
| [looped_vllm_plugin/devmap.py](looped_vllm_plugin/devmap.py)、[eplb_ctl.py](looped_vllm_plugin/eplb_ctl.py)、[noop_allreduce.py](looped_vllm_plugin/noop_allreduce.py)、[fi_plan_fix.py](looped_vllm_plugin/fi_plan_fix.py)、[dbo_probe.py](looped_vllm_plugin/dbo_probe.py) | 实验用的钩子，都要设环境变量才生效。`fi_plan_fix.py` 修的问题 0.35.0 已经自带修复，它检测到以后不会再装。`dbo_probe.py` 在设了 `LOOPED_DBO_PROBE=1` 时打印 vLLM 0.35.0 的 `enable_dbo` 把哪些步切成了两半，计时时不要开 |
| [run035.sh](run035.sh) | 不 `conda activate` 直接用 `vllm-0.35` 环境跑脚本，并把 `CUDA_HOME` 指到环境自带的 CUDA 13.2。环境不在默认位置时设 `VLLM_ENV` |
| [tests/](tests/) | 等价性测试：同一批 prompt 的 token id 喂给 HF 官方实现和 vLLM，比贪心生成的 token 和 log 概率 |
| [bench/](bench/) | decode 计时、profiler、拟合脚本。为 0.34.0 写的，0.35.0 上没跑过 |

## Ouro 相对 vLLM 0.18.0 原文件改了什么

1. 两处相对导入（`.interfaces`、`.utils`）改成绝对导入，因为文件不在 vLLM 包里了。
2. 一处权重加载：`AutoWeightsLoader(self, skip_prefixes=...)` 改成 `AutoWeightsLoader(self)`，因为 0.34 删掉了 `skip_prefixes` 参数，权重共享的情况它自己会跳过。
3. **搬到 0.35.0 时改的（`ouro.py` 和 `ouro_pp.py` 各一处）**：0.35.0 的 `get_rope` 不再接受 `dual_chunk_attention_config` 参数，这个功能在 0.35.0 里整个移除了。Ouro 不用它，所以去掉了这个参数；模型配置里如果带了它，现在会直接报错。

模型计算部分一行没动。

## 模型在引擎里的执行方式

和 vLLM 自带的 looped 模型一样：**所有 token 跑满全部轮次**，每个“层 × 轮”占一个独立的 KV 层。

| | 每轮的层 | 轮数 | KV 层数 | 轮数怎么改 |
|---|---|---|---|---|
| Ouro-1.4B | 24 | 4 | 96 | `--hf-overrides '{"total_ut_steps": R}'` |
| Huginn-0125 | 2 层 prelude + 4 层 core × R 轮 + 2 层 coda | 32 | 132 | `--hf-overrides '{"mean_recurrence": R}'` |

Huginn 另有一个设置 `init_scale`（core 循环初始状态的随机幅度，默认 1.0，和 HF 一致；设成 0 是全零初始状态，结果确定，等价性测试用它）。

**轮数和 `init_scale` 必须走 `--hf-overrides`，不要用环境变量。** vLLM 把 `torch.compile` 的结果缓存在 `~/.cache/vllm/torch_compile_cache/`，缓存的键里有模型配置但没有环境变量。第一版 Huginn 用环境变量控制轮数，把轮数从 32 改成 16 后引擎直接加载了 32 轮的编译结果，启动时报 `KeyError: '16'`。报错是运气好；如果是从 16 改成 32，会静默地只跑 16 轮。

## 安装和卸载

```bash
uv pip install --python <vllm-0.35 环境>/bin/python --no-deps -e plugins/looped-vllm-plugin
# 卸载：
<vllm-0.35 环境>/bin/python -m pip uninstall looped-vllm-plugin
```

`-e` 是可编辑安装：环境里只多一个指向本目录的链接，改这里的代码立即生效。

## 起服务

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<卡号> ./run035.sh -m vllm.entrypoints.openai.api_server \
    --model <权重目录>/Ouro-1.4B --trust-remote-code \
    --dtype bfloat16 --max-model-len 4096
```

Huginn 把 `--model` 换成 `huginn-0125` 的目录。Huginn 的权重存的是 float32，不写 `--dtype bfloat16` 的话 vLLM 会自动选 float16。

## 重跑等价性测试

HF 参考输出（`tests/out_*_hf_*.json`）已经在仓库里，是 2026-11-19 用 transformers 4.57 生成的（Huginn 的 HF 代码只能在 4.57 下加载）。要重新生成用 `tests/gen_hf.py`。vLLM 一侧：

```bash
M=<权重目录>
G="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<卡号>"
env $G ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B   tests/prompts_ouro.json   tests/out_ouro_vllm035_fp32.json   float32
env $G ./run035.sh tests/gen_vllm.py $M/huginn-0125 tests/prompts_huginn.json tests/out_huginn_vllm035_fp32.json float32 1024 '{"init_scale": 0.0}'
python tests/compare.py tests/out_ouro_hf_fp32.json   tests/out_ouro_vllm035_fp32.json
python tests/compare.py tests/out_huginn_hf_fp32.json tests/out_huginn_vllm035_fp32.json
```

`gen_vllm.py` 的第 6 个参数是 `hf_overrides`，第 7 个参数是传给 `LLM(...)` 的额外选项，例如 `'{"enforce_eager": true}'`。`compare.py` 只读 json，任何 python 都能跑。

## 在 0.35.0 上的验收（2026-12-11）

条件：vLLM 0.35.0，torch 2.14.0+cu132，一张 RTX 6000 Ada，attention 后端是默认选的 FlashAttention 2。8 条 prompt，每条贪心生成 64 个 token，共 512 个。“相同的 token”数的是每条 prompt 在第一次出现不同 token 之前相同的个数，8 条相加。

**float32：和 HF 逐 token 相同。** 这是判断“有没有算错”的标准。

| 比较 | 相同的 token | 被选中 token 的 log 概率差：中位数 | 最大 |
|---|---|---|---|
| Ouro：HF 对 vLLM 0.35.0 | 512 / 512 | 0.000033 | 0.0063 |
| Ouro：HF 对 vLLM 0.34.0（11/19） | 512 / 512 | 0.000032 | 0.0039 |
| Huginn：HF 对 vLLM 0.35.0（全零初始状态） | 512 / 512 | 0.00020 | 0.033 |
| Huginn：HF 对 vLLM 0.34.0（11/19） | 512 / 512 | 0.00021 | 0.033 |
| Ouro 的 PP 版本、只有一段：HF 对 vLLM 0.35.0 | 512 / 512 | — | 0.0089 |

**bfloat16：分叉程度和以前同一个量级。** bfloat16 的舍入误差会让贪心生成在两个候选 token 概率接近的位置选到不同的 token，所以只看量级。参照是 HF 的 float32。

| | Ouro | Huginn（全零初始状态） |
|---|---|---|
| HF 自己换成 bfloat16 | 239 / 512 | 262 / 512 |
| vLLM 0.34.0 的 bfloat16 | 216 / 512 | 308 / 512 |
| vLLM 0.35.0 的 bfloat16 | 216 / 512 | 395 / 512 |

- Ouro 在 0.35.0 和 0.34.0 上的 bfloat16 输出逐位相同（512 个 token 和每步前 5 名的 log 概率都一样）。
- Huginn 在两个版本上的 bfloat16 输出不逐位相同（409 / 512），分叉的位置都是两个候选 log 概率打平的地方。float32 下两个版本 512 / 512 相同。

**Ouro 的 PP 版本在只有一段时，和普通版本算的是同一个函数，但 0.35.0 编译以后不再逐位相同。**

| 条件（bfloat16，0.35.0） | 普通版本对 PP 版本 |
|---|---|
| 不编译（`enforce_eager`），一次只跑一条 prompt | 512 / 512，log 概率差 0 |
| 编译，一次只跑一条 prompt | 436 / 512，log 概率差最大 0.089 |
| 编译，8 条一起提交 | 381 / 512，log 概率差最大 0.30 |

- 在 0.34.0 上，同样的代码、编译、8 条一起提交，两个版本逐位相同。所以差别是 0.35.0 的 `torch.compile` 把两个类编译成了数值上略有不同的代码造成的，不是模型算错了。哪一步编译不同没有查。
- 同一个类，8 条一起提交和一条一条跑，结果也不逐位相同（403 / 512）。批里有哪些请求会影响舍入。vLLM 有一个让结果不随批变化的开关 `VLLM_BATCH_INVARIANT`，但它要求 GPU 的计算能力版本不低于 9.0，RTX 6000 Ada 是 8.9，用不了。
- 以后在 0.35.0 上要做“逐位相同”的核对，要关掉编译，并且一次只跑一条。`tests/gen_vllm_one_by_one.py` 是为这个写的。

输出文件：`tests/out_*_vllm035_*.json`。上面 PP 版本那几项对比的输出没有放进仓库。

## 多卡在 0.35.0 上的验收（2026-12-11 晚，Ouro）

**为什么单独测。** 上一节只验了单卡。TP、PP 和 0.35.0 新加的 `enable_dbo`（纯 TP 下把一步的 token 切成两半，一半做跨卡合并时另一半在算）各有自己的代码路径，尤其 DBO 会把一条请求的 prefill 从中间切开，要确认 looped 模型在这些路径下没有算错。

输入是 [tests/prompts_ouro_long.json](tests/prompts_ouro_long.json)：原来的 8 条短 prompt，加 2 条真实长文本（CNN/DailyMail 验证集文章拼接，5,000 和 3,300 个 token）。每条贪心生成 64 个 token，共 640 个。每步最多算 2,048 个 token（`max_num_batched_tokens`），所以长文本跨几步。两张卡。

**float32，引擎默认的 attention 后端，对 HF 的 float32：**

| 配置 | 相同的 token | 被选中 token 的 log 概率差：最大 |
|---|---|---|
| 单卡 | 640 / 640 | 0.0051 |
| TP=2 | 640 / 640 | 0.0065 |
| TP=2 开 DBO，默认阈值 | 640 / 640 | 0.0075 |
| TP=2 开 DBO，两个阈值都调到 2（每一步都切） | 640 / 640 | 0.0059 |
| PP=2（每段两轮） | 640 / 640 | 0.0036 |

**bfloat16 加 FlashInfer，对同配置的单卡：** TP=2 是 452 / 640，TP=2 开 DBO 是 432 / 640（每步都切时 373 / 640），PP=2 是 552 / 640，log 概率差最大 0.11–0.25。分叉都在前两名 log 概率相差 0.0000 或 0.125 的位置，是舍入造成的；两条长文本在开 DBO 时 64 / 64 全同。这一组的输出没有放进仓库。

- **DBO 真的切了。** 开着探针跑时，默认阈值下日志里有 `microbatch tokens [1024, 1024]`（2,048 个 token 的 prefill 步切成两半），阈值调到 2 时有 `[5, 5]`（10 行的 decode 步切成两半）。
- **FlashInfer 不支持 float32**（报 `dtype not supported`），所以 float32 这一组用的是引擎默认后端（RTX 6000 Ada 上是 FlashAttention 2）。
- DBO 不能和 PP 一起开，0.35.0 的配置检查会拒绝。
- 没有验的：Huginn、MoE-Ouro、Loopie 的多卡；TP=4、PP=4；独立副本和 PD。

重跑（`$G` 里放两张卡；`$M` 同上）：

```bash
B='"max_num_batched_tokens": 2048'
env $G ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_tp2.json float32 8192 '{}' "{$B, \"tensor_parallel_size\": 2}"
env $G LOOPED_DBO_PROBE=1 ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_tp2dbo.json float32 8192 '{}' "{$B, \"tensor_parallel_size\": 2, \"enable_dbo\": true}"
env $G ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_pp2.json float32 8192 '{"architectures": ["OuroPPForCausalLM"]}' "{$B, \"pipeline_parallel_size\": 2}"
python tests/compare.py tests/out_ouro_long_hf_fp32.json out_tp2.json
```

输出文件：`tests/out_ouro_long_hf_fp32.json`（HF 参考，2026-12-11 用 `tests/gen_hf.py` 在 transformers 4.57 下生成）和 `tests/out_ouro_long_vllm035_fp32_*.json`。

## 计时脚本

`bench/` 下的脚本是为 0.34.0 写的，说明见各脚本开头的注释；0.35.0 上还没有跑过。`bench_decode.py` 往结果文件里**追加**，重跑同一个配置前先把旧文件挪走。`CUDA_DEVICE_ORDER=PCI_BUS_ID` 不能省：脚本用 `CUDA_VISIBLE_DEVICES` 的数字去查 NVML，只有按总线编号时两边的卡号才保证一致。
