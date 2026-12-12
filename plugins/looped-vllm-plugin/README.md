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
| [looped_vllm_plugin/loop_state.py](looped_vllm_plugin/loop_state.py) | 轮数控制：每条请求的退出阈值、最少和最多轮数、回放、整条请求的轮数。见下面“轮数控制”一节 |
| [tests/](tests/) | 等价性测试：同一批 prompt 的 token id 喂给 HF 官方实现和 vLLM，比贪心生成的 token 和 log 概率 |
| [tests/loop_control/](tests/loop_control/) | 轮数控制各项功能的参照输出（vllm-rlt、Loop-SGLang、HF）和插件的输出；`compare_all.py` 不用 GPU 就能把全部比对重算一遍 |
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

**float32，引擎默认的 attention 后端（float32 时是 Triton），对 HF 的 float32：**

| 配置 | 相同的 token | 被选中 token 的 log 概率差：最大 |
|---|---|---|
| 单卡 | 640 / 640 | 0.0051 |
| TP=2 | 640 / 640 | 0.0065 |
| TP=2 开 DBO，默认阈值 | 640 / 640 | 0.0075 |
| TP=2 开 DBO，两个阈值都调到 2（每一步都切） | 640 / 640 | 0.0059 |
| PP=2（每段两轮） | 640 / 640 | 0.0036 |

**bfloat16 加 FlashInfer，对同配置的单卡：** TP=2 是 452 / 640，TP=2 开 DBO 是 432 / 640（每步都切时 373 / 640），PP=2 是 552 / 640，log 概率差最大 0.11–0.25。分叉都在前两名 log 概率相差 0.0000 或 0.125 的位置，是舍入造成的；两条长文本在开 DBO 时 64 / 64 全同。这一组的输出没有放进仓库。

- **DBO 真的切了。** 开着探针跑时，默认阈值下日志里有 `microbatch tokens [1024, 1024]`（2,048 个 token 的 prefill 步切成两半），阈值调到 2 时有 `[5, 5]`（10 行的 decode 步切成两半）。
- **FlashInfer 和 FlashAttention 2 都不支持 float32**（FlashInfer 报 `dtype not supported`），float32 的模型 vLLM 0.35.0 自动选 Triton 后端；bfloat16 时默认是 FlashAttention 2。
- **Triton 后端在 float32 下的点积用的是 TF32**（约 10 位尾数），每次 attention 的输出带约 4e-4 的相对误差，所以上表的 log 概率差在 0.004–0.008，不是 1e-4。设环境变量 `TRITON_F32_DEFAULT=ieee`（并换一个 `TRITON_CACHE_DIR`，免得用到按 TF32 编译好的缓存）以后是标准 float32，和 vllm-rlt 的 log 概率差降到 0.0000（见下一节）。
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

## 轮数控制：提前退出、每条请求的轮数、KV 布局（2026-12-11 至 12-12）

**为什么有这一节。** 公开的 looped 引擎（vllm-rlt、Loop-SGLang）都能让每个 token 提前退出循环、让每条请求自己定轮数、让各轮共用 KV。移植版要把这些功能搬进 vLLM。这一节是这些功能里“输出是什么”的部分：哪一轮的隐状态当输出、之后的轮读哪份 KV。**每个 token 现在仍然把全部轮都算了，不省计算**；省计算要等按轮组批的 decode。

**怎么接进 vLLM 的。** vLLM 0.35.0 允许模型自带一个“每条请求的状态”类（`get_model_state_cls`）。[loop_state.py](looped_vllm_plugin/loop_state.py) 用它记下每条请求的设置，每步给模型多传一个张量 `loop_ctl`（每个 token 一行：阈值、最少轮数、最多轮数）。模型里用张量运算决定每个 token 在哪一轮退出，所以开着编译和 CUDA Graph 也能用。没有改 vLLM。

### 怎么用

起服务时加 `--hf-overrides`（或 `LLM(hf_overrides=...)`）：

| 键 | 含义 | 默认 |
|---|---|---|
| `loop_control` | `true` 才启用本节的全部功能；不设时模型走原来的路径，行为不变 | 关 |
| `loop_kv_layout` | `per_loop`：每轮各一份 KV。`shared`：所有轮共用一份，后算的轮覆盖先算的轮（只有 Ouro） | `per_loop` |
| `exit_gate_type` | `early_exit`：Ouro 自带的 gate。`lookahead`：Loop-SGLang 作者训练的头，第 $d$ 轮的分数决定第 $d+1$ 轮退不退出。权重在作者的模型分支里（`model.lookahead_exit_gate`），用原版权重时不能选 | `early_exit` |
| `loop_exit_delay` | `true`：gate 的决定晚一轮生效（vllm-rlt 的 `ouro_delayed`，Loop-SGLang 用原 gate 时的默认调度） | 关 |

每条请求在 `SamplingParams.extra_args` 里带自己的设置（OpenAI 接口里是 `vllm_xargs`）：

| 键 | 含义 | Ouro 默认 | Huginn 默认 |
|---|---|---|---|
| `exit_threshold` | Ouro：累计退出概率达到它就退出，取值 0 到 1。Huginn：相邻两轮状态的相对变化小于它就退出 | 1.0（不提前退出） | 不提前退出 |
| `min_loops` | 至少算几轮才允许退出 | 2 | 1 |
| `max_loops` | 生成的 token 最多算几轮 | 模型的轮数 | 模型的轮数 |
| `exit_trace` | 一个列表，第 $k$ 项是第 $k$ 个输出 token 的轮数。给了就不看 gate，按它回放 | — | — |
| `loops` | 整条请求（含 prompt）每个 token 都只算这么多轮，等于用这么多轮加载模型。不能和上面几个键同时用 | — | — |

规则（Ouro，和 vllm-rlt 的 `ouro` 模式相同）：一个 token 算完第 $d$ 轮后，记 $r_d = \prod_{i \le d} (1 - \sigma(g_i))$，$g_i$ 是第 $i$ 轮 gate 的输出。满足下面任一条就在第 $d$ 轮退出：$d \ge$ `max_loops`；或者 `exit_threshold` $< 1$ 且 $d \ge$ `min_loops` 且 $1 - r_d \ge$ `exit_threshold`。

三点要知道：

- **prompt 的 token 一律算满轮数**，只有生成出来再喂回去的 token 才会提前退出。所以第一个输出 token 总是来自满深度。两个参照引擎都是这样。
- **退出之后的轮读哪份 KV。** `per_loop` 布局下，一个 token 在第 $d$ 轮退出后，第 $d+1$ 轮及以后存的是它第 $d$ 轮的 KV（两个参照引擎叫 last_exited）。`shared` 布局下留下的就是它最后算的那一轮的 KV。
- **`shared` 布局下 prefill 的结果和分块方式有关。** 一步里同一条请求的多个 token 是按轮一起算的，同一步里互相读到的是同一轮的 KV；之前的步算过的 token 读到的是它们最后一轮的 KV。Loop-SGLang 就是这个定义。vllm-rlt 的定义是 prompt 的 token 一个一个算，要得到它的结果，把 `max_num_batched_tokens` 设成 1。

想看每个 token 实际算了几轮：设环境变量 `LOOPED_EXIT_TRACE=<文件>`，每采样一个 token 追加一行 `{"req_id": ..., "depth": ...}`。只能在 `enforce_eager` 下用。

### 验收：和现有引擎直接比

做法：同一批 prompt 的 token id 喂给原引擎和插件，贪心生成 64 个 token，比 token 和每个 token 的退出轮数。Ouro 用 [tests/prompts_ouro_long.json](tests/prompts_ouro_long.json)（10 条，共 640 个 token），Huginn 用 [tests/prompts_huginn.json](tests/prompts_huginn.json)（8 条，共 512 个）。表里“token”是第一次出现不同 token 之前相同的个数之和，“轮数”是这些 token 里退出轮数相同的个数。

**Ouro，float32，对 vllm-rlt（v0.2.0）。** 全部逐 token、逐轮数相同。

| 配置 | token | 轮数 | 退出轮数的分布（第 1 / 2 / 3 / 4 轮） |
|---|---|---|---|
| 阈值 0.5，最少 2 轮 | 640 / 640 | 640 / 640 | 0 / 48 / 473 / 119 |
| 阈值 0.2，最少 1 轮 | 640 / 640 | 640 / 640 | 205 / 171 / 205 / 59 |
| 阈值 0.35，最少 2 轮 | 640 / 640 | 640 / 640 | 0 / 266 / 336 / 38 |
| 阈值 0.9，最少 2 轮 | 640 / 640 | 640 / 640 | 0 / 0 / 0 / 640 |
| 最多 3 轮 | 640 / 640 | 640 / 640 | 0 / 0 / 630 / 10 |
| 最多 2 轮 | 640 / 640 | 640 / 640 | 0 / 630 / 0 / 10 |
| 开着功能但不退出 | 640 / 640 | 640 / 640 | 0 / 0 / 0 / 640 |
| 晚一轮生效，阈值 0.5，最少 2 轮 | 640 / 640 | 640 / 640 | 0 / 0 / 56 / 584 |
| 回放阈值 0.5 那次的轮数 | 640 / 640 | 640 / 640 | 同第一行 |
| 同一批 10 条请求轮流用四种设置 | 640 / 640 | 640 / 640 | — |
| 阈值 0.5，开编译和 CUDA Graph | 640 / 640 | 这个模式记不了轮数 | — |
| TP=2，阈值 0.5 | 640 / 640 | 640 / 640 | 同第一行 |
| TP=2，阈值 0.2，最少 1 轮 | 640 / 640 | 640 / 640 | 同第二行 |
| TP=2，阈值 0.5，开编译和 CUDA Graph | 640 / 640 | 记不了 | — |

“最多 2 轮 / 3 轮”那两行里算满 4 轮的 10 个 token 是每条请求的第一个输出 token。插件是 10 条请求一起提交的，vllm-rlt 是一条一条跑的。阈值 0.5 那一行被选 token 的 log 概率最大相差 0.0056；Triton 点积改用标准 float32 后是 0.0000。

**Ouro，float32，整条请求只跑 2 轮或 3 轮，对 HF 用 2 轮、3 轮加载的模型：** 都是 640 / 640。

**Ouro，float32，`shared` 布局**（Triton 点积用标准 float32，原因见上一节）：

| 配置 | 参照 | token | 轮数 | log 概率最大相差 |
|---|---|---|---|---|
| 每步一个 token，不退出 | vllm-rlt | 640 / 640 | 640 / 640 | 0.0009 |
| 每步一个 token，不退出 | HF 官方代码加共用缓存 | 640 / 640 | — | 0.0033 |
| 每步一个 token，阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | — |
| 每步一个 token，阈值 0.2，最少 1 轮 | vllm-rlt | 640 / 640 | 640 / 640 | — |
| 2,048 个 token 一块，不退出 | HF 官方代码加共用缓存 | 640 / 640 | — | 0.0002 |
| 16 个 token 一块，不退出，8 条短 prompt | HF 官方代码加共用缓存 | 512 / 512 | — | 0.0002 |

“HF 官方代码加共用缓存”是 [tests/gen_hf_shared.py](tests/gen_hf_shared.py)：模型不改，只换传进去的缓存对象。`shared` 布局不能用默认的 TF32 验：TF32 的误差在这个布局下沿序列放大，640 个 token 里只有 514 个对得上，log 概率差到 0.2。

**Ouro，bfloat16，对 Loop-SGLang（d6a382a）。** Loop-SGLang 不支持 float32。bfloat16 下两个引擎舍入不同，会在前两名 log 概率几乎相同的位置分叉，所以这一组不要求全同，看三件事：和不开退出时的水平比、分叉点是不是平局、分叉之前轮数是否一致。

| 配置 | token | 轮数 | 分叉处前两名的 log 概率差 |
|---|---|---|---|
| 固定 4 轮，不退出（基准） | 524 / 640 | — | 0.125、0、0 |
| 原 gate，阈值 0.5，当轮退出 | 448 / 640 | 445 / 448 | 0、0.125、0、0.062 |
| 同上，改成回放 Loop-SGLang 的轮数 | 448 / 640 | 448 / 448 | 同上 |
| lookahead 头，阈值 0.5 | 404 / 640 | 404 / 404 | 0、0、0.125、0.125、0、0.062 |
| 原 gate，晚一轮生效 | 462 / 640 | 457 / 462 | 0.125、0、0、0、0 |
| 同上，改成回放 | 462 / 640 | 462 / 462 | 同上 |

分叉都在平局处，分叉之前轮数相同的比例是 98.9%–100%。`shared` 布局在 bfloat16 下两个引擎很快就分叉（舍入误差被放大），没有判断力，所以 `shared` 只用上面 float32 的结果。

**Huginn。** 不开退出时和 HF 的固定 32 轮相同（float32，512 / 512）。提前退出有两个参照。

对 HF 官方的 `generate_with_adaptive_compute`（float32，判据 `latent-diff`，KV 取法 `latest-m4`，prompt 不提前退出，全零初始状态；参照脚本 [tests/gen_hf_huginn_adaptive.py](tests/gen_hf_huginn_adaptive.py)）。HF 遇到停止符会停，所以只比到它停的地方：

| 阈值 | token | 轮数 | HF 一侧退出轮数的范围 |
|---|---|---|---|
| 0.03 | 475 / 475 | 474 / 475 | 13–32 轮，多数在 15–24 轮 |
| 0.10 | 467 / 467 | 467 / 467 | 9–32 轮，多数在 11–16 轮 |

轮数不同的那一个 token 是 27 轮对 28 轮，token 本身相同，是相对变化落在阈值边上时两套代码的舍入差别。

对 Loop-SGLang（bfloat16）：Huginn 跑 32 轮，舍入累积得多，不开退出时两个引擎的基准只有 202 / 512，退出轮数也容易差一两轮。把它的轮数喂给插件回放后是 333、364、306 / 512（阈值 0.03、0.10、0.03 加晚一轮生效），分叉都在平局处。

### 验收里发现的四件事

- **vLLM 的 Triton attention 在 float32 下用 TF32。** 见上一节。验 float32 的等价性要设 `TRITON_F32_DEFAULT=ieee`。
- **HF 官方 Ouro 代码在已有缓存时一次喂多个 token，自己生成的因果掩码不对。** 16 个 token 一块喂和整条喂的 log 概率差到 3–10。显式传 4 维掩码后两者相差 1e-5 以内。`gen_hf_shared.py` 里按这个做了。
- **插件原来的退出 gate 在 TP 下形状不对**（用了按输入维度切分的线性层，而 gate 读的是每张卡上都完整的隐状态）。以前 gate 没被调用，所以没暴露。已改成每张卡各存一份。
- **两个引擎对 `shared` 的 prefill 定义不同**（见上面“三点要知道”）。

### 还没做的

- 省计算：每个 token 现在都算满轮数。
- PP：`OuroPPForCausalLM` 没接轮数控制。
- Huginn 的 `shared` 布局、Huginn 的 TP。
- Ouro 作者分支里的另一个头 `preloop_exit_gate`（循环开始前预测深度），权重加载时跳过了。
- MoE-Ouro、Loopie。

### 重跑

参照一侧各用各的环境，一次一条 prompt：

```bash
# vllm-rlt（它自己的 venv）
python tests/gen_rlt.py $M/Ouro-1.4B tests/prompts_ouro_long.json ref.json float32 '{"exit_threshold": 0.5, "min_loops": 2}'
# Loop-SGLang（它自己的 venv，PATH 里要有 venv 的 bin；只支持 bfloat16 / float16）
python tests/gen_loopsgl.py <作者的 Ouro 分支目录> tests/prompts_ouro_long.json ref.json bfloat16 '{"exit_threshold": 0.5, "disable_lookahead_exit": true}'
# HF 加共用缓存（最后一个参数是一块多少个 token）
python tests/gen_hf_shared.py tests/prompts_ouro_long.json ref.json float32 1
```

插件一侧：

```bash
env $G LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 '{"loop_control": true}' \
  '{"enforce_eager": true, "max_num_batched_tokens": 2048, "async_scheduling": false}' '{"exit_threshold": 0.5, "min_loops": 2}'
python tests/compare_exit.py ref.json out.json
python tests/loop_control/compare_all.py     # 用仓库里存的结果把上面各表重算一遍，不用 GPU
```

Huginn 给 Loop-SGLang 用的权重要先转一遍名字：`tests/convert_huginn_for_loopsgl.py <原版目录> <新目录> zero`。

## 计时脚本

`bench/` 下的脚本是为 0.34.0 写的，说明见各脚本开头的注释；0.35.0 上还没有跑过。`bench_decode.py` 往结果文件里**追加**，重跑同一个配置前先把旧文件挪走。`CUDA_DEVICE_ORDER=PCI_BUS_ID` 不能省：脚本用 `CUDA_VISIBLE_DEVICES` 的数字去查 NVML，只有按总线编号时两边的卡号才保证一致。
