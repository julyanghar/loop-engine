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
| [tests/per_loop/](tests/per_loop/) | 按轮执行的输出、计时结果（`timing/`）；`compare_all.py` 不用 GPU 就能把全部比对重算一遍。见下面“按轮执行”一节 |
| [tests/time_decode_steps.py](tests/time_decode_steps.py)、[time_decode_steps_rlt.py](tests/time_decode_steps_rlt.py) | 量 decode 每步时间：前一个量插件，后一个用同样的办法量 vllm-rlt |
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

**为什么有这一节。** 公开的 looped 引擎（vllm-rlt、Loop-SGLang）都能让每个 token 提前退出循环、让每条请求自己定轮数、让各轮共用 KV。移植版要把这些功能搬进 vLLM。这一节是这些功能里“输出是什么”的部分：哪一轮的隐状态当输出、之后的轮读哪份 KV。**只开本节的开关时，每个 token 仍然把全部轮都算了，不省计算**；省计算见下一节“按轮执行”。

**怎么接进 vLLM 的。** vLLM 0.35.0 允许模型自带一个“每条请求的状态”类（`get_model_state_cls`）。[loop_state.py](looped_vllm_plugin/loop_state.py) 用它记下每条请求的设置，每步给模型多传一个张量 `loop_ctl`（每个 token 一行：阈值、最少轮数、最多轮数）。模型里用张量运算决定每个 token 在哪一轮退出，所以开着编译和 CUDA Graph 也能用。没有改 vLLM。

### 怎么用

起服务时加 `--hf-overrides`（或 `LLM(hf_overrides=...)`）：

| 键 | 含义 | 默认 |
|---|---|---|
| `loop_control` | `true` 才启用本节的全部功能；不设时模型走原来的路径，行为不变 | 关 |
| `loop_kv_layout` | `per_loop`：每轮各一份 KV。`shared`：所有轮共用一份，后算的轮覆盖先算的轮（只有 Ouro）。`folded`：内容和 `per_loop` 一样，换了存法，只能和按轮执行一起用（只有 Ouro，见“按轮执行”一节末尾） | `per_loop` |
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

- 省计算：见下一节“按轮执行”（不补位的部分已做，补位还没做）。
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

## 按轮执行：退出的 token 后面几轮不再算（2026-12-12）

**为什么有这一节。** 上一节做完以后，提前退出只决定“输出取哪一轮”，每个 token 仍然把全部轮都算了。拿阈值 0.5、最少 2 轮的那次验收来说：10 条请求各生成 64 个 token，其中要喂回模型的是每条请求的前 63 个，共 630 个。按它们各自的退出轮数加起来只需要 1,951 轮，引擎算的却是 $630 \times 4 = 2{,}520$ 轮，多算的 569 轮占 2,520 轮的 22.6%。这一节让已经退出的 token 在后面几轮不再被计算。

**做到哪。** 两个参照引擎都有两种模式。不补位（vllm-rlt 的 `no_refill`，Loop-SGLang 的 `refill=False`）：一步里每条请求前进一个 token，一轮一轮算，每轮结束把已经退出的行拿掉，这一步到最后一行退出时结束。补位（两个引擎的默认）：一行退出后马上采样，它的下一个 token 立刻进来接着算。**这一节做的是不补位。** 补位要动调度和 KV 的放法，方案在引擎方案文档的 10.5.2 节，还没做。

### 怎么用

在上一节的 `loop_control` 之外再加两个 `--hf-overrides` 键，并且要 `enforce_eager`（不要 vLLM 自己整步一张的图）：

| 键 | 含义 | 默认 |
|---|---|---|
| `loop_compact` | `true`：一轮一轮执行，每轮只算还没退出的行 | 关 |
| `loop_graphs` | `true`（要同时开 `loop_compact`）：一步里每条请求都只有一个 token 时（也就是 decode 步），每一轮用一张事先录好的 CUDA Graph 来跑。带 prompt 分块的步仍然逐个 kernel 发 | 关 |

每条请求的设置（阈值、最少最多轮数、回放、整条请求的轮数）、KV 布局、lookahead 头、晚一轮生效都和上一节一样用，输出也必须和上一节逐个相同。Ouro 和 Huginn 都支持，TP 也支持。

设了 `LOOPED_EXIT_TRACE` 时，文件里每一步多一行 `{"loop_rows": [...], "on_graphs": ...}`：这一步每一轮算了多少行、这一步是不是用图跑的。

### 怎么做的

**不录图的版本**（`forward_compact`，[ouro.py](looped_vllm_plugin/ouro.py)、[huginn.py](looped_vllm_plugin/huginn.py)）。模型的 `forward` 里按轮循环。每轮算完读回哪些行退出了，把它们的输出和退出轮数记下，从批里拿掉，再让状态类用 vLLM 的 `build_attn_metadata` 给剩下的行重建 attention 的元数据（`LoopedModelState.subset_attn`）。

**录图的版本**（`LoopedModelState.run_graph_step`，[loop_state.py](looped_vllm_plugin/loop_state.py)）。不录图时每一轮要把这一轮的几百个 kernel 逐个发一遍，行数少的时候发 kernel 比算还慢（下面计时表里“不录图”几行）。录图的做法：

- 给每个“第几轮、多少行”录一张图（`shared` 和 `folded` 布局每层只有一个 KV 模块，同一行数的图所有轮共用，只按行数录）。行数取 1、2、4、8、16、24、32、48、64、96、128、192、256、384、512 里不超过 `max_num_seqs` 的那些；实际行数用不小于它的最小一档，多出来的行是填充（序列长度 0、不写 KV，和 vLLM 自己整步的图对填充行的约定一样）。
- 图读写的是一组固定的缓冲区：每行的隐状态和退出规则要用的量、位置、序列长度、块表、写 KV 的位置。一轮算完，主机读回退出标志，把留下的行挪到缓冲区前面，下一轮换一张行数更小的图。
- 图是在第一个能用它的步里录的（启动时 vLLM 的预热步就会触发），之后每步重放。

**三件要处理的事。**

- **每轮要知道哪些行退出了。** gate 的结果在 GPU 上，主机读回来要等这一轮算完。主机自己能算出来的情况不读：还没到最少轮数的轮、没开阈值的请求、按记录回放的请求，退出与否只取决于轮数。
- **退出的行在后面几轮的 KV。** 每轮各一份 KV 时，一个 token 在第 $d$ 轮退出，第 $d+1$ 轮及以后的 KV 里要存它第 $d$ 轮的 K/V（上一节的 last_exited）。行被拿掉以后没有人替它写，所以在它退出的那一刻把这份 K/V 写进后面各轮。录图的版本里，每一轮的图把各层的 K/V 另存一份到缓冲区，另有一种图（每轮一张）把缓冲区里的 K/V 写进后面各轮，没退出的行用“不写”的位置标记屏蔽掉。`shared` 布局不需要这一步。
- **prompt 的 token。** 一律算满轮数，一直留在批里，只有 decode 的行会被拿掉。Huginn 的前置层和后置层对全部 token 照常算，只有中间的循环按轮执行。

### 验收：输出不能变，算的轮数要对

按轮执行不应该改变任何输出，所以验收有两条：token 和退出轮数与参照逐个相同；实际算的“行 × 轮”等于应该算的。应该算的 = prompt 的 token 数 × 轮数 + 喂回去的生成 token 各自的退出轮数之和（实际算的由每一步每一轮的行数加起来得到）。float32，Triton 点积用 IEEE（`TRITON_F32_DEFAULT=ieee`），和上一节同一批 prompt（Ouro 10 条 × 64 个 token，Huginn 8 条 × 64 个 token）。

Ouro。“算的轮数”一列是“实际算的 / 不按轮执行时要算的”，括号里是 decode 部分省掉的比例（分母是喂回去的 630 个 token 各算 4 轮的 2,520 轮）。不录图和录图两种跑法的 token、退出轮数、算的轮数完全一样，所以只列一次：

| 设置 | 参照 | token | 退出轮数 | 算的轮数 |
|---|---|---|---|---|
| 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 36,324（省 22.6%） |
| 阈值 0.2，最少 1 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,162 / 36,324（省 46.1%） |
| 阈值 0.35，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,456 / 36,324（省 34.4%） |
| 阈值 0.9，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 36,324 / 36,324（没有 token 提前退出） |
| 最多 3 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,694 / 36,324（省 25.0%） |
| 最多 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,064 / 36,324（省 50.0%） |
| 固定 4 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 36,324 / 36,324 |
| 晚一轮生效，阈值 0.5 | vllm-rlt（`ouro_delayed`） | 640 / 640 | 640 / 640 | 36,268 / 36,324（省 2.2%） |
| 按记录回放 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 36,324 |
| 一批里四种设置混合 | vllm-rlt（每条对它自己那种设置） | 640 / 640 | 640 / 640 | 35,711 / 36,324 |
| 整条请求只跑 2 轮 | 插件不按轮执行（已对过 HF） | 640 / 640 | 640 / 640 | 18,162 / 36,324 |
| lookahead 头，阈值 0.5，最少 1 轮 | 插件不按轮执行 | 640 / 640 | 640 / 640 | 35,799 / 36,324 |
| `shared`，每步 2,048 个 token，阈值 0.5 | 插件不按轮执行 | 640 / 640 | 640 / 640 | 35,619 / 36,324 |
| `shared`，每步 1 个 token，阈值 0.5 | vllm-rlt | 640 / 640 | 640 / 640 | 35,393 / 36,324 |
| `shared`，每步 1 个 token，阈值 0.2 | vllm-rlt | 640 / 640 | 640 / 640 | 35,000 / 36,324 |

Huginn（32 轮；不按轮执行时要算 20,864 轮，其中 decode 16,128 轮）：

| 设置 | 参照 | token | 退出轮数 | 算的轮数 |
|---|---|---|---|---|
| 阈值 0.03 | HF 的 `generate_with_adaptive_compute` | 475 / 475 | 474 / 475 | 14,777 / 20,864（decode 省 37.7%） |
| 阈值 0.10 | HF 的 `generate_with_adaptive_compute` | 467 / 467 | 467 / 467 | 11,378 / 20,864（decode 省 58.8%） |
| 阈值 0.03，晚一轮生效 | 插件不按轮执行 | 512 / 512 | 512 / 512 | 15,125 / 20,864 |
| 最多 8 轮 | 插件不按轮执行 | 512 / 512 | 512 / 512 | 8,768 / 20,864 |

Huginn 阈值 0.03 那一个不同的退出轮数（27 对 28）在上一节不按轮执行时就有，是同一个 token。

TP=2（GPU 6、7，Ouro）：不录图的阈值 0.5、录图的阈值 0.5、阈值 0.2、四种设置混合，四项都是 token 640 / 640、退出轮数 640 / 640，算的轮数和单卡相同。

录图的版本里用图跑的步数：10 条一起交时 69 步里 63 步（其余 6 步带 prompt 分块）；一次交一条时 643 步里 630 步；每步 1 个 token 时 9,081 步全部。

**bfloat16（vLLM 默认的 attention 后端）。** bfloat16 下一次 kernel 调用的舍入和行数有关，按轮执行改了每次调用的行数，所以不能要求逐位相同。和插件不按轮执行比：Ouro 阈值 0.5 时 token 591 / 640（不录图）和 540 / 640（录图），阈值 0.2 时两种都是 527 / 640；分叉全部发生在两个最高分 token 打平的地方（差距为 0），分叉之前退出轮数相同的有 585 / 591、536 / 540、526 / 527。Huginn 阈值 0.03 录图：token 472 / 512（一处分叉，也是平局），分叉之前退出轮数相同 440 / 472。

**验收里发现的一件事。** `shared` 布局加每步 2,048 个 token 时，10 条 prompt 一起交，两次运行的结果可以不同。原因是第一步开始时已经到达引擎的请求数不固定（一次是 1 条，一次是好几条），长 prompt 的分块边界跟着变，而 `shared` 布局的结果和分块有关（上一节“三点要知道”的第三点）。所以这一项改成一次交一条 prompt 来比。

### decode 每步时间

为什么量：按轮执行每一轮多了主机上的事（读退出标志、挪行、重放更多张图），省下的计算有可能被它吃掉，要量了才知道。

怎么量：Ouro-1.4B，bfloat16，单卡（GPU 7），不锁频。$b$ 条短 prompt（5–39 个 token）一起交，各生成 256 个 token（不遇停止符停），第二遍的总时间除以 256。$b$ 条请求是齐步走的，所以这个数就是“$b$ 行时一步的时间”（毫秒）；补位模式下各行不齐步，它是每条请求每个 token 平均占的时间。脚本是 [tests/time_decode_steps.py](tests/time_decode_steps.py) 和 [time_decode_steps_rlt.py](tests/time_decode_steps_rlt.py)，原始结果在 [tests/per_loop/timing/](tests/per_loop/timing/)。每格只量了一次，有一格例外：“按轮执行，录图，阈值 0.5，$b=8$”前后量过四次，是 17.3、18.0（带分项计时）、40.2、18.0。40.2 那一次没有复现，原因没查到（那次没有记录别人是否在用这张卡），表里填的是最后一次。

| 跑法 | 退出设置 | $b=1$ | $b=8$ | $b=32$ | $b=128$ |
|---|---|---|---|---|---|
| vLLM 原样（编译加整步一张图，不开轮数控制） | 4 轮全算 | 13.5 | 15.2 | 19.3 | 36.3 |
| 上一节（开轮数控制，编译加整步一张图） | 阈值 0.5 | 13.7 | 15.4 | 19.5 | 没量 |
| 上一节，`enforce_eager` | 阈值 0.5 | 33.7 | 31.4 | 35.2 | 没量 |
| 按轮执行，不录图 | 4 轮全算 | 35.7 | 26.7 | 28.8 | 没量 |
| 按轮执行，不录图 | 阈值 0.5 | 25.0 | 41.6 | 39.8 | 没量 |
| 按轮执行，不录图 | 阈值 0.2 | 20.7 | 42.3 | 43.1 | 没量 |
| **按轮执行，录图** | 4 轮全算 | 16.3 | 18.7 | 22.9 | 41.3 |
| **按轮执行，录图** | 阈值 0.5 | 10.8 | 18.0 | 21.8 | 34.3 |
| **按轮执行，录图** | 阈值 0.2 | 7.6 | 17.3 | 20.1 | 30.9 |
| vllm-rlt `no_refill` | 4 轮全算 | 21.0 | 27.1 | 40.0 | 100.7 |
| vllm-rlt `no_refill` | 阈值 0.5 | 14.5 | 26.7 | 37.7 | 93.6 |
| vllm-rlt `no_refill` | 阈值 0.2 | 9.9 | 26.4 | 41.0 | 90.3 |
| vllm-rlt `refill`（它的默认） | 4 轮全算 | 20.9 | 28.2 | 41.1 | 95.9 |
| vllm-rlt `refill`（它的默认） | 阈值 0.5 | 14.1 | 23.9 | 33.7 | 79.5 |
| vllm-rlt `refill`（它的默认） | 阈值 0.2 | 9.6 | 22.1 | 31.6 | 76.6 |

vllm-rlt 的设置：Triton attention 加打包 prefill、静态缓冲区、行数补到 2 的幂、开 CUDA Graph、同步调度、退出模式 `ouro`，图的缓存上限放到 256 种形状。它默认的上限是 16 种，开退出时会写满（日志里有 `RecurrentGraphs cache is full`），之后的新形状不用图；用默认上限时，24 格（两种模式 × 三种退出设置 × 四种行数）里有 17 格更慢，最多慢 30%（数字在 `timing/vllmrlt_*_graphcache16_*.json`；每格一次测量，相差 5% 以内的不能当真）。阈值 0.5 时它每个 token 平均 2.65（$b=1$）到 2.94 轮，阈值 0.2 时 1.69 到 2.11 轮。

怎么读这张表：

- **录图以后按轮执行才可用。** 不录图时每步时间是 vLLM 原样的 1.5–2.8 倍（9 格）。
- **4 轮全算时，录图的按轮执行比 vLLM 原样慢 2.8–5.1 ms**（$b=1$ 是 16.3 对 13.5，$b=128$ 是 41.3 对 36.3）。这是按轮执行的固定开销：一步重放 4 张图而不是 1 张；图里的算子没有经过 vLLM 的编译；每轮多存一份 K/V。量过一次分项（$b=1$，4 轮全算）：4 张图重放合计 13.7 ms，重建 attention 元数据 0.42 ms（那时每轮重建一次，现在只在行变了时重建），填缓冲区、读退出、取输出合计约 0.35 ms。
- **一行时提前退出直接变成时间。** $b=1$：阈值 0.5 是 10.8 ms，vLLM 原样 13.5 ms，是它的 0.80 倍；阈值 0.2 是 7.6 ms，0.56 倍。
- **8 行、32 行时不补位的按轮执行比 vLLM 原样还慢**（阈值 0.5：18.0 对 15.2，21.8 对 19.3）。原因有两个，都能从表里读出来：这一步要等最晚退出的那一行，行一多几乎每步都有行算到第 3、第 4 轮；行数这么少时一轮的时间几乎不随行数变（vLLM 原样从 1 行到 32 行只从 13.5 涨到 19.3 ms），拿掉几行省不下多少。vllm-rlt 的 `no_refill` 也是这样：8 行、32 行时开退出（8 行 26.7 和 26.4，32 行 37.7 和 41.0）和 4 轮全算（27.1、40.0）几乎一样。
- **128 行时开始有收益**：阈值 0.5 是 34.3 ms，vLLM 原样 36.3 ms（0.94 倍）；阈值 0.2 是 30.9 ms（0.85 倍）。
- **和 vllm-rlt 比**：同样的退出设置下，插件不补位的每一格都比 vllm-rlt 的两种模式快。阈值 0.5 时是 vllm-rlt `refill` 的 0.76（$b=1$）、0.75、0.65、0.43（$b=128$）倍。两个引擎的 attention kernel、有没有编译都不同，这个比较说明的是“vLLM 里的实现没有比专用引擎慢”，不是两种调度方式的比较。
- **补位值多少**，只能从 vllm-rlt 自己的两种模式看：有提前退出、$b \ge 8$ 时 `refill` 是 `no_refill` 的 0.77–0.90 倍（6 格），$b=1$ 时是 0.97 倍（2 格）。

这些数是不锁频、每格一次的测量，卡的频率会随功耗变，只适合看量级和方向。

### KV 的第三种放法 `folded`：为“一次调用里的行处在不同轮”做准备

**为什么要它。** 补位、跨轮次分块 prefill 都要求一次调用里有的行在算第 1 轮、有的行在算第 3 轮。vLLM 给每个 Attention 模块一块 KV 张量，所有模块共用同一套块号，一次 attention 调用只读一块张量。`per_loop` 布局给每个（层，轮）建一个模块，所以一次调用只能算处在同一轮的行，图也要按“第几轮 × 多少行”录。两个参照引擎没有这个限制：它们每层只有一个 KV 池，行在第几轮只是查表时的一个下标。

**怎么放。** 每层只建一个模块（[`FoldedAttention`](looped_vllm_plugin/ouro.py)，继承 vLLM 的 `Attention`），用 vLLM 留给层的两个钩子：`get_kv_cache_config` 里把每个块要的字节数报成轮数 $L$ 倍，`bind_kv_cache` 里把分到的张量看成 $L$ 倍那么多的块。vLLM 的块 $b$ 里，第 $d$ 轮（从 0 数）的 K/V 放在这个模块的块 $bL + d$。于是“第几轮”变成块表和写入位置里的一个偏移（`LoopedModelState.fold_tables`、`fold_slots`），不再是选哪块张量。存的内容和 `per_loop` 完全一样，每个 token 占的显存也一样（同一批配置下 vLLM 报的容量是 23,616 对 23,552 个 token）。

**怎么用。** `--hf-overrides` 里 `"loop_kv_layout": "folded"`，同时要开 `loop_compact`，并设环境变量 `VLLM_KV_CACHE_LAYOUT=LBHNC`。这个环境变量选的是 vLLM 的 KV 在显存里的排列方式：要每层的块连续排、块内头这一维在最外，才能把一个大块当成 $L$ 个小块来看；vLLM 默认的排列（`LBNHC`）不满足，这时启动会报错并提示设它。

**现在得到的。** 录图时一档行数只录一张图，所有轮共用（`shared` 布局顺带也变成这样），Ouro 的图从“4 × 档数”降到“档数”。一次调用里混不同轮的行这件事本身还没有用上，要等补位。

**验收。** float32，和 `per_loop` 同样的参照：不录图 4 种设置（阈值 0.5、阈值 0.2、四种设置混合、整条请求 2 轮），录图 9 种设置（再加最多 3 轮、固定 4 轮、晚一轮生效、按记录回放、lookahead 头），TP=2 录图 2 种（阈值 0.5、四种设置混合），15 项全部 token 640 / 640、退出轮数 640 / 640，算的轮数和 `per_loop` 相同。加这个布局时改了图里“第几轮”的读法（从写死在图里改成读每行的状态），改完后 `per_loop` 和 `shared` 的图、Huginn 重跑了 7 项，结果不变。

**每步时间**（同上一小节的量法，同一天同一张卡，毫秒）：

| 布局 | 退出设置 | $b=1$ | $b=8$ | $b=32$ | $b=128$ |
|---|---|---|---|---|---|
| `per_loop`，录图 | 4 轮全算 | 16.5 | 18.7 | 23.1 | 40.8 |
| `folded`，录图 | 4 轮全算 | 15.9 | 18.2 | 23.2 | 40.0 |
| `per_loop`，录图 | 阈值 0.5 | 10.9 | 16.9 | 20.1 | 34.4 |
| `folded`，录图 | 阈值 0.5 | 12.0 | 17.4 | 21.4 | 35.2 |
| `per_loop`，录图 | 阈值 0.2 | 7.8 | 17.7 | 20.8 | 32.3 |
| `folded`，录图 | 阈值 0.2 | 8.6 | 19.3 | 21.9 | 32.8 |

没有 token 退出时两种相差不到 0.8 ms，方向不固定；有退出时 `folded` 每步慢 0.5–1.6 ms（8 格）。多出来的是主机上的事：每轮要把块表和写入位置按当前轮换算一遍；token 退出时往后面每一轮各重放一次写 KV 的图（`per_loop` 是一张图里写完）。阈值 0.2 的两行第一次量的时候，我自己的一个 TP=2 任务同时在用这张卡，数字作废重量了，表里是重量的。

**没做的。** Huginn（前置层、后置层不循环，和中间层每块字节数不同，要分成两组 KV，还没处理）；不按轮执行的路径（那条路径一步里 vLLM 只建一份 attention 元数据，没有地方放“每轮一个偏移”）。

### 还没做的

- 补位（退出的行马上开始下一个 token）。
- 带 prompt 分块的步不用图，逐个 kernel 发。
- 要 `enforce_eager`，所以 prefill 也没有 vLLM 的编译和图。
- 图的行数上限是 512 和 `max_num_seqs` 里小的那个；一步的行数超过最大一档时走不录图的路径。
- 只在 Triton（float32）和 vLLM 默认的后端（bfloat16）下跑过；FlashInfer 没跑。
- PP、MoE-Ouro、Loopie 没接。
- Huginn 录图时图的数量是 32 轮 × 行数档，前置层和后置层没有录图。

### 重跑

```bash
env $G LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true}' \
  '{"enforce_eager": true, "max_num_batched_tokens": 2048, "async_scheduling": false}' '{"exit_threshold": 0.5, "min_loops": 2}'
python tests/per_loop/compare_all.py     # 用仓库里存的结果把上面各表重算一遍，不用 GPU
# 计时（插件一侧；vllm-rlt 一侧用它自己的环境跑 tests/time_decode_steps_rlt.py）
env $G ./run035.sh tests/time_decode_steps.py $M/Ouro-1.4B tests/prompts_ouro.json t.json bfloat16 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true}' '{"enforce_eager": true}' '{"exit_threshold": 0.5, "min_loops": 2}' 1,8,32,128
```

`gen_vllm.py` 的结果里多三个字段：`token_loops`（实际算的行 × 轮）、`steps`、`graph_steps`（用图跑的步数）。

## 计时脚本

`bench/` 下的脚本是为 0.34.0 写的，说明见各脚本开头的注释；0.35.0 上还没有跑过。`bench_decode.py` 往结果文件里**追加**，重跑同一个配置前先把旧文件挪走。`CUDA_DEVICE_ORDER=PCI_BUS_ID` 不能省：脚本用 `CUDA_VISIBLE_DEVICES` 的数字去查 NVML，只有按总线编号时两边的卡号才保证一致。
