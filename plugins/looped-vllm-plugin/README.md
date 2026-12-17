# looped-vllm-plugin：把 Ouro、Huginn 等 looped 模型接进 vLLM 0.35.0

这个目录是一个 vLLM 插件（`looped_vllm_plugin/`）加上它的等价性测试（`tests/`）和 decode 计时脚本（`bench/`）。代码最初是为 vLLM 0.34.0 写的，2026-12-11 搬到 0.35.0。

**在 0.35.0 上验过什么，先看下面的[总表](#在-0350-上验过什么模型--功能总表2026-12-13)；每一项的做法和数字在后面各节。还没有跑过的：Dory（没有权重）、真正四张卡上的 TP=4 和 PP=4、Huginn 的 TP（55 个注意力头，做不了）；计时脚本只冒烟跑过 `bench_decode.py`（见末尾“计时脚本”一节）。**

## 在 0.35.0 上验过什么：模型 × 功能总表（2026-12-13）

每一格是验收的结果，细节在后面对应的小节。“相同的 token”数的是每条 prompt 在第一次出现不同 token 之前相同的个数，各条相加；没写精度的都是 float32。“没验”是没跑过，“—”是这个模型没有这一项。12/13 夜到 12/14 凌晨补的格子标了“（夜）”。

**vLLM 自带的部署和功能：**

| | Ouro-1.4B | Ouro-2.6B | Huginn | MoE-Ouro、Loopie | Nanbeige4.2-3B |
|---|---|---|---|---|---|
| 单卡，对参照实现 | 对 HF 512 / 512 | 对 HF 512 / 512 | 对 HF 512 / 512 | bfloat16，对作者实现和 transformers：只在前两名打平处分叉 | 对 HF 512 / 512 |
| TP=2 | 对 HF 640 / 640 | 对 HF 512 / 512（夜） | 做不了（55 个头） | float32 对单卡 4 条全同（夜）；bfloat16 分叉在前两名接近处 | 对 HF 512 / 512 |
| TP=2 加 DBO | 对 HF 640 / 640 | 没验 | 做不了 | float32 对不开 DBO 的 TP=2 和对单卡都 4 条全同（夜）；EP 开 DBO 起不来（要另装后端） | 没验 |
| TP=4（4 个 rank 在同一张卡上） | 对 HF 512 / 512（短 prompt） | 没验 | 做不了 | 没验 | 没验 |
| PP=2 | 对 HF 640 / 640 | 对 HF 512 / 512（夜） | 两张卡，对单段逐位相同 | 不编译时和单卡逐位相同（bfloat16 和 float32 都是） | 起不来（vLLM 认不出它的层） |
| EP=2（TP=2 加按专家分卡） | — | — | — | float32 对单卡 4 条全同（夜） | — |
| PP 三段、四段（要开着异步调度） | 对单卡逐位相同，对 HF 640 / 640 | 没验 | 对单段逐位相同，对 HF 512 / 512 | 没验 | — |
| 独立副本（两个） | 对 HF 640 / 640 | 没验 | 对 HF 512 / 512（夜） | 对单卡 128 / 128（夜） | 没验 |
| PD 的 KV 往返（一张卡，测试连接器） | 256 / 256 | 没验 | 256 / 256（夜） | 128 / 128（夜） | 没验 |
| 前缀缓存 | 原样模型不改输出；两种例外见“前缀缓存”一小节；开着提前退出时，多轮对话第二轮的输出随缓存命中而变（夜，见“前缀缓存遇上提前退出”一节） | 没验 | 不改输出（夜） | 不改输出（夜） | 没验 |
| 异步调度开和关 | 逐位相同 | 没验 | 没验 | 没验 | 没验 |
| FP8 KV | 能跑，有损（406 / 640） | 没验 | 没验 | 没验 | 没验 |
| 请求被抢占、按优先级调度、中途取消 | 47 组加 8 组，见 12/13 一节 | 没验 | 抢占 1 组 | 没验 | 没验 |
| 经 `vllm serve` | 5 种部署各 640 / 640 | 没验 | 没验 | 没验 | 没验 |

**公开 looped 引擎的功能**（只有 Ouro 和 Huginn 有退出判据；MoE-Ouro、Loopie、Nanbeige 没有这些功能）：

| | Ouro-1.4B | Ouro-2.6B | Huginn |
|---|---|---|---|
| 每个 token 提前退出，每条请求的阈值和最少、最多轮数 | 对 vllm-rlt、Loop-SGLang 逐个相同 | 没单独验 | 对 HF 的自适应生成和 Loop-SGLang；非默认的最少轮数对 HF 475 / 475（夜） |
| 按记录回放、晚一轮生效 | 验过 | 没验 | 验过 |
| 整条请求只跑几轮 | 验过（开着前缀缓存时不允许，起引擎后收到就报错） | 没验 | 对 HF 512 / 512（夜；代码本来就支持，以前没跑过） |
| KV 布局 `shared`、`first_then_shared`、`folded` | 验过 | `folded`：对自己的原样路径 512 / 512（夜） | 没做（只有 `per_loop`） |
| 按轮执行、按轮录 CUDA 图 | 验过，含 TP=2 | 对自己的原样路径 512 / 512（夜） | 验过（不补位） |
| 补位 | 验过；对 Loop-SGLang 见“补位”一节（夜）；配 `shared` 布局对原样路径逐位相同（夜） | 512 / 512（夜） | 没做 |
| 自投机：分块式、流水式、`chain`、改稿 | 验过 | 分块式 512 / 512（夜） | 没做 |
| 跨轮次分块 prefill | 验过；可以和补位同开（夜） | 没验 | 没做 |
| `preloop` 退出头、lookahead 头 | 验过（`preloop` 没和原引擎比） | — | — |
| 以上功能经 `vllm serve` | 11 组，token 和退出轮数各 640 / 640 | 没验 | 没验 |
| 以上功能在 FlashInfer 后端下（bfloat16）（夜） | 按轮图、`folded`、补位、两种自投机、`chain` 对同后端的原样路径逐位相同；跨轮次分块 prefill 见该节 | 没验 | 没验 |
| 批不变模式下对原样路径逐位核对（夜） | 9 种设置全部逐位相同（FlashAttention 2）；最后的代码在 Triton（float32）下 11 种设置也全部逐位相同 | 没验 | 只开轮数控制、按轮录图各 512 / 512 逐位相同（夜） |
| 带惩罚项、结构化输出的请求（夜） | 两种自投机、`chain`、补位都不改输出；带结构化输出的请求不补位 | 没验 | 没验 |
| 请求中途停止、槽位被后面的请求接着用（夜） | 10 种设置全部和一次交一条的原样路径逐位相同（批不变模式）；停止字符串 5 种设置同样 | 没验 | 没验 |
| TP 加 DBO 时的轮数控制（夜） | 640 / 640；按轮执行不能配 DBO，起引擎时报错 | 没验 | 没验（TP 做不了；单卡开 DBO 被 vLLM 拒绝） |
| PP 加轮数控制 | 不支持，启动时报错 | 不支持 | 不支持，启动时报错 |

Inkling 2 Mini 不在上面两张表里（它用的是 vLLM 自带的类和另一个插件，没有 looped 功能）：0.35.0 自带的类单卡、PP 插件的 PP=1 和 PP=2 都验了，五种跑法逐位相同（夜），见“Inkling 2 Mini”一节。没有验收的模型：Dory（本机没有权重）。

## 为什么是插件，不改 vLLM 本体

vLLM 0.35.0 不带这些模型：Ouro 的实现在 0.26.0 之后被移除，Huginn 从来没进过 vLLM。把模型文件直接放进 `site-packages/vllm/` 也能跑，但那样环境就和官方发行版不一样了，以后升级或者别人复现都要重放补丁。vLLM 自带插件入口（`vllm.general_plugins`），每个进程启动时都会调用一次注册函数，所以用插件可以让环境里的 vLLM 一个字节都不改。

## 文件

| 文件 | 内容 |
|---|---|
| [looped_vllm_plugin/\_\_init\_\_.py](looped_vllm_plugin/__init__.py) | 注册架构名：`OuroForCausalLM`、`OuroPPForCausalLM`、`RavenForCausalLM`（Huginn 的 HF 架构名）、`HuginnPPForCausalLM`、`MoEOuroForCausalLM`、`LoopieForCausalLM`；另外按环境变量装几个实验用的钩子，不设环境变量时什么都不做 |
| [looped_vllm_plugin/ouro.py](looped_vllm_plugin/ouro.py) | vLLM 0.18.0 的 `ouro.py` 搬过来，改动见下 |
| [looped_vllm_plugin/ouro_pp.py](looped_vllm_plugin/ouro_pp.py) | Ouro 的流水并行（PP）版本，用 `hf_overrides={"architectures": ["OuroPPForCausalLM"]}` 切换 |
| [looped_vllm_plugin/huginn.py](looped_vllm_plugin/huginn.py) | 对照 HF 的 `raven_modeling_minimal.py` 新写的。用的是普通线性层，开 TP 时不切权重；这个类没有 PP 支持 |
| [looped_vllm_plugin/huginn_pp.py](looped_vllm_plugin/huginn_pp.py) | Huginn 的流水并行（PP）版本，按轮切段，用 `hf_overrides={"architectures": ["HuginnPPForCausalLM"]}` 切换；不支持轮数控制。见下面“Huginn 的流水并行”一小节 |
| [looped_vllm_plugin/moe_ouro.py](looped_vllm_plugin/moe_ouro.py)、[loopie.py](looped_vllm_plugin/loopie.py) | 两个 looped MoE 模型 |
| [looped_vllm_plugin/devmap.py](looped_vllm_plugin/devmap.py)、[eplb_ctl.py](looped_vllm_plugin/eplb_ctl.py)、[noop_allreduce.py](looped_vllm_plugin/noop_allreduce.py)、[fi_plan_fix.py](looped_vllm_plugin/fi_plan_fix.py)、[dbo_probe.py](looped_vllm_plugin/dbo_probe.py) | 实验用的钩子，都要设环境变量才生效。`fi_plan_fix.py` 修的问题 0.35.0 已经自带修复，它检测到以后不会再装。`dbo_probe.py` 在设了 `LOOPED_DBO_PROBE=1` 时打印 vLLM 0.35.0 的 `enable_dbo` 把哪些步切成了两半，计时时不要开 |
| [run035.sh](run035.sh) | 不 `conda activate` 直接用 `vllm-0.35` 环境跑脚本，并把 `CUDA_HOME` 指到环境自带的 CUDA 13.2。环境不在默认位置时设 `VLLM_ENV` |
| [looped_vllm_plugin/loop_state.py](looped_vllm_plugin/loop_state.py) | 轮数控制：每条请求的退出阈值、最少和最多轮数、回放、整条请求的轮数。见下面“轮数控制”一节 |
| [tests/](tests/) | 等价性测试：同一批 prompt 的 token id 喂给 HF 官方实现和 vLLM，比贪心生成的 token 和 log 概率 |
| [tests/loop_control/](tests/loop_control/) | 轮数控制各项功能的参照输出（vllm-rlt、Loop-SGLang、HF）和插件的输出；`compare_all.py` 不用 GPU 就能把全部比对重算一遍 |
| [tests/per_loop/](tests/per_loop/) | 按轮执行的输出、计时结果（`timing/`）；`compare_all.py` 不用 GPU 就能把全部比对重算一遍。见下面“按轮执行”一节 |
| [looped_vllm_plugin/self_spec.py](looped_vllm_plugin/self_spec.py) | 自投机：注册成 vLLM 的一种投机解码方法 `loop_self`。见下面“自投机”一节 |
| [tests/self_spec/](tests/self_spec/) | 自投机的参照输出（vllm-rlt）、插件的输出、计时结果；`compare_all.py` 不用 GPU 就能重算 |
| [tests/refill/](tests/refill/) | 补位的输出和计时结果；`compare_all.py` 不用 GPU 就能重算 |
| [tests/wavefront/](tests/wavefront/) | 跨轮次分块 prefill 的参照输出（vllm-rlt）、插件的输出、计时结果；`compare_all.py` 不用 GPU 就能重算 |
| [tests/pipeline_exit/](tests/pipeline_exit/)、[tests/chain/](tests/chain/)、[tests/redraft/](tests/redraft/) | 其余几种自投机（WaveFront 的提前退出、CopyLoop、LoopCache 方法 1）的输出；各有 `compare_all.py`，不用 GPU 就能重算 |
| [tests/first_then_shared/](tests/first_then_shared/) | `first_then_shared` KV 布局的输出和 HF 参照；`compare_all.py` 不用 GPU 就能重算 |
| [tests/preloop/](tests/preloop/) | `preloop` 退出头的输出；`compare_all.py` 不用 GPU 就能重算，`check_depths.py` 从权重算深度（要读权重文件） |
| [tests/prompts_ouro_repeat.json](tests/prompts_ouro_repeat.json) | 4 条文字重复的 prompt（从 `prompts_ouro_long.json` 两条长 prompt 里各取两段，每段重复两遍半），抄上下文的自投机在这上面会抄对 |
| [tests/time_decode_steps.py](tests/time_decode_steps.py)、[time_decode_steps_rlt.py](tests/time_decode_steps_rlt.py) | 量 decode 每步时间：前一个量插件，后一个用同样的办法量 vllm-rlt |
| [tests/time_prefill.py](tests/time_prefill.py)、[time_prefill_rlt.py](tests/time_prefill_rlt.py) | 量小分块下的 prefill 时间：前一个量插件，后一个用同样的办法量 vllm-rlt |
| [tests/check_prefix_cache.py](tests/check_prefix_cache.py) | 前缀缓存不改输出的检查（同一引擎跑三遍，对不开缓存的引擎） |
| [tests/gen_hf_first_then_shared.py](tests/gen_hf_first_then_shared.py) | `first_then_shared` KV 布局的 HF 参照（官方代码，只换缓存对象） |
| [tests/serve_client.py](tests/serve_client.py) | 给起好的 `vllm serve` 发 token id 形式的 prompt（全部同时发，或者 `--sequential` 一次发一条），结果存成和 `gen_vllm.py` 一样的格式。`--xargs` 带每条请求的 looped 设置，`--trace` 读回退出轮数，`--dp-rank` 指定发给哪个独立副本 |
| [tests/pd/](tests/pd/) | PD 分离 KV 往返的输出（`ExampleConnector`）；`compare_all.py` 不用 GPU 就能重算，`zero_store.py` 做负对照的存储 |
| [tests/huginn_pp/](tests/huginn_pp/) | Huginn 流水并行的输出；`compare_all.py` 不用 GPU 就能重算 |
| [tests/async_on/](tests/async_on/) | 开着异步调度时各种 looped 功能的输出；`compare_all.py` 不用 GPU 就能重算 |
| [tests/preempt/](tests/preempt/) | 请求被抢占、被取消的测试：`make_continuations.py`、`check_preempt.py`、`gen_cancel.py`、`check_cancel.py` 和两份 prompt；`results/` 是存下的结果，`compare_all.py` 不用 GPU 就能重算 |
| [tests/moe/](tests/moe/)、[tests/ouro_pp1/](tests/ouro_pp1/)、[tests/deploy_bf16/](tests/deploy_bf16/)、[tests/prefix_cache/](tests/prefix_cache/) | 12/11–12/12 几项验收当时只留在本机的输出，12/13 补进仓库：MoE-Ouro 和 Loopie（0.34、0.35 上的输出和参照）、Ouro 的 PP 版本只有一段时、原样模型 bfloat16 下的多卡部署和异步调度及 FP8 KV、前缀缓存的结果。各有 `compare_all.py`，不用 GPU 就能重算 |
| [launch/](launch/) | 五种部署的启动脚本：单卡、TP、TP 加 DBO、PP、独立副本。见“起服务”一节 |
| [tests/serve/](tests/serve/)、[tests/launch_smoke/](tests/launch_smoke/) | looped 功能经 `vllm serve` 的输出和离线参照；五个启动脚本冒烟的输出。各有 `compare_all.py` |
| [tests/multi_rank/](tests/multi_rank/) | PP 三段、四段和 TP=4 的输出（几个 rank 共用卡），含关着异步调度时算错的那几份；`compare_all.py` 不用 GPU 就能重算 |
| [tests/nanbeige/](tests/nanbeige/)、[tests/prompts_nanbeige.json](tests/prompts_nanbeige.json) | Nanbeige4.2-3B 的 HF 参照和 vLLM 0.35.0 的输出；`compare_all.py` |
| [tests/flashinfer/](tests/flashinfer/) | FlashInfer 后端下 looped 功能的输出：改之前的报错、对 FlashAttention 2、批不变模式下的逐位比较、float32 回归（`reg_f32/`）、TP=2（`tp2/`）；`bi_shim/` 是让 vLLM 接受“FlashInfer 加批不变模式”的测试垫片。`compare_all.py`、`compare_reg_f32.py` 不用 GPU 就能重算 |
| [tests/stop_slots/](tests/stop_slots/) | 请求中途停止、槽位被后面的请求接着用时各功能的输出；`compare_all.py` |
| [tests/pen_so/](tests/pen_so/) | 带惩罚项、结构化输出的请求配自投机、`chain`、补位的输出（含改之前算错的那一份）；`compare_all.py` |
| [tests/dbo_loop/](tests/dbo_loop/) | TP 加 DBO 加轮数控制的输出、改之前的报错、探针的日志行；`compare_all.py` |
| [tests/refill_lsg/](tests/refill_lsg/)、[tests/shared_refill/](tests/shared_refill/) | 补位对 Loop-SGLang 的输出；补位配 `shared` 布局的输出。各有 `compare_all.py` |
| [tests/ouro26/](tests/ouro26/)、[tests/huginn_min/](tests/huginn_min/)、[tests/huginn_loops/](tests/huginn_loops/) | Ouro-2.6B 的输出和 HF 参照；Huginn 非默认最少轮数、整条请求只跑几轮的输出和 HF 参照。各有 `compare_all.py` |
| [tests/others/](tests/others/) | Huginn、MoE-Ouro、Loopie 上前缀缓存、PD 的 KV 往返、独立副本的输出；`compare_all.py` |
| [tests/moe/f32/](tests/moe/f32/)、[tests/moe/tuned_f32/](tests/moe/tuned_f32/)、[tests/moe/route_shim/](tests/moe/route_shim/) | MoE 两个模型 float32 下多卡对单卡的输出（`compare_f32.py`）；float32 起引擎要带的 MoE kernel 配置；记录和回放“每次选了哪些专家”的测试垫片（`route_check.py`，结果在 `f32/route/`） |
| [tests/wavefront/refill/](tests/wavefront/refill/)、[tests/prefix_cache/two_turns/](tests/prefix_cache/two_turns/) | 跨轮次分块 prefill 和补位同开的输出；两轮对话下前缀缓存遇上提前退出的输出（脚本 [tests/check_prefix_cache_decode.py](tests/check_prefix_cache_decode.py)）。各有 `compare_all.py` |
| [tests/final_reg/](tests/final_reg/) | 12/14 凌晨的最终回归：批不变模式下全部功能对原样路径的逐位比较，三种 attention 后端，外加补位配 `shared` 和 Huginn；`compare_all.py` |
| [looped_vllm_plugin/relay_rounds.py](looped_vllm_plugin/relay_rounds.py)、[round_plans.py](looped_vllm_plugin/round_plans.py)、[wave.py](looped_vllm_plugin/wave.py)、[flight.py](looped_vllm_plugin/flight.py)、[coread.py](looped_vllm_plugin/coread.py)、[step_log.py](looped_vllm_plugin/step_log.py)、[step_profile.py](looped_vllm_plugin/step_profile.py) | 按轮执行的定形步（一次调用算一轮，退出在图里处理）和其上的六种自投机、共读组、逐步计数。见“按轮执行的定形步”一节 |
| [looped_vllm_plugin/coop_rounds.py](looped_vllm_plugin/coop_rounds.py)、[fs_style.py](looped_vllm_plugin/fs_style.py) | 几个实例按轮接力长请求（`LOOPED_COOP=rounds`）；Flying Serving 式的对照（`LOOPED_FS`）。用法写在各文件开头 |
| [tests/selfspec_modes/](tests/selfspec_modes/) | 上面六种自投机和“退出的行不读历史 KV”的逐位验收；FlashInfer 一个错误的最小复现 |
| [bench/](bench/) | decode 计时、profiler、拟合脚本。为 0.34.0 写的，0.35.0 上只冒烟跑过 `bench_decode.py`（见末尾“计时脚本”一节） |

## Ouro 相对 vLLM 0.18.0 原文件改了什么

1. 两处相对导入（`.interfaces`、`.utils`）改成绝对导入，因为文件不在 vLLM 包里了。
2. 一处权重加载：`AutoWeightsLoader(self, skip_prefixes=...)` 改成 `AutoWeightsLoader(self)`，因为 0.34 删掉了 `skip_prefixes` 参数，权重共享的情况它自己会跳过。
3. **搬到 0.35.0 时改的（`ouro.py` 和 `ouro_pp.py` 各一处）**：0.35.0 的 `get_rope` 不再接受 `dual_chunk_attention_config` 参数，这个功能在 0.35.0 里整个移除了。Ouro 不用它，所以去掉了这个参数；模型配置里如果带了它，现在会直接报错。

模型计算部分一行没动。

## 模型在引擎里的执行方式

和 vLLM 自带的 looped 模型一样：**所有 token 跑满全部轮次**，每个“层 × 轮”占一个独立的 KV 层。这是不开 `loop_control` 时的默认行为；提前退出和别的 KV 布局见后面“轮数控制”起的各节。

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

**五种部署各有一个启动脚本**，在 [launch/](launch/) 下，用法都是 `<权重目录> <卡号，逗号分隔> [端口] [其它 vllm serve 参数...]`，卡数就是 TP 的大小、PP 的段数或者副本数；精度和最大长度用环境变量 `DTYPE`（默认 bfloat16）、`MAXLEN`（默认 8192）改：

| 脚本 | 部署 | 冒烟（12/13，对 HF float32） |
|---|---|---|
| [launch/serve_single.sh](launch/serve_single.sh) | 单卡 | 640 / 640，log 概率差最大 1.5e-5 |
| [launch/serve_tp.sh](launch/serve_tp.sh) | TP | TP=2：640 / 640，1.5e-5 |
| [launch/serve_tp_dbo.sh](launch/serve_tp_dbo.sh) | TP 加 DBO | TP=2：640 / 640，1.7e-5 |
| [launch/serve_pp.sh](launch/serve_pp.sh) | PP（按轮切段；默认用 Ouro 的 PP 类，Huginn 用 `HF_OVERRIDES` 换） | PP=2：640 / 640，2.6e-5 |
| [launch/serve_dp.sh](launch/serve_dp.sh) | 独立副本 | 两个副本：640 / 640，1.5e-5 |

冒烟的做法：原样 Ouro-1.4B，float32，Triton 点积用 IEEE，每步 2,048 个 token，每个引擎 16 GiB 的 KV，`tests/serve_client.py` 把 `prompts_ouro_long.json` 的 10 条 prompt 同时发出去。输出在 `tests/launch_smoke/`（`compare_all.py` 重算上表）。PD 分离没有脚本：两张卡的 PD 要另装 `nixl`。两个副本是不是都真的在算，另验了一次（12/13 晚）：用请求头 `X-data-parallel-rank`（`serve_client.py --dp-rank`）把 10 条 prompt 先全发给副本 0，再全发给副本 1，两遍对 HF 都是 640 / 640；服务 `/metrics` 里每个引擎完成的请求数，第一遍以后是 10 和 0，第二遍以后是 10 和 10。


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

输出文件：`tests/out_*_vllm035_*.json`。上面 PP 版本那几项对比的输出在 `tests/ouro_pp1/`（12/13 补进仓库，`compare_all.py` 重算上表）。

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

**bfloat16 加 FlashInfer，对同配置的单卡：** TP=2 是 452 / 640，TP=2 开 DBO 是 432 / 640（每步都切时 373 / 640），PP=2 是 552 / 640，log 概率差最大 0.11–0.25。分叉都在前两名 log 概率相差 0.0000 或 0.125 的位置，是舍入造成的；两条长文本在开 DBO 时 64 / 64 全同。这一组的输出在 `tests/deploy_bf16/`（12/13 补进仓库，`compare_all.py` 重算这几个数）。

- **DBO 真的切了。** 开着探针跑时，默认阈值下日志里有 `microbatch tokens [1024, 1024]`（2,048 个 token 的 prefill 步切成两半），阈值调到 2 时有 `[5, 5]`（10 行的 decode 步切成两半）。
- **FlashInfer 和 FlashAttention 2 都不支持 float32**（FlashInfer 报 `dtype not supported`），float32 的模型 vLLM 0.35.0 自动选 Triton 后端；bfloat16 时默认是 FlashAttention 2。
- **Triton 后端在 float32 下的点积用的是 TF32**（约 10 位尾数），每次 attention 的输出带约 4e-4 的相对误差，所以上表的 log 概率差在 0.004–0.008，不是 1e-4。设环境变量 `TRITON_F32_DEFAULT=ieee`（并换一个 `TRITON_CACHE_DIR`，免得用到按 TF32 编译好的缓存）以后是标准 float32，和 vllm-rlt 的 log 概率差降到 0.0000（见下一节）。
- DBO 不能和 PP 一起开，0.35.0 的配置检查会拒绝。
- MoE-Ouro、Loopie 的两卡、独立副本、PD、Huginn 的 PP 在下一节（12/12 补）。TP=4 和 PP 三段、四段 12/13 晚验了（几个 rank 共用卡），见[后面一节](#pp-三段以上tp4huginn-的-pp-上两张卡2026-12-13-晚)；真正四张卡上的没跑。Huginn 的 TP 做不了（55 个注意力头只能被 5、11、55 整除，两张、四张卡都不行）。

重跑（`$G` 里放两张卡；`$M` 同上）：

```bash
B='"max_num_batched_tokens": 2048'
env $G ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_tp2.json float32 8192 '{}' "{$B, \"tensor_parallel_size\": 2}"
env $G LOOPED_DBO_PROBE=1 ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_tp2dbo.json float32 8192 '{}' "{$B, \"tensor_parallel_size\": 2, \"enable_dbo\": true}"
env $G ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_pp2.json float32 8192 '{"architectures": ["OuroPPForCausalLM"]}' "{$B, \"pipeline_parallel_size\": 2}"
python tests/compare.py tests/out_ouro_long_hf_fp32.json out_tp2.json
```

输出文件：`tests/out_ouro_long_hf_fp32.json`（HF 参考，2026-12-11 用 `tests/gen_hf.py` 在 transformers 4.57 下生成）和 `tests/out_ouro_long_vllm035_fp32_*.json`。

## vLLM 自带的其它功能在 looped 模型上（2026-12-12）

**为什么有这一节。** 移植版要拿 vLLM 自带的部署方式当对照，每一项都要先确认在 looped 模型上没有算错（引擎方案 10.2 节的表）。前两节验了单卡、TP、TP 加 DBO、PP=2；这一节补其余几项。没有特别说明的都是 Ouro-1.4B、`prompts_ouro_long.json` 的 10 条 prompt 各 64 个 token。

| 功能 | 怎么验 | 结果 |
|---|---|---|
| 异步调度 | bfloat16，原样模型，单卡，开对关 | 640 / 640，log 概率逐位相同（输出在 `tests/deploy_bf16/`）。另外，0.35.0 的异步调度默认就是开的，上一节 TP=2、PP=2 那几项没有关它，所以“TP、PP 开着异步调度”也已经验过（都是 640 / 640）。轮数控制、按轮执行、补位、自投机、跨轮次分块 prefill 开着异步调度的结果见[后面一节](#开着异步调度请求被抢占或被取消时2026-12-13) |
| FP8 KV（`kv_cache_dtype="fp8"`） | bfloat16，原样模型，对 bfloat16 KV | 406 / 640，log 概率差最大 0.34；有损。10 条里 6 条分叉：4 条的第一次分叉在前两名打平的位置，另外 2 条在前两名差 0.19 和 0.25 的位置（输出在 `tests/deploy_bf16/`）。Ouro 的权重里没有 KV 的缩放系数，用的是默认值 1 |
| 前缀缓存 | 见下 | 见下 |
| Ouro-2.6B 单卡 | float32，对 HF float32（transformers 4.57.6），`prompts_ouro.json` 的 8 条 prompt | Triton 点积用 IEEE 时 512 / 512，log 概率差最大 8.7e-6；用默认的 TF32 时 487 / 512，唯一的分叉在 HF 前两名只差 0.0034 的位置。输出 `tests/out_ouro26_*.json` |
| MoE-Ouro、Loopie 单卡 | bfloat16，和 11/29 在 0.34 上同一套脚本、同一批 4 条 prompt、同一份参照（MoE-Ouro 是作者的 xLLM，Loopie 是 transformers） | 和 0.34 上的情况一样：每条 prompt 和参照在同一类位置分叉（前两名打平或只差一档量化）。0.35 对 0.34 的 vLLM 输出：MoE-Ouro 编译版 4 条里 3 条 32 / 32 相同，eager 版 2 条相同；Loopie 编译版 3 条、eager 版 3 条相同；其余 5 条分叉处 0.34 一侧前两名的 log 概率差是 0、0.125、0.125、0.125、0.25（bfloat16 在这个量级的一档是 0.125） |
| MoE-Ouro、Loopie 两卡（PP=2、TP=2、EP=2） | 同上，GPU 3、7 | **不编译时 PP=2 和单卡逐位相同**（两个模型各 4 / 4 条，和 0.34 上一样；这套脚本一次交一条 prompt，PP 不改变每一层怎么算，所以必须逐位相同；几条一起交时 vLLM 的 PP 调度会把请求分成更小的组，见下面“Huginn 的流水并行”）。编译版 PP=2、TP=2、EP=2 对编译版单卡：MoE-Ouro 4 条里分别有 2、3、2 条全同，Loopie 分别有 3、3、1 条；分叉处单卡一侧前两名的 log 概率差在 0.125–1.125 之间。差值偏大的几处，推断是 bf16 求和顺序的差让某一层选到了别的专家（MoE 的专家选择是离散的），没有逐层核对。这两行的输出、参照和 0.34 上的输出在 `tests/moe/`（12/13 补进仓库，`compare_all.py` 重算这两行的数） |
| 独立副本（`vllm serve --data-parallel-size 2`） | 原样 Ouro-1.4B，float32（Triton 点积用默认的 TF32），GPU 5、7，`tests/serve_client.py` 把 10 条 prompt 同时发出去；参照是单卡 `vllm serve`、离线单卡和 HF。0.35.0 的离线 `LLM` 不支持 `data_parallel_size`，所以起服务 | 640 / 640（对单卡服务、离线单卡、HF 都是），log 概率差最大 3.3e-3、3.3e-3、4.4e-3，在 TF32 的误差范围里（单卡服务对 HF 是 5.1e-3）。两个副本都起来了；10 条请求各分到哪个副本没有记录（服务只跑了几秒，vLLM 每 10 秒才打一次统计）。输出 `tests/out_ouro_long_vllm035_fp32_serve_*.json`。前两次起服务时挑到的第二张卡都在那一分钟里被别人的任务占上，KV 检查失败，第三次才跑成 |
| PD 分离 | vLLM 自带的测试连接器 `ExampleConnector`（P 把 KV 存成文件、D 读回来），一张卡上先 P 后 D，float32 | 原样模型和 `per_loop` 布局（含提前退出、按轮执行）下 D 和不分离时逐个相同（各 256 / 256），负对照通过；`folded` 布局不兼容。真正两张卡的 PD 要装 `nixl`，没跑。见下面“PD 分离”一小节 |
| Huginn 的 TP | — | 两张卡做不了：Huginn 有 55 个注意力头，TP 的卡数要整除头数 |
| Huginn 的 PP | 新写的 `HuginnPPForCausalLM`（按轮切段），PP=2 两段放在同一张卡上，float32 | 一次交一条时和原来的单段类逐位相同（512 / 512）；8 条一起交时 512 / 512、log 概率差 1.1e-5（推断是 vLLM 的 PP 调度把请求分成了更小的组）；对 HF 各 512 / 512。见下面“Huginn 的流水并行”一小节 |

**12/13 夜补：float32 下 TP=2、EP=2、PP=2 对单卡。** 上面两行里编译版的多卡对单卡只有一部分 prompt 全同，分叉处的差值有大到 1.125 的，当时推断是 bfloat16 下求和顺序不同、让某一层选到了别的专家，没有核对。float32 的舍入比 bfloat16 小得多（尾数 24 位对 8 位），如果多卡的实现没有错，float32 下应当和单卡逐 token 相同。同一批 4 条 prompt（token id 和 12/12 相同），每条 32 个 token，一次交一条，不编译，attention 用 Triton（FlashInfer 不支持 float32），点积用 IEEE float32：

| | TP=2 对单卡 | EP=2 对单卡 | PP=2 对单卡 |
|---|---|---|---|
| MoE-Ouro：4 条都全同？首选 log 概率差最大 | 4 / 4，8.0e-6 | 4 / 4，6.4e-6 | 4 / 4，逐位相同 |
| Loopie | 4 / 4；三条短的不超过 2.9e-5，**3,000 token 那条 0.036** | 4 / 4，1.5e-5 | 4 / 4，逐位相同 |

- **Loopie 的 TP=2 在 3,000 token 那条上差到 0.036：原因是一个 token 在一次 MoE 调用里选了另一个专家，不是 TP 算错（12/14 凌晨做了干预，实测）。** 4 条 prompt 的 token 都相同，但这一条的首选 log 概率差比 float32 的舍入（1e-5 量级）大三个量级。查法分两步，都用一个只给测试用的垫片（[tests/moe/route_shim/](tests/moe/route_shim/)，目录放进 `PYTHONPATH` 并设了环境变量才生效）：
  1. **记录。** 记下每次选专家的结果，和 router 分数里第 8 名减第 9 名的差（每个 token 选 8 个专家）。这条请求一共做 109,116 次选择：prompt 是 36 次 MoE 调用 × 3,000 个 token，后面 31 步 decode 各 36 次。单卡对 TP=2：prompt 的前 7 次 MoE 调用（21,000 次选择）两边选的专家完全相同；第 8 次调用里只有第 1395 个 token 不同，它在单卡上第 8 名只比第 9 名高 2.4e-6（全部选择的中位数是 0.027，小四个量级），TP=2 上这两个专家的先后反了过来；再往后，不同的 token 逐次调用变多（1、1、1、3、4、6、20、18、35……最后几次调用每次 100–142 个，占 3,000 个的 3%–5%），全部 109,116 次里不同的有 1,999 次（1.8%）。
  2. **干预。** TP=2 再跑一遍：哪一行选出的专家集合和单卡那次的记录不一样，就强制换成单卡的集合（权重用 TP 自己的 router 分数按 vLLM 的算法重算），别的都不动。整次运行只换了 1 行，就是第 8 次调用的第 1395 个 token；换完以后 109,116 次选择全部和单卡相同，首选 log 概率差最大从 0.036 降到 6.4e-6。垫片本身不改结果：让单卡回放自己的记录，换了 0 行，输出和原来的单卡逐位相同；重算的权重和 vLLM 自己给的权重在这条请求的全部调用里最大差 1.8e-7。
  
  所以这 0.036 是“一个 token 的两个专家分数几乎相同，TP 的舍入让它选了另一个”之后一路传下去的结果（换了专家的 token 状态变了，经 attention 传给后面的 token，后面分数接近的再跟着换）。任何舍入和单卡不同的实现都可能碰上；prompt 越长，分数接近的选择越多（这条 prompt 里分数差小于 1e-5 的有 34 次），碰上的机会应当越大（这半句是推断，没有按长度测过）。12/12 在 bfloat16 下看到的多卡分叉（上面两行）当时推断是同一个原因；这里在 float32 下把这个机制直接验了，bfloat16 那几处没有逐个做这个干预。PP=2 每张卡跑的是和单卡相同的 kernel，本来就逐位相同；EP=2 和 MoE-Ouro 的 TP=2 只能说在这 4 条 prompt 上没有碰上。
- 上面这一条的输出和汇总在 [tests/moe/f32/route/](tests/moe/f32/route/)（`summary.txt` 是 `python tests/moe/route_check.py <日志目录>` 的输出；逐次调用的日志每份 8.5 MB，没有放进仓库，按下面的命令重跑会重新写出来）。
- **float32 的 MoE 在这种卡上要带一份调过的 kernel 配置才起得来。** vLLM 0.35.0 给 MoE 的 Triton kernel 选的默认分块，在 float32 下要 131,072 字节的共享内存，RTX 6000 Ada（SM 8.9）的上限是 101,376，起引擎做预热时就报 `OutOfResources: out of resource: shared memory`。bfloat16 的元素是一半宽，不超。办法是用 vLLM 自己的环境变量 `VLLM_TUNED_CONFIG_FOLDER` 指到一个目录，里面按 vLLM 找的文件名（日志里 `Config file not found at ...` 那一行会给出）放一份流水级数不超过 3 的配置。这次用的 7 个文件在 [tests/moe/tuned_f32/](tests/moe/tuned_f32/)，只验了对错，没有调速度。
- 输出在 [tests/moe/f32/](tests/moe/f32/)，`python tests/moe/compare_f32.py` 重算上表。重跑（`$C` 是放两个模型 HF 格式权重的目录）：

```bash
env $G2 TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> VLLM_TUNED_CONFIG_FOLDER=$PWD/tests/moe/tuned_f32 ./run035.sh tests/gen_vllm.py \
  $C/hf-moe-ouro-500b tests/moe/f32/prompts_moeouro.json out_tp2.json float32 4096 '{}' \
  '{"enforce_eager": true, "async_scheduling": false, "one_by_one": true, "enable_prefix_caching": false, "kv_cache_memory_bytes": 4294967296, "tensor_parallel_size": 2}'
# EP：再加 "enable_expert_parallel": true；PP：把 tensor_parallel_size 换成 "pipeline_parallel_size": 2
```

选专家的记录和干预（`$L` 是放日志的目录；单卡那次去掉 `tensor_parallel_size`，前缀用 `route_single`）：

```bash
# 记录：每个进程写一个 $L/route_tp2.<pid>.npy
env $G2 PYTHONPATH=$PWD/tests/moe/route_shim MOE_ROUTE_LOG=$L/route_tp2 TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> VLLM_TUNED_CONFIG_FOLDER=$PWD/tests/moe/tuned_f32 ./run035.sh tests/gen_vllm.py \
  $C/hf-loopie-6b tests/moe/f32/route/prompts_loopie_cnn3k.json out_tp2.json float32 4096 '{}' \
  '{"enforce_eager": true, "async_scheduling": false, "one_by_one": true, "enable_prefix_caching": false, "kv_cache_memory_bytes": 4294967296, "tensor_parallel_size": 2}'
# 干预：再加 MOE_ROUTE_REPLAY=<单卡那次的 .npy>，前缀换成 $L/replay_tp2（单卡回放自己用 $L/replay_single）
python tests/moe/route_check.py $L
```

**Loopie 的一个现象（不是移植的问题）。** Loopie 的词表在权重里补齐到 152,064 行，后 128 行（id 151,936 以后）是补齐用的空行。参照（transformers）在 gsm8k0 第 8 个 token、sql0 第 26 个 token 处也把概率平均分给这 128 个 id（每个约 $e^{-4.85} \approx 1/128$），选了 151,955；vLLM 在同样位置选了 151,936。这是同分取哪个的差别，之后两边就分叉了。0.35 的 eager 版在 gsm8k0 第 25 个 token 处也出现了这种情况（第一名的 log 概率 −4.67，0.34 上是 −0.001），但选出的 token 和 0.34 一样。

### 前缀缓存

`tests/check_prefix_cache.py`：同一个引擎开前缀缓存，第一遍跑 10 条 prompt，第二遍原样再跑一遍（整块的部分从缓存取），第三遍跑“前半段相同、后半段不同”的 10 条（只有前半段的整块能从缓存取）；参照是不开前缀缓存的引擎跑同样的 prompt。比的是每条 prompt 的 64 个 token 是否全同。

| 设置 | 精度 | 第二遍（整块从缓存取 8,256 个 token 时） | 第三遍 |
|---|---|---|---|
| 原样模型（编译、CUDA 图） | float32，IEEE | 10 / 10 条全同 | 10 / 10 |
| 原样模型 | bfloat16 | 8 / 10 | 10 / 10 |
| 按轮执行 + `folded` + 按轮录图，阈值 0.5、最少 2 轮 | float32，IEEE | 10 / 10 | 10 / 10 |
| 按轮执行 + `per_loop` + 按轮录图，阈值 0.5、最少 2 轮 | float32，IEEE | 10 / 10 | 10 / 10 |
| `shared` 布局，阈值 0.5、最少 2 轮 | float32，IEEE | 8 / 10 | 8 / 10 |

- float32 下，原样模型和按轮执行（含提前退出）开前缀缓存都不改输出。bfloat16 的 2 条不同是舍入：用了缓存以后 prompt 剩下的部分换了一种切法算，kernel 的行数不同。
- **`shared` 布局开前缀缓存会改输出，这是这个布局本身的性质，不是缓存的错。** `shared` 下一个 token 存的 K/V 是它最后一轮写的，后面的 token 读到的是什么取决于 prompt 怎么切块（上面“轮数控制”一节的“三点要知道”）；从缓存取的块是上一条请求按它自己的切法算的。
- 两个按轮执行的设置第二遍只命中 3,776 和 3,392 个 token：为了让 float32 的 KV 放得下把 `max_model_len` 设成 5,120，KV 池小，一部分块被挤掉了。原样模型那一行命中 8,256 个。
- 第三遍是“前半段相同、后半段不同”，只有前半段的整块能命中（原样模型 4,096 个 token）。
- 五组的结果在 `tests/prefix_cache/`（12/13 补进仓库，`compare_all.py` 打印上表）。

**12/13 晚补：缓存里的块不是按满轮数算出来的两种情况。** `vllm serve` 默认开着前缀缓存，下面两种情况上面那张表没有覆盖。Ouro-1.4B，float32，开着轮数控制（`per_loop` 布局），同一个引擎里一条一条交；开前缀缓存和关前缀缓存各跑一遍，比同一条请求的输出。

| 情况 | 开对关：相同的 token | log 概率差最大 |
|---|---|---|
| 先交一条 `{"loops": 2}` 的请求（3,300 token 的 prompt），再交同一条 prompt 的满 4 轮请求，看后一条 | 9 / 64 | 0.13 |
| 先开着提前退出（阈值 0.5）生成 64 个 token（5,000 token 的 prompt），再把“prompt 加这 64 个 token”当成新 prompt 交，看后一条 | 64 / 64 | 0.076 |

- **第一种会算错。** 后一条请求对 HF：关着前缀缓存 64 / 64，开着只有 9 / 64，第一个 token 的 log 概率就差 0.012。原因：只跑 2 轮的请求留在缓存里的块，第 3、4 轮的 KV 没有被算过；满轮数的请求命中这些块以后直接读。反过来的顺序没有问题（先满轮数、后 2 轮：2 轮的请求只读前两轮的 KV；`vllm serve` 那一节的“整条请求 2 轮”就是这个顺序，640 / 640）。
- **第二种是输出取决于缓存命没命中。** 命中的块里，那些生成出来的 token 的 KV 是按提前退出算的（退出以后的几轮放的是退出那一轮的 K/V）；不命中时它们被当成 prompt 按满轮数重算。这一例 token 没变，log 概率差 0.076，不是舍入。和“请求被抢占”一小节是同一类行为：vllm-rlt 没有前缀缓存，相当于总是重算。
- **怎么处理（12/13 晚用户定）。** 第一种加了检查：引擎开着前缀缓存时，收到 `loops` 小于模型轮数的请求就报错（`loops below the model's 4 needs enable_prefix_caching=False`，在 `LoopedModelState.add_request` 里）；要用这个选项，起引擎时关掉前缀缓存（`enable_prefix_caching=False`，起服务是 `--disable-prefix-caching`）。按轮数分开缓存（让只算了几轮的块不会被要更多轮的请求拿去用）没做，两个开关要同时开时再做。第二种不改代码。
- **检查验过四件。** 离线开着前缀缓存、带 `{"loops": 2}`：报上面那条错。关着前缀缓存，同样四条请求：token、退出轮数、log 概率和加检查之前逐位相同（256 / 256）。“整条请求 2 轮”经关着前缀缓存的服务：一次发一条对离线逐位相同（640 / 640），见“looped 功能经 `vllm serve`”一节。第四件是下一条。
- **这类检查会让整个服务退出。** 服务开着前缀缓存时收到一条 `{"loops": 2}` 的请求：这条请求返回 HTTP 500，随后引擎报 `EngineDeadError`，`/health` 不通，服务进程结束。原因：每条请求设置的合法性检查都在 worker 里（`add_request` 抛 `ValueError`），vLLM 把 worker 里的异常当成引擎故障。阈值超出范围、回放的轮数不合法等别的检查走的是同一条路径，推断同样会让服务退出，没有逐个试。要只拒绝那一条请求，检查得挪到前端：vLLM 0.35.0 收请求时会调自定义 logits processor 类的 `validate_params`（`vllm/v1/engine/input_processor.py` 的 `_validate_params`），在那里抛 `ValueError` 只会回 HTTP 400。这要起服务时多带一个 `--logits-processors` 的类，它和自投机能不能同开没查，没做。
- 结果：`tests/prefix_cache/` 的 `prompts_pc_loops.json`、`out_pc_loops_on.json`、`out_pc_loops_off.json`，`compare_all.py` 的后半段重算上表。

### PD 分离：KV 从 P 搬到 D（2026-12-12 晚）

**为什么这样验。** PD 分离是两个实例：P（prefill 实例）算完 prompt，把 KV 交给 D（decode 实例），D 接着生成。looped 模型在这里要确认的是：KV 搬过去以后，D 接着算出来的和不分离时一样。looped 模型特别的地方是一层不止一个 Attention 模块（原样的 Ouro-1.4B 每轮一个，共 24 × 4 = 96 个），连接器要把每个模块的 KV 都搬对；开轮数控制时，提前退出的 token 在后几轮的模块里存的是它退出那一轮的 K/V，也要原样搬过去。这些和 KV 走哪条传输路径（网卡、NVLink、文件）无关。

vLLM 0.35.0 自带的跨卡连接器都要另装软件：`NixlConnector` 要 `nixl` 包，本机 vllm-0.35 环境没装；0.34 上用过的 `P2pNcclConnector` 在 0.35.0 里已经删掉了。所以这里用 vLLM 自带的测试连接器 `ExampleConnector`：P 把每条 prompt 的 KV 按 Attention 模块存成文件，D 读回来写进自己的分页 KV。P、D 在同一张卡上先后跑。**真正两张卡、走网络或 NVLink 的 PD 没有跑，要先装 `nixl`。**

**怎么验。** P 和 D 用同一套设置、同一个存储目录各跑一遍 `gen_vllm.py`（Ouro-1.4B，float32，Triton 点积用 IEEE）：

- P：每条请求第一次被排进来的那一步，存下 prompt 的 KV（长度向下取整到 KV 块大小的倍数，这里一块是 64 个 token），同时照常生成 64 个 token。存 KV 不改计算，所以 P 的输出就是不分离时的输出。
- D：读回每条 prompt 前“长度减 1”个 token 的 KV（同样向下取整到 64 的倍数），只算 prompt 剩下的几十个 token，再生成 64 个 token。`prompts_ouro_repeat.json` 的 4 条 prompt 是 750、500、625、300 个 token，D 读回 704、448、576、256 个（日志里 `Inject KV cache of ... tokens`）。
- 比 D 对 P：token、被选中 token 的 log 概率，开轮数控制时还有每个 token 的退出轮数。
- 负对照：把 P 存下的 KV 全换成 0，再跑一遍 D。D 真用了读回来的 KV，输出就该变；如果 D 其实自己把 prompt 重算了，输出不会变。

| 设置（没写的都是 `prompts_ouro_repeat.json` 的 4 条，共 256 个 token） | D 对 P：相同的 token | log 概率差最大 | 退出轮数相同的 prompt |
|---|---|---|---|
| 原样模型，eager | 256 / 256 | 2.3e-7 | — |
| 原样模型，编译加 CUDA 图（vLLM 默认） | 256 / 256 | 3.4e-7 | — |
| 原样模型，`prompts_ouro_long.json` 的 10 条（一次交一条，共 640 个 token） | 640 / 640 | 2.2e-5 | — |
| 负对照：存下的 KV 全换成 0 | 2 / 256 | — | — |
| 轮数控制，每个 token 算满 4 轮再取退出那一轮，`per_loop`，阈值 0.5、最少 2 轮 | 256 / 256 | 3.4e-7 | 4 / 4 |
| 按轮执行，`per_loop`，同上 | 256 / 256 | 1.2e-7 | 4 / 4 |
| 按轮执行，`folded`，按轮录图，同上 | 65 / 256 | 2.1 | 0 / 4 |

- 原样模型和 `per_loop` 布局（含提前退出、按轮执行）经过 KV 往返后和不分离时逐个相同。负对照 256 个 token 里只有 2 个在第一次分叉前，说明 D 确实用了读回来的 KV。
- **`folded` 布局和连接器不兼容。** 连接器按 vLLM 的块号读写每个 Attention 模块的 `kv_cache`。`folded` 的模块把 vLLM 的一块拆成 4 块（第 $d$ 轮放在第 $4b+d$ 块，见 `FoldedAttention`），连接器按块号 $b$ 读到的是别的块、别的轮的内容，而且只有四分之一（存下的文件 745 MB，`per_loop` 是 3.0 GB）。要用 PD 就用 `per_loop` 布局；`folded` 要配连接器得改连接器或这个模块，没做。
- **`ExampleConnector` 只在请求第一次被排进来的那一步存 KV，所以 prompt 必须一步算完。** 10 条长 prompt 一起交时总长 8,451 个 token，超过每步预算 8,192，3,300 个 token 那条在 P 的第一步没有整条排进去，存下的 KV 长度（3,200 个 token）和 D 要读的（3,264 个）对不上，D 报错。改成一次交一条以后每条都在一步里算完，就是上表那一行：两条长 prompt 读回 4,992 和 3,264 个 token，8 条短的不到一块（64 个 token），什么也不读、D 自己算。差值 2.2e-5 出在 3,300 个 token 那条，推断是舍入：D 只重算最后 36 个 token，kernel 的行数和 P 一次算 3,300 行时不同（没有逐个 kernel 核对）。这是这个测试连接器的限制；NIXL 这类连接器在 prompt 算完以后按块传，按设计不受这个限制（没验）。
- 这一项只验对错，不计时（KV 经过文件，时间没有意义）。
- 结果在 `tests/pd/`：`compare_all.py` 重算上表，`zero_store.py` 是负对照用的“把存储里的张量全换成 0”。

重跑（`$G` 里放一张卡；`$S` 是一个空目录；P、D 是同一条命令跑两遍，第一遍存 KV，第二遍读）：

```bash
IEEE="TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=$HOME/tmp/triton-cache-ieee"
KV="{\"enforce_eager\": true, \"async_scheduling\": false, \"max_num_batched_tokens\": 2048, \"kv_transfer_config\": {\"kv_connector\": \"ExampleConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"shared_storage_path\": \"$S\"}}}"
env $G $IEEE ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_repeat.json out_P.json float32 8192 '{}' "$KV"
env $G $IEEE ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_repeat.json out_D.json float32 8192 '{}' "$KV"
python tests/compare.py out_P.json out_D.json
python tests/pd/zero_store.py $S $S-zero     # 负对照：把 KV 里 $S 换成 $S-zero 再跑一遍 D
# 开轮数控制：hf_overrides 换成 '{"loop_control": true}'（按轮执行再加 "loop_compact": true），最后加一个参数 '{"exit_threshold": 0.5, "min_loops": 2}'；
# 要比退出轮数时再设 LOOPED_EXIT_TRACE=<文件>
```

### Huginn 的流水并行（2026-12-12 晚）

**为什么另写一个类。** 原来的 `HuginnForCausalLM` 在每张卡上都建全部模块，也没有声明支持 PP，vLLM 开 `pipeline_parallel_size > 1` 时直接拒绝。Huginn 的 TP 在两张卡上做不了（55 个注意力头），两张卡上能用的多卡部署就只剩 PP。所以照 Ouro 的做法（`ouro_pp.py`）另写了 `HuginnPPForCausalLM`（[huginn_pp.py](looped_vllm_plugin/huginn_pp.py)），用 `hf_overrides={"architectures": ["HuginnPPForCausalLM"]}` 切换，不传就还是原来的类。原来的 `huginn.py` 只改了一处：Attention 模块的列表里允许空位（别的段负责的轮），原来的类不会用到空位。

**怎么切。** 按轮切段：32 轮用 vLLM 的 `get_pp_indices` 分，PP=2 时第一段算第 0–15 轮、第二段算第 16–31 轮。第一段另外算 embedding、2 个 prelude 块和初始状态，最后一段另外算 `ln_f`、2 个 coda 块和 `lm_head`。每段都放 4 个 core 块和 adapter 的权重（每一轮都要用），但只为本段的轮建 Attention 模块，所以每段只给自己的轮分 KV（两段各 66 个 Attention 模块）。段之间传两个张量：状态 $x$ 和 prelude 的输出 $e$（每一轮的 adapter 都要读 $e$）。不支持轮数控制（开 `loop_control` 时报错）。

**怎么验。** 第二张卡一直被别人的任务占着，所以两段放在同一张卡上（GPU 7，`OURO_PP_DEVICE_MAP=0,0`，见 `devmap.py`）。切得对不对只取决于模型代码，和两段在不在同一张卡上无关；段之间照样走 NCCL 传张量。float32，Triton 点积用 IEEE，`init_scale` 设 0（初始状态全零，结果确定），`prompts_huginn.json` 的 8 条 prompt 各 64 个 token。参照是原来的单段类（同样设置）和 HF float32。

| 对比 | 相同的 token | log 概率差最大 |
|---|---|---|
| PP=1 对原来的类，eager | 512 / 512 | 0（逐位相同） |
| PP=2 对原来的类，eager，一次交一条 | 512 / 512 | 0（逐位相同） |
| PP=2 对原来的类，eager，8 条一起交 | 512 / 512 | 1.1e-5 |
| PP=2 对原来的类，编译加 CUDA 图，8 条一起交 | 512 / 512 | 8.3e-6 |
| 上面各项（含原来的类自己）对 HF float32 | 各 512 / 512 | 1.3e-5 至 1.8e-5 |

- 一次交一条时 PP=2 和单段逐位相同：PP 不改变任何一个块怎么算。
- 8 条一起交时差 1e-5。12/12 这里写的推断是“vLLM 0.35.0 的 PP 调度把请求分成了更小的组（`PPMicrobatchCap`）”，**12/13 晚的区分实验否定了它**：单段类自己隔一天重跑一遍，“8 条一起交”的 log 概率也差 7.3e-6；把引擎核心放在本进程里（`VLLM_ENABLE_V1_MULTIPROCESSING=0`，请求全部加进去以后才走第一步）以后，单段跑两遍逐位相同，PP=2 跑两遍逐位相同，PP=2 对单段也逐位相同。所以这个差来自离线 `LLM` 类默认的前端：请求是陆续送进另一个进程里的引擎的，第一步里有哪几条不固定。和 PP 无关。
- 真正两张卡上的 PP 12/13 晚跑了，和单段逐位相同，见[后面一节](#pp-三段以上tp4huginn-的-pp-上两张卡2026-12-13-晚)。
- 结果在 `tests/huginn_pp/`（`compare_all.py` 重算上表）。

重跑（`$G` 里放一张卡，两段都放在这张卡上；有两张空卡时去掉 `OURO_PP_DEVICE_MAP`、`NCCL_MULTI_RANK_GPU_ENABLE`、`gpu_memory_utilization` 和 `kv_cache_memory_bytes`，`$G` 里放两张卡）：

```bash
IEEE="TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=$HOME/tmp/triton-cache-ieee"
SAME="OURO_PP_DEVICE_MAP=0,0 NCCL_MULTI_RANK_GPU_ENABLE=1"
PP2='"pipeline_parallel_size": 2, "distributed_executor_backend": "mp", "gpu_memory_utilization": 0.45, "kv_cache_memory_bytes": 4294967296'
env $G $IEEE ./run035.sh tests/gen_vllm.py $M/huginn-0125 tests/prompts_huginn.json out_single.json float32 1024 '{"init_scale": 0.0}' '{"enforce_eager": true, "async_scheduling": false, "one_by_one": true}'
env $G $IEEE $SAME ./run035.sh tests/gen_vllm.py $M/huginn-0125 tests/prompts_huginn.json out_pp2.json float32 1024 '{"init_scale": 0.0, "architectures": ["HuginnPPForCausalLM"]}' "{\"enforce_eager\": true, \"async_scheduling\": false, \"one_by_one\": true, $PP2}"
python tests/compare.py out_single.json out_pp2.json     # 一次交一条：应逐位相同
```

## 轮数控制：提前退出、每条请求的轮数、KV 布局（2026-12-11 至 12-12）

**为什么有这一节。** 公开的 looped 引擎（vllm-rlt、Loop-SGLang）都能让每个 token 提前退出循环、让每条请求自己定轮数、让各轮共用 KV。移植版要把这些功能搬进 vLLM。这一节是这些功能里“输出是什么”的部分：哪一轮的隐状态当输出、之后的轮读哪份 KV。**只开本节的开关时，每个 token 仍然把全部轮都算了，不省计算**；省计算见下一节“按轮执行”。

**怎么接进 vLLM 的。** vLLM 0.35.0 允许模型自带一个“每条请求的状态”类（`get_model_state_cls`）。[loop_state.py](looped_vllm_plugin/loop_state.py) 用它记下每条请求的设置，每步给模型多传一个张量 `loop_ctl`（每个 token 一行：阈值、最少轮数、最多轮数）。模型里用张量运算决定每个 token 在哪一轮退出，所以开着编译和 CUDA Graph 也能用。没有改 vLLM。

### 怎么用

起服务时加 `--hf-overrides`（或 `LLM(hf_overrides=...)`）：

| 键 | 含义 | 默认 |
|---|---|---|
| `loop_control` | `true` 才启用本节的全部功能；不设时模型走原来的路径，行为不变 | 关 |
| `loop_kv_layout` | `per_loop`：每轮各一份 KV。`shared`：所有轮共用一份，后算的轮覆盖先算的轮（只有 Ouro）。`folded`：内容和 `per_loop` 一样，换了存法，只能和按轮执行一起用（只有 Ouro，见“按轮执行”一节末尾）。`first_then_shared`：第 1 轮单独一份、后面几轮共用一份，份数用 `loop_kv_slots`（只有 Ouro，见下面“第四种 KV 布局”） | `per_loop` |
| `exit_gate_type` | `early_exit`：Ouro 自带的 gate。`lookahead`：Loop-SGLang 作者训练的头，第 $d$ 轮的分数决定第 $d+1$ 轮退不退出。权重在作者的模型分支里（`model.lookahead_exit_gate`），用原版权重时不能选。`preloop`：同一个分支里的另一个头，循环开始前就定每个 token 的深度（见下面 `preloop` 一小节） | `early_exit` |
| `loop_exit_delay` | `true`：gate 的决定晚一轮生效（vllm-rlt 的 `ouro_delayed`，Loop-SGLang 用原 gate 时的默认调度） | 关 |

每条请求在 `SamplingParams.extra_args` 里带自己的设置（OpenAI 接口里是 `vllm_xargs`）：

| 键 | 含义 | Ouro 默认 | Huginn 默认 |
|---|---|---|---|
| `exit_threshold` | Ouro：累计退出概率达到它就退出，取值 0 到 1。Huginn：相邻两轮状态的相对变化小于它就退出 | 1.0（不提前退出） | 不提前退出 |
| `min_loops` | 至少算几轮才允许退出 | 2 | 1 |
| `max_loops` | 生成的 token 最多算几轮 | 模型的轮数 | 模型的轮数 |
| `exit_trace` | 一个列表，第 $k$ 项是第 $k$ 个输出 token 的轮数。给了就不看 gate，按它回放 | — | — |
| `loops` | 整条请求（含 prompt）每个 token 都只算这么多轮，等于用这么多轮加载模型。不能和上面几个键同时用。前缀缓存开着时，小于模型轮数的值会被拒绝（12/13 晚加的检查，见“前缀缓存”一小节末） | — | — |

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

### 循环开始前就定深度的退出头 `preloop`（2026-12-12 补）

Loop-SGLang 版的 Ouro-1.4B 权重（本机 `KristianS7-Ouro-1.4B`）除了 lookahead 头，还带一个 `preloop_exit_gate`：一个线性层，读 token 的 embedding，输出 4 个深度上的概率。深度在算第 1 轮之前就定了，所以不用每轮停下来看 gate。CDB 论文的引擎支持它（`looped_cdb/continuous_depth_batching/exit_policy.py` 的 `select_preloop_steps`），规则是：累计概率第一次达到阈值的那个深度，一个都达不到就取最后一个，再夹在 `min_loops` 和 `max_loops` 之间。

用法：`hf_overrides` 里加 `"exit_gate_type": "preloop"`，请求照常带 `exit_threshold`（和 `min_loops`）。实现上是在 forward 开头把每个 token 的深度算出来，当成它的 `max_loops`，同时关掉每轮的 gate（`OuroForCausalLM.preloop_ctl`），所以按轮执行、按轮录图、`folded`、TP 都不用改。现在不能和 `loop_self` 的任何模式（分块式、流水式、补位、chain）同开：这几种模式都在 forward 里自己开始新 token，那些 token 的深度也得从这个头来。CDB 论文的引擎默认是 `preloop` 加补位，这个组合还没做。

验收（float32，Triton 点积用 IEEE；10 条 prompt 各 64 个 token；结果在 [tests/preloop/](tests/preloop/)）：

- **深度对不对：用权重直接算。** 拿 run 生成的 token，从权重文件里读 embedding 和 `preloop_exit_gate`，用 float64 按上面的规则算每个 token 该跑几轮，和 run 记下的退出轮数比：阈值 0.5、最少 2 轮 630 / 630 相同；阈值 0.3、最少 1 轮 630 / 630 相同。（第一个生成的 token 来自 prompt，跑满 4 轮，不算在内。）
- **按轮执行不改输出。** 以“每个 token 都算满 4 轮、按深度取输出”为参照：按轮执行（eager）、`per_loop` 按轮录图、`folded` 按轮录图、TP=2 加 `folded` 按轮录图，token 都是 640 / 640，10 条 prompt 的退出轮数全同，实际算的“行 × 轮”和这些深度要算的逐项相等（阈值 0.5 时 35,758，阈值 0.3 时 35,484）。
- 阈值 0.5、最少 2 轮时，630 个 token 里 566 个跑 3 轮、64 个跑 4 轮；阈值 0.3、最少 1 轮时 220 个跑 2 轮、400 个跑 3 轮、10 个跑 4 轮。

没有和别的引擎比 token：Loop-SGLang 没有这个头，CDB 论文的引擎这次没有跑。

### 第四种 KV 布局 `first_then_shared`（2026-12-12 补）

CDB 论文的引擎（`looped_cdb/kv_cache_policy.py`）除了“每轮一份”“缺的轮抄退出那一轮”“所有轮共用一份”，还有第四种：第 $d$ 轮（从 0 数）写第 $\min(d, S-1)$ 份 KV。$S$ 默认 2，就是第 1 轮单独一份，第 2、3、4 轮共用一份（读、写都是这一份，后写的覆盖先写的）。这样每层只要 $S$ 份 KV，不随轮数增长。

用法：`hf_overrides` 里 `"loop_kv_layout": "first_then_shared"`，份数用 `"loop_kv_slots"`（2 到轮数之间）。实现上每层建 $S$ 个 Attention 模块，第 $d$ 轮用第 $\min(d, S-1)$ 个；按轮录图时共用模块的几轮共用一张图；有 token 提前退出时，它退出那一轮的 K/V 只补写进后面那些轮用到的、和退出那一轮不同的模块（共用的那一份它在退出那一轮已经写过）。

验收（结果在 [tests/first_then_shared/](tests/first_then_shared/)）：参照是 HF 官方代码只换了缓存对象（[tests/gen_hf_first_then_shared.py](tests/gen_hf_first_then_shared.py)，和 `shared` 布局的参照同一个写法），一次交一条、每块 2,048 个 token，float32。

| 设置 | 对谁比 | token | log 概率差最大 | 行 × 轮（实际 / 应该） |
|---|---|---|---|---|
| 2 份，每个 token 算满 4 轮 | HF | 640 / 640 | 2.0e-5 | — |
| 3 份，每个 token 算满 4 轮 | HF | 640 / 640 | 7.0e-6 | — |
| 2 份，按轮执行 | HF | 640 / 640 | 2.0e-5 | 36,324 / 36,324 |
| 2 份，按轮录图 | HF | 640 / 640 | 2.0e-5 | 36,324 / 36,324 |
| 2 份，阈值 0.5、最少 2 轮，按轮执行 | 插件算满 4 轮 | 640 / 640，退出轮数 640 / 640 | 0 | 35,352 / 35,352 |
| 2 份，阈值 0.5、最少 2 轮，按轮录图 | 同上 | 640 / 640，退出轮数 640 / 640 | 0 | 35,352 / 35,352 |
| 3 份，阈值 0.2、最少 2 轮，按轮录图 | 同上 | 640 / 640，退出轮数 640 / 640 | 0 | 35,294 / 35,294 |

带提前退出的几行只和插件自己比，因为 HF 没有提前退出。最少轮数取 2（Ouro 的默认值）：这时退出的 token 至少写过一次共用的那一份，和 CDB 引擎（退出时不补写）的结果一样；最少 1 轮、并且在第 1 轮就退出的 token，插件会把它第 1 轮的 K/V 补写进共用的那一份，CDB 引擎不补写（那一格留着旧值），两边不一样。

### 还没做的

- PP：`OuroPPForCausalLM`、`HuginnPPForCausalLM` 都没接轮数控制，带了 `loop_control` 一类的选项起引擎就报错（Ouro 的这个检查是 12/13 加的，之前不报错、每个 token 静默跑满轮数，见[后面一节](#开着异步调度请求被抢占或被取消时2026-12-13)）。没有公开引擎做过 PP 加轮数控制。
- Huginn 的 `shared` 布局。Huginn 的 TP 在两张卡上做不了：它有 55 个注意力头，TP 的卡数必须整除头数（只能是 5、11、55）。
- MoE-Ouro、Loopie 的轮数控制：这两个模型没有退出判据，也没有公开引擎支持，大概不用做。
- 按概率随机退出（loop-infer 的 `exit_policy=sample`）。
- `preloop`、`first_then_shared` 没有和 CDB 论文的引擎比（执行下载来的代码要放行）。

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

**做到哪。** 两个参照引擎都有两种模式。不补位（vllm-rlt 的 `no_refill`，Loop-SGLang 的 `refill=False`）：一步里每条请求前进一个 token，一轮一轮算，每轮结束把已经退出的行拿掉，这一步到最后一行退出时结束。补位（两个引擎的默认）：一行退出后马上采样，它的下一个 token 立刻进来接着算。**这一节做的是不补位。** 补位在后面单独的“补位”一节。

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

- 给每个“第几轮、多少行”录一张图（`shared` 和 `folded` 布局每层只有一个 KV 模块，同一行数的图所有轮共用，只按行数录）。行数取 1、2、4、8、16、24、32、48、64、96、128、192、256、384、512 里小于一步最多行数的各档，再加上装得下最多行数的那一档（一步最多的行数是 `max_num_seqs`，开自投机时是 `max_num_seqs` 乘 $1+K$；12/13 夜之前只取不超过它的各档，于是它不在表里时，满载的步走不了图）；实际行数用不小于它的最小一档，多出来的行是填充（序列长度 0、不写 KV，和 vLLM 自己整步的图对填充行的约定一样）。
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

- 带 prompt 分块的步不用图，逐个 kernel 发。
- 要 `enforce_eager`，所以 prefill 也没有 vLLM 的编译和图。
- 图的行数最大一档是 512；一步的行数超过它时走不录图的路径。
- FlashInfer 后端 12/13 夜跑通并验过，见“FlashInfer 后端下的 looped 功能”一节。
- 不能和 DBO 同开，起引擎时报错（见“TP 开着 DBO 时的轮数控制”一节）。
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

## 自投机：前几轮起草，剩下的轮验证（2026-12-12）

**为什么有这一节。** looped 模型算完前几轮的隐状态就可以读出一个 token，它和算满轮数读出的 token 多数时候相同。公开引擎 vllm-rlt 利用这一点做自投机：用前 $d$ 轮连着起草 $K$ 个 token，再把这 $K$ 个位置的后几轮一次算完来验证，和满轮数结果一致的草稿直接采用。输出和不开投机时相同，省的是“必须一个接一个算”的次数。移植版要有这个功能。这一节先讲 vllm-rlt 的分块式（`mode="block"`，同步），流水式在本节后面“流水式”一小节。vLLM 上游没合入的 PR #63784（给 Dory 写的）做的也是“前几轮起草、后几轮验证、共用前几轮的 KV”，机制上就是分块式；它自己的接口没有搬，本机没有 Dory 的权重，没有对它验收。

**怎么接进 vLLM 的。** vLLM 0.35.0 允许插件注册自己的投机解码方法（`register_speculative_method`，源码注明是实验性接口）。[self_spec.py](looped_vllm_plugin/self_spec.py) 注册了 `loop_self`。分工是：

- vLLM 负责的：每步采样之后向草稿来源要每条请求的 $K$ 个草稿；下一步把“上一个 token 加 $K$ 个草稿”一起排进去；模型算完后用它自己的采样器逐个核对，交回被接受的草稿再加一个新 token；给草稿要写的位置预留 KV。这些都没改。
- 插件负责的两件事（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `draft` 和 `spec_lookup`）：
  1. **起草。** 对刚采样出来的 token 跑前 $d$ 轮，从这时的隐状态读出下一个 token，再对它跑前 $d$ 轮，共 $K$ 遍。每一遍都把这 $d$ 轮的 KV 写到对应位置，并把算到的状态按请求记下来。用的是上一节按轮录的图。
  2. **验证时接着算。** 下一步排进来的行里，token 和位置都和记下的一样的（并且同一条请求里排在它前面的行也都一样），直接从记下的状态出发，只算后 $4-d$ 轮；其余的行从第 1 轮算起。一次调用里前者在算第 3 轮、后者在算第 1 轮，所以需要 `folded` 布局。

### 怎么用

```python
LLM(model, enforce_eager=True,
    hf_overrides={"loop_control": True, "loop_compact": True, "loop_graphs": True, "loop_kv_layout": "folded"},
    speculative_config={"method": "loop_self", "num_speculative_tokens": 4,
                        "speculator_options": {"draft_loops": 2}})
```

环境变量 `VLLM_KV_CACHE_LAYOUT=LBHNC`（`folded` 布局要求的）。`num_speculative_tokens` 是 $K$，`draft_loops` 是 $d$（默认 2，要小于模型的轮数）。不用 `folded` 也能跑（比如 `per_loop`），那时验证从第 1 轮重算，输出相同，只是没有省下起草已经算过的轮。

限制（分块式）：起草默认取概率最大的 token，`speculative_config` 里设 `draft_sample_method: "probabilistic"` 时按请求的温度抽样（见下面“按温度起草”）；每条请求不能带自己的轮数设置或退出阈值（和 vllm-rlt 一样，分块式要求每个 token 算满轮数）；只有 Ouro。流水式下请求可以带 `exit_threshold`、`min_loops`、`max_loops`，不能带 `loops`、`exit_trace`；chain 模式不能带任何轮数设置。

### 验收：和 vllm-rlt 的自投机逐步相同

同样的 $K$ 和 $d$，同样的 10 条 prompt 各生成 64 个 token，float32（Triton 点积用 IEEE）。比三样：token；每一步交了几个 token（prompt 结束的那一步是 1 个，之后每一轮是“被接受的草稿数 + 1”）；被接受的草稿总数。vllm-rlt 一次跑一条 prompt，插件 10 条一起跑。

| 设置 | token（对 vllm-rlt 开投机 / 不开投机） | 每步交的 token 数逐步相同的 prompt | 被接受的草稿（插件 / vllm-rlt） | 轮数 |
|---|---|---|---|---|
| $K=4$，$d=2$ | 640 / 640，640 / 640 | 10 / 10 | 464 / 464 | 166 |
| $K=2$，$d=2$ | 640 / 640，640 / 640 | 10 / 10 | 389 / 389 | 241 |
| $K=8$，$d=2$ | 640 / 640，640 / 640 | 10 / 10 | 511 / 511 | 119 |
| $K=4$，$d=1$ | 640 / 640，640 / 640 | 10 / 10 | 432 / 432 | 198 |
| $K=4$，$d=3$ | 640 / 640，640 / 640 | 10 / 10 | 481 / 481 | 149 |
| $K=4$，$d=2$，一次交一条 | 640 / 640，640 / 640 | 10 / 10 | 464 / 464 | 166 |
| $K=4$，$d=2$，`per_loop` 布局（不接着算） | 640 / 640，640 / 640 | 10 / 10 | 464 / 464 | 166 |
| TP=2，$K=4$，$d=2$ | 640 / 640，640 / 640 | 10 / 10 | 464 / 464 | 166 |
| TP=2，$K=8$，$d=2$ | 640 / 640，640 / 640 | 10 / 10 | 511 / 511 | 119 |

“轮数”是 10 条 prompt 的验证步数之和。不开投机时要 630 步（每条 63 个 token 各一步），$K=4$、$d=2$ 时是 166 轮。

**接着算确实发生了。** $K=4$、$d=2$、10 条一起跑：验证步的行一共 830 行，其中 524 行是从记下的状态出发的（少算 2 轮）；一次交一条时 830 行里有 664 行（每轮 5 行里的 4 行，第 5 行是最后一个草稿，起草时没有对它跑过）。10 条一起跑时少的那 140 行，出在长 prompt 还在 prefill 的那几步：带 prompt 分块的步不走图，那些步里的验证行从第 1 轮重算。每次运行都核对了“实际算的行 × 轮 + $d$ × 接着算的行 = 4 × 总行数”，也就是每一行最后都到了 4 轮。

**bfloat16。** 和插件不开投机比，token 498 / 640，三处分叉都在两个最高分 token 相差不到一档量化（0.125）的地方。

### 每个 token 的时间

量法同上一节（Ouro-1.4B，bfloat16，单卡，不锁频，$b$ 条短 prompt 各生成 256 个 token，第二遍总时间除以 256，毫秒，每格一次）。数字取决于草稿被接受的比例，换一批 prompt 会变。

| 引擎 | 设置 | $b=1$ | $b=8$ | $b=32$ |
|---|---|---|---|---|
| vLLM 原样 | 不开投机 | 13.5 | 15.3 | 19.3 |
| 插件，`folded` 加按轮的图 | 不开投机 | 16.6 | 19.0 | 23.2 |
| 插件 | $K=2$，$d=2$ | 11.5 | 14.5 | 18.3 |
| 插件 | $K=4$，$d=2$ | 10.2 | 14.6 | 20.3 |
| 插件 | $K=8$，$d=2$ | 10.2 | 15.9 | 24.5 |
| 插件 | $K=4$，$d=1$ | 7.1 | 17.5 | 20.8 |
| vllm-rlt | 不开投机（`refill`） | 22.0 | 31.2 | 43.3 |
| vllm-rlt | $K=2$，$d=2$ | 13.9 | 19.6 | 26.8 |
| vllm-rlt | $K=4$，$d=2$ | 13.0 | 24.7 | 28.5 |
| vllm-rlt | $K=8$，$d=2$ | 12.0 | 23.5 | 34.2 |
| vllm-rlt | $K=4$，$d=1$ | 8.6 | 21.2 | 36.5 |

- 同样的设置下，插件 12 格都比 vllm-rlt 快（每个 token 的时间是它的 0.57–0.85 倍）。
- 和 vLLM 原样（不开投机、整步一张图）比：1 行时快，$K=4$、$d=2$ 是 0.76 倍，$K=4$、$d=1$ 是 0.52 倍；8 行时 $K=2$ 和 $K=4$（$d=2$）是 0.95 倍，其余两种更慢；32 行时只有 $K=2$ 还快一点（0.95 倍），$K=8$ 慢到 1.27 倍。行数多了以后起草和验证多算的那些轮开始花时间：$K=4$、$d=2$ 时 decode 部分一共算了 2,272 + 1,440 = 3,712 行 × 轮（验证加起草），不开投机是 2,520。
- 和插件自己不开投机的按轮执行比（同一条执行路径），12 格里 11 格更快。

### 流水式（vllm-rlt 的 `mode="pipeline"`）

**它是什么。** 分块式是“起草 $K$ 个、再一起验证”。流水式让一条请求同时有几个相邻的 token 在算，彼此错开 $d$ 轮：一个 token 算完前 $d$ 轮就读出下一个 token，下一个 token 马上从第 1 轮开始跟上。每个子步把所有在算的 token 各推进 $d$ 轮。最老的那个 token 算满轮数时交出结果：如果它交出的 token 正是后面那个已经在算的 token，后面的都保留，再过一个子步又能交一个；如果不是，后面的全部作废，从交出的 token 重新开始。$d=1$、4 轮的模型，一路都对的时候每个 token 只要 1 个子步（1 次“一轮”的调用），不开投机是 4 次。

**怎么接进 vLLM 的。** 用法是在 `speculator_options` 里加 `"mode": "pipeline"`，其余同上（必须用 `folded` 布局）。vLLM 一侧每步只交一个 token：草稿来源不向 vLLM 交草稿（一律 -1），只借它给后面几个位置预留的 KV；在算的 token 留在状态类里（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `run_pipeline_step`）。每一步里连做几个子步，直到这一步里每条请求最老的 token 都算满轮数。下一步 vLLM 交来的 token 如果和在算的第二个 token 相同，就接着算，否则作废重来。

**验收**（float32，一次交一条 prompt，对 vllm-rlt 的流水式）：token 相同；每个 token 用了几个子步，和 vllm-rlt 从一次交 token 到下一次之间走的引擎步数逐个相同。

| 设置 | token（对 vllm-rlt / 对不开投机） | 630 个 token 用的子步（插件 / vllm-rlt） | 逐个相同 |
|---|---|---|---|
| $K=4$，$d=1$ | 640 / 640，640 / 640 | 1,050 / 1,050 | 是 |
| $K=4$，$d=2$ | 640 / 640，640 / 640 | 708 / 708 | 是 |
| $K=2$，$d=1$ | 640 / 640，640 / 640 | 1,425 / 1,425 | 是 |
| $K=8$，$d=1$ | 640 / 640，640 / 640 | 1,050 / 1,050 | 是 |

$K=4$、$d=1$ 时平均每个 token 1.67 个子步（不开投机相当于 4 个）。（12/12 下午起流水式按“一拍一轮”记数，结果文件里叫 `ticks`；固定轮数时 $d=2$ 的拍数正好是这里子步数的 2 倍，见“其余五种自投机”一节。）10 条一起交、TP=2 加 10 条一起交，token 也都是 640 / 640。bfloat16（一次交一条，对插件不开投机）：381 / 640，5 处分叉都在两个最高分 token 只差一档量化的地方。

**几条请求一起跑时现在没有收益。** 一步要等这一步里最慢的那条请求交出 token。10 条一起交、$K=4$、$d=1$：63 个 decode 步一共用了 240 个子步，平均每步 3.8 个，和不开投机的 4 个几乎一样（一条一条交时是 1.67 个）。原因是 10 条里几乎每一步都有一条刚作废重来，要 4 个子步，其余 9 条陪着等（它们在算的 token 这时会继续往前算，但这一步只能交一个）。vllm-rlt 没有这个问题，它的调度不把请求绑在同一步里。

**每个 token 的时间**（量法同上，毫秒）：

| 引擎 | 设置 | $b=1$ | $b=8$ | $b=32$ |
|---|---|---|---|---|
| 插件 | 流水式，$K=4$，$d=1$ | 9.9 | 22.8 | 31.5 |
| 插件 | 流水式，$K=4$，$d=2$ | 11.6 | 19.1 | 24.0 |
| 插件 | 流水式，$K=8$，$d=1$ | 8.7 | 20.4 | 28.3 |
| vllm-rlt | 流水式，$K=4$，$d=1$ | 7.2 | 15.6 | 25.9 |
| vllm-rlt | 流水式，$K=4$，$d=2$ | 11.5 | 16.0 | 23.9 |
| vllm-rlt | 流水式，$K=8$，$d=1$ | 7.3 | 15.9 | 24.7 |

这是目前唯一一项插件比 vllm-rlt 慢的功能：9 格里 8 格更慢，剩下一格（$K=4$、$d=2$、$b=32$）持平。两个原因：

- 上面说的“等最慢的一条”，$b=8$ 和 $b=32$ 时主要是它。
- 1 行时也慢（9.9 对 7.2）：流水式每个 token 只有 1–2 次“一轮”的调用，vLLM 每一步自己的开销（调度、组输入、对 $K+1$ 行算 logits、采样）就占了不小的一份；vllm-rlt 的一步轻得多。

两个原因的解法是同一个：让一步能交多个 token（下面“补位”用的办法），请求之间不再互相等，vLLM 每步的开销也摊到多个 token 上。流水式还没有这样改。

### 还没做的

- 流水式一步交多个 token（见上）。
- 带 prompt 分块的步里，验证行不接着算；流水式在这种步里不推进在算的 token。
- Huginn。

### 按温度起草（2026-12-12 补）

vllm-rlt 的分块式对开了温度的请求是这样做的：草稿按浅轮分布在请求的温度下抽样，验证时按 $\min(1, p/q)$ 的概率接受（$p$ 是满轮数的分布，$q$ 是起草的分布），被拒的位置从 $\max(0, p-q)$ 归一化后抽样。这样输出仍是满轮数模型的样本，草稿被接受的机会比“草稿取最大值”大。

vLLM 0.35.0 自己就支持这种核对：投机解码配置里 `"draft_sample_method": "probabilistic"`，草稿来源把起草时的 logits 存进 vLLM 的 `DraftLogitsCache`，拒绝采样器就会按 $p/q$ 核对。插件的做法：开了这个选项时，起草那一步不再取最大值，而是调用 vLLM 自己的起草采样函数（`gumbel_sample`，带请求的温度和种子），它同时把起草的 logits 写进缓存。贪心请求仍取最大值。只在分块式里有（流水式、补位、chain 模式不交这种草稿）。

```python
speculative_config={"method": "loop_self", "num_speculative_tokens": 4, "draft_sample_method": "probabilistic",
                    "speculator_options": {"draft_loops": 2}}
```

**验收：输出分布不能变。** 带温度的输出逐个比没有意义（随机数用法不同），所以比分布：同一条 prompt（`prompts_ouro.json` 第 1 条），温度 1，每次生成 3 个 token，采 4,000 次（种子 0–3,999 或换一段），bfloat16，开投机的几组是分块式 $K=2$、$d=1$。参照是插件不开投机、种子 100,000 起的那一组。“总变差”是两组 4,000 个样本的经验分布之差（$\frac12\sum_x |P(x)-Q(x)|$），同一个正确采样器换种子得到的数就是抽样噪声的大小。

| 和参照比的那一组 | 第 1 个 token 的总变差 | 第 2 个 | 第 3 个 | 前两个 token 合起来 | 卡方检验（前两个合起来） |
|---|---|---|---|---|---|
| 不开投机，种子 0 起（噪声的大小） | 0.065 | 0.087 | 0.165 | 0.157 | p = 0.65 |
| 按温度起草，种子 0 起 | 0.064 | 0.088 | 0.167 | 0.156 | p = 0.48 |
| 按温度起草，种子 200,000 起 | 0.067 | 0.085 | 0.174 | 0.145 | p = 0.56 |
| 草稿取最大值，种子 0 起 | 0.065 | 0.091 | 0.167 | 0.154 | p = 0.59 |

两种起草和不开投机分不出来（总变差都在噪声的大小，卡方检验 p 在 0.48–0.59）。4,000 个样本能看出的偏差有限：总变差的噪声在 0.06–0.17，比它小的系统偏差看不出来。贪心请求不受这个选项影响：开着它跑 $K=4$、$d=2$ 的贪心验收，token 640 / 640、每步交的 token 数 10 / 10 条相同、被接受的草稿 464 / 464，和 vllm-rlt 一样。结果在 `tests/self_spec/temperature/`；在这个目录里跑 `python compare_dist.py dist_plain_b.json dist_plain_a.json dist_prob_a.json dist_prob_b.json dist_greedydraft_a.json` 重算上表（第一个文件是参照）。不要拿种子也从 0 起的 `dist_plain_a.json` 当参照：第 1 个 token 是 prefill 那一步抽的，和投机无关，种子相同时几乎每次都抽到同一个 token（总变差 0.006），看起来“更像”，其实是两组样本不独立。

**草稿确实被接受得多了。** 温度 1、种子 0，10 条 prompt 各 64 个 token，$K=4$、$d=2$，float32：按温度起草时 210 个 decode 步里一共接受了 420 个草稿（平均每次核对 2.0 个）；草稿取最大值时 308 个 decode 步接受了 322 个（平均 1.05 个）。两组的 token 不一样（随机数用法不同），所以只比步数和接受数。

### 重跑

```bash
# vllm-rlt 一侧（它自己的 venv）
python tests/gen_rlt.py $M/Ouro-1.4B tests/prompts_ouro_long.json ref.json float32 '{"speculative": {"num_speculative_tokens": 4, "draft_loops": 2}}'
# 插件一侧
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "max_num_batched_tokens": 2048, "async_scheduling": false, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"draft_loops": 2}}}'
python tests/self_spec/compare_all.py     # 用仓库里存的结果把上面的表重算一遍，不用 GPU
```

开投机时 `gen_vllm.py` 的结果里每条请求多一个 `tokens_per_step`，顶层多 `draft_token_loops`（起草算的行 × 轮）、`kept_rows`（接着算的行数）、`step_rows`（各步的行数之和）。

## 补位：退出的请求不等别人，接着算下一个 token（2026-12-12）

**为什么有这一节。** “按轮执行”一节做的是不补位：一步里每条请求前进一个 token，退出早的请求要等这一步里退出最晚的那条。两个参照引擎默认是补位（vllm-rlt 的 `refill`，Loop-SGLang 的 `refill=True`）：一条请求的 token 一退出，它的下一个 token 马上开始算。移植版要有。它排在自投机后面做，是因为两者在 vLLM 里要的是同一套东西。

**怎么接进 vLLM 的。** 难点有两个，都是 vLLM 的结构决定的：一步里每条请求只交一个 token；采样在模型算完之后才做。解法是借投机解码的记账，不改 vLLM：

- 用法上它是 `loop_self` 的又一种模式：`speculator_options` 里写 `"mode": "refill"`，`num_speculative_tokens` 是 $K$。vLLM 因此每步给每条请求排 $1+K$ 行，并预留后面 $K$ 个位置的 KV。草稿来源不交草稿（一律 -1），后 $K$ 行开始时是空的。
- 模型的 forward 里（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `run_refill_step`）每条请求占一行，一次调用把所有行各推进一轮，各行可以处在不同轮（靠 `folded` 布局）。一行的 token 退出时：记下它的输出；取概率最大的 token 当下一个输入，在同一行从第 1 轮开始算下一个位置。这一步在每条请求都至少完成一个 token 时结束；那时还没算完的 token 连同状态留到下一步接着算。
- **怎么让 vLLM 一步交出多个 token。** vLLM 的采样器是在 forward 之后，从这一步的输入行里读“草稿”的：第 $j+1$ 行里的 token 如果等于它自己对第 $j$ 行输出的采样结果，就算草稿被接受，一起交出去。所以 forward 把自己已经**算完**的 token 写进对应的输入行就行了。只开始、还没算完的 token 不能写，否则 vLLM 会去读它那一行还不存在的输出（第一版就错在这里，输出只有 65 / 640 对得上）。
- 正确性不靠我们自己保证：一行被接受的前提是 vLLM 自己的采样结果等于我们填的 token。请求开了温度、惩罚项之类，vLLM 采出别的 token，我们提前算的就作废，输出仍然是 vLLM 的。所以只有贪心解码的请求会提前开始下一个 token，其余请求照常每步一个。**这条对结构化输出不成立（12/13 夜查出）**：vLLM 给这类请求每一行 logits 套的屏蔽表是这一步开始前算好的，管不到一步里面提前开的 token，采样结果本身就不对。所以带结构化输出的请求现在也不提前开 token。见“带惩罚项、结构化输出的请求”一节。

和自投机不同，补位模式下每条请求可以带自己的退出阈值和轮数设置，输出和不补位时必须逐个相同。

### 怎么用

```python
LLM(model, enforce_eager=True,
    hf_overrides={"loop_control": True, "loop_compact": True, "loop_graphs": True, "loop_kv_layout": "folded"},
    speculative_config={"method": "loop_self", "num_speculative_tokens": 1,
                        "speculator_options": {"mode": "refill", "min_tokens_per_step": 1}})
```

环境变量 `VLLM_KV_CACHE_LAYOUT=LBHNC`。也可以配 `shared` 布局（12/13 夜放开的）：把 `"loop_kv_layout"` 写成 `"shared"`，这时不用设这个环境变量，见下面“配 `shared` 布局”一小节。两个参数：

- `num_speculative_tokens`（$K$）：一条请求一步最多完成 $1+K$ 个 token。**取 1 或 2 就够**。取大了反而慢：vLLM 每步要对 $(1+K) \times$ 请求数那么多行算 logits、做采样，哪怕其中大部分行是空的（下面计时表里 $K=4$、128 条请求的那一列）。
- `min_tokens_per_step`（默认 1）：每条请求至少完成这么多个 token（或者已经不能再完成更多）这一步才结束。取 1 就是“每条请求都有一个 token 了就结束”。取大一点，同样多的 token 用的引擎步数更少，vLLM 每步自己的开销摊得更薄，代价是 token 一批一批地交、新请求要等这一步结束才能加入。

### 验收：输出和不补位时逐个相同

float32（Triton 点积用 IEEE），10 条 prompt 一起交，各生成 64 个 token，$K=4$（另注的除外）。比 token 和每个 token 的退出轮数。“步数”是整次运行的引擎步数，不补位时是 69 步（6 步带 prompt 分块，63 个 decode 步）。

| 设置 | 参照 | token | 退出轮数 | 步数 | 一个 decode 步交 1、2、3、4、5 个 token 的次数 |
|---|---|---|---|---|---|
| 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 65 | 438、96 |
| 阈值 0.2，最少 1 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 60 | 298、103、34、6 |
| 阈值 0.35，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 64 | 430、100 |
| 最多 3 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 69 | 630 |
| 最多 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 69 | 630 |
| 固定 4 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 69 | 630 |
| 一批里四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 65 | 363、115、11、1 |
| 按记录回放 | vllm-rlt | 640 / 640 | 640 / 640 | 65 | 440、95 |
| 晚一轮生效，阈值 0.5 | vllm-rlt | 640 / 640 | 640 / 640 | 69 | 608、11 |
| lookahead 头，阈值 0.5，最少 1 轮 | 插件不按轮执行 | 640 / 640 | 640 / 640 | 65 | 470、80 |
| $K=1$，阈值 0.2 | vllm-rlt | 640 / 640 | 640 / 640 | 58 | 274、178 |
| $K=8$，阈值 0.2 | vllm-rlt | 640 / 640 | 640 / 640 | 61 | 311、99、31、7 |
| 每步至少 4 个 token，阈值 0.2 | vllm-rlt | 640 / 640 | 640 / 640 | 21 | 37、2、1、44、82 |
| 每步至少 4 个，一次交一条，阈值 0.5 | vllm-rlt | 640 / 640 | 640 / 640 | 173 | 0、0、10、150 |
| TP=2，阈值 0.5 | vllm-rlt | 640 / 640 | 640 / 640 | 64 | 444、93 |
| TP=2，四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 65 | 363、115、11、1 |
| 温度 0.8（不提前开始下一个 token） | 插件不补位，同一个随机种子 | 640 / 640 | 640 / 640 | 69 | 630 |

几点说明：

- 所有行都算到同样的轮数才退出的设置（最多 2 轮、3 轮、固定 4 轮）没有谁等谁，补位不起作用，每步仍然交 1 个。
- 补位不改变算的总量：实际算的“行 × 轮”比“喂回去的 token 各自的退出轮数之和”只多 0 到 31（17 项），多出来的是请求结束时还在算、最后没用上的那个 token。
- 一次交一条时请求没有别人可等，补位本身不起作用；`min_tokens_per_step` 这时的作用只是把几个 token 放进一步（630 个 token 用了 160 个 decode 步）。

### 补位对 Loop-SGLang（2026-12-13 夜补）

**为什么补这一项。** 上面的验收参照全是 vllm-rlt。Loop-SGLang 默认也补位（`refill=True`），移植版的两个参照引擎应当都比过。

**能比到什么程度。** Loop-SGLang 只支持 bfloat16。bfloat16 下两个引擎舍入不同，会在前两名 log 概率几乎相同的位置分叉，分叉以后的 token 就没法比了，所以这一项做不到逐 token 相同，看的是三件事：补位对不补位（同一个引擎、同一种交法）输出变不变；补位以后和 Loop-SGLang 相同的 token 数比不补位时掉了多少；分叉处是不是平局。参照是 12/12 存在 [tests/loop_control/](tests/loop_control/) 的三份 Loop-SGLang 输出（`ref_loopsgl_bf16_*`，当时是一次交一条跑的）。三种设置：阈值 0.5、最少 1 轮；同上加“晚一轮生效”；lookahead 头（用 Loop-SGLang 作者的权重）。bfloat16，FlashAttention 2，`folded` 加按轮图，异步调度关着（和 12/12 一样）。

**先说第一遍为什么不算数。** 第一遍是一次交一条跑的：补位对不补位 640 / 640，对 Loop-SGLang 的 448、462、404 / 640 和不补位时一模一样。但只有一条请求时，它一拿到 token 这一步就结束，补位根本不会提前开下一个 token，所以这一遍只说明“打开补位的开关、单条请求时输出不变”。下面是 10 条一起交重跑的结果，日志里确认过补位真的发生了（一步里一条请求完成不止一个 token 的次数：三种设置分别 83、7、93 次）。

| 设置（10 条一起交） | 补位对不补位：分叉前相同的 token / 640，分叉处差值 | 不补位对 Loop-SGLang | 补位对 Loop-SGLang |
|---|---|---|---|
| 阈值 0.5 | 479，0–0.125；退出轮数 470 / 479 | 477 | 444 |
| 晚一轮生效 | 421，0–0.125；退出轮数 417 / 421 | 391 | **258** |
| lookahead 头 | 465，0–0.125；退出轮数 464 / 465 | 389 | 384 |

- 跑之前定的判据有两条。第一条（补位对不补位，每条 prompt 要么全同、要么分叉处差值不超过 0.25，分叉前退出轮数不同的不超过 2%）三种设置都满足，最紧的是阈值 0.5 那组的 9 / 479 = 1.9%。
- **第二条（补位对 Loop-SGLang 相同的 token 数不低于不补位时的 90%）在“晚一轮生效”那组没满足**：258 对 391，是 66%。另两组是 93% 和 99%。
- 没满足的那组，8 处分叉全在平局上（差值 5 处是 0、3 处是 0.125），分叉之前的退出轮数 257 / 258 相同，看不出算错的迹象。这个指标本身很粗：一条 prompt 早分叉一次就少几十个 token，10 条 prompt 里多两条早分叉就是这个幅度。**它说明不了补位在这个设置下是对的，也说明不了是错的。** 能说明的是 float32 下的验收：补位加“晚一轮生效”对 vllm-rlt 是 640 / 640，退出轮数 640 / 640（上面的表），以及“FlashInfer 后端”一节里批不变模式下补位对原样路径逐位相同。

输出在 [tests/refill_lsg/](tests/refill_lsg/)，`python tests/refill_lsg/compare_all.py` 重算上表。

### 配 `shared` 布局（2026-12-13 夜）

**为什么要放开。** 补位原来只能配 `folded` 布局。`shared`（每个 token 只留一份 KV，所有轮共用）是公开引擎里省 KV 的那种布局；想同时要“省 KV”和“补位”，以前做不到。

**为什么 `shared` 可以直接用。** 补位的一次调用里，各行处在不同的轮。`per_loop` 布局每一轮有自己的一份 KV，一次调用只能读写其中一轮的，所以才要 `folded`（把各轮的 KV 放进同一个块，按行换算位置）。`shared` 布局所有轮本来就读写同一份 KV，行处在哪一轮都一样，不用换算。

**改了什么。**

- 起引擎时的检查放开：`"mode": "refill"` 可以配 `"loop_kv_layout": "shared"`（报错文字改成 `refill needs the folded or the shared KV layout`），带 decode 行的步在 `shared` 下也走补位的图路径。`shared` 不需要 `VLLM_KV_CACHE_LAYOUT=LBHNC`。
- **修了一个错。** 带 prompt 的步不走图，那一步里补位只算每条 decode 请求的第一行（其余 $K$ 行是空的）。只有 `folded` 会按“要算的行”重建 attention 的元数据；`shared` 下第一轮用的还是 vLLM 给整步所有行建的元数据，行对不上。现在不是 `folded` 时也按要算的行重建（[ouro.py](looped_vllm_plugin/ouro.py) 的 `forward_compact`）。第一次验收 640 个 token 里只有 7–8 个对得上，一部分就是它。

**验收，以及第一次验收为什么不成立。** 第一次用的是长 prompt（`prompts_ouro_long.json`），参照是不补位的同一套设置，结果几乎全不同。除了上面那个错，比法本身也不成立：`shared` 布局的结果和 prompt 怎么分块有关（“轮数控制”一节“验收：和现有引擎直接比”里的“三点要知道”），而开补位以后每条 decode 请求占 $1+K$ 行的每步预算，长 prompt 的分块边界和不补位时不一样，两边本来就不该相同。

所以换成 8 条短 prompt（`prompts_ouro.json`，每条一步算完，不存在分块的差别），参照是“一次交一条、只开轮数控制、`shared` 布局”的原样路径。为了让“一步里既有 prompt 行又有 decode 行”出现，加了 4 个槽位配停止符的两组（`max_num_seqs=4` 加 `stop_token_ids=[198]`：请求长短不一，后 4 条在前面的请求还在 decode 时进来）。

| 被测（8 条一起交） | FlashAttention 2，bfloat16，批不变模式 | Triton，float32，批不变模式 | 一步完成不止一个 token 的“请求·步”（两列分别） |
|---|---|---|---|
| 按轮图、不补位，四种退出设置混着 | 512 / 512 逐位相同 | 512 / 512 逐位相同 | 0、0 |
| 补位，阈值 0.5 | 512 / 512 | 512 / 512 | 103、82 |
| 补位，阈值 0.2 | 512 / 512 | 512 / 512 | 111、104 |
| 补位，四种设置混着 | 512 / 512 | 512 / 512 | 116、116 |
| 4 个槽位加停止符，按轮图，四种设置混着 | 200 / 200 | 245 / 245 | 0、0 |
| 4 个槽位加停止符，补位，四种设置混着 | 200 / 200 | 245 / 245 | 30、48 |

“逐位相同”比的是输出长度、每个位置的 token、前 5 名 log 概率、退出轮数；分母是参照的输出位置数（两种精度下请求停的位置不同，所以后两行分母不一样）。批不变模式见“FlashInfer 后端下的 looped 功能”一节的验收四。

- **不开批不变模式的 float32 在这里没有判断力。** 同样 6 组，Triton float32、不开批不变模式：token 和退出轮数也全部相同（512 / 512、245 / 245），但首选 log 概率差最大到 1.2e-2–6.0e-2，我事先定的判据（不超过 1e-4）没过。差集中在第 4 条 prompt（阈值 0.5 时还有第 1 条），从第 20 多个 token 起逐个变大。追查的结果是舍入被这种布局放大，不是逻辑有差别，证据两条：开了批不变模式以后 6 组逐位相同（上表第三列）；同一条原样路径（一次交一条）只换算术（开和不开批不变模式），第 4 条 prompt 在阈值 0.5 下首选 log 概率就差到 0.3，还有 1 个 token 的退出轮数不同，其余 prompt 不超过 2e-3。所以 `shared` 布局下 float32 的“log 概率差多少算对”定不出一个通用的数，要逐位比就得用批不变模式。
- 没验的：`first_then_shared`、`per_loop` 下的补位（仍然不支持，起引擎时报错）；`shared` 配补位的计时；Huginn。

输出在 [tests/shared_refill/](tests/shared_refill/)，`python tests/shared_refill/compare_all.py` 重算上表。重跑其中一组：

```bash
env $G VLLM_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TRITON_CACHE_DIR=<新目录> LOOPED_EXIT_TRACE=trace.jsonl ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro.json out.json bfloat16 4096 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "shared"}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_seqs": 4, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 12884901888, "sampling": {"stop_token_ids": [198]}, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"mode": "refill"}}}' \
  '[{"exit_threshold": 0.2, "min_loops": 1}, {"max_loops": 3}, {}, {"exit_threshold": 0.5, "min_loops": 2}]'
```

### 每个 token 的时间

量法同前（Ouro-1.4B，bfloat16，单卡，不锁频，毫秒，每格一次，相差 5% 以内的不能当真）。“不补位”是上上节的按轮执行（`folded` 布局，录图），和补位同一天同一张卡量的。

阈值 0.5、最少 2 轮：

| 跑法 | $b=1$ | $b=8$ | $b=32$ | $b=128$ |
|---|---|---|---|---|
| 不补位 | 11.9 | 17.9 | 23.5 | 37.5 |
| 补位，$K=1$ | 12.2 | 19.1 | 23.2 | 35.7 |
| 补位，$K=1$，每步至少 2 个 | 11.3 | 18.1 | 21.1 | 35.8 |
| 补位，$K=4$ | 13.3 | 22.4 | 25.3 | 58.6 |
| 补位，$K=4$，每步至少 4 个 | 11.4 | 18.4 | 21.3 | 50.4 |
| vllm-rlt `refill`（上午量的） | 14.1 | 23.9 | 33.7 | 79.5 |

阈值 0.2、最少 1 轮：

| 跑法 | $b=1$ | $b=8$ | $b=32$ | $b=128$ |
|---|---|---|---|---|
| 不补位 | 9.1 | 19.8 | 22.5 | 33.1 |
| 补位，$K=1$ | 10.4 | 17.4 | 22.1 | 30.5 |
| 补位，$K=1$，每步至少 2 个 | 8.3 | 18.6 | 21.5 | 31.7 |
| 补位，$K=2$，每步至少 3 个 | 8.0 | 19.8 | 20.4 | 31.4 |
| 补位，$K=4$ | 9.6 | 19.4 | 20.1 | 54.9 |
| 补位，$K=4$，每步至少 4 个 | 8.0 | 17.4 | 20.3 | 54.0 |
| 补位，$K=8$，每步至少 8 个 | 8.4 | 17.0 | 19.6 | 51.2 |
| vllm-rlt `refill`（上午量的） | 9.6 | 22.1 | 31.6 | 76.6 |

怎么读：

- **补位的收益不大。** $K=1$ 加每步至少 2 个，对不补位是 0.90–1.01 倍（两种阈值、四种行数共 8 格）。动手前的估算是最多省 12%–23%（没算主机开销），vllm-rlt 自己两种模式的比值是 0.77–0.90。
- **$K$ 取大了在请求多的时候很亏。** $K=4$、128 条请求：58.6 对不补位的 37.5。原因是上面说的 vLLM 一侧的开销：每步 640 行要算 logits 和采样，其中真正有内容的不到一半。
- **1 行时 `min_tokens_per_step` 有用**（阈值 0.2：8.0–8.4 对不补位的 9.1），它省的是 vLLM 每步自己的开销，和补位无关。
- 和 vllm-rlt 的 `refill` 比：$K=1$ 加每步至少 2 个（阈值 0.2 时还有 $K=2$ 加至少 3 个）每一格都更快；$K=1$ 不加“每步至少”时有一格更慢（阈值 0.2、1 行，10.4 对 9.6）。
- 和 vLLM 原样不开提前退出（13.5 / 15.3 / 19.3 / 36.3）比：阈值 0.2 时 1 行（8.0）和 128 行（30.5–31.7）更快，8 行、32 行仍然更慢。也就是说在这个模型上，提前退出加按轮执行加补位，中等并发时还是追不上“整步一张图、4 轮全算”。这一条在“按轮执行”一节已经看到，补位没有改变它。

### 还没做的

- Huginn（没有 `folded` 布局）。
- 带 prompt 分块的步不走图，那些步里不补位。
- `first_then_shared`、`per_loop` 布局下不能补位（`shared` 12/13 夜放开了，见“配 `shared` 布局”）。
- 带结构化输出的请求不提前开 token，每步一个（见“带惩罚项、结构化输出的请求”一节）。
- 流水式自投机还没用上“一步交多个 token”。
- 开始下一个 token 时要自己算一遍 logits 取最大值，vLLM 之后对同一行还会再算一遍，这一遍是重复的。

### 重跑

```bash
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "max_num_batched_tokens": 2048, "async_scheduling": false, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"mode": "refill"}}}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
python tests/refill/compare_all.py     # 用仓库里存的结果把上面的表重算一遍，不用 GPU
```

## 跨轮次分块 prefill：一个分块每步只算一轮（2026-12-12）

**为什么有这一节。** vLLM 的分块 prefill 把长 prompt 切成块，每个引擎步只给一条请求算一块，别的请求的 decode 夹在中间不用等。looped 模型上，一块要把全部轮算完，下一块才能开始，因为下一块的第 $d$ 轮要读前面所有 token 第 $d$ 轮的 K/V。在按轮执行里这就是每块 4 次调用，每次只有这一块的行。块小的时候，时间主要跟调用次数走（每次调用都要把 24 层的权重读一遍、主机把 kernel 发一遍），和一次调用里有多少行关系不大：下面的计时表里，块大小 16 时 1 条 prompt 和 4 条 prompt 的调用次数相同、行数差 4 倍，时间是 4.60 秒对 4.67 秒。

vllm-rlt 有一个功能专门处理这件事（`wavefront_chunked_prefill`，它自己叫 WCPB）：一块被排进来的那一步只算第 1 轮；以后这条请求每排进来一块，前面的块就各再算一轮。于是一次调用里同时有最新的一块（算第 1 轮）、前一块（第 2 轮）、再前一块（第 3 轮）、再前一块（第 4 轮）。能这样做，是因为第 $k$ 块算第 $d$ 轮时要读的是前面各块第 $d$ 轮的 K/V，而前一块的第 $d$ 轮在上一步已经算完了。要算的“行 × 轮”不变，调用次数约为原来的四分之一。移植版要有这个功能。

一个实测的例子（一次交一条 prompt，每步最多 16 个 prompt token）：10 条 prompt 共 8,451 个 token，切成 534 块。不开时每块 4 次调用，共 $534 \times 4 = 2{,}136$ 次，每次最多 16 行（这个数是按做法算出来的，没有单独数）。开了以后实测 564 次：534 个带 prompt 的步各 1 次，每条 prompt 结束的那一步多 3 次，$534 + 3 \times 10 = 564$；每次最多 64 行。两种做法算的“行 × 轮”相同，都是 $8{,}451 \times 4 = 33{,}804$。

**怎么接进 vLLM 的。** 都在插件里，vLLM 的调度器不知道这件事：

- vLLM 照常每步给请求排一块，而且一排上就把这些 token 记成“已算”。插件按请求记着还没算完 4 轮的块（每块的位置和各行的状态），每一步把这条请求记着的每一块各推进一轮（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `run_wavefront_step`）。
- 一次调用里各块处在不同轮，靠的是 `folded` 布局：每块是一条 attention 序列，查询是这一块的 token，上下文是这条请求到这一块末尾为止的全部 token，块表和槽位按这一块所在的轮偏移。
- prompt 的最后一块被排进来的那一步，这条请求记着的块把剩下的轮全部算完（最多再多 3 次调用），因为 vLLM 在这一步结束后就要对最后一个 prompt token 的输出采样。
- 这些调用不走 CUDA 图，是普通的 eager 调用。第一版把每个 token 当成一条序列放进按轮的图里，输出是对的，但同一块的 token 各自把整段上下文读一遍，64 行的一次调用要多花约 15 ms（实测），当时量的 6 格里有 5 格比不开还慢（例如 4 条 prompt、块大小 64：3.88 秒对不开的 1.11 秒），所以改成了每块一条序列。
- **同一步里已经过了 prompt 的请求（decode 行）不进这些调用，走按轮的图**，和不带 prompt 分块的步一样（`run_graph_step` 加了一个只跑部分请求的参数）。中间试过把 decode 行并进同一批 eager 调用：decode 行最多要算 4 轮，所以每步还是 4 次 eager 调用，开这个功能省下的调用次数就没有了。10 条一起交、每步 256 个 token 时，带 prompt 的步里的 eager 调用次数（都是实测；带 prompt 的步有 35 或 36 个，取决于第一步开始时到了几条请求）：不开这个功能 140 次（35 步），decode 行并进去 136 次（35 步），decode 行走图 48 次（36 步）。
- **前缀缓存必须关**（`enable_prefix_caching=False`，不关启动时报错）。vLLM 认为一个块排上就算完了，别的请求可以马上复用它的 KV；而这里它后面几轮还没算。

### 怎么用

```python
LLM(model, enforce_eager=True, enable_prefix_caching=False,
    max_num_batched_tokens=256, long_prefill_token_threshold=64,
    hf_overrides={"loop_control": True, "loop_compact": True, "loop_graphs": True,
                  "loop_kv_layout": "folded", "loop_wavefront": True})
```

环境变量 `VLLM_KV_CACHE_LAYOUT=LBHNC`。`max_num_batched_tokens` 是一步的 token 预算，`long_prefill_token_threshold` 是一条请求一步最多排几个 prompt token，都是 vLLM 自己的参数。`loop_wavefront` 要求同时开 `loop_compact`、`loop_graphs` 和 `folded` 布局；可以和补位同开（12/14 凌晨放开，见下面“和补位同开”）；不能和 `loop_self` 的其余模式（分块式、流水式、chain）同开，请求也不能带整条的 `loops`。每条请求可以带自己的退出阈值和轮数设置。

一次调用的行数最多是一步预算的 4 倍（4 块同时在算），显存要留够：预算 2,048 时一次调用最多 8,192 行。

### 验收：输出不能变，算的轮数要对

先确认参照本身：vllm-rlt 开 WCPB（每块 64 token、阈值 0.5，每块 16 token、固定 4 轮）和它自己不开时比，10 条 prompt 的 token 和退出轮数都逐个相同。所以下面直接拿 vllm-rlt 不开 WCPB 的输出当参照。

float32（Triton 点积用 IEEE），10 条 prompt（共 8,451 个 token，其中两条长 5,000 和 3,300），各生成 64 个 token。“行 × 轮”一栏是实际算的对应该算的（每个 prompt token 4 轮，加上每个喂回去的 token 各自的退出轮数）。

| 怎么交 | 设置 | 参照 | token | 退出轮数 | 行 × 轮 | 步数（其中带 prompt 的） | eager 调用次数 |
|---|---|---|---|---|---|---|---|
| 一次一条，每步 128 | 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 704（74） | 104 |
| 一次一条，每步 64 | 阈值 0.2，最少 1 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,162 / 35,162 | 769（139） | 169 |
| 一次一条，每步 16 | 固定 4 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 36,324 / 36,324 | 1,164（534） | 564 |
| 10 条一起，每步 256 | 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 99（36） | 48 |
| 10 条一起，每步 256 | 阈值 0.2，最少 1 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,162 / 35,162 | 99（36） | 48 |
| 10 条一起，每步 256 | 最多 3 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,694 / 35,694 | 99（36） | 48 |
| 10 条一起，每步 256 | 四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 35,711 / 35,711 | 99（36） | 48 |
| 10 条一起，每步 64、每条请求 16 | 四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 35,711 / 35,711 | 347（284） | 302 |
| 10 条一起，每步 2,048、每条请求 64 | 四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 35,711 / 35,711 | 143（80） | 92 |
| 10 条一起，每步 2,048 | 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 69（6） | 18 |
| 10 条一起，每步 256 | 按记录回放 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 99（36） | 48 |
| 10 条一起，每步 256 | 晚一轮生效，阈值 0.5 | vllm-rlt | 640 / 640 | 640 / 640 | 36,268 / 36,268 | 99（36） | 48 |
| 10 条一起，每步 256 | lookahead 头，阈值 0.5，最少 1 轮 | 插件不按轮执行 | 640 / 640 | 640 / 640 | 35,799 / 35,799 | 99（36） | 48 |
| TP=2，10 条一起，每步 256 | 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 99（36） | 48 |
| TP=2，10 条一起，每步 256 | 四种设置混合 | vllm-rlt | 640 / 640 | 640 / 640 | 35,711 / 35,711 | 99（36） | 48 |
| 对照：不开 `loop_wavefront`，10 条一起，每步 256 | 阈值 0.5，最少 2 轮 | vllm-rlt | 640 / 640 | 640 / 640 | 35,755 / 35,755 | 98（35） | 140 |

几点说明：

- “eager 调用次数”只数不走图的模型调用（一次调用是若干行各算一轮）；带 prompt 的步里 decode 行走的图不算在内。10 条一起、每步 256 时是 48 次：36 个带 prompt 的步各 1 次，有 prompt 结束的 4 个步各多 3 次。
- 这个功能不减少引擎步数，减少的是带 prompt 的步里的调用次数。一次一条时，带 prompt 的步数等于分块数（74、139、534），这是 vLLM 的调度器定的，开不开都一样；10 条一起、每步 256、阈值 0.5 时开了是 99 步，不开是 98 步，差的 1 步是第一步开始时到了几条请求不同造成的。
- bfloat16（10 条一起、每步 256、阈值 0.5）和插件不开这个功能比：613 / 640 个 token 在第一次分叉之前相同，10 条 prompt 里 8 条到结尾都相同。一次调用里有哪些行变了，舍入就不一样，这和“按轮执行”一节里 bfloat16 的情况相同；严格的比对看上面 float32 的表。

改完以后的回归（不开这个功能的几条路径，因为 `run_graph_step` 和 `forward_compact` 动过），8 项：`folded` 布局走图（四种设置混合；每步 256、阈值 0.5）、补位（阈值 0.2）、分块式自投机（$K=4$、$d=2$）、流水式自投机（$K=4$、$d=1$）、`per_loop` 布局不走图（阈值 0.5）和走图（阈值 0.2）、Huginn 走图（阈值 0.03）。前 7 项的 token（各 640 / 640）和退出轮数仍然和各自的参照逐个相同，自投机两项每步交的 token 数、子步数也和原来相同；Huginn 那一项和改动前的结果比，8 条 prompt 的 token 和退出轮数全部相同。

### prefill 时间

量法（[tests/time_prefill.py](tests/time_prefill.py)，vllm-rlt 一侧是 [tests/time_prefill_rlt.py](tests/time_prefill_rlt.py)）：从最长的一条 prompt 里截出 1 条或 4 条 2,048 个 token 的 prompt 一起交，各只生成 1 个 token，量从交进去到全部返回的墙上时间。每条请求每步最多排“块大小”那么多个 prompt token。Ouro-1.4B，bfloat16，单卡（GPU 7），不锁频，前缀缓存关。每格先跑 1 次不计，再跑 3 次取中位数；括号里是 3 次的最小和最大。五种跑法的第一个输出 token 在 8 格里都相同。

只有 prefill（秒）：

| 块大小 | prompt 条数 | vLLM 原样 | 插件，不开 | 插件，开 | vllm-rlt，不开 WCPB | vllm-rlt，开 WCPB |
|---|---|---|---|---|---|---|
| 16 | 1 | 2.08（2.08–2.08） | 4.60（4.50–4.68） | 1.51（1.50–1.69） | 6.32（6.18–6.80） | 1.65（1.63–1.68） |
| 16 | 4 | 2.45（2.45–2.46） | 4.67（4.62–4.80） | 1.56（1.56–1.63） | 7.28（7.07–8.18） | 2.50（2.31–2.79） |
| 64 | 1 | 0.55（0.55–0.55） | 1.18（1.15–1.18） | 0.35（0.34–0.36） | 1.63（1.59–1.66） | 0.51（0.47–0.74） |
| 64 | 4 | 1.04（1.04–1.04） | 1.12（1.11–1.41） | 0.87（0.87–0.87） | 2.20（2.18–2.22） | 1.04（1.03–1.09） |
| 128 | 1 | 0.31（0.31–0.32） | 0.83（0.83–0.83） | 0.24（0.24–0.24） | 0.80（0.77–1.03） | 0.36（0.31–0.47） |
| 128 | 4 | 0.89（0.89–0.89） | 0.95（0.93–0.97） | 0.84（0.84–0.84） | 1.71（1.27–1.72） | 0.95（0.94–0.95） |
| 512 | 1 | 0.22（0.22–0.22） | 0.22（0.22–0.22） | 0.21（0.21–0.21） | 0.25（0.25–0.25） | 0.25（0.25–0.25） |
| 512 | 4 | 0.83（0.83–0.84） | 0.85（0.80–0.86） | 0.82（0.82–0.83） | 1.03（0.96–1.16） | 0.90（0.90–0.90） |

“vLLM 原样”是不带任何 `hf_overrides` 的插件模型：一步一次前向跑完 4 轮，走 vLLM 自己的 CUDA 图。“插件，不开”是按轮执行加 `folded` 布局，带 prompt 的步是 eager 调用，每块 4 次。

1 条 prompt 的同时另有几条请求在 decode（秒）。这几条请求先交，各带 16 个 token 的 prompt，生成的 token 数等于长 prompt 的块数，所以几乎每一步里都是“一块 prompt 加每条 decode 请求一行”；时间是到全部请求结束为止。只量了插件和 vLLM 原样：

| 块大小 | decode 请求数 | decode 请求的退出设置 | vLLM 原样 | 插件，不开 | 插件，开 |
|---|---|---|---|---|---|
| 16 | 8 | 固定 4 轮 | 2.23（2.23–2.23） | 4.74（4.72–4.77） | 3.74（3.67–3.77） |
| 64 | 8 | 固定 4 轮 | 0.62（0.62–0.62） | 1.26（1.20–1.72） | 1.18（0.99–1.18） |
| 64 | 32 | 固定 4 轮 | 0.72（0.71–0.72） | 1.26（1.23–1.26） | 1.16（1.05–1.26） |
| 128 | 32 | 固定 4 轮 | 0.46（0.44–0.47） | 0.75（0.74–0.75） | 0.73（0.72–0.73） |
| 16 | 8 | 阈值 0.5，最少 2 轮 | 不适用 | 5.70（4.49–5.91） | 3.51（3.51–3.59） |
| 64 | 8 | 阈值 0.5，最少 2 轮 | 不适用 | 1.34（1.33–1.72） | 0.99（0.98–1.00） |
| 64 | 32 | 阈值 0.5，最少 2 轮 | 不适用 | 1.59（1.52–1.61） | 1.20（1.10–1.33） |
| 128 | 32 | 阈值 0.5，最少 2 轮 | 不适用 | 0.91（0.76–1.03） | 0.72（0.71–0.72） |
| 16 | 8 | 阈值 0.2，最少 1 轮 | 不适用 | 7.02（5.89–7.62） | 3.71（3.70–4.01） |
| 64 | 8 | 阈值 0.2，最少 1 轮 | 不适用 | 1.60（1.57–1.85） | 1.14（0.91–1.16） |
| 64 | 32 | 阈值 0.2，最少 1 轮 | 不适用 | 2.03（1.83–2.56） | 1.20（1.15–1.25） |
| 128 | 32 | 阈值 0.2，最少 1 轮 | 不适用 | 0.89（0.89–0.92） | 0.81（0.76–0.88） |

怎么读：

- **只有 prefill、块小的时候，开这个功能把时间降到不开的 0.29–0.33 倍**（1 条 prompt、块大小 16、64、128 三格，加上 4 条、块大小 16 一格）。vllm-rlt 自己开和不开的比值在这四格是 0.26–0.45，方向和大小都对得上。
- **一次调用的行数多了以后收益变小**：4 条 prompt、块大小 64 和 128 时是 0.78 和 0.88 倍；块大小 512 时是 0.95 和 0.96 倍，等于没有区别。原因（推断，没有单独量）：这个功能省的是调用次数；行少时一次调用的时间几乎不随行数变，行多了以后时间跟着行数涨，4 次小调用和 1 次大调用花的时间就差不多了。**vLLM 默认不限制每条请求每步的 prompt token 数（`long_prefill_token_threshold` 默认 0），每步预算默认是 2,048 个 token，那样的设置下开不开没有区别**；它只在特意把块切小（为了让 decode 请求每步等得短）的时候有用。
- 开了以后 8 格都不比 vLLM 原样慢（0.64–0.99 倍），也都不比 vllm-rlt 开 WCPB 慢（0.62–0.92 倍）。小块时比 vLLM 原样快，是因为原样每步要过 $24 \times 4 = 96$ 层，开了以后每步只过 24 层（4 块各算一轮，合在一次调用里）。
- **同时有 decode 请求时，收益小很多，而且两种跑法都比 vLLM 原样慢**。decode 请求固定 4 轮时，开对不开是 0.79–0.97 倍；开了以后仍是 vLLM 原样的 1.6–1.9 倍（3.74 对 2.23、1.18 对 0.62、1.16 对 0.72、0.73 对 0.46）。慢在 decode 行上：按轮执行里 decode 行每一轮是一次图调用，轮和轮之间主机要读退出标志、挪行，vLLM 原样是一步一张图跑完 4 轮。这和“按轮执行”一节里 8 行、32 行时比 vLLM 原样慢是同一件事。
- decode 请求开提前退出以后，不开这个功能的跑法反而更慢（块大小 16、8 条 decode：固定 4 轮 4.74，阈值 0.5 是 5.70，阈值 0.2 是 7.02）：它在带 prompt 的步里整步都是 eager 调用，每一轮有行退出都要读回、给后面几轮补写 K/V、重建元数据。开了以后 decode 行走图，时间基本不随退出设置变（3.74、3.51、3.71），所以开对不开的比值变成 0.53–0.91 倍（阈值 0.5 四格 0.62–0.79，阈值 0.2 四格 0.53–0.91）。
- 不开这个功能的那一列波动大：同一格 3 次之间最多差到 1.4 倍（块大小 64、8 条 decode、固定 4 轮：1.20–1.72），1 条 prompt、块大小 16 那一格隔半小时量了四回，是 6.57、7.04、4.77、4.60（前三回各只量 1 次）。量的时候机器上别人的任务一直在跑（其余几张卡满载）。上面的比值相差 10% 以内的不能当真。

### 和补位同开（2026-12-14 凌晨）

**为什么要放开。** 这个功能原来和 `loop_self` 的所有模式都不能同开，补位也在内。而 vllm-rlt 默认是补位的，WCPB 是它可以再打开的选项；长 prompt 和短请求混着来的时候，这两样会同时开着。移植版要能表示这种配置。

**怎么做的。** 两种步分开处理，各用各已有的路径：

- 没有 prompt 分块的步：和以前一样是补位的步（`run_refill_step`）。
- 有 prompt 分块的步：分块照旧一步推进一轮。开着补位时 vLLM 给每条 decode 请求排了 $1+K$ 行，这种步里只算第一行（请求正在等的那个 token），从第 1 轮算起，走按轮图；其余 $K$ 行不算，也不写 KV。上一步结束时如果有 token 还在半路上（补位留下的），这一步不接着它算，下一个补位步发现位置对不上就丢掉它（它写过的那几轮 KV 会被重新算出的同样的值盖掉）。所以带 prompt 的步里没有补位，和不开这个功能时一样。

改动只有三处（[loop_state.py](looped_vllm_plugin/loop_state.py)）：起引擎的检查只对补位放开，别的投机模式仍然报错（`loop_wavefront can be combined with refill only, not with the other speculation modes`）；`run_wavefront_step` 里 decode 请求不再要求只有一行；`run_graph_step` 给主机一侧的序列长度改用精确值（已经算过的 token 数加 1；原来用的是 vLLM 给的上界，开着投机时上界多出 $K$，只有在主机上做规划的后端会用到它）。

**验收。** `prompts_ouro_long.json` 的 10 条一起交，各 64 个 token，`folded` 布局，关着前缀缓存。批不变模式下的参照是“一次交一条、只开轮数控制”的原样路径，比每个位置的 token、前 5 名 log 概率、退出轮数。

| 被测 | 逐位相同的位置 | 一步完成不止一个 token 的“请求·步” | 不走图的调用（分块的调用） |
|---|---|---|---|
| FlashAttention 2，bfloat16：每步 256，不开补位（改动的回归） | 640 / 640 | 0 | 44 |
| 每步 256，补位 $K=4$，阈值 0.5 | 640 / 640 | 40 | 49 |
| 每步 256，补位 $K=4$，四种退出设置混着 | 640 / 640 | 63 | 49 |
| 每步 2,048，补位 $K=4$，四种设置混着 | 640 / 640 | 126 | 14 |
| 每步 128，补位 $K=1$，四种设置混着 | 640 / 640 | 10 | 87 |
| 4 个槽位加停止符，每步 256，补位 $K=4$，四种设置混着 | 388 / 388 | 36 | 61 |
| Triton，float32：每步 256，补位 $K=4$，阈值 0.5 | 640 / 640 | 42 | 52 |

- 后两列说明两件事在同一次运行里都发生了：有请求一步完成了不止一个 token（补位在起作用），也有分块的调用（跨轮次分块在起作用）。
- **FlashInfer。** 不开补位的那组（回归）和最终回归里同设置的输出逐位相同（640 / 640），说明主机一侧长度的改动没有改它。开补位的那组对“10 条一起交、只开轮数控制”是 509 / 640，不同的是 3 条 prompt（一条 64 个位置都不同但 token 全同，一条在第 21 个 token 分叉、分叉处前两名的 log 概率差 0.125，一条差 3 个位置）。这和不开补位、只开跨轮次分块时一模一样（见“FlashInfer 后端下的 looped 功能”一节：FlashInfer 的 prefill 随分块变），不是补位带来的。
- **对 vllm-rlt**（float32，不开批不变模式；参照是 12/12 存的 vllm-rlt 一次交一条、不开 WCPB 的输出）：每步 256 加补位，阈值 0.5 和四种设置混着两组，token 640 / 640、退出轮数 640 / 640；一次交一条、每步 64 加补位，也是 640 / 640、640 / 640（一条请求时补位不会发生，这一组只说明两个开关同开不影响单条请求）。
- **TP=2**（两张卡，float32，对同样的 vllm-rlt 参照）：每步 256 加补位，阈值 0.5 和四种设置混着两组，token 640 / 640、退出轮数 640 / 640（一步完成不止一个 token 的“请求·步”39 和 63 个，分块的调用各 53 次）。
- **经 `vllm serve`**（一张卡，float32，每步 256，补位 $K=4$；每条请求的设置走 `vllm_xargs`）：阈值 0.5 和四种设置混着，一次发一条和 10 条同时发，四遍的 token 和退出轮数都是 640 / 640（对同样的 vllm-rlt 参照）；10 条同时发的两遍里有 69 和 73 个“请求·步”一步完成了不止一个 token。这也是这一夜全部改动落定以后，服务这条路的一次冒烟。
- 配别的投机模式（分块式）起引擎：报上面那条错，没有悄悄跑。
- 没验的：这个组合的计时；请求在 prompt 算到一半时被抢占或取消。vllm-rlt 自己同时开 WCPB 和补位、几条请求一起跑的输出没有另外生成（它的参照脚本是一次交一条的；两个引擎各自“开和不开都不改输出”已经分别验过）。

输出在 [tests/wavefront/refill/](tests/wavefront/refill/)，`python tests/wavefront/refill/compare_all.py` 重算上表。重跑（批不变模式那一组）：

```bash
env $G VLLM_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TRITON_CACHE_DIR=<新目录> VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json bfloat16 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded", "loop_wavefront": true}' \
  '{"enforce_eager": true, "async_scheduling": true, "enable_prefix_caching": false, "max_num_batched_tokens": 256, "kv_cache_memory_bytes": 12884901888, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"mode": "refill"}}}' \
  '[{"exit_threshold": 0.2, "min_loops": 1}, {"max_loops": 3}, {}, {"exit_threshold": 0.5, "min_loops": 2}]'
```

### 还没做的

- Huginn（没有 `folded` 布局）。
- 和自投机的三种模式（分块式、流水式、chain）同开；请求带整条的 `loops`。
- 请求在 prompt 算到一半时被抢占或取消的情况没有测。
- prompt 分块的那次调用不走图。要走图得按“每条序列多个 token”另录一套图。
- 不开这个功能时，带 prompt 的步里 decode 行仍然和 prompt 的行一起走 eager 调用（“decode 行单独走图”只接在了这个功能里）。上面的计时表里，decode 请求开提前退出后“插件，不开”那一列变慢，就是这个原因。

### 重跑

```bash
# vllm-rlt 开 WCPB（它自己的 venv）
<vllm-rlt 的 venv>/bin/python tests/gen_rlt.py $M/Ouro-1.4B tests/prompts_ouro_long.json ref.json float32 \
  '{"exit_threshold": 0.5, "min_loops": 2, "wavefront": true, "prefill_chunk_size": 64}'
# 插件
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded", "loop_wavefront": true}' \
  '{"enforce_eager": true, "async_scheduling": false, "enable_prefix_caching": false, "max_num_batched_tokens": 256}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
# 计时：插件一侧（最后四个参数：每条请求每步的 prompt token 数、prompt 条数、prompt 长度、同时在 decode 的请求数）
env $G VLLM_KV_CACHE_LAYOUT=LBHNC ./run035.sh tests/time_prefill.py $M/Ouro-1.4B tests/prompts_ouro_long.json t.json bfloat16 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded", "loop_wavefront": true}' '{"enforce_eager": true}' 64 1 2048 8
# 计时：vllm-rlt 一侧（最后三个参数：块大小、prompt 条数、是否开 WCPB）
<vllm-rlt 的 venv>/bin/python tests/time_prefill_rlt.py $M/Ouro-1.4B tests/prompts_ouro_long.json t.json bfloat16 64 1 1
python tests/wavefront/compare_all.py     # 用仓库里存的结果把上面的表重算一遍，不用 GPU
```

`gen_vllm.py` 的结果里多了一个 `eager_step_calls`（不走图的模型调用次数）。

## 其余五种自投机：WaveFront、LoopSpec、CopyLoop、LoopCache、Late Entry（2026-12-12）

**为什么有这一节。** 移植版要包含有公开代码的自投机做法。这五种都是论文配套的代码，各自跑在自己写的 HF 或 SGLang 实现上，一次只处理一条请求。这一节说每一种在插件里对应什么、做到了哪一步、怎么验的。

**先说验收的缺口：五个原实现一次都没有跑。** 2026-12-12 下午执行这几个刚下载的仓库的代码时，Claude Code 的自动权限检查拒绝了两次。所以下面的验收只做到两件事：

- 输出不能变：token（开提前退出时还有每个 token 的退出轮数）和同样设置下不开投机的输出逐个相同。参照是 vllm-rlt，或者插件自己不开投机。
- 调度和原实现的规则一致：规则是读原实现的代码得到的（每一项都写了出处）。CopyLoop 一项用每一步的决定重算它的调度应该花几拍，再和插件实际花的拍数比。

原实现自己的计数（拍数、接受数）还没有和插件的比。WaveFront、LoopSpec、CopyLoop、LoopCache 的驱动脚本已经写好，在本机 `~/tmp/loop-engine-exit/refdrv/`（没进仓库），放行以后就能跑；LoopCache 还要先建 transformers 4.55.0 的环境，Late Entry 的驱动没写。

| 方法 | 草稿从哪来 | 插件里怎么用 | 状态 |
|---|---|---|---|
| WaveFront | 每个 token 算完前 $d$ 轮就读出下一个 token，相邻 token 错开一轮同时推进 | 流水式 `"mode": "pipeline"`，$K$ = 轮数 ÷ $d$；它的另一种调度（先起草再验证）就是分块式 | 原有，补了提前退出，改成一拍一轮 |
| LoopSpec | 同上，另在更深一轮再读一次，不同就多开一个分支 | 只开第一读出时就是流水式；第二读出没做 | 部分 |
| CopyLoop | 从上下文里抄一段接在后面，浅轮筛一遍，满轮验证 | 新的 `"mode": "chain"` | 做了 |
| LoopCache | 方法 1：流水式，每一拍都重新读出、需要时改稿；方法 2、3：全体每拍只读一轮的 KV | 方法 1：流水式加 `"redraft_margin"`；方法 2、3 没做 | 部分 |
| Late Entry | 新 token 只跑后几轮，用占位行起草，前几轮以后补算；要作者微调过的权重 | 没做 | 没做 |

下面的验收都是 float32（Triton 点积用 IEEE），`prompts_ouro_long.json` 的 10 条 prompt 各生成 64 个 token；CopyLoop 另用 `prompts_ouro_repeat.json`（4 条，每条是一段长 prompt 里的文字重复两遍半，抄的东西会对）。“一拍”是一次调用：所有在算的 token 各推进一轮。

### WaveFront：流水式就是它，补了提前退出

读 WaveFront 的代码（`src/decoding/scheduler.py` 的 `generate_wavefront_dynamic`，`src/decoding/ouro_blocks.py` 的 `R_dyn`）：每一拍所有在算的 token 各推进一轮；一个 token 算完第 $d$ 轮（它叫 `T_draft`）就读出下一个 token，下一拍开始算；最老的 token 算满轮数时核对后一个 token，对就留着，不对就丢掉后面的全部，从正确的 token 重来。这和 vllm-rlt 的流水式是同一个规则，在算的 token 最多是 轮数 ÷ $d$ 个，所以对应插件的流水式取 $K$ = 轮数 ÷ $d$（Ouro：$d=1$ 时 $K=4$，$d=2$ 时 $K=2$）。它的另一种调度 `generate_draft_then_verify`（先用前 $d$ 轮连着起草 $K$ 个，再一起算满）就是分块式：多算了第 $K$ 个草稿自己的浅轮，接受的 token 不变。

补了两处，行为和 WaveFront 代码里的一致（插件里的实现是在 vLLM 里另写的，没有拷贝它的代码；WaveFront 和 LoopSpec 的仓库没有许可证）：

- **一拍一轮。** 原来流水式的一个“子步”是 $d$ 轮。现在一拍一轮，token 算到第 $d$ 轮才读出。不开提前退出时两者一样：$d=2$ 时 630 个 token 用了 1,416 拍，正好是原来 708 个子步的 2 倍，每个 token 都对得上。开了提前退出，一个 token 作废重来时下一拍就开始，不必等到下一个 $d$ 轮的边界，这是 WaveFront 的做法。`gen_vllm.py` 的结果里这一项现在叫 `ticks`。
- **提前退出**（WaveFront 代码里的 adaptive-total-T）。在算的 token 按请求自己的退出设置在某一轮退出，那一轮的 K/V 当场写进后面几轮的 KV，然后停着等，直到它是最老的。一个 token 如果恰好在它该读出的那一轮退出，就不读出（WaveFront 也是这样）。现在流水式下请求可以带 `exit_threshold`、`min_loops`、`max_loops`。

验收（参照是 vllm-rlt 不开投机的同一设置；lookahead 头那一项的参照是插件不按轮执行）：

| 怎么交 | 设置 | token | 退出轮数 | 拍数 |
|---|---|---|---|---|
| 一次一条，$K=4$，$d=1$ | 固定 4 轮 | 640 / 640 | 640 / 640 | 1,050（和 vllm-rlt 流水式的子步逐个相同） |
| 一次一条，$K=4$，$d=2$ | 固定 4 轮 | 640 / 640 | 640 / 640 | 1,416（÷2 = 708，和 vllm-rlt 逐个相同） |
| 一次一条，$K=4$，$d=1$ | 阈值 0.5，最少 1 轮 | 640 / 640 | 640 / 640 | 966 |
| 一次一条，$K=4$，$d=1$ | 阈值 0.2，最少 1 轮 | 640 / 640 | 640 / 640 | 898 |
| 一次一条，$K=2$，$d=2$ | 阈值 0.5，最少 1 轮 | 640 / 640 | 640 / 640 | 1,361 |
| 一次一条，$K=2$，$d=2$ | 阈值 0.2，最少 1 轮 | 640 / 640 | 640 / 640 | 1,122 |
| 10 条一起，$K=4$，$d=1$ | 四种设置混合 | 640 / 640 | 640 / 640 | 214 |
| 10 条一起，$K=4$，$d=1$ | 阈值 0.5，最少 2 轮 | 640 / 640 | 640 / 640 | 208 |
| 10 条一起，$K=2$，$d=2$ | 四种设置混合 | 640 / 640 | 640 / 640 | 217 |
| 10 条一起，$K=4$，$d=1$ | 最多 3 轮 | 640 / 640 | 640 / 640 | 171 |
| 10 条一起，$K=4$，$d=1$ | 晚一轮生效，阈值 0.5 | 640 / 640 | 640 / 640 | 236 |
| 10 条一起，$K=4$，$d=1$ | lookahead 头，阈值 0.5，最少 1 轮 | 640 / 640 | 640 / 640 | 204 |
| TP=2，10 条一起，$K=4$，$d=1$ | 四种设置混合 | 640 / 640 | 640 / 640 | 211 |

“拍数”是整次运行的调用次数，10 条一起时一拍里有所有请求的行。一次一条、阈值 0.5、最少 1 轮时，630 个 token 用 966 拍，固定 4 轮时是 1,050 拍：提前退出让最老的 token 早一点交出来。

### LoopSpec：只开第一读出就是流水式，第二读出没做

读 LoopSpec 的代码（`sglang_recurrent/loopspec/pipeline.py`、`executor.py`）：一个周期所有行各推进 $K$ 轮（它的 $K$ 是 `--first`，Ouro 用 1），算完第 $K$ 轮读出第一候选、马上开下一个位置，最老的行算满轮数时提交它自己的结果。只开第一候选（配置 `1`）时，这和流水式 $d=1$、$K=4$ 是同一个调度。

配置 `1:2` 在第 2 轮再读一次（第二候选），和第一候选不同就在同一个位置另开一行，算出来一棵树：Ouro 上一条请求最多 7 行，同一个位置可能有两个以上的候选 token，每个候选往后还各有自己的后代。**这一项没做**，原因是 KV：每个候选在每一轮都要有自己那个位置的 K/V，后代要读的是自己祖先的那一份。vLLM 的分页 KV 给一条请求的每个位置只有一个槽，块的粒度是 16 个 token，没法给单个 token 换槽。要做得有树状 attention 掩码，或者分支时把整块 KV 复制一份、之后每一轮都同步写；两种都要另外写 kernel 或者大量复制。

### CopyLoop：`"mode": "chain"`

**它是什么**（读 CopyLoop 的代码：`src/copyloop/_backends/ouro14/sglang_recurrent/loopspec/chain_pipeline.py`、`lookup_chain.py`；Apache-2.0）。流水式里在算的单位从一个 token 变成一组：组头一个 token，后面接最多 `chain_k` 个从上下文里抄来的 token。抄的规则：在“prompt + 已经生成的 token + 组头”这串 token 里，取最后 4 个（找不到再试 3、2、1 个）往前找最近一次出现，把它后面的最多 `chain_k` 个 token 抄过来。

- 一组的每个 token 占一行，同一组的行在同一次调用里，后面的行能看到前面的行刚写的同一轮 K/V。
- 一组算完前 $d$ 轮时筛一遍：第 $i$ 行在这一轮的预测和第 $i+1$ 行的 token 不同，就在第 $i$ 行截断，后面的丢掉。第 $i$ 行的预测成为下一组的组头，再抄一段接上，下一拍开始算。
- 最老的一组算满轮数时提交：从组头开始逐个核对，提交“前面都对的那些 + 第一个不对的位置上满轮数的结果”（全对就多交一个）。全对、并且下一组的组头正好等于多交的那个 token，下一组接着用；否则在算的全部丢掉，从刚提交的 token 重来。

**怎么接进 vLLM 的。** 和补位一样借投机解码的记账：每步把最老一组抄来的那几个 token 当草稿交给 vLLM，vLLM 下一步把“组头 + 这些 token”排成这条请求的前几行；模型算完以后把这一组每一行满轮数的结果放在对应的行上，vLLM 自己的采样器去核对、提交。所以“提交哪些 token”是 vLLM 定的，插件只负责算。筛选如果截掉了已经交给 vLLM 的草稿，就把 vLLM 那几行的草稿改成 -1，vLLM 就不会接受它们。在算的组最多占 $4 \times (\text{chain\_k}+1) = 28$ 个位置，vLLM 只给 $1+K$ 个位置预留 KV，所以要 `num_speculative_tokens` 至少 27（`chain_k=6`、$d=1$ 时）。

```python
LLM(model, enforce_eager=True, async_scheduling=False,
    hf_overrides={"loop_control": True, "loop_compact": True, "loop_graphs": True, "loop_kv_layout": "folded"},
    speculative_config={"method": "loop_self", "num_speculative_tokens": 27,
                        "speculator_options": {"mode": "chain", "draft_loops": 1, "chain_k": 6}})
```

`draft_loops` 是筛选深度 $d$（CopyLoop 的 `--first`，Ouro 用 1），`chain_k` 是最多抄几个（Ouro-1.4B 用 6，Thinking 模型用 2），`"screen": false` 关掉筛选。要求 `num_speculative_tokens` ≥ (轮数 ÷ $d$) × (`chain_k` + 1) − 1。只对贪心请求抄；带温度的请求每步一个 token，不抄。

验收（参照：长 prompt 用 vllm-rlt 固定 4 轮；重复文本和带温度那一项用插件不开投机）。“核对”是每次最老一组算满时的那次核对（每个 decode 步一次，加上 prompt 结束的那一步）；“抄来被接受”是每次核对里 vLLM 接受了几个抄来的 token。“调度对得上”一栏：用每一步“接着用 / 重来”的决定，按 CopyLoop 的规则重算到下一次核对要几拍（接着用是 $d$ 拍，重来是 4 拍），和实际花的拍数逐条比。

| prompt | 怎么交、设置 | token | 拍数 | 核对次数（接着用的） | 抄来被接受 0、1、2…6 个的次数 | 调度对得上 |
|---|---|---|---|---|---|---|
| 长 | 一次一条，`chain_k` 6，$d=1$ | 640 / 640 | 940 | 530（384） | 472、29、15、8、2、1、3 | 10 / 10 |
| 长 | 一次一条，`chain_k` 2，$d=1$ | 640 / 640 | 955 | 545（399） | 479、33、33 | 10 / 10 |
| 长 | 一次一条，`chain_k` 6，$d=2$ | 640 / 640 | 1,184 | 524（442） | 465、29、15、8、1、3、3 | 10 / 10 |
| 长 | 10 条一起，`chain_k` 6，$d=1$ | 640 / 640 | 214 | 532（359） | 474、30、15、7、2、1、3 | — |
| 长 | 10 条一起，不筛 | 640 / 640 | 229 | 525（192） | 466、30、15、7、1、2、4 | — |
| 长 | 10 条一起，温度 0.8（不抄） | 640 / 640 | 252 | 640（0） | 640 次都是 0 | — |
| 长 | TP=2，10 条一起 | 640 / 640 | 214 | 532（359） | 和单卡相同 | — |
| 重复 | 一次一条，`chain_k` 6，$d=1$ | 256 / 256 | 48 | 40（36） | 4 次 0 个，36 次 6 个 | 4 / 4 |
| 重复 | 一次一条，不筛 | 256 / 256 | 48 | 40（36） | 同上 | 4 / 4 |
| 重复 | 一次一条，$d=2$ | 256 / 256 | 80 | 40（36） | 同上 | 4 / 4 |
| 重复 | 4 条一起 | 256 / 256 | 12 | 41（35） | 5 次 0 个，36 次 6 个 | — |
| 重复 | TP=2，4 条一起 | 256 / 256 | 12 | 41（35） | 同上 | — |

怎么读：

- 长 prompt 上抄来的 token 大多不对：一次一条、`chain_k` 6 时筛了 476 组，其中 449 组被截断；530 次核对里 472 次一个抄来的都没被接受。即便如此，630 个 token 用 940 拍，比流水式的 1,050 拍少：抄错的那组在筛选时就截断了，下一组从浅轮的预测接着走，和流水式一样。
- 重复文本上抄得准：40 次核对里 36 次 6 个全被接受，一次一条 252 个 token 只用了 48 拍（流水式每个 token 至少 1 拍）。
- 带温度的请求不抄、每步一个 token，输出和不开投机时逐个相同（同一个随机种子）。

限制：

- 一条请求每步有 28 行，按轮的图最多 512 行，所以一步最多 18 条请求能走图；更多时这一步走 eager，不抄，每条请求只交一个 token（输出仍然对，只是没有加速）。
- vLLM 每步对 $28 \times$ 请求数那么多行算 logits、做采样，大部分行是空的；补位一节已经看到 $K$ 大时请求多就很亏。
- 需要 `async_scheduling=False`。

### LoopCache：方法 1 是流水式加改稿，方法 2、3 没做

LoopCache 按 prompt 长度选方法：短于 8,192 个 token 用方法 1（`--method auto`），我们的测试 prompt 都在这个范围里。

**方法 1**（读 LoopCache 的代码：`loopcache/dynamic.py`、`loopcache/kernels/dynamic_schedule.py`；MIT）。Ouro 上同时最多 5 个 token 在算（对应 $K=4$）。和 WaveFront 不同的是：每一拍，所有已经算了至少 $d$ 轮的 token 都读出一次；从最老的往后看，第一个“读出和它后面那个 token 不同、而且读出的 logit 比后面那个 token 的 logit 高出至少 margin”的 token，把它后面的全部丢掉、在它后面接上它的读出；最后一个 token 只要算过 $d$ 轮、后面有空位就接一个。一拍只处理最靠前的一处。插件里是流水式加一个选项：

```python
speculative_config={"method": "loop_self", "num_speculative_tokens": 4,
                    "speculator_options": {"mode": "pipeline", "draft_loops": 1, "redraft_margin": 0.125}}
```

margin 0.125 是 LoopCache 在 Ouro 上方法 1 的默认值；margin 0 是“不同就改”。

| prompt | 怎么交、设置 | token | 退出轮数 | 拍数 |
|---|---|---|---|---|
| 长 | 一次一条，margin 0.125 | 640 / 640 | 640 / 640 | 907 |
| 长 | 一次一条，margin 0 | 640 / 640 | 640 / 640 | 921 |
| 长 | 10 条一起，margin 0.125 | 640 / 640 | 640 / 640 | 218 |
| 长 | 一次一条，margin 0.125，阈值 0.5，最少 1 轮 | 640 / 640 | 640 / 640 | 865 |
| 长 | 10 条一起，margin 0.125，四种设置混合 | 640 / 640 | 640 / 640 | 185 |
| 长 | TP=2，10 条一起，margin 0.125 | 640 / 640 | 640 / 640 | 218 |
| 重复 | 一次一条，margin 0.125 | 256 / 256 | 256 / 256 | 264 |

一次一条、固定 4 轮时 907 拍，流水式（WaveFront 的规则）是 1,050 拍：草稿在更深的轮上被改对，作废重来的次数少了。LoopCache 不提前退出；带提前退出的两行是插件自己的组合，参照是同样设置下不开投机的输出。

**方法 2、3 没做。** 它们的做法是：一个周期 4 拍，第 $c$ 拍所有行都读第 $c$ 轮的 KV，这样每一拍整批只读一份 KV。为此每个在算的 token 有两行：一行“精确行”从第 1 轮算起、每拍算的正好是这一拍的那一轮，写主 KV；另一行“草稿行”算它自己那一轮、却读这一拍那一轮的 KV，不写主 KV，同一拍里草稿行之间互相读刚算出的 K/V。每 4 拍按精确行提交一次。插件缺两样东西：草稿行“算第 $s$ 轮、读第 $c$ 轮”的 KV 槽位规则，以及草稿行不写主 KV、却要互相看见的临时 K/V 区。两样都要改 attention 的读写，不是换个调度能做到的。

### Late Entry：没做

Late Entry 要作者微调过的权重（`Xalphinions/ouro-1.4b-late-entry`，本机没有）。它的做法和插件现有的东西差得最远：新 token 从后几轮直接用 embedding 进入，读上下文同一轮的 KV；草稿来自 `<|mask|>` 占位行，占位行和验证行在同一次调用里按格子形状的掩码互相看；已提交的位置在之后几步里补算前几轮、覆盖临时 KV；读出是几轮 logits 按门控加权混合，不是最后一轮；它的 Wake 模式还会撤回几步之前已经提交的 token。插件要补的是：同一槽位先写临时 KV 再被精确值覆盖、一条请求在一次调用里拆成几段 query 各带掩码、跨步保存每个位置的隐状态、混合读出、以及 vLLM 侧“没验完的 token 先别交出去”。

### 还没做的

- 原实现都没跑：拍数、接受数这些计数还没有和原实现比（驱动脚本见上）。
- LoopSpec 的第二候选、LoopCache 的方法 2 和 3、Late Entry（原因见上）。
- 以上几种都只在 Ouro 上；Huginn 没有 `folded` 布局。
- chain 模式下一步最多 18 条请求走图。

### 重跑

```bash
# CopyLoop（chain 模式），一次一条；长 prompt
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "max_num_batched_tokens": 2048, "async_scheduling": false, "one_by_one": true, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 27, "speculator_options": {"mode": "chain", "draft_loops": 1, "chain_k": 6}}}' '{}'
# 流水式加提前退出：speculator_options {"mode": "pipeline", "draft_loops": 1}，num_speculative_tokens 4，最后一个参数换成 '{"exit_threshold": 0.5, "min_loops": 1}'
# LoopCache 方法 1：再加 "redraft_margin": 0.125
python tests/chain/compare_all.py; python tests/pipeline_exit/compare_all.py; python tests/redraft/compare_all.py     # 不用 GPU
```

`gen_vllm.py` 在 chain 模式下的结果多了 `chain_counts`（筛选、截断、新开的组）和 `chain_decisions`（每次核对 vLLM 接受了几个抄来的 token、是否接着用下一组）。

## 开着异步调度、请求被抢占或被取消时（2026-12-13）

前面各节的验收，大多是在“关着异步调度、KV 够用、每条请求都跑到结束”的条件下做的。插件给每条请求记着跨步的状态：退出设置、回放到第几个 token、流水式还在算的 token、补位没算完的 token、跨轮次分块 prefill 的各块算到第几轮。异步调度、抢占、取消这三件事都会打乱“一步接一步、一条请求从头跑到尾”的节奏，状态记错的话不会报错，只会让输出悄悄变掉。这一节把这三件事各测了一遍，另外改了两处该报错却没报错的配置。

都是 Ouro-1.4B（一组 Huginn），float32，Triton 点积用 IEEE，单卡。结果存在 [tests/async_on/](tests/async_on/) 和 [tests/preempt/results/](tests/preempt/results/)，两个目录下的 `compare_all.py` 不用 GPU 就能重算下面的表。

### 开着异步调度

vLLM 0.35.0 默认开着异步调度：上一步的结果还没回来，调度器就先把下一步排出去。前面各节的 looped 功能验收都把它关了（`"async_scheduling": false`）。这里每种功能挑一两组设置，开着重跑，和仓库里关着时存的输出逐个比（`prompts_ouro_long.json`，10 条 prompt 各 64 个 token）。

| 功能 | 设置 | token 相同 | 退出轮数相同 | 每步交的 token 数相同的 prompt | 算的“行 × 轮”：开 / 关 |
|---|---|---|---|---|---|
| 轮数控制（不按轮执行） | 阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 不适用 | 没记 |
| 轮数控制（不按轮执行） | 四种设置混合 | 640 / 640 | 640 / 640 | 不适用 | 没记 |
| 按轮执行加图，`per_loop` | 阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 不适用 | 35,755 / 35,755 |
| 按轮执行加图，`folded` | 四种设置混合 | 640 / 640 | 640 / 640 | 不适用 | 35,711 / 35,711 |
| 按轮执行加图，`folded` | 按记录回放 | 640 / 640 | 640 / 640 | 不适用 | 35,755 / 35,755 |
| 补位，$K=4$ | 阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 10 / 10 | 35,770 / 35,760 |
| 补位，$K=4$ | 四种设置混合 | 640 / 640 | 640 / 640 | 10 / 10 | 35,734 / 35,730 |
| 分块式自投机 | $K=4$、$d=2$ | 640 / 640 | 都是 4（没有退出设置） | 10 / 10 | 36,148 / 36,076 |
| 流水式自投机，10 条一起 | $K=4$、$d=1$ | 640 / 640 | 都是 4 | 10 / 10 | 37,535 / 37,538 |
| 流水式自投机，一次一条 | $K=4$、$d=1$ | 640 / 640 | 都是 4 | 10 / 10 | 37,164 / 37,164 |
| 跨轮次分块 prefill，每步 256 | 阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 不适用 | 35,755 / 35,755 |
| 跨轮次分块 prefill，每步 256 | 四种设置混合 | 640 / 640 | 640 / 640 | 不适用 | 35,711 / 35,711 |

- 12 组的输出都和关着时逐个相同。
- 算的“行 × 轮”在 4 组里有很小的出入：补位多算 10 和 4，分块式自投机多算 72（多走了一步，30 步对 29 步），10 条一起的流水式少算 3。占各自总数的比例都不超过 0.2%（分母是关着时算的行 × 轮，35,730–37,538）。原因没有单独查，推断出在请求快结束的那一两步：开着异步调度时，调度器排下一步的时候还不知道上一步有没有把请求跑完，多排或少排的行不影响交回的 token。
- 这 4 组“关”的数是 12/13 用同一份代码、关着异步调度重跑的（[tests/async_on/](tests/async_on/) 的 `ref_off_*.json`），不是仓库里原来存的。原因：流水式那一组原来存的结果记的是 38,095 行 × 轮，比现在的代码关着异步调度时的 37,538 多 557。原来的结果是 12/12 上午跑的，下午流水式的代码改过（在算的 token 可以按退出设置退出、一拍一轮），推断差别来自这次改动，没有回到旧提交重跑确认。新旧结果的 token、每步交的 token 数、拍数相同；另外三组重跑出来的数和原来存的相同。
- chain 模式仍然要求关掉异步调度，开着时起引擎就报错（这是原来就有的限制）。

### 请求被抢占

**vLLM 怎么抢占。** KV 池不够、一条正在跑的请求要不到新的块时，vLLM 挑一条正在跑的请求（先来先服务时挑最晚进来的那条，按优先级调度时挑优先级最低的那条），把它的 KV 全部释放，放回等待队列的队头。等有了块，这条请求从头开始：prompt 加上它已经生成的 token，当成一次 prefill 重算。

**和参照引擎不一样的地方。** vllm-rlt 抢占时把请求的状态存到 CPU，恢复后原样放回，输出不受影响。Loop-SGLang 两种都有（`--retraction-mode offload` 和 `recompute`），它的帮助文字对重算那一种写着：在几轮共用 KV 的布局下，重算可能算出不一样的 KV。插件现在走的是 vLLM 自己的做法，也就是重算；存到 CPU 的做法没做。

**重算对输出意味着什么。**

- 每个 token 都算满轮数时（原样模型、固定轮数、整条请求固定几轮、分块式自投机、不带退出设置的流水式、chain），重算出来的 KV 和原来一样，输出不变。
- 开了提前退出时，输出可以变。一条请求已经生成的 token 当初是提前退出的，比如只算了 2 轮，它第 3、4 轮的 KV 存的是第 2 轮的拷贝。重算时这些 token 是 prefill 的一部分，prefill 一律算满轮数，第 3、4 轮的 KV 变成真算出来的值。后面的 token 读到的 KV 不同，输出就可能不同。
- 恢复以后的行为是确定的：它等同于一条新请求，prompt 是“原 prompt 加已生成的 token”，设置不变。按记录回放的请求接着原来的位置往下回放。

**验收三条。**

1. 恢复之前交出的 token 和退出轮数，等于不抢占时的。
2. 每个 token 都算满轮数的设置下，整段输出等于不抢占时的。
3. 开了提前退出的设置下，每次恢复之后的输出，等于上面说的那条新请求在一个不抢占的引擎里的输出。

**做法。** 每组设置跑三次（[tests/preempt/](tests/preempt/)）：KV 够用的一次；用 `num_gpu_blocks_override` 把 KV 池压小的一次；再把被抢占的请求从每次恢复的地方切出来、当成新请求跑的一次（`make_continuations.py` 生成这些请求）。恢复发生在第几个 token，由插件写进 `LOOPED_EXIT_TRACE` 的文件（请求重新进来时如果已经带着生成过的 token，就记一行 `{"resumed": 请求号, "generated": 个数}`）；vLLM 自己数的抢占次数从请求的统计里读（要 `disable_log_stats=False`）。三次运行都关了前缀缓存、关了异步调度。

主要的一套负载是 16 条短 prompt（5–45 个 token），各生成 64 个 token，KV 池 11 个可用块（一块 64 个 token）。16 条不能同时进来，生成到后面每条要第二块，池子不够，vLLM 就开始抢占。

| 设置 | 被抢占的请求 | 恢复次数（vLLM 计的抢占次数） | 恢复之前：token，退出轮数 | 整段输出：token，退出轮数 | 恢复之后对新请求：token，退出轮数 |
|---|---|---|---|---|---|
| 原样模型（不开轮数控制） | 6 / 16 | 0（6） | 1,024 / 1,024 | 1,024 / 1,024 | 不适用 |
| 轮数控制，不按轮执行，阈值 0.5、最少 2 轮 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,001 / 1,024，996 / 1,001 | 136 / 136，136 / 136 |
| 轮数控制，不按轮执行，五种设置混合 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,024 / 1,024，1,020 / 1,024 | 136 / 136，136 / 136 |
| 整条请求只跑 2 轮 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 按轮执行加图，`per_loop` 布局，阈值 0.5 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,001 / 1,024，996 / 1,001 | 136 / 136，136 / 136 |
| 按轮执行加图，`folded` 布局，五种设置混合 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,024 / 1,024，1,020 / 1,024 | 136 / 136，136 / 136 |
| 按轮执行加图，`folded` 布局，固定 4 轮 | 7 / 16 | 7（7） | 830 / 830，830 / 830 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 按轮执行加图，`folded` 布局，按记录回放 | 6 / 16 | 6（6） | 887 / 887，887 / 887 | 1,001 / 1,024，996 / 1,001 | 137 / 137，137 / 137 |
| 补位，$K=4$，阈值 0.5 | 7 / 16 | 11（11） | 804 / 804，804 / 804 | 968 / 1,024，960 / 968 | 220 / 220，220 / 220 |
| 补位，$K=1$、每步至少 2 个 token，四种设置混合 | 7 / 16 | 7（7） | 821 / 821，821 / 821 | 1,024 / 1,024，1,019 / 1,024 | 203 / 203，203 / 203 |
| 分块式自投机，$K=4$、$d=2$ | 8 / 16 | 10（10） | 708 / 708，708 / 708 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 流水式自投机，$K=4$、$d=1$，不退出 | 6 / 16 | 6（6） | 840 / 840，840 / 840 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 流水式自投机，$K=4$、$d=1$，阈值 0.5、最少 1 轮 | 6 / 16 | 6（6） | 840 / 840，840 / 840 | 1,024 / 1,024，1,017 / 1,024 | 184 / 184，184 / 184 |
| chain 模式（CopyLoop），重复文本的 4 条 prompt | 1 / 4 | 1（1） | 221 / 221，221 / 221 | 256 / 256，256 / 256 | 不适用 |
| 长 prompt 负载，原样模型 | 0 / 10 | 0（0） | 640 / 640 | 640 / 640 | 不适用 |
| 长 prompt 负载，`folded` 布局，阈值 0.5 | 0 / 10 | 0（0） | 640 / 640，640 / 640 | 640 / 640，640 / 640 | 不适用 |
| 长 prompt 负载，跨轮次分块 prefill，阈值 0.5 | 1 / 10 | 1（1） | 577 / 577，577 / 577 | 640 / 640，640 / 640 | 63 / 63，63 / 63 |
| 长 prompt 负载，跨轮次分块 prefill，四种设置混合 | 1 / 10 | 1（1） | 577 / 577，577 / 577 | 577 / 640，577 / 577 | 63 / 63，63 / 63 |
| 按优先级调度，原样模型 | 8 / 16 | 0（8） | 1,024 / 1,024 | 1,024 / 1,024 | 不适用 |
| 按优先级调度，`folded` 布局，五种设置混合 | 8 / 16 | 8（8） | 806 / 806，806 / 806 | 1,016 / 1,024，1,008 / 1,016 | 218 / 218，218 / 218 |

怎么读这张表：

- “恢复之前”一列全部相同，“恢复之后对新请求”一列全部相同，所以三条验收都过了。
- 第三列括号外面是插件记下的“请求带着已生成的 token 重新进来”的次数，括号里是 vLLM 自己数的抢占次数。原样模型的几行括号外是 0，因为原样模型不用插件的状态类，没有这份记录；它的抢占只能看括号里的数。两个数不等的另一种情况是请求在交出第一个 token 之前就被抢占（见下面“prefill 到一半被抢占”）。
- “整段输出”一列在开了提前退出的几组里不是全同（例如第 2 行 1,001 / 1,024），这就是上面说的重算带来的差别，不是错。每个 token 都算满轮数的几组（原样模型、整条请求 2 轮、固定 4 轮、分块式自投机、不退出的流水式、chain）整段全同。
- 补位那一组里，有一条请求被连续抢占了 4 次（在第 44、45、46、47 个 token 上），结果仍然对。
- “长 prompt 负载”是 `prompts_ouro_long.json`（8 条短的加 5,000 和 3,300 token 两条），KV 池 131 个可用块。前两组没有请求被抢占：vLLM 默认只在一条新请求的整个 prompt 放得下时才让它进来（`scheduler_reserve_full_isl`，读源码），放不下就让它等，不去抢别人。后两组每步只排 256 个 token，有一条请求在生成了 1 个 token 以后被抢占。
- 按优先级调度两组：16 条请求的优先级按 0、3、1、2、3、0、2、1 循环给。
- chain 那一行用的是 4 条重复文本的 prompt（300–750 个 token，`prompts_ouro_repeat.json`），KV 池 39 个可用块。

**长 prompt 在 prefill 到一半时被抢占、开着前缀缓存、Huginn。**

| 设置 | 被抢占的请求 | 恢复次数（vLLM 计的抢占次数） | 恢复之前：token，退出轮数 | 整段输出：token，退出轮数 | 恢复之后对新请求：token，退出轮数 |
|---|---|---|---|---|---|
| 开前缀缓存，原样模型 | 7 / 16 | 0（7） | 1,024 / 1,024 | 1,024 / 1,024 | 不适用 |
| 开前缀缓存，`folded` 布局，五种设置混合 | 6 / 16 | 6（6） | 888 / 888，888 / 888 | 1,024 / 1,024，1,020 / 1,024 | 136 / 136，136 / 136 |
| Huginn，按轮执行加图，阈值 0.03 | 5 / 8 | 5（5） | 334 / 334，333 / 334 | 512 / 512，503 / 512 | 178 / 178，178 / 178 |
| prefill 到一半被抢占，原样模型 | 1 / 9 | 0（1） | 576 / 576 | 576 / 576 | 不适用 |
| prefill 到一半被抢占，`folded` 布局，阈值 0.5 | 1 / 9 | 0（1） | 576 / 576，576 / 576 | 576 / 576，576 / 576 | 不适用 |
| prefill 到一半被抢占，跨轮次分块 prefill，阈值 0.5 | 1 / 9 | 0（1） | 576 / 576，576 / 576 | 576 / 576，576 / 576 | 不适用 |
| prefill 到一半被抢占，跨轮次分块 prefill，四种设置混合 | 1 / 9 | 0（1） | 576 / 576，576 / 576 | 576 / 576，576 / 576 | 不适用 |

- 标着“prefill 到一半被抢占”的四行，负载是 8 条短 prompt 加一条 3,300 token 的 prompt（最后提交），每步只排 64 个 prompt token，KV 池 62 个可用块。长 prompt 还没算完，前面的短请求就要第二块了，于是长 prompt 在 prefill 中途被抢占（vLLM 数到 1 次抢占，而“已经有输出的恢复”是 0 次）。它之后从头重算，输出和不抢占时全同。跨轮次分块 prefill 的两组里，长 prompt 被抢占时有的分块只算了一部分轮；它重新开始以后输出全同，说明这份“各块算到第几轮”的状态没有被带过去（读代码：请求重新进来时插件把它清掉）。
- 开着前缀缓存的两组，负载和 KV 池同上面那张表的 16 条短 prompt，结果和关着时一样。
- Huginn 那一行的负载是 8 条短 prompt（6–36 个 token），KV 池 6 个可用块。
- Huginn 那一行，“恢复之前”的退出轮数差了 1 个：有一条请求在被抢占之前，一个 token 的退出轮数是 27，KV 够用时是 28（token 相同）。这不是抢占造成的。KV 池压小以后，一开始只有前 6 条请求一起跑；KV 够用时是 8 条一起跑。在 KV 够用的引擎里只交前 6 条，那个 token 的退出轮数也是 27，而且这 6 条请求在第一次抢占之前的 168 个 token（每条 28 个）的退出轮数和压小 KV 池时逐个相同（168 / 168；对 8 条一起跑是 167 / 168）。Huginn 按隐状态的相对变化退出，判断落在临界处时，一起跑的请求不同带来的 float32 舍入差别会让它差一轮；“按轮执行”一节里 Huginn 对 HF 也有 1 个 token 差一轮。

**开着异步调度时的抢占。** 同样的设置，`"async_scheduling": true`，20 组。chain 模式不能开异步调度，没有这一行；“prefill 到一半被抢占”挑了三组放在最后。三条验收同样全过。

| 设置 | 被抢占的请求 | 恢复次数（vLLM 计的抢占次数） | 恢复之前：token，退出轮数 | 整段输出：token，退出轮数 | 恢复之后对新请求：token，退出轮数 |
|---|---|---|---|---|---|
| 原样模型（不开轮数控制） | 7 / 16 | 0（7） | 1,024 / 1,024 | 1,024 / 1,024 | 不适用 |
| 轮数控制，不按轮执行，阈值 0.5、最少 2 轮 | 7 / 16 | 7（7） | 830 / 830，830 / 830 | 954 / 1,024，947 / 954 | 194 / 194，194 / 194 |
| 轮数控制，不按轮执行，五种设置混合 | 7 / 16 | 7（7） | 831 / 831，831 / 831 | 977 / 1,024，972 / 977 | 193 / 193，193 / 193 |
| 整条请求只跑 2 轮 | 7 / 16 | 7（7） | 831 / 831，831 / 831 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 按轮执行加图，`per_loop` 布局，阈值 0.5 | 7 / 16 | 7（7） | 831 / 831，831 / 831 | 954 / 1,024，948 / 954 | 193 / 193，193 / 193 |
| 按轮执行加图，`folded` 布局，五种设置混合 | 7 / 16 | 7（7） | 831 / 831，831 / 831 | 977 / 1,024，972 / 977 | 193 / 193，193 / 193 |
| 按轮执行加图，`folded` 布局，固定 4 轮 | 7 / 16 | 7（7） | 831 / 831，831 / 831 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 按轮执行加图，`folded` 布局，按记录回放 | 8 / 16 | 8（8） | 766 / 766，766 / 766 | 954 / 1,024，948 / 954 | 258 / 258，258 / 258 |
| 补位，$K=4$，阈值 0.5 | 8 / 16 | 15（15） | 712 / 712，712 / 712 | 991 / 1,024，978 / 991 | 312 / 312，312 / 312 |
| 补位，$K=1$、每步至少 2 个 token，四种设置混合 | 7 / 16 | 7（7） | 817 / 817，817 / 817 | 1,024 / 1,024，1,019 / 1,024 | 207 / 207，207 / 207 |
| 分块式自投机，$K=4$、$d=2$ | 9 / 16 | 10（10） | 636 / 636，636 / 636 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 流水式自投机，$K=4$、$d=1$，不退出 | 10 / 16 | 13（13） | 592 / 592，592 / 592 | 1,024 / 1,024，1,024 / 1,024 | 不适用 |
| 流水式自投机，$K=4$、$d=1$，阈值 0.5、最少 1 轮 | 10 / 16 | 13（13） | 592 / 592，592 / 592 | 991 / 1,024，983 / 991 | 432 / 432，432 / 432 |
| 长 prompt 负载，跨轮次分块 prefill，阈值 0.5 | 1 / 10 | 0（1） | 640 / 640，640 / 640 | 640 / 640，640 / 640 | 不适用 |
| 长 prompt 负载，跨轮次分块 prefill，四种设置混合 | 1 / 10 | 0（1） | 640 / 640，640 / 640 | 640 / 640，640 / 640 | 不适用 |
| 按优先级调度，原样模型 | 8 / 16 | 0（8） | 1,024 / 1,024 | 1,024 / 1,024 | 不适用 |
| 按优先级调度，`folded` 布局，五种设置混合 | 8 / 16 | 8（8） | 804 / 804，804 / 804 | 1,016 / 1,024，1,008 / 1,016 | 220 / 220，220 / 220 |
| prefill 到一半被抢占，原样模型 | 1 / 9 | 0（1） | 576 / 576 | 576 / 576 | 不适用 |
| prefill 到一半被抢占，`folded` 布局，阈值 0.5 | 1 / 9 | 0（1） | 576 / 576，576 / 576 | 576 / 576，576 / 576 | 不适用 |
| prefill 到一半被抢占，跨轮次分块 prefill，阈值 0.5 | 1 / 9 | 0（1） | 576 / 576，576 / 576 | 576 / 576，576 / 576 | 不适用 |

**查出并修掉的一个错。** 按记录回放退出轮数的请求（`exit_trace`），恢复以后回放的位置是从头数的：代码用“已算的 token 数减去 prefill 的长度”当下标，而恢复以后 prefill 里含着已生成的 token。修之前，恢复之后的退出轮数只有 86 / 114 个和应该回放的相同，token 是 114 / 137（[tests/preempt/results/before_fix/](tests/preempt/results/before_fix/)）。改成按“原 prompt 之后第几个输出”计以后是 137 / 137 和 137 / 137（上面第一张表的“按记录回放”一行）。这个错只影响“回放加抢占”，前面各节的回放结果都没有抢占，不受影响。

### 请求中途被取消

用 vLLM 的 `AsyncLLM` 交请求（[tests/preempt/gen_cancel.py](tests/preempt/gen_cancel.py)）：全部 prompt 一起交，指定的几条在交回若干个 token 以后取消；取消的同时把同一条 prompt 重新交一次，让新请求马上用上刚空出来的槽位。括号里的 0 表示这条请求还没交回任何 token 就取消（长 prompt，prefill 到一半）。参照是抢占测试里“KV 够用”那一次的输出。

| 设置 | 取消哪几条（生成到第几个 token 时） | 没被取消的：token，退出轮数 | 被取消的（已交回的部分）：token，退出轮数 | 重新提交的：token，退出轮数 |
|---|---|---|---|---|
| 原样模型（不开轮数控制） | 第 2 条（5）、第 5 条（20）、第 10 条（40）、第 13 条（1）、第 15 条（60） | 11 条：704 / 704 | 5 条：126 / 126 | 5 条：320 / 320 |
| 按轮执行加图，`folded` 布局，五种设置混合 | 第 2 条（5）、第 5 条（20）、第 10 条（40）、第 13 条（1）、第 15 条（60） | 11 条：704 / 704，704 / 704 | 5 条：126 / 126，126 / 126 | 5 条：320 / 320，320 / 320 |
| 补位，$K=4$，阈值 0.5 | 第 2 条（5）、第 5 条（20）、第 10 条（40）、第 13 条（1）、第 15 条（60） | 11 条：704 / 704，704 / 704 | 5 条：127 / 127，127 / 127 | 5 条：320 / 320，320 / 320 |
| 分块式自投机，$K=4$、$d=2$ | 第 2 条（5）、第 5 条（20）、第 10 条（40）、第 13 条（1）、第 15 条（60） | 11 条：704 / 704，704 / 704 | 5 条：129 / 129，129 / 129 | 5 条：320 / 320，320 / 320 |
| 流水式自投机，$K=4$、$d=1$，阈值 0.5、最少 1 轮 | 第 2 条（5）、第 5 条（20）、第 10 条（40）、第 13 条（1）、第 15 条（60） | 11 条：704 / 704，704 / 704 | 5 条：126 / 126，126 / 126 | 5 条：320 / 320，320 / 320 |
| chain 模式（CopyLoop），重复文本的 4 条 prompt | 第 2 条（10）、第 3 条（30） | 2 条：128 / 128，128 / 128 | 2 条：45 / 45，45 / 45 | 2 条：128 / 128，128 / 128 |
| 长 prompt 负载，跨轮次分块 prefill，阈值 0.5 | 第 4 条（10）、第 9 条（0）、第 10 条（5） | 7 条：448 / 448，448 / 448 | 3 条：15 / 15，15 / 15 | 3 条：192 / 192，192 / 192 |
| 长 prompt 负载，`folded` 布局，阈值 0.5 | 第 4 条（10）、第 9 条（0）、第 10 条（5） | 7 条：448 / 448，448 / 448 | 3 条：15 / 15，15 / 15 | 3 条：192 / 192，192 / 192 |

- 没被取消的请求、被取消的请求已经交回的那部分、重新提交的请求，token 和退出轮数都和没有取消时相同。也就是说，一条请求被取消以后留在槽位上的状态（流水式在算的 token、补位没算完的 token、chain 的组、分块的轮次）不会带给下一条用这个槽位的请求。

### 两处原来不报错的配置

- **Ouro 的 PP 版本带轮数控制的选项。** `OuroPPForCausalLM` 没有实现轮数控制。原来 `hf_overrides` 里带了 `loop_control` 等选项也照常启动，每个 token 跑满轮数，请求带的退出设置不起作用，而且没有任何提示。现在带 `loop_control`、`loop_compact`、`loop_graphs`、`loop_wavefront`、`loop_exit_delay` 或者不是 `per_loop` 的 `loop_kv_layout` 时，起引擎就报 `NotImplementedError`。
- **按温度起草配了分块式以外的模式。** `draft_sample_method: "probabilistic"` 只有分块式自投机用得上。原来流水式、补位、chain 配了它也不报错（检查写在这三种模式提前返回之后，走不到）。现在起引擎就报 `ValueError`。

验了 8 项：6 种错误配置（PP 带 `loop_control`、PP 带 `loop_compact` 和 `loop_graphs`、PP 带 `loop_kv_layout: shared`、流水式、补位、chain 各配按温度起草）都在启动时报了上面的错；两种正常配置照常跑（PP 只有一段、不带任何轮数选项，10 条 prompt 的 token 和单卡输出 640 / 640 相同；分块式配按温度起草，10 条 prompt 都交回 64 个 token）。

### 还没做的

- 抢占时把请求的状态存到 CPU、恢复后输出不变（vllm-rlt 的做法，Loop-SGLang 的 `offload`）。现在开了提前退出的请求，被抢占以后的输出会和不被抢占时不同。
- 前缀缓存和提前退出放在一起的另一种情况（一条请求 decode 时写满的块进了前缀缓存，被后来 prompt 里含着同样 token 的请求直接用）12/14 凌晨测了：第二轮对话的输出确实会随缓存命中而变，见“前缀缓存遇上提前退出”一节。
- TP、PP 下的抢占和取消没测；Huginn 只测了一组抢占。
- 带温度采样、惩罚项、结构化输出的请求被抢占没测。

### 重跑

```bash
T5='{"exit_threshold": 0.5, "min_loops": 2}'
FF='{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}'
LLM='"enforce_eager": true, "async_scheduling": false, "enable_prefix_caching": false, "disable_log_stats": false, "max_num_batched_tokens": 2048'
RUN="env $G VLLM_KV_CACHE_LAYOUT=LBHNC TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B"
# KV 够用
LOOPED_EXIT_TRACE=t1.jsonl $RUN tests/preempt/prompts_short16.json plain.json float32 512 "$FF" "{$LLM}" "$T5"
# KV 池压到 12 块（其中 1 块 vLLM 自己留着），逼出抢占
LOOPED_EXIT_TRACE=t2.jsonl $RUN tests/preempt/prompts_short16.json pre.json float32 512 "$FF" "{$LLM, \"num_gpu_blocks_override\": 12}" "$T5"
# 把被抢占的请求从恢复的地方切成新请求，再跑一次
python tests/preempt/make_continuations.py tests/preempt/prompts_short16.json pre.json "$T5" cont_prompts.json
LOOPED_EXIT_TRACE=t3.jsonl $RUN cont_prompts.json cont.json float32 512 "$FF" "{$LLM}" null
python tests/preempt/check_preempt.py 说明 plain.json pre.json cont_prompts.json cont.json
# 取消：最后一个参数是“第几条 prompt（从 0 数）在交回几个 token 以后取消”
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=t4.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/preempt/gen_cancel.py \
  $M/Ouro-1.4B tests/preempt/prompts_short16.json cancel.json float32 512 "$FF" \
  '{"enforce_eager": true, "async_scheduling": false, "enable_prefix_caching": false, "max_num_batched_tokens": 2048}' "$T5" '{"1": 5, "4": 20}'
python tests/preempt/check_cancel.py 说明 plain.json cancel.json
# 用仓库里存的结果重算上面各表，不用 GPU
python tests/async_on/compare_all.py
python tests/preempt/compare_all.py
```

## looped 功能经 `vllm serve`（2026-12-13 晚）

**为什么单独验。** 前面各节的 looped 功能都是用离线的 `LLM` 类验的。以后的实验要起服务跑，这条路有三处和离线不同：每条请求的设置要经 OpenAI 接口传进来；服务的默认配置不一样（每步 2,048 个 token、开着前缀缓存、开着异步调度）；请求是陆续到的，哪几条同一步跑不由我们定。

**怎么用。** 起服务时用 `--hf-overrides` 开功能（和离线的 `hf_overrides` 同样的键），要记退出轮数或用按轮执行时加 `--enforce-eager`；自投机和补位用 `--speculative-config`；跨轮次分块 prefill 要加 `--disable-prefix-caching`。每条请求的设置放在请求体的 `vllm_xargs` 里，vLLM 把它原样放进 `SamplingParams.extra_args`：

```json
{"model": "Ouro-1.4B", "prompt": [1, 2, 3], "max_tokens": 64, "temperature": 0.0,
 "vllm_xargs": {"exit_threshold": 0.5, "min_loops": 2}}
```

`vllm_xargs` 的值只能是数、字符串或它们的列表，插件用到的五个键（`exit_threshold`、`min_loops`、`max_loops`、`loops`、`exit_trace`）都放得进去。

**怎么验。** Ouro-1.4B，float32，Triton 点积用 IEEE，`--enforce-eager`，异步调度用默认（开），KV 显存定死 16 GiB，`prompts_ouro_long.json` 的 10 条 prompt 各 64 个 token。客户端是 [tests/serve_client.py](tests/serve_client.py)（这次加了 `--xargs`、`--sequential`、`--trace`）。每种设置比四份输出：

- 离线，一次交一条（`gen_vllm.py` 的 `one_by_one`）；
- 服务，客户端一次发一条：每条请求单独跑，和上一份应当是同一种算法；
- 服务，10 条同时发：哪几条同一步跑取决于请求到达的先后；
- 离线，10 条一起交（12/13 存在 `tests/async_on/` 的）。

每条请求的退出轮数从服务那边 `LOOPED_EXIT_TRACE` 写的文件里读（按请求号对上）。

| 设置（起了 7 个服务） | 一次发一条，对离线一次交一条：token | 退出轮数 | 前 5 名 log 概率逐位相同的步 | 10 条同时发，对两份离线参照：token | 退出轮数 |
|---|---|---|---|---|---|
| 轮数控制，阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| 轮数控制，四种设置混合 | 640 / 640 | 640 / 640 | 512 / 640 | 640 / 640 | 640 / 640 |
| 轮数控制，整条请求 2 轮（服务关着前缀缓存） | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| `folded` 加按轮录图，四种设置混合 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| `folded` 加按轮录图，按记录回放 | 640 / 640 | 640 / 640 | 512 / 640 | 640 / 640 | 640 / 640 |
| 补位，阈值 0.5、最少 2 轮 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| 补位，四种设置混合 | 640 / 640 | 640 / 640 | 512 / 640 | 640 / 640 | 640 / 640 |
| 分块式自投机，$K=4$、$d=2$ | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| 流水式自投机，$K=4$、$d=1$ | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| 跨轮次分块 prefill，每步 256，阈值 0.5 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |
| 跨轮次分块 prefill，每步 256，四种设置混合 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 | 640 / 640 |

- **结论：经服务和离线算出来的一样。** 11 种设置下，一次发一条和 10 条同时发，token 和退出轮数都和离线逐个相同。“整条请求 2 轮”那一行没有“10 条一起交”的离线参照，只对了离线一次交一条的。
- **有 3 行的 log 概率不是每一步都逐位相同（512 / 640）。** 不同的全在两条长 prompt 上（各 64 步），差最大 5.5e-6。这 3 行都是同一个服务上的第二遍：长 prompt 的整块从前缀缓存里取了（服务日志里的命中率 73%–81%），剩下的部分换了一种切法算，float32 的舍入就不同。每个服务的第一遍，和关了前缀缓存的三行（整条请求 2 轮、跨轮次分块 prefill 的两行），都是 640 / 640 逐位相同。“整条请求 2 轮”要关前缀缓存，原因见“前缀缓存”一小节末。
- **自投机每步交的 token 数。** 分块式和流水式：一次发一条、10 条同时发都和离线相同（各 10 / 10 条）。补位：一次发一条时相同（10 / 10），10 条同时发时不同，因为补位把几条请求的 token 拼进同一步，哪几条同一步跑不一样，每步交几个就不一样；token 和退出轮数不受影响。
- **请求带了不合法的设置会让整个服务退出。** 这类检查现在在 worker 里抛异常，vLLM 把它当成引擎故障：那条请求返回 HTTP 500，随后服务进程结束。实测的一例和怎么改见“前缀缓存”一小节末。
- **没验的。** `chain` 模式（要 `--no-async-scheduling`）；退出轮数还不能随结果返回，只能读服务那边的文件。

结果在 `tests/serve/`（`compare_all.py` 重算上表）。重跑（`$G` 里放一张卡）：

```bash
IEEE="TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=$HOME/tmp/triton-cache-ieee"
# 服务（这里是 folded 加按轮录图；别的设置换 --hf-overrides，自投机加 --speculative-config）
env $G $IEEE VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl ./run035.sh -m vllm.entrypoints.cli.main serve $M/Ouro-1.4B \
    --trust-remote-code --dtype float32 --max-model-len 8192 --port 8000 --served-model-name ouro --enforce-eager \
    --kv-cache-memory-bytes 17179869184 --max-num-batched-tokens 2048 \
    --hf-overrides '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}'
# 客户端：一次发一条，再 10 条同时发
python tests/serve_client.py http://127.0.0.1:8000 ouro tests/prompts_ouro_long.json out_seq.json 64 \
    --xargs '{"exit_threshold": 0.5, "min_loops": 2}' --trace trace.jsonl --sequential
python tests/serve_client.py http://127.0.0.1:8000 ouro tests/prompts_ouro_long.json out_conc.json 64 \
    --xargs '{"exit_threshold": 0.5, "min_loops": 2}' --trace trace.jsonl
# 离线参照：一次交一条
env $G $IEEE VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace_ref.jsonl ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json ref1.json float32 8192 \
    '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
    '{"enforce_eager": true, "one_by_one": true, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 17179869184}' '{"exit_threshold": 0.5, "min_loops": 2}'
```

`--xargs` 可以是一个字典（每条请求都用它）或一个列表（按 prompt 轮流用）；`{"exit_trace_from": "<结果文件>"}` 表示按那个文件里同一条 prompt 的退出轮数回放。自投机的几种模式读退出轮数时加 `--speculative`。

## PP 三段以上、TP=4、Huginn 的 PP 上两张卡（2026-12-13 晚）

**为什么有这一节。** 多卡部署以前只验过两段的 PP 和 TP=2，Huginn 的 PP=2 还是两段挤在一张卡上验的。这一节补三件事：Huginn 的 PP=2 放到真正两张卡上；PP 三段、四段；TP=4。能用的卡只有两张，所以三段以上和 TP=4 是让几个 rank 共用一张卡跑的（`OURO_PP_DEVICE_MAP`，见 `devmap.py`）；切得对不对只取决于模型代码，和 rank 在哪张卡上无关。float32，Triton 点积用 IEEE，不编译，除非另外写明。

**先说结论。**

- Huginn 的 PP=2 在两张卡上和单段逐位相同。
- PP 三段、四段在开着异步调度（vLLM 的默认）时是对的。**关着异步调度时，单独在跑的一条请求会被算错；这是 vLLM 0.35.0 自己的问题，插件现在在启动时把这种配置拦掉。**
- TP=4 是对的。
- 过程里碰到两个要知道的坑：编译缓存里写死了卡号；“几条一起交”的离线运行两次之间不逐位相同。

### Huginn 的 PP=2 在两张卡上

`prompts_huginn.json` 的 8 条 prompt，`init_scale` 设 0，GPU 6、7。单段的参照用同一份代码当天重跑。

| 对比 | 相同的 token | log 概率差最大 |
|---|---|---|
| PP=2 对单段，一次交一条 | 512 / 512 | 0（前 5 名逐位相同） |
| PP=2 两张卡对 12/12 的 PP=2 同一张卡，一次交一条 | 512 / 512 | 0 |
| PP=2 对单段，8 条一起交 | 512 / 512 | 7.3e-6 |
| PP=2 对单段，编译加 CUDA 图，8 条一起交 | 512 / 512 | 8.6e-6 |
| 上面三种 PP=2 的输出对 HF float32 | 各 512 / 512 | 1.5e-5 至 1.8e-5 |

结果在 `tests/huginn_pp/`（`out_1213_*.json`，`compare_all.py` 的后半段）。

### PP 三段以上要开着异步调度

**实测。** 一次交一条，和单段（单卡）比：

| 模型和配置 | 异步调度 | 相同的 token | 说明 |
|---|---|---|---|
| Huginn，PP=3（三段在同一张卡上），float32 | 关 | 8 / 512 | 每条只有第一个 token 对 |
| Huginn，同上 | 开 | 512 / 512 | 前 5 名的 log 概率逐位相同 |
| Ouro，PP=3（三段在同一张卡上），bfloat16 | 关 | 9 / 512 | 同样的错法 |
| Ouro，同上 | 开 | 512 / 512 | 逐位相同 |
| Huginn，PP=3，float32，8 条一起交 | 关 | 512 / 512 | token 对；见下面的解释 |

错的那几组，输出里能看到正确的 token 晚几步才出现、中间夹着重复的 token，像是喂进去的输入 token 是旧的。

**原因（读 vLLM 0.35.0 的源码）。** PP 下采样在最后一段做，采出来的 token 要传回前面几段，下一步才能当输入。0.35.0 的做法是晚 `pp_size` 步才交给前面几段（`vllm/v1/worker/gpu/pp_utils.py` 的 `PPHandler`：第 $T$ 步收到的 token 在第 $T + \text{pp\_size}$ 步才生效）。所以同一条请求相邻两次 decode 必须正好隔 `pp_size` 步。保证这个间隔的代码只在异步调度的调度器里（`vllm/v1/core/sched/async_scheduler.py` 的 `decode_stagger`）。关掉异步调度以后，调度器排完一步、下一步没有东西可排，就等结果回来再排，单独一条请求于是每 2 步 decode 一次：两段时 2 正好等于 `pp_size`，所以 PP=2 关着异步调度一直是对的；三段以上间隔不够，前面几段读到的是旧 token。

8 条一起交时为什么 token 是对的，没有逐步核对，推断是：vLLM 的 PP 调度会把请求分成 `pp_size` 个小批轮流跑（`PPMicrobatchCap`），三个小批轮流，每条请求正好每 3 步轮到一次。这靠的是请求够多，不是保证。

**启动检查。** `OuroPPForCausalLM` 和 `HuginnPPForCausalLM` 在 `pipeline_parallel_size > 2` 而异步调度关着时，起引擎就报错（`pipeline_parallel_size > 2 needs async scheduling ...`）。加之前，这种配置不报错、悄悄算错。验过：Ouro、Huginn 的 PP=3 关着异步调度各一组（三段在一张卡上），和 Ouro 的 PP=3 关着异步调度放两张卡上的一组，都在启动时报这条错；下面开着异步调度的各组照常跑；PP=2 关着异步调度照常跑（上一小节的几组就是）。

**开着异步调度时的三段、四段。** PP=4 是每张卡两段、两张卡；PP=3 是一张卡两段、另一张一段。Ouro 用 `prompts_ouro_long.json`（10 条，640 个 token），Huginn 用 `prompts_huginn.json`（8 条，512 个）。

| 模型和配置 | 对单卡，一次交一条：token | log 概率 | 对单卡，几条一起交：token | log 概率差最大 | 几条一起交对 HF：token |
|---|---|---|---|---|---|
| Ouro，PP=4 | 640 / 640 | 逐位相同 | 640 / 640 | 9.1e-6 | 640 / 640 |
| Ouro，PP=4，编译加 CUDA 图 | — | — | 640 / 640 | 1.2e-5 | — |
| Ouro，PP=3 | 640 / 640 | 逐位相同 | 640 / 640 | 9.4e-6 | 640 / 640 |
| Huginn，PP=4 | 512 / 512 | 逐位相同 | 512 / 512 | 9.5e-6 | 512 / 512 |
| Huginn，PP=3（三段在一张卡上） | 512 / 512 | 逐位相同 | 没跑 | — | — |

### TP=4

Ouro-1.4B 有 16 个注意力头，TP=4 时每个 rank 4 个。4 个 rank 放在同一张卡上，`prompts_ouro.json` 的 8 条短 prompt 各 64 个 token，8 条一起交：

| 对比 | 相同的 token | log 概率差最大 |
|---|---|---|
| TP=4 对 HF float32 | 512 / 512 | 1.0e-5 |
| TP=4 对同一份代码的单卡 | 512 / 512 | 8.7e-6 |

- 只跑了短 prompt。几个 rank 共用一张卡时，每次跨 rank 求和都要等几次进程切换，一步约 2.5 秒（65 步用了 165 秒）；带两条长 prompt 的那一组 7.5 分钟没跑完，停掉了。权重切错或者求和错了，第一个 token 就会不同，所以短 prompt 够判断对错。
- 两张以上的 PCIe 卡时 vLLM 不用它自带的 custom all-reduce（日志：`Custom allreduce is disabled because it's not supported on more than two PCIe-only GPUs`），求和走 NCCL。
- 真正四张卡上的 TP=4、PP=4 没跑（没有四张卡）。Huginn 的 TP 仍然做不了（55 个头）。

结果在 `tests/multi_rank/`（`compare_all.py` 重算上面两小节的表）。

### 两个坑

**编译缓存里写死了卡号。** vLLM 把编译产物存在 `<缓存根目录>/torch_aot_compile/<配置哈希>/rank_<r>_0/`，编译出的代码里写死了当时那个 rank 用的卡号。12/12 验 Huginn 的 PP=2 时两段放在同一张卡上，rank 1 的那一份是按第 0 张卡编的；这次同一份配置换成两张卡，rank 1 一加载就报 `RuntimeError: CUDA driver error: invalid argument`。换一个空的 `VLLM_CACHE_ROOT` 重新编以后正常（上面表里编译那一行）。所以“几个 rank 共用一张卡”的运行要用自己的 `VLLM_CACHE_ROOT`，不要和“每个 rank 一张卡”的混用；不编译（`enforce_eager`）的运行不受影响。

**“几条一起交”两次运行之间不逐位相同。** 离线 `LLM` 类默认把引擎核心放在另一个进程里，请求是陆续送进去的，引擎可能在请求到齐之前就开始走步，第一步里有哪几条不固定，float32 的舍入跟着变。单段类自己 12/12 和 12/13 各跑一遍“8 条一起交”，token 512 / 512 相同，log 概率差到 7.3e-6。设 `VLLM_ENABLE_V1_MULTIPROCESSING=0`（引擎核心在本进程，请求全部加进去以后才走第一步）以后，同一个配置跑两遍逐位相同（PP=2 两张卡跑了两遍，512 / 512、log 概率差 0）。一次交一条不受影响。这时单段类跑两遍也逐位相同，PP=2 对单段也逐位相同（512 / 512，log 概率差 0）。所以前面各节里“几条一起交时 PP 和单段差 1e-5”不是 PP 造成的，是这个原因；“Huginn 的流水并行”一小节里 12/12 写的推断已经改掉。以后要比“几条一起交”的 log 概率，先设这个环境变量。

### 还没做的

- 真正四张卡上的 PP=4、TP=4。（Ouro-2.6B 的 TP=2、PP=2 12/13 夜验了，见“Ouro-2.6B”一节。）
- MoE-Ouro、Loopie 的 PP 三段以上。
- PP 版本的类仍然不支持轮数控制。

### 重跑

```bash
IEEE="TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=$HOME/tmp/triton-cache-ieee"
# 几个 rank 共用卡时：NCCL 要允许一张卡上有几个 rank，编译缓存单独放
SAME="NCCL_MULTI_RANK_GPU_ENABLE=1 VLLM_CACHE_ROOT=$HOME/tmp/vllm-cache-devmap"
# Ouro PP=4，两张卡，每张两段（$G2 里放两张卡）。异步调度不要关
env $G2 $IEEE $SAME OURO_PP_DEVICE_MAP=0,0,1,1 ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro_long.json out_pp4.json float32 8192 \
    '{"architectures": ["OuroPPForCausalLM"]}' \
    '{"enforce_eager": true, "one_by_one": true, "max_num_batched_tokens": 2048, "pipeline_parallel_size": 4, "distributed_executor_backend": "mp", "gpu_memory_utilization": 0.45, "kv_cache_memory_bytes": 4294967296}'
# Ouro TP=4，四个 rank 在一张卡上（$G 里放一张卡），短 prompt
env $G $IEEE $SAME OURO_PP_DEVICE_MAP=0,0,0,0 ./run035.sh tests/gen_vllm.py $M/Ouro-1.4B tests/prompts_ouro.json out_tp4.json float32 8192 '{}' \
    '{"enforce_eager": true, "tensor_parallel_size": 4, "distributed_executor_backend": "mp", "gpu_memory_utilization": 0.22, "kv_cache_memory_bytes": 4294967296}'
# Huginn PP=2，两张卡，每段一张
env $G2 $IEEE ./run035.sh tests/gen_vllm.py $M/huginn-0125 tests/prompts_huginn.json out_pp2.json float32 1024 \
    '{"init_scale": 0.0, "architectures": ["HuginnPPForCausalLM"]}' '{"enforce_eager": true, "one_by_one": true, "pipeline_parallel_size": 2, "distributed_executor_backend": "mp"}'
```

四份 float32 的 Ouro-1.4B 权重加各自的 KV 一张卡放不下（NCCL 报显存不够），所以 PP=4 用两张卡；三份 bfloat16 的放得下。

## Nanbeige4.2-3B（2026-12-13 晚）

Nanbeige4.2-3B 是 22 层、循环 2 轮的模型。vLLM 0.35.0 自带对它的支持，不经过这个插件：架构名 `NanbeigeForCausalLM` 登记在 vLLM 的 `TransformersForCausalLM` 下，启动日志里是 44 个 Attention 模块（22 层 × 2 轮，每轮一份 KV）。这一节只是验收。

输入是 [tests/prompts_nanbeige.json](tests/prompts_nanbeige.json)（`make_prompts.py` 的 8 条短 prompt，用它自己的分词器），每条贪心生成 64 个 token。参照是 HF 官方实现（transformers 4.57.6，`tests/gen_hf.py nanbeige`）和 vllm-rlt（`tests/gen_rlt.py`，只有 token，没有 log 概率）。

| 配置（vLLM 0.35.0） | 对 HF float32：相同的 token | log 概率差最大 |
|---|---|---|
| float32，单卡，不编译，一次交一条 | 512 / 512 | 1.7e-5 |
| float32，单卡，不编译，8 条一起交 | 512 / 512 | 5.6e-5 |
| float32，单卡，编译加 CUDA 图，8 条一起交 | 512 / 512 | 1.1e-4 |
| float32，TP=2，不编译，8 条一起交（两张卡） | 512 / 512 | 2.2e-5 |
| float32，PP=2 | 起不来 | — |
| bfloat16，单卡，编译，8 条一起交 | 407 / 512 | 0.13 |

- **单卡和 TP=2 都对。** float32（Triton 点积用 IEEE）下和 HF 逐 token 相同。
- **PP 开不了。** 起引擎时报 `ValueError: Could not identify the decoder layers of <class '...modeling_nanbeige.NanbeigeModel'>`，位置在 vLLM 的 `vllm/model_executor/models/transformers/base.py` 的 `pipeline_parallel`：vLLM 这条通用路径要自己认出模型的层列表才能分段，Nanbeige 的认不出来。要给它 PP 就得像 Ouro、Huginn 那样另写一个类，没做。
- **bfloat16 的分叉和 HF 自己换精度是同一个量级。** HF 的 bfloat16 对 HF 的 float32 是 391 / 512；vLLM 的 bfloat16 对 HF 的 bfloat16 是 381 / 512。
- **vllm-rlt 的参照没拿到。** `tests/gen_rlt.py` 在 float32 下起不来：vllm-rlt 的显存规划报 `no memory remains for KV blocks`，把 `gpu_memory_utilization` 从 0.5 调到 0.9（`gen_rlt.py` 新加的选项）也一样，没有再查。这个模型的验收以 HF 为准。

结果在 `tests/nanbeige/`（`compare_all.py` 重算上表）。重跑（HF 参照要在 transformers 4.57 的环境里跑）：

```bash
python tests/gen_hf.py nanbeige tests/prompts_nanbeige.json out_hf_fp32.json float32
env $G $IEEE ./run035.sh tests/gen_vllm.py $M/Nanbeige4.2-3B tests/prompts_nanbeige.json out.json float32 4096 '{}' '{"enforce_eager": true, "one_by_one": true}'
env $G2 $IEEE ./run035.sh tests/gen_vllm.py $M/Nanbeige4.2-3B tests/prompts_nanbeige.json out_tp2.json float32 4096 '{}' '{"enforce_eager": true, "tensor_parallel_size": 2}'
python tests/compare.py out_hf_fp32.json out.json
```

## FlashInfer 后端下的 looped 功能，和批不变模式下的逐位核对（2026-12-13 夜）

**为什么有这一节。** 12/13 晚定了优化版第一版的 decode 用 FlashInfer（bfloat16 下它的 decode 每步比 FlashAttention 2 快，数字见 [tests/coop_probe/README.md](tests/coop_probe/README.md)）。而 looped 功能（按轮执行、`folded` 布局、补位、两种自投机、`chain`、跨轮次分块 prefill）以前只在 Triton（float32）和 FlashAttention 2（bfloat16）下跑过。这一节先把它们在 FlashInfer 下跑通，再回答“跑通以后算得对不对”。后一个问题在 bfloat16 下不好答，因为两个后端舍入不同，输出本来就会在前两名几乎打平的位置分叉；这一节后半用 vLLM 0.35.0 的批不变模式把它变成了逐位比较。

### 改之前是什么样

Ouro-1.4B，bfloat16，`attention_backend="FLASHINFER"`，不编译：

| 设置 | 结果 |
|---|---|
| 只开轮数控制（每个 token 仍算满 4 轮） | 能跑 |
| 按轮录 CUDA 图 | 第一个 decode 步就非法访存（`CUDA error: an illegal memory access`，出在重放按轮图的那一行） |
| `folded` 布局（补位、两种自投机、`chain`、跨轮次分块 prefill 都要它） | 起引擎后第一步报错 `num_qo_heads 16 should be divisible by num_kv_heads 64` |

### 三处原因和改法

1. **`folded` 布局声明显存的办法不对。** 这个布局让一层的一个 KV 模块装下全部 4 轮，要的显存是原来的 4 倍。以前的做法是把 KV 规格里的头数乘以 4（16 变 64），拿到显存以后再按“4 倍的块、原来的头数”去看它。FlashAttention 2 不读规格里的头数，所以没出事；FlashInfer 用它做规划，64 不能整除 16 就报错。改成用 vLLM 0.35.0 规格里专门的字段 `num_head_slots`（每块有多少个头槽）来多要显存，头数保持 16（[ouro.py](looped_vllm_plugin/ouro.py) 的 `FoldedAttention.get_kv_cache_config`）。分到的显存和看它的方式都没变。
   - 这一改对 Triton 后端有一个附带影响：Triton 按规格里的头数决定少量行的 decode 用哪个 kernel，分界是 $128 \div$ 头数，以前 `folded` 下是 $128 \div 64 = 2$ 行，现在和别的布局一样是 $128 \div 16 = 8$ 行。两个 kernel 算的是同一个东西，求和顺序不同。float32 的回归见本节末。
2. **按轮图重放时，FlashInfer 的 kernel 读到的是已经释放的缓冲区。** FlashInfer 每次 attention 调用之前要在主机上做一次规划（每一行读哪些 KV 页、怎么分块），结果放进几个缓冲区，kernel 从缓冲区里读。CUDA 图把 kernel 的参数地址录死了，所以这些缓冲区在每次重放时必须是同一批。vLLM 给自己的整步图是这样做的：构建器开着 `enable_cuda_graph` 时，每个批大小留一个 decode wrapper，都往构建器自己的固定缓冲区里规划。但这个开关只在编译模式下打开，而按轮执行要求不编译（`enforce_eager`），于是规划每次都分配新缓冲区，录下的地址就悬空了。改法（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `prepare_host_planners` 和 `graph_attn`）：
   - 插件给按轮图构建元数据的那一次调用，临时把 FlashInfer 构建器的 `enable_cuda_graph` 打开，构建完关掉。同一个引擎里不走图的调用（prefill、不录图的按轮执行）不受影响。
   - 构建器的缓冲区是按 `max_num_seqs` 条请求开的。自投机时一条请求的每个 token 各占一行，行数会超过它，所以录图之前按图的最大行数把这几个缓冲区重开一遍。
   - `folded` 布局下同一行在不同轮读的块号不同，FlashInfer 的规划里存的是块号的拷贝，所以每一轮重放之前都重新规划一次（别的后端直接读块表，不需要）。
3. **跨轮次分块 prefill 传错了一个长度。** 构建元数据时除了 GPU 上的序列长度，还要给一份主机上的。以前给的是整条请求的长度，FlashAttention 2 和 Triton 不用它；FlashInfer 把它当成精确长度来规划。改成每个分块自己的结束位置（`wavefront_call`）。

改动没有碰 vLLM 的文件，但 1 用到 0.35.0 才有的规格字段，2 改的是 vLLM 构建器对象上的属性（`enable_cuda_graph`、`_decode_wrappers_cudagraph`、`_decode_cudagraph_max_bs` 和三个缓冲区），换 vLLM 版本时要重新核对。

### 验收一：一次交一条，FlashInfer 自己和自己逐位相同

只换代码路径、别的都不变时，输出应当逐位相同。`prompts_ouro_long.json` 的 10 条 prompt 各 64 个 token，阈值 0.5、最少 2 轮，参照是“只开轮数控制”（原样路径）。比的是每个位置的 token、前 5 名 log 概率和退出轮数，分母 640 个位置。

| 被测 | FlashInfer | FlashAttention 2（同样的比较） |
|---|---|---|
| 按轮执行，不录图 | 640 / 640 | 640 / 640 |
| 按轮录 CUDA 图 | 640 / 640 | 640 / 640 |
| `folded` 布局，不录图 | 640 / 640 | 640 / 640 |
| `folded` 布局加按轮图 | 640 / 640 | 640 / 640 |

这四组说明：固定缓冲区的 wrapper、每轮重新规划、`folded` 的块号换算，在一行的情况下算出来的和原样路径一位不差。

### 验收二：FlashInfer 对 FlashAttention 2

两个后端舍入不同，只能看分叉是不是发生在前两名几乎打平的位置。跑之前定的判据：每条 prompt 要么 64 个 token 全同，要么第一次分叉处 FlashAttention 2 一侧前两名的 log 概率差不超过 0.25；分叉之前退出轮数不同的比例不超过 2%。不带任何按轮功能的对照（第一行）给出这种比较本身的噪声水平。

| 设置 | 一次交一条：分叉前相同的 token / 640，各分叉处的差值 | 10 条一起交 |
|---|---|---|
| 只开轮数控制（对照） | 525，0.062–0.188 | 600，0 和 0.125 |
| 按轮录图，阈值 0.5 | 525，0.062–0.188 | 534，0–0.062 |
| `folded` 加按轮图，四种退出设置混着 | 508，0–0.125 | 392，0–0.125 |
| 补位，阈值 0.5 | 525，0.062–0.188 | 455，0–0.125 |
| 分块式自投机 $K=4$、起草 2 轮 | 404，0–0.125 | 495，0–0.125 |
| 流水式自投机 $K=4$、起草 1 轮 | 379，0–0.125，**另有一处 0.5** | 431，0–0.125 |
| 跨轮次分块 prefill，每步 256 | 501，0.062–0.125 | 483，0–0.125 |
| 分块式自投机，`max_num_seqs=2`（行数多于请求数） | — | 413，0–0.125 |
| `chain`，$K=27$ | — | 476，0–0.125 |

- 表里 14 组带功能的比较，13 组满足判据（没列进表的三组：一次交一条的“按轮执行不录图”“`folded` 不录图”“`folded` 加按轮图、阈值 0.5”，数字和对照那一行相同）。分叉之前退出轮数不同的比例最高是补位 10 条一起交那组的 9 / 455 = 2.0%。
- **没过判据的一处**：流水式一次交一条，有一条 prompt 在第 52 个 token 分叉时 FlashAttention 2 一侧的差值是 0.5。查了这个位置：FlashInfer 下的分块式自投机（另一条代码路径）在同一位置给出几乎相同的分布，说明不是流水式特有的；而各种 bfloat16 运行相对 float32 的偏差里本来就有 0.4–0.9 的点（原样模型单卡 FlashInfer 最大 0.41、PP=2 最大 0.65，FlashAttention 2 下的分块式自投机最大 0.81；每组比了 300–400 个位置）。所以 0.25 这个门槛定紧了，这一处判为舍入。能排除“算错”的是下面的验收四，不是这张表。

### 验收三：反向对照

为了确认上面的比较查得出错，做了一份故意改坏的插件：`folded` 布局下不在每一轮之前重新规划（后几轮读到的是第 1 轮的 KV 块）。一次交一条、阈值 0.5：

| | 正确的版本 | 改坏的版本 |
|---|---|---|
| 对 FlashInfer 原样路径，分叉前相同的 token / 640 | 640 | 60 |
| 各分叉处的差值 | 没有分叉 | 0.125–3.06，10 条里 5 条超过 0.25 |
| 分叉前退出轮数相同 | 640 / 640 | 36 / 60 |

### 验收四：批不变模式下逐位核对

**这个模式是什么。** vLLM 0.35.0 有环境变量 `VLLM_BATCH_INVARIANT=1`：线性层换成一种矩阵乘法，每一行的结果不依赖同批还有哪些行；softmax、求均值等也换成不依赖批的实现。开着它，同一个 token 无论和谁一起算、分几步算，结果应当逐位相同。于是“10 条一起交、开着某个 looped 功能”可以直接和“一次交一条、只开轮数控制”逐位比：参照走的是原样路径，被测走的是按轮路径，两边的批组成也完全不同，能相同只可能是算的东西真的一样。比的是每个位置的 token、前 5 名 log 概率、退出轮数。

**FlashAttention 2（vLLM 支持这个组合）：9 种设置全部逐位相同。**

| 被测（10 条一起交） | 参照（一次交一条，只开轮数控制） | 逐位相同的位置 |
|---|---|---|
| 只开轮数控制，阈值 0.5 | 同设置 | 640 / 640 |
| 按轮录图，阈值 0.5 | 阈值 0.5 | 640 / 640 |
| `folded` 加按轮图，四种退出设置混着 | 四种设置混着 | 640 / 640 |
| 补位，阈值 0.5 | 阈值 0.5 | 640 / 640 |
| 分块式自投机 | 满 4 轮 | 640 / 640 |
| 流水式自投机 | 满 4 轮 | 640 / 640 |
| 跨轮次分块 prefill，每步 256 | 阈值 0.5 | 640 / 640 |
| 分块式自投机，`max_num_seqs=2` | 满 4 轮 | 640 / 640 |
| `chain` | 满 4 轮 | 640 / 640 |

这张表验的是插件自己的逻辑（哪一行读写哪个 KV 块、状态怎么留、退出怎么记账），和后端无关。它比以前 float32 下“token 相同、log 概率差 1e-5”的验收更严：这里连前 5 名的 log 概率都要求一位不差。

**FlashInfer（vLLM 不支持这个组合，用了只给测试用的垫片）。** vLLM 在这个模式下拒绝选 FlashInfer（后端类没有声明支持），虽然它的构建器里有对应的设置（不切分 KV）。测试时用一个垫片把这个声明改成“支持”，再看它是不是真的不依赖批：

- **它的 decode 不依赖批，prefill 对少数 prompt 依赖。** 原样模型一次交一条对 10 条一起交：10 条 prompt 里 9 条的 64 个位置逐位相同（含两条 3,300、5,000 token 的长 prompt），只有 39 个 token 的那条 64 个位置都不同。它的 prefill 结果有两种，取决于同一步里还有谁。
- **所以参照要和被测有同样的 prefill 组成**：改用“10 条一起交、只开轮数控制”当参照，并设 `VLLM_ENABLE_V1_MULTIPROCESSING=0`（引擎和前端在同一个进程，全部请求加完才走第一步；默认的多进程前端下请求是陆续到的，第一步里有几条每次不一样）。这样设置以后同一份参照跑两遍逐位相同。

| 被测（10 条一起交，FlashInfer） | 对同样交法的参照 | 说明 |
|---|---|---|
| 按轮录图，阈值 0.5 | 640 / 640 | |
| `folded` 加按轮图，四种设置混着 | 640 / 640 | |
| 补位，阈值 0.5 | 640 / 640 | |
| 分块式自投机 | 640 / 640 | |
| 流水式自投机 | 640 / 640 | |
| `chain` | 640 / 640 | |
| 分块式自投机，`max_num_seqs=2` | 576 / 640（那条 39 token 的不同） | prefill 是两条两条算的，组成和参照不同；对一次交一条的参照是 640 / 640 |
| 跨轮次分块 prefill，每步 256 | 509 / 640（3 条不同） | 见下 |
| 改坏的版本（反向对照） | 69 / 640 | 10 条都不同 |

- **跨轮次分块 prefill 那一行。** 不同的 3 条是那条 39 token 的（64 个位置都不同；对一次交一条的参照它是相同的）和两条长 prompt（一条 64 个位置都不同、一条 3 个位置不同），差的大小是 bfloat16 舍入的量级（这 3 条里分叉前首选 log 概率差最大 0.11）。同一比较在 FlashAttention 2 下逐位相同，所以插件的逻辑没错；剩下要分清的是“FlashInfer 的 prefill 本来就随分块方式变”还是“这个功能在 FlashInfer 下另有问题”。为此做了一个区分实验：不开跨轮次分块，只把原样路径（只开轮数控制）的每步预算从 2,048 改成 256，这条路径没有任何插件的按轮逻辑。FlashInfer 下这两次运行相比，不同的正是同样那 3 条 prompt（各 64 个位置都不同，两条长 prompt 在第 21、24 个 token 处连 token 也分叉了）；FlashAttention 2 下 10 条全部逐位相同。所以是前一种：FlashInfer 的 prefill 结果随一步里怎么分块、和谁同批而变，和插件的功能无关。

### 验收五：TP=2 下（优化版第一版 decode 用的组合）

优化版第一版的 decode 是 TP 加 FlashInfer，所以把按轮功能在这个组合下也跑了一遍。两张卡，bfloat16，一次交一条，阈值 0.5、最少 2 轮：

| 被测 | FlashInfer，TP=2 | FlashAttention 2，TP=2 |
|---|---|---|
| 按轮录图，对 TP=2 的原样路径 | 逐位相同，640 / 640 | 逐位相同，640 / 640 |
| `folded` 加按轮图，对 TP=2 的原样路径 | 逐位相同，640 / 640 | 逐位相同，640 / 640 |
| 补位，对 TP=2 的原样路径（一步里行数不同，不要求逐位） | token 640 / 640，退出轮数 640 / 640 | token 640 / 640，退出轮数 640 / 640 |

FlashInfer 对 FlashAttention 2（都是 TP=2）：四种阈值 0.5 的设置都是分叉前相同 574 / 640，3 处分叉全在差值为 0 的平局上；分块式自投机是 510 / 640，差值 0–0.125。批不变模式下的逐位核对在 TP=2 上没做（TP 把矩阵乘拆到两张卡上再求和，和单卡不会逐位相同，要另找参照）。

### decode 每步时间：FlashInfer 对 FlashAttention 2（短历史，12/14 凌晨）

**为什么量。** FlashInfer 的 attention 每次调用前要在主机上规划一次。按轮执行一步有 4 次调用（不退出时），`folded` 布局下每一轮都要重新规划，这些是上面的改法新加的主机开销，要知道有多大。

**怎么量。** 和“按轮执行”一节的“decode 每步时间”同一个脚本、同一种量法（[tests/time_decode_steps.py](tests/time_decode_steps.py)）：Ouro-1.4B，bfloat16，单卡（GPU 7），不锁频；$b$ 条短 prompt（5–39 个 token）一起交，各生成 256 个 token，第二遍的总时间除以 256，单位毫秒。两个后端交替着跑，同一张卡，跑的时候卡上没有别人的进程。每格只量一次；“按轮录图、阈值 0.5”那一行量了两次，用来看一次测量会晃多少。

| 跑法 | FlashAttention 2：$b=1$ | 8 | 32 | 128 | FlashInfer：$b=1$ | 8 | 32 | 128 |
|---|---|---|---|---|---|---|---|---|
| vLLM 原样（编译加整步一张图，不开轮数控制），4 轮全算 | 13.6 | 15.3 | 19.4 | 39.0 | 13.7 | 15.6 | 19.4 | 36.6 |
| 按轮执行加按轮图，4 轮全算 | 15.6 | 17.7 | 22.7 | 42.2 | 16.1 | 18.9 | 22.9 | 41.3 |
| 按轮执行加按轮图，阈值 0.5 | 11.2 | 17.1 | 21.8 | 34.2 | 12.0 | 18.7 | 21.5 | 35.3 |
| 同上，再量一次 | 10.9 | 16.3 | 19.9 | 34.7 | 11.7 | 18.0 | 22.7 | 36.9 |
| `folded` 加按轮图，阈值 0.5 | 12.1 | 17.1 | 20.5 | 35.9 | 12.3 | 18.7 | 22.1 | 35.6 |
| 补位（`folded`，$K=1$），阈值 0.5 | 12.6 | 19.2 | 22.9 | 36.8 | 13.7 | 20.8 | 24.1 | 37.3 |

怎么读：

- **一次测量会晃到 9%。** 量了两次的那一行，同一格两次的差：FlashAttention 2 是 3%、4%、9%、1%（$b$ 从 1 到 128），FlashInfer 是 3%、4%、6%、4%。所以下面只说两次测量方向一致、或者差得比这个幅度大的。
- **原样路径上两个后端在这种短历史下一样快**（$b \le 32$ 相差不超过 2%；$b=128$ 时 FlashInfer 快 6%，在一次测量的波动以内，不能当真）。FlashInfer 快在长历史的 decode（[tests/coop_probe/README.md](tests/coop_probe/README.md) 里历史 16,000 token 时的数），这张表没有量那种情况。
- **按轮执行在 FlashInfer 下每步多 0.8–1.7 ms，只在行少的时候看得出来。** “按轮录图、阈值 0.5”两次测量里，$b=1$ 都是多 0.8 ms（12.0 对 11.2，11.7 对 10.9），$b=8$ 都是多 1.7 ms（18.7 对 17.1，18.0 对 16.3），也就是多 7% 和 10%。$b=32$、128 两次测量方向不一致（0.99 和 1.14 倍，1.03 和 1.06 倍），分不出。这符合“多出来的是主机上每次调用的规划”：它不随行数变多少，行少时一步本身短，所以占比大。
- **`folded` 每轮重新规划的开销看不出来。** FlashInfer 下 `folded`（12.3、18.7、22.1、35.6）和不用 `folded` 的同一设置（两次测量 12.0 / 11.7、18.7 / 18.0、21.5 / 22.7、35.3 / 36.9）相比，差都在一次测量的波动以内。
- **这一夜的改动没有让原来的后端变慢。** FlashAttention 2 这一侧的 20 格（5 种跑法 × 4 种行数）和 12/12 量的同一格相比（“按轮执行”“补位”两节的计时表），相差最多 7.5%（原样路径 128 行那一格 36.2 变 39.0，这条路径没有改过），其余不超过 5.3%，都在一次测量的波动以内。
- 这些数都是不锁频、每格一次的，只适合看量级。没量的：长历史；自投机开着时（vLLM 的 FlashInfer 构建器每次规划前要把序列长度从 GPU 读回主机）；TP=2。

结果在 [tests/flashinfer/timing/](tests/flashinfer/timing/)，`python tests/flashinfer/timing/table.py` 打出上表。

### 这一节的改动有没有碰坏别的

- FlashAttention 2，一次交一条的 6 种设置（按轮图、`folded`、补位、两种自投机、跨轮次分块 prefill）：改动后的代码和改动前的代码，token、首选 log 概率、退出轮数逐位相同（640 / 640）。
- float32（Triton）：`tests/async_on/` 的 12 组设置用改动后的代码重跑，和改动前存的输出相比，token 和退出轮数都是 640 / 640，首选 log 概率差最大 2.2e-5。log 概率没有逐位相同，有两个原因：这 12 组里 11 组是 10 条一起交的，多进程前端下每步的组成不可复现；一次交一条的那组（流水式）是 `folded` 布局，Triton 按上面说的换了 kernel（最大 1.5e-5）。跑之前我把“不用 `folded` 的 3 组应当逐位相同”写成了判据，这一条定错了（3 组里 1 组逐位相同，2 组不是）。输出在 [tests/flashinfer/reg_f32/](tests/flashinfer/reg_f32/)，`python tests/flashinfer/compare_reg_f32.py` 重算。

### 还没做的，和要知道的限制

- **只在这台机器的卡（RTX 6000 Ada，SM 8.9）上跑过。** 这种卡上 FlashInfer 用的是它自己的 decode 和 prefill kernel，要主机规划。Hopper、Blackwell 上 vLLM 会给 decode 换成 XQA 或 trtllm-gen kernel（直接读块表，不用主机规划），那条路上面的改动不起作用（代码里按这个条件跳过了），也没有跑过。
- 主机规划的开销只在短历史、不开自投机时量过（上面“decode 每步时间”）：按轮执行每步多 0.8–1.7 ms（1 行和 8 行时），`folded` 每轮重新规划多出来的看不出。自投机开着时，vLLM 的 FlashInfer 构建器每次规划前要把序列长度从 GPU 读回主机（它不信主机侧的上界），这会让主机等 GPU，没有计时。
- FlashInfer 不支持 float32，所以它这条路没有 float32 的验收，靠的是上面的验收一和验收四。
- 批不变模式本身很慢（线性层全部换成 Triton 写的矩阵乘法），只用来验收。给 FlashInfer 用的垫片不是产品代码，在 [tests/flashinfer/bi_shim/](tests/flashinfer/bi_shim/)。

### 重跑

```bash
# FlashInfer 下跑一组（folded 加按轮图，四种退出设置混着）
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json bfloat16 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 12884901888, "attention_backend": "FLASHINFER"}' \
  '[{"exit_threshold": 0.2, "min_loops": 1}, {"max_loops": 3}, {}, {"exit_threshold": 0.5, "min_loops": 2}]'
# 批不变模式：前面加 VLLM_BATCH_INVARIANT=1 和一个单独的 TRITON_CACHE_DIR；
# FlashInfer 还要加 VLLM_ENABLE_V1_MULTIPROCESSING=0 和 PYTHONPATH=tests/flashinfer/bi_shim
python tests/flashinfer/compare_all.py     # 用仓库里存的结果把本节的表重算一遍，不用 GPU
```

## 请求中途停止、槽位被后面的请求接着用（2026-12-13 夜）

**为什么有这一节。** 以前所有的验收都是每条请求固定生成 64 个 token（`ignore_eos`），而且请求数不超过 `max_num_seqs`。所以有两件事一直没有考到：一条请求在别人还在跑的时候结束；它腾出来的槽位被排队的请求接着用。补位、两种自投机、`chain`、跨轮次分块 prefill 都按槽位存着跨步的状态（没算完的 token、草稿、分块的进度），槽位换人时这些状态必须清干净。

**设置。** 用批不变模式做逐位比较（做法见“FlashInfer 后端下的 looped 功能”一节的验收四）：Ouro-1.4B，bfloat16，FlashAttention 2，`prompts_ouro_long.json`。

- 每条请求带 `stop_token_ids=[198]`（换行符）。不开提前退出时，10 条请求分别在第 3、8、11、36、52、18、36、45 个 token 停下，另两条跑满 64 个。
- `max_num_seqs=4`：10 条请求一起交，排队用 4 个槽位。
- 参照：一次交一条、只开轮数控制（原样路径）、同样的停止设置。

**结果。** 比的是每条请求的输出长度、每个位置的 token、前 5 名 log 概率、退出轮数。分母是参照的输出位置数（退出设置不同，停的位置不同，所以各行不一样）。

| 被测（4 个槽位，10 条请求） | 逐位相同的请求 | 逐位相同的位置 |
|---|---|---|
| 只开轮数控制，四种退出设置混着 | 10 / 10 | 388 / 388 |
| 按轮录图，四种设置混着 | 10 / 10 | 388 / 388 |
| `folded` 加按轮图，四种设置混着 | 10 / 10 | 388 / 388 |
| 跨轮次分块 prefill（每步 256），阈值 0.5 | 10 / 10 | 368 / 368 |
| 补位，阈值 0.5 | 10 / 10 | 368 / 368 |
| 补位，四种设置混着 | 10 / 10 | 388 / 388 |
| 分块式自投机 | 10 / 10 | 337 / 337 |
| 流水式自投机 | 10 / 10 | 337 / 337 |
| 流水式自投机，四种退出设置混着 | 10 / 10 | 388 / 388 |
| `chain`（`chain_k` 6） | 10 / 10 | 337 / 337 |

- 请求提前停下、槽位换人，都不改输出。
- **顺带查出一个会让引擎起不来的错（是这一夜自己引进来的，已改）。** `chain` 那组第一次跑时引擎起不来（`KeyError: 0`）。原因：这一夜把按轮图的行数档多取了一档（让满载的步也能走图，见“按轮执行”一节的“怎么做的”），于是 vLLM 起引擎时那一步预热（112 行的假请求，不经过 `add_request`）第一次装得下最大的图，走进了 `chain` 的图路径，而 `chain` 按请求记的那张表里没有这些假请求。改动：`chain` 模式下，一步里只要有哪个槽位不在表里，就不走图（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `graph_step_ok`）。改后重跑就是上表最后一行。这一行里 `chain` 确实起了作用：10 条请求一共 287 个“请求·步”，其中 26 个一步完成了不止一个 token，最多一步 6 个。
- **停止字符串（12/14 凌晨补）。** 上表用的是停止 token（`stop_token_ids`），由引擎里的调度器检查。停止字符串（`stop`）走的是另一条路：前端把 token 还原成文字以后查，查到了再回头让引擎中止这条请求，和中途取消是同一条路；一步交多个 token 时，停止字符串可能落在这几个 token 中间。同样的设置（4 个槽位、10 条请求），把每条请求的停止条件换成 `stop=["\n"]`，参照是一次交一条、同样的停止字符串：

  | 被测 | 逐位相同的请求 | 逐位相同的位置 | 输出文字相同的请求 | 一步完成不止一个 token 的“请求·步” |
  |---|---|---|---|---|
  | 按轮录图，阈值 0.5 | 10 / 10 | 368 / 368 | 10 / 10 | 0 |
  | 补位，阈值 0.5 | 10 / 10 | 368 / 368 | 10 / 10 | 26 |
  | 分块式自投机 | 10 / 10 | 337 / 337 | 10 / 10 | 78 |
  | 流水式自投机 | 10 / 10 | 337 / 337 | 10 / 10 | 0 |
  | `chain` | 10 / 10 | 337 / 337 | 10 / 10 | 26 |

  输出的 token 也没有比参照多：停止字符串落在一步交出的几个 token 中间时，vLLM 只交到停止处为止。
- 没验的：真正的结束符（这里用的是停止 token 和停止字符串；vLLM 里结束符和停止 token 走同一条结束路径，没有单独跑）；Huginn。

输出在 [tests/stop_slots/](tests/stop_slots/)，`python tests/stop_slots/compare_all.py` 重算上表。重跑其中一组（前面的环境变量是批不变模式和“引擎与前端同一个进程”）：

```bash
env $G VLLM_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 TRITON_CACHE_DIR=<新目录> VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json bfloat16 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_seqs": 4, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 12884901888, "sampling": {"stop_token_ids": [198]}, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"mode": "refill"}}}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
```

## 带惩罚项、结构化输出的请求下，补位和自投机改不改输出（2026-12-13 夜）

**为什么有这一节。** 补位和自投机都是在 vLLM 采样之前就动手：补位在一步里面提前开始下一个 token，自投机提前起草后面几个 token，用的都是“概率最大的 token”。而带惩罚项或结构化输出的请求，vLLM 会在模型算完以后先改 logits 再采样：惩罚项按已经生成的 token 压低某些 token 的分数，结构化输出按语法把不允许的 token 整个屏蔽掉。所以“概率最大的 token”不一定是 vLLM 最后选的那个。设计上这不该影响输出，因为提前算的 token 要经过 vLLM 自己的采样结果核对才算数（见“补位”一节）。以前没有拿这两种请求验过。

**设置。** Ouro-1.4B，float32，Triton 点积用 IEEE float32，`folded` 布局加按轮图，异步调度开着，`prompts_ouro_long.json` 的 10 条 prompt 各 64 个 token。两种请求：

- 惩罚项：`repetition_penalty` 1.3 加 `frequency_penalty` 0.5（前一个看 prompt 加已生成的 token，后一个数每个 token 已经生成了几次）。
- 结构化输出：正则 `([A-Z][a-z]+ ){80,160}`（首字母大写的词加一个空格，64 个 token 之内不会结束）。

先确认这两种设置真的改了输出：10 条 prompt 的输出和不带这些设置时相比，两种设置下都是 10 条全不相同。

**结果。** 每种请求先不开投机、不开补位跑一遍当参照，再开分块式自投机（$K=4$，起草 2 轮）、流水式自投机（$K=4$，起草 1 轮）、补位（阈值 0.5、最少 2 轮，参照也带同样的退出设置）各跑一遍。“相同的 token”的分母是 640。

| | 一次交一条 | 10 条一起交 |
|---|---|---|
| 惩罚项，分块式自投机 | 640 / 640 | 640 / 640 |
| 惩罚项，流水式自投机 | 640 / 640 | 640 / 640 |
| 惩罚项，补位 | 640 / 640，退出轮数 640 / 640 | 640 / 640，退出轮数 640 / 640 |
| 结构化输出，分块式自投机 | 640 / 640 | 640 / 640 |
| 结构化输出，流水式自投机 | 640 / 640 | 640 / 640 |
| 结构化输出，补位 | 640 / 640，退出轮数 640 / 640 | **改之前 527 / 640**；改之后 640 / 640，退出轮数 640 / 640 |

首选 log 概率差的最大绝对值，除“改之前”那一格外都不超过 5.1e-5。

**查出一个错：结构化输出的请求开着补位、几条请求一起跑时，输出会变。** 改之前 640 个 token 里只有 527 个和不补位时相同，分叉前的 log 概率差最大 0.55，float32 下这不是舍入。

- **原因。** vLLM 给结构化输出的请求每一行 logits 套的屏蔽表，是调度器在这一步开始之前、按当时的语法状态算好的。补位在一步里面提前开的 token，调度器不知道，所以这些 token 对应的行用的是前一个状态的屏蔽表，或者根本没有屏蔽表。“补位”一节里原来写的“正确性不靠我们自己保证，vLLM 采出别的 token 时我们提前算的就作废”对惩罚项成立（惩罚项是采样器在 GPU 上按输入行里的 token 现算的），对结构化输出不成立：vLLM 对这些行采样时用的屏蔽表本身就是错的。
- **为什么一次交一条时没事。** 只有一条请求时，它一拿到 token 这一步就结束，不会提前开下一个 token。所以第一遍（一次交一条）六组全过，是因为没有考到。10 条一起交才考到。
- **改法。** 带结构化输出的请求在补位模式下不提前开 token，和带温度采样的请求一样每步完成一个（[loop_state.py](looped_vllm_plugin/loop_state.py) 的 `add_request`）。这类请求用不上补位，别的请求不受影响。
- 分块式和流水式自投机没有这个问题：分块式的草稿是交给 vLLM 调度器的，调度器会按语法核对草稿再算每一行的屏蔽表；流水式每步只交一个 token。

**`chain` 模式也补了一遍**（乙 9 原来没列它）：10 条一起交，`chain`（$K=27$，异步调度关着）对不开投机的输出，惩罚项 640 / 640，结构化输出 640 / 640。`chain` 的草稿和分块式一样是交给调度器的，调度器会按语法核对。

**补位配惩罚项时白算了多少。** 提前开的 token 是按没加惩罚的分数选的，vLLM 加了惩罚以后可能选别的，那次提前开的就白算。10 条一起交、阈值 0.5 时，补位算了 36,036 个“token × 轮”，不补位是 35,816 个，多 0.6%（分母 35,816）。

输出在 [tests/pen_so/](tests/pen_so/)（含改之前的那一份），`python tests/pen_so/compare_all.py` 不用 GPU 就能把上表重算一遍。重跑其中一组：

```bash
env $G VLLM_KV_CACHE_LAYOUT=LBHNC LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_batched_tokens": 2048, "sampling": {"structured_outputs": {"regex": "([A-Z][a-z]+ ){80,160}"}}, "speculative_config": {"method": "loop_self", "num_speculative_tokens": 4, "speculator_options": {"mode": "refill"}}}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
```

## 前缀缓存遇上提前退出：第二轮对话的输出随缓存命中而变（2026-12-14 凌晨）

**这一节说的是一个要知道的行为，不是修了什么。** vLLM 的前缀缓存默认是开的。它把每个写满的 KV 块都放进缓存，一条请求 decode 时写满的块也算。下一条请求的 prompt 如果是“上一条的 prompt 加上一条的输出”（多轮对话的第二轮就是这样），这些块会被直接拿来用。开了提前退出以后，这些块里的 token 是在各自的退出轮数停下的（后面几轮存的是退出那一轮的 K/V）；而同样的 token 如果当成 prompt 现算，每个都要算满 4 轮。两种 KV 不一样。12/13 的“还没做的”里把这一条写成了推断，这里测了：**成立，第二轮的输出会随“这些块是从缓存取的还是现算的”而变。**

**做法。** [tests/check_prefix_cache_decode.py](tests/check_prefix_cache_decode.py)：同一个引擎开着前缀缓存，一次交一条；第一轮每条 prompt 生成 128 个 token，第二轮交“prompt 加第一轮的输出”，生成 64 个。另一个引擎关着前缀缓存做同样两轮。比两个引擎第二轮的输出。Ouro-1.4B，bfloat16，FlashAttention 2，`prompts_ouro_long.json` 的 10 条，批不变模式，所以不同就不是舍入。

第二轮的 prompt 一共 9,731 个 token，开着缓存的引擎里有 9,536 个是从缓存取的；其中 1,085 个是第一轮生成的 token（第一轮一共生成 1,280 个，其余的落在没写满的块里）。

| 设置 | 第一轮两个引擎逐位相同 | 第二轮 token 相同的 prompt | 第二轮逐位相同的 prompt | 第二轮到第一个不同 token 为止相同的 token | 在那之前首选 log 概率差最大 |
|---|---|---|---|---|---|
| 只开轮数控制，不退出（对照） | 10 / 10 | 10 / 10 | 10 / 10 | 640 / 640 | 0 |
| 只开轮数控制，阈值 0.5、最少 2 轮 | 10 / 10 | 8 / 10 | 0 / 10 | 554 / 640 | 0.12 |
| 只开轮数控制，阈值 0.2、最少 1 轮 | 10 / 10 | 4 / 10 | 0 / 10 | 306 / 640 | 1.2 |
| 按轮执行加按轮图，阈值 0.5 | 10 / 10 | 8 / 10 | 0 / 10 | 554 / 640 | 0.12 |

- **不退出时缓存不改输出**（对照行）：decode 写的块和现算的块逐位相同。所以差别来自提前退出，不是前缀缓存本身。
- **开了提前退出，10 条 prompt 的第二轮没有一条逐位相同**；退出越早差得越多（阈值 0.2 时 10 条里 6 条的 token 也变了）。按轮执行和只开轮数控制的结果一样（这两条路径本来就逐位相同）。
- **哪一种算“对”，没有标准答案。** 从缓存取的 KV 就是第一轮后面的 token 当时读到的那一份，现算的是“把历史当 prompt、全部算满轮数”的那一份；公开的 looped 引擎怎么处理这种情况没有查到。能确定的只有：开着前缀缓存时，带提前退出的多轮对话，输出取决于缓存里还留着哪些块（块被挤掉以后就变成现算）。
- **12/14 定：这个行为可以接受，引擎不改。** 缓存还在，就用第一轮提前退出时留下的 KV；缓存被挤掉了，就按满轮数重算。两种结果都算数。
- **某次实验需要结果不随缓存变时怎么办。** 最简单的是关前缀缓存（`enable_prefix_caching=False`），或者给每条请求不同的 `cache_salt`（vLLM 自带的参数，不同 salt 的请求不共用缓存）。这两种办法连 prompt 的缓存也一起关掉了。只把“decode 写的块”挡在缓存外面，vLLM 没有现成的开关，要另想办法，没有做。
- 没测的：`shared`、`folded` 布局下的同一情况；Huginn。

输出在 [tests/prefix_cache/two_turns/](tests/prefix_cache/two_turns/)，`python tests/prefix_cache/two_turns/compare_all.py` 重算上表。重跑：

```bash
env $G VLLM_BATCH_INVARIANT=1 TRITON_CACHE_DIR=<新目录> ./run035.sh tests/check_prefix_cache_decode.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json bfloat16 8192 '{"loop_control": true}' \
  '{"enforce_eager": true, "async_scheduling": true, "kv_cache_memory_bytes": 8589934592, "max_num_batched_tokens": 2048}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
```

## TP 开着 DBO 时的轮数控制（2026-12-13 夜）

**为什么有这一节。** vLLM 0.35.0 的 DBO（`enable_dbo`）是 TP 这一侧最强的对照：把一步的 token 切成两半（两个微批），一半做跨卡合并时另一半在算。原样模型开 DBO 已经验过（“多卡在 0.35.0 上的验收”一节）。但对照臂如果还要带提前退出，就得同时开着轮数控制，这个组合没有跑过。

**改之前：第一个被切开的步就报错，引擎退出。** 报的是 `RuntimeError: The size of tensor a (256) must match the size of tensor b (128)`。原因：vLLM 给每个微批各调一次模型，只把它认识的逐 token 输入（token id、位置、embedding）切成两半；插件的 `loop_ctl`（每个 token 一行退出设置）不在其中，每个微批拿到的仍是整步的 `loop_ctl`，行数对不上。好在这是报错，不是悄悄算错。

**改了什么。**

- 模型的 forward 里，开着 DBO 时用 vLLM 提供的 `dbo_current_ubatch_token_offset()`（当前微批在整步里的起始行）取自己那一段 `loop_ctl`（[ouro.py](looped_vllm_plugin/ouro.py) 和 [huginn.py](looped_vllm_plugin/huginn.py) 的 `forward`）。没被切开的步，这个函数返回 0，取到的就是整步。
- 记退出轮数时（`LOOPED_EXIT_TRACE`），两个微批各自把自己那几行写进同一个缓冲区，不再互相覆盖。
- **按轮执行（`loop_compact`）不能和 DBO 同开，起引擎时报错**（`loop_compact cannot be combined with enable_dbo or ubatch_size > 1`）。按轮执行是一次调用里自己循环着跑完整步的，和“一步两次调用”对不上。所以开着 DBO 时能用的只有“轮数控制”这一层：输出按退出规则取，但每个 token 仍然把全部轮算完，不省计算。

**验收。** Ouro-1.4B，TP=2（两张卡），float32，Triton 点积用 IEEE float32，异步调度开着，`prompts_ouro_long.json` 的 10 条 prompt 一起交，各 64 个 token。参照是同样设置、不开 DBO 的 TP=2。退出设置用“四种设置按 prompt 轮流”：第二个微批如果取错了行，拿到的是别的请求的设置，退出轮数会对不上（不开 DBO 时，这种设置和“全部阈值 0.5”相比，10 条 prompt 里 7 条的 token 不同，所以取错行在 token 上也看得出来）。

| 设置 | 相同的 token | 退出轮数相同 | 首选 log 概率差最大 |
|---|---|---|---|
| DBO，两个阈值都调到 2（凡是有 2 个以上 token 的步都切），不编译 | 640 / 640 | 640 / 640 | 1.7e-5 |
| 同上，但 10 条请求都用同一种退出设置（阈值 0.5、最少 2 轮），对同设置不开 DBO 的 TP=2 | 640 / 640 | 640 / 640 | 7.6e-6 |
| DBO，默认阈值（只有 prefill 的步被切），不编译 | 640 / 640 | 640 / 640 | 1.0e-5 |
| DBO，每步都切，编译加 CUDA Graph（vLLM 的默认模式），对同模式不开 DBO 的 TP=2 | 640 / 640 | 这个模式记不下 | 8.6e-6 |
| `loop_compact` 加 DBO | 起引擎时报上面那条错 | | |

- 步确实被切了：开着探针（`LOOPED_DBO_PROBE=1`）的日志里，每步都切的两组有 `[5, 5]`（10 行的 decode 步切成两半，第 16、32、64 个被切的步都是），默认阈值那组只有 `[128, 128]` 和 `[1024, 1024]`（prefill 的步）。同一种退出设置的那组里还有 `[2, 3]`（5 行的步切成 2 行和 3 行）。
- 编译模式那一行说明取行的办法在 CUDA Graph 下也对：vLLM 给每种批大小录的整步图里，两个微批的起始行是录图时定死的，重放时切法相同。
- **Huginn 的这段代码没有被运行过。** Huginn 做不了 TP=2（55 个注意力头），而 vLLM 0.35.0 的微批在这台机器上只有纯 TP 时能开：12/14 凌晨试过在单卡上给 Huginn 开 DBO，起引擎时被 vLLM 拒绝，报的是不是纯 TP 时微批要 `deepep_low_latency` 等几种专家间通信的后端（这台机器没装；MoE 的 EP 开 DBO 也是这条报错）。Huginn 的 forward 里取行的代码和 Ouro 的是同样几行，Ouro 的在 TP=2 上验过。
- 没验的：`ubatch_size` 大于 1 的另一种切法（走的是同一段代码，没单独跑）；TP=4。

输出在 [tests/dbo_loop/](tests/dbo_loop/)（含改之前的报错和探针的日志行），`python tests/dbo_loop/compare_all.py` 重算上表。重跑（`$G` 里放两张卡）：

```bash
env $G LOOPED_DBO_PROBE=1 LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/Ouro-1.4B tests/prompts_ouro_long.json out.json float32 8192 '{"loop_control": true}' \
  '{"enforce_eager": true, "async_scheduling": true, "tensor_parallel_size": 2, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 8589934592, "enable_dbo": true, "dbo_decode_token_threshold": 2, "dbo_prefill_token_threshold": 2}' \
  '[{"exit_threshold": 0.2, "min_loops": 1}, {"max_loops": 3}, {}, {"exit_threshold": 0.5, "min_loops": 2}]'
```

## Ouro-2.6B：TP、PP 和 looped 功能（2026-12-13 夜）

**为什么有这一节。** Ouro-2.6B（48 层，比 1.4B 多一倍）以前在 0.35.0 上只验过单卡对 HF。多卡部署和 looped 功能的验收全是在 Ouro-1.4B 上做的。两个模型用的是同一个类（[ouro.py](looped_vllm_plugin/ouro.py)），差别只在层数和宽度，所以这里不是重新验一遍全部设置，而是每类功能挑一两组确认换了大小以后没有出问题。

**设置。** float32，Triton 点积用 IEEE float32，不编译，异步调度开着。`tests/prompts_ouro.json` 的 8 条短 prompt 一起交，每条 64 个 token，共 512 个。

**结果。** 表里“相同的 token”是 8 条 prompt 各自在第一次出现不同 token 之前相同的个数之和，分母 512。

| 比较 | 相同的 token | 退出轮数相同 | 首选 log 概率差的最大绝对值 |
|---|---|---|---|
| 单卡，对 HF | 512 / 512 | — | 7.4e-6 |
| TP=2（两张卡），对 HF | 512 / 512 | — | 7.5e-6 |
| PP=2（两张卡，`OuroPPForCausalLM`），对 HF | 512 / 512 | — | 5.8e-6 |
| 按轮录 CUDA 图，阈值 0.5，对“只开轮数控制” | 512 / 512 | 512 / 512 | 7.2e-6 |
| `folded` 布局加按轮图，阈值 0.5，对“只开轮数控制” | 512 / 512 | 512 / 512 | 5.2e-6 |
| 补位，阈值 0.5，对“只开轮数控制” | 512 / 512 | 512 / 512 | 1.2e-5 |
| `folded` 布局加按轮图，不设退出，对单卡 | 512 / 512 | — | 0（逐位相同） |
| 分块式自投机 $K=4$、起草 2 轮，对单卡 | 512 / 512 | — | 1.3e-5 |

- **looped 功能这几行没有别的引擎当参照。** vllm-rlt 没在这个模型上跑过，比的是插件自己“只开轮数控制、不按轮执行”的输出（那条路径每个 token 仍然把 4 轮都算了，只是按规则取某一轮当输出）。它和原引擎的一致性是在 1.4B 上验的。
- PP=2 那一组跑了两遍：第一遍（12/13 22:15）跑的时候，两张卡里的一张上出现过别的用户的进程（10 秒一次的采样里出现 1 次），第二遍（12/14 00:05）两张卡上只有自己的进程。两遍的 token 完全相同（8 条 prompt 的 512 个），对 HF 的首选 log 概率差最大分别是 6.9e-6 和 5.8e-6。仓库里留的是第二遍。
- 没跑的：TP=2 加 DBO、独立副本、PD 往返、前缀缓存、流水式自投机、`chain`、跨轮次分块 prefill、请求被抢占。

输出在 [tests/ouro26/](tests/ouro26/)，`python tests/ouro26/compare_all.py` 不用 GPU 就能把上表重算一遍。重跑其中一组（`$G` 里放卡号，`$M` 是权重目录）：

```bash
env $G LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> VLLM_KV_CACHE_LAYOUT=LBHNC ./run035.sh tests/gen_vllm.py \
  $M/Ouro-2.6B tests/prompts_ouro.json out.json float32 4096 \
  '{"loop_control": true, "loop_compact": true, "loop_graphs": true, "loop_kv_layout": "folded"}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 17179869184}' \
  '{"exit_threshold": 0.5, "min_loops": 2}'
```

## Huginn：非默认的最少轮数、整条请求只跑几轮（2026-12-14 凌晨）

**为什么有这一节。** Huginn 上两个每条请求的设置以前没有验过：`min_loops`（最早从第几轮起允许退出）只跑过默认值；`loops`（整条请求每个 token 只跑几轮）在总表里一直写的是“没做”。两项都对 HF 官方实现比。

### 非默认的最少轮数

HF 一侧是 `generate_with_adaptive_compute(min_steps=m)`。

**先说对应关系：HF 的 `min_steps=m` 等于插件的 `min_loops=m+2`，不是 `m+1`。** 第一次按 `m+1` 跑，对不上（下表第二行）。读 HF 的代码（`raven_modeling_minimal.py`）得到的原因：HF 在前 $m$ 轮不调用判据，第 $m+1$ 轮才第一次调用；而判据里“上一轮的状态”是判据自己存的一份，只在被调用时更新，所以第一次调用时它还是初始状态（全零），相对变化等于 1，过不了阈值。最早能退出的是第 $m+2$ 轮。插件的 `min_loops` 指的就是最早能退出的那一轮，所以要填 $m+2$。默认值也符合这个关系：HF 默认 $m=0$，最早第 2 轮退出；插件默认 `min_loops=1`，第 1 轮的相对变化同样是对全零初始状态算的，等于 1，最早也是第 2 轮。这是测试脚本里对应关系写错了，插件没有改。

**结果。** Huginn-0125，float32，Triton 点积用 IEEE float32，全零初始状态，`prompts_huginn.json`（8 条，一次交一条，各 64 个 token）。HF 遇到停止符会停，所以只比到 HF 给出的长度（分母 475 或 467）。

| 阈值 | HF | 插件 | 相同的 token | 这些位置里退出轮数相同 | 正好在最早那一轮退出的 token（HF / 插件） |
|---|---|---|---|---|---|
| 0.03 | `min_steps=15`（最早第 17 轮） | `min_loops=17` | 475 / 475 | 475 / 475 | 138 / 138 |
| 0.03 | 同上 | `min_loops=16`（少填一轮，当对照） | 439 / 475 | 354 / 439 | 138 / 70 |
| 0.03 | `min_steps=7` | `min_loops=8` | 475 / 475 | 474 / 475 | 0 / 0 |
| 0.1 | `min_steps=7`（最早第 9 轮） | `min_loops=9` | 467 / 467 | 467 / 467 | 2 / 2 |
| 0.1 | 同上 | `min_loops=8` | 467 / 467 | 467 / 467 | 2 / 2 |

- **能区分 $m+1$ 和 $m+2$ 的只有前两行。** 阈值 0.03、$m=15$ 时，HF 的 475 个 token 里有 138 个正好在第 17 轮退出（它们本来想更早退出，被最少轮数挡住了）；插件填 17 时 token 和退出轮数全部相同，填 16 时有 85 个位置的退出轮数不同（439 个里），token 也在第 439 个之后分叉。
- 后三行没有区分力，只说明没有别的差别：阈值 0.03、$m=7$ 时 HF 最小的退出轮数是 13，最少轮数根本没有起作用；阈值 0.1、$m=7$ 时只有 2 个 token 在第 9 轮退出，而且没有 token 想在第 8 轮退出，所以填 8 填 9 结果一样。
- 按轮录图的版本（`loop_compact` 加 `loop_graphs`）和只开轮数控制的版本比：`min_loops=17`（阈值 0.03）和 `min_loops=9`（阈值 0.1）两组，token 和退出轮数都是 512 / 512。
- 没验的：别的 $m$ 值（有区分力的只有 $m=15$ 这一处，另加上面读代码的解释）；Loop-SGLang 的同名参数没有用非默认值比过。

输出在 [tests/huginn_min/](tests/huginn_min/)，`python tests/huginn_min/compare_all.py` 重算上表。重跑：

```bash
# HF 一侧，在装了 transformers 4.57 的环境里跑（最后一个参数是 min_steps）
env $G python tests/gen_hf_huginn_adaptive.py tests/prompts_huginn.json ref.json float32 0.03 15
# 插件一侧
env $G LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/huginn-0125 tests/prompts_huginn.json out.json float32 1024 '{"loop_control": true, "init_scale": 0.0}' \
  '{"enforce_eager": true, "async_scheduling": true, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 8589934592}' \
  '{"exit_threshold": 0.03, "min_loops": 17}'
```

### 整条请求只跑几轮

请求带 `{"loops": n}`：这条请求的每个 token（prompt 也算）只跑 $n$ 轮。处理这个设置的代码在 `LoopedModelState` 里，不分模型，所以 Huginn 上其实一直能用，只是从来没有跑过，总表里就写成了“没做”。这里补上验收。HF 一侧是每次 forward 都带 `num_steps=n`（`tests/gen_hf.py huginn ... '{"mean_recurrence": n}'`）。

设置同上（float32，全零初始状态，`prompts_huginn.json` 的 8 条一起交，各 64 个 token），关着前缀缓存（`loops` 小于满轮数的请求在开着前缀缓存时会被拒绝，原因见“前缀缓存”一小节）。

| 被测 | 参照 | 相同的 token | 首选 log 概率差最大 | 记下的退出轮数等于请求的轮数 |
|---|---|---|---|---|
| 只开轮数控制，每条请求 `loops` 8 | HF 8 轮 | 512 / 512 | 1.6e-5 | 512 / 512 |
| 只开轮数控制，每条请求 `loops` 16 | HF 16 轮 | 512 / 512 | 1.2e-5 | 512 / 512 |
| 按轮录图，`loops` 8 | HF 8 轮 | 512 / 512 | 1.6e-5 | 512 / 512 |
| 8 条请求轮流带 `loops` 8、`loops` 16、不带（满 32 轮），只开轮数控制 | 每条对自己那个轮数的 HF 输出 | 512 / 512 | 1.6e-5 | 512 / 512 |
| 同上，按轮录图 | 同上 | 512 / 512 | 1.6e-5 | 512 / 512 |
| 旁证：整个引擎按 8 轮的模型加载（`hf_overrides` 里 `mean_recurrence` 8），不开轮数控制 | HF 8 轮 | 512 / 512 | 1.6e-5 | 这种跑法不记 |

- 这个比较分得出轮数不对的情况：HF 的 8 轮和 16 轮输出，8 条 prompt 里没有一条 token 全同；16 轮和 32 轮只有 3 条全同。
- 第四、五行是不同轮数的请求在同一批里一起算，各算各的轮数，互不影响。
- 和 Ouro 一样，一条请求的 `loops` 不能和退出阈值、最少最多轮数同带（收到就报错）。

输出在 [tests/huginn_loops/](tests/huginn_loops/)，`python tests/huginn_loops/compare_all.py` 重算上表。重跑：

```bash
env $G python tests/gen_hf.py huginn tests/prompts_huginn.json ref_steps8.json float32 '{"mean_recurrence": 8}'    # HF 一侧，transformers 4.57 的环境
env $G LOOPED_EXIT_TRACE=trace.jsonl TRITON_F32_DEFAULT=ieee TRITON_CACHE_DIR=<新目录> ./run035.sh tests/gen_vllm.py \
  $M/huginn-0125 tests/prompts_huginn.json out.json float32 1024 '{"loop_control": true, "init_scale": 0.0}' \
  '{"enforce_eager": true, "async_scheduling": true, "enable_prefix_caching": false, "max_num_batched_tokens": 2048, "kv_cache_memory_bytes": 8589934592}' \
  '[{"loops": 8}, {"loops": 16}, {}]'
```

## vLLM 自带的功能在 Huginn、MoE-Ouro、Loopie 上：前缀缓存、PD 的 KV 往返、独立副本、DBO（2026-12-14 凌晨）

**为什么有这一节。** 前缀缓存、PD 的 KV 往返、独立副本以前只在 Ouro-1.4B 上验过。这几样都是 vLLM 自带的，模型这边要配合的只有一件事：每个（层，轮）是一个 KV 层，缓存和存取 KV 都得对全部 KV 层做对。Huginn 有 132 个 KV 层，MoE 两个模型多了选专家这一步，所以各跑一遍。做法和 Ouro 上一样（“vLLM 自带的其它功能在 looped 模型上”一节）。

**设置。** float32，Triton 点积用 IEEE float32，不编译，不开任何 looped 功能。MoE 两个模型带着调过的 kernel 配置（见上面 MoE 一节）。Huginn 用全零初始状态。

| | Huginn | MoE-Ouro | Loopie |
|---|---|---|---|
| **前缀缓存**：同一个引擎跑三遍（第一次；原样再来一遍；前半相同、后半不同），每条 prompt 的 token 都和不开缓存的引擎相同 | 4 / 4、4 / 4、4 / 4；第二遍 2,175 个 prompt token 里 1,984 个从缓存取，第三遍 896 个（KV 给 16 GiB 的那一次，见下） | 4 / 4、4 / 4、4 / 4；第二遍 3,217 个 prompt token 里 3,136 个从缓存取，第三遍 1,536 个 | 4 / 4、4 / 4、4 / 4；第二遍 3,221 个里 3,136 个，第三遍 1,536 个 |
| **PD 的 KV 往返**（vLLM 的测试连接器 `ExampleConnector`，一张卡，P 存、D 读）：D 的 token 对 P | 256 / 256，首选 log 概率差最大 6.6e-7 | 128 / 128，8.0e-6 | 128 / 128，2.6e-5 |
| 反向对照：把存下的 KV 全部换成 0，D 的 token 对 P | 2 / 256 | 4 条里 3 条从第 1 个 token 就不同；另一条 prompt 只有 6 个 token，不满一个块，本来就不经过存储 | 同左（5 个 token 的那条） |
| **独立副本**（两张卡各一个副本，`launch/serve_dp.sh`，用请求头把请求分别发给两个副本）：两个副本各自的输出对参照 | 对 HF：512 / 512、512 / 512，log 概率差最大 1.1e-5、1.7e-5 | 对单卡离线的输出：128 / 128、128 / 128，9.2e-6、7.5e-6 | 128 / 128、128 / 128，1.8e-5、1.8e-5 |
| 两个引擎各自完成的请求数：全部发给副本 0 之后；再全部发给副本 1 之后 | 8 和 0；8 和 8 | 4 和 0；4 和 4 | 4 和 0；4 和 4 |

- prompt：Huginn 的前缀缓存和 PD 用 4 条 300–750 token 的 prompt（把 `prompts_huginn.json` 的短 prompt 重复拼长，让它们跨过好几个 KV 块），独立副本用 `prompts_huginn.json` 的 8 条；MoE 两个模型用上面 MoE 一节那 4 条（6 个 token 到 3,000 个 token）。每条生成 64 个（Huginn）或 32 个（MoE）token。
- **Huginn 的 KV 很大，测这几项要把 KV 给够。** float32 下每个 token 的 KV 是 132 个 KV 层 × K 和 V 两份 × 5,280 维 × 4 字节 = 5.6 MB（Ouro-1.4B 是 96 个 KV 层 × 2 × 2,048 维 × 4 字节 = 1.5 MB）。PD 的测试连接器把 4 条 prompt 的整块存下来是 11 GB。前缀缓存第一次测时 KV 只给了 8 GiB，只放得下约 1,500 个 token：一次交一条时，前一条 prompt 的块被后一条挤掉了，三遍的输出都对，但第二遍报告的缓存 token 数是 0，等于没测到。给到 16 GiB 重跑，才是上表的数。
- PD 这一行验的是“KV 存下来、读回去，接着算出来的结果不变”，在一张卡上、用 vLLM 自带的测试连接器。真正两张卡之间搬 KV 的连接器要另装 `nixl`，没装，没验。
- **MoE 两个模型的 TP=2 开 DBO。** float32，4 条 prompt 一起交，DBO 的两个阈值都调到 2（凡是有 2 个以上 token 的步都切成两个微批；探针日志里有 `[2, 2]`、`[2, 3]` 的 decode 步，也有 `[1501, 1502]` 的 prefill 步）。对不开 DBO 的 TP=2：两个模型 4 条 prompt 的 32 个 token 都全部相同，首选 log 概率差最大 8.8e-6（MoE-Ouro）、1.9e-5（Loopie）；对单卡也是 4 条全同（8.8e-6、2.5e-5）。顺带一条：这次 4 条一起交的 TP=2，Loopie 那条 3,000 token 的 prompt 对单卡只差 8.5e-6，没有出现上面 MoE 一节里一次交一条时的 0.036。批的组成变了，舍入就变了，那个分数几乎并列的专家这次没有换，和那一节的解释一致。输出在 [tests/moe/f32/dbo/](tests/moe/f32/dbo/)，`python tests/moe/compare_dbo.py` 重算。
- **EP=2 开 DBO 在这台机器上起不来。** vLLM 0.35.0 起引擎时就拒绝，报的是：微批只支持 `deepep_low_latency`、`deepep_high_throughput`、`nixl_ep`、`mooncake_ep` 这几种专家间通信的后端，默认的 `allgather_reducescatter` 不行。这几种后端都要另装，这台机器上没有，所以这个组合没法验（报错原文在 `tests/moe/f32/dbo/ep2_dbo_error.txt`）。

输出在 [tests/others/](tests/others/)，`python tests/others/compare_all.py` 重算上表。

## Inkling 2 Mini：0.35.0 自带的类和 PP 插件（2026-12-13 夜）

**为什么有这一节。** vLLM 0.35.0 自带 Inkling 2 Mini 的模型类，但它不支持 PP（`Inkling2ForConditionalGeneration.__init__` 里断言 `pipeline_parallel_size == 1`）。11/29 在 vLLM 的 nightly（0.34.1rc1.dev346）上给它写过一个 PP 插件，在本仓库的 [plugins/inkling-pp-plugin/](../inkling-pp-plugin/)。这一节回答两件事：自带的类在 0.35.0 上的输出和 nightly 上一样不一样；那个插件到了 0.35.0 上还能不能用。

**结论。** 插件原样可用，代码没有改。五种跑法的输出全部逐位相同，每一种和 11/29 在 nightly 上存下的同一种跑法也逐位相同。

**设置。** 五条请求一条一条交：输入 25、512、3,023、16,000、16,000 个 token，输出 48、48、48、32、48 个。贪心，每个位置记前 5 名 log 概率；关异步调度、关前缀缓存、不建视觉塔，每步预算 2,048，`max_model_len` 40,960，精度用模型自带的设置。用法和 nightly 上一样：设环境变量 `INKLING_PP=1`，插件把原来的架构名指到 PP 版的类。

| 跑法 | 卡 | 和谁比 | 结果（token、所选 token 的 log 概率、前 5 名） |
|---|---|---|---|
| 自带的类，不编译 | 1 张 | 当参照 | — |
| 插件的类，PP=1，不编译 | 1 张 | 自带的类，不编译 | 5 条全部逐位相同 |
| 插件的类，PP=2，不编译 | 2 张 | 自带的类，不编译 | 5 条全部逐位相同 |
| 自带的类，编译加 CUDA Graph（vLLM 的默认模式） | 1 张 | 当参照 | — |
| 插件的类，PP=2，编译加 CUDA Graph | 2 张 | 自带的类，编译加 CUDA Graph | 5 条全部逐位相同 |

- **对 nightly。** 五种跑法各自和 11/29 在 nightly 上存下的同名结果比：5 条请求的 token 和所选 token 的 log 概率全部逐位相同。请求里两条长文本是从当时那个 nightly 环境的包说明文件拼出来的，那个环境不在了就拼不出同样的请求。
- **插件没有装进环境也能跑。** `tests/run_numcheck_035.sh` 在输出目录下放一个指向插件包的软链和一份手写的 `dist-info/entry_points.txt`，再把它放进 `PYTHONPATH`，vLLM 找插件时一样找得到。这次就是这样跑的，`vllm-0.35` 环境里没有装这个插件。
- 没验的：TP；PP 三段以上；looped 的功能（这个模型没有退出判据，轮数控制、按轮执行、自投机都没有接）。

结果在 `plugins/inkling-pp-plugin/tests/results_035/`（`compare.md` 是 0.35.0 内部的比较，`cross.md` 是对 nightly 的比较），11/29 的结果在同目录的 `results_nightly_1129/`。重跑（两张卡，约 6 分钟）：

```bash
../inkling-pp-plugin/tests/run_numcheck_035.sh <输出目录> <卡A,卡B>
```

## 最终回归：全部功能对原样路径逐位比，三种 attention 后端（2026-12-14 凌晨）

**为什么有这一节。** 12/13 夜改了插件的三个文件（`loop_state.py`、`ouro.py`、`huginn.py`），前面各节的验收是边改边做的，用的不是同一版代码。所以全部改完以后，用仓库里最后的代码，把“带功能的路径对原样路径”在三种 attention 后端上各跑一遍。这套回归跑了两遍：第一遍（12/14 00:28–00:48）之后又加了一处改动（跨轮次分块 prefill 可以和补位同开，02:03），所以用最后的代码又完整跑了一遍（02:12–02:32）。两遍 50 个输出文件的结果（token、前 5 名 log 概率、退出轮数）全部逐位相同；仓库里存的是第二遍。这也是第一次在 float32 的 Triton 后端上做逐位比较：以前 float32 的验收只到“token 相同、log 概率差 1e-5”。

**设置。** 批不变模式（见“FlashInfer 后端下的 looped 功能”一节的验收四）。Ouro-1.4B，`prompts_ouro_long.json` 的 10 条 prompt 一起交，各 64 个 token，不编译。比的是每个位置的 token、前 5 名 log 概率、退出轮数，分母 640 个位置。Triton 和 FlashAttention 2 的参照是“一次交一条、只开轮数控制”；FlashInfer 的参照是“10 条一起交、只开轮数控制”（它的 prefill 结果随同一步里有哪些 prompt 而变，参照要有同样的组成）。

| 被测（10 条一起交） | Triton，float32 | FlashAttention 2，bfloat16 | FlashInfer，bfloat16 |
|---|---|---|---|
| 原样模型，不开轮数控制 | 640 / 640 | 640 / 640 | 当参照 |
| 只开轮数控制，阈值 0.5 | 640 / 640 | 640 / 640 | 当参照 |
| 只开轮数控制，四种退出设置混着 | 640 / 640 | 640 / 640 | 当参照 |
| 按轮录图，阈值 0.5 | 640 / 640 | 640 / 640 | 640 / 640 |
| `folded` 加按轮图，四种设置混着 | 640 / 640 | 640 / 640 | 640 / 640 |
| 补位，阈值 0.5 | 640 / 640 | 640 / 640 | 640 / 640 |
| 分块式自投机 $K=4$、起草 2 轮 | 640 / 640 | 640 / 640 | 640 / 640 |
| 流水式自投机 $K=4$、起草 1 轮 | 640 / 640 | 640 / 640 | 640 / 640 |
| 跨轮次分块 prefill，每步 256 | 640 / 640 | 640 / 640 | 509 / 640（3 条 prompt 不同） |
| 分块式自投机，`max_num_seqs=2` | 640 / 640 | 640 / 640 | 576 / 640（1 条 prompt 不同） |
| `chain`，$K=27$ | 640 / 640 | 640 / 640 | 640 / 640 |

- **Triton（float32）和 FlashAttention 2（bfloat16）下 11 组全部逐位相同。** “一步里一条请求完成不止一个 token”在这些运行里确实发生了：补位 91–106 个“请求·步”，分块式自投机 141–144 个，`chain` 53–58 个。
- **FlashInfer 下 8 组里 6 组逐位相同，另两组和 12/13 夜第一次测的数字完全一样（509、576）。** 这两组的 prefill 组成和参照不同（一组每步只算 256 个 token，一组每次只进两条请求），不同的 prompt 正是 FlashInfer 的原样路径改变分块时也会变的那几条，原因和区分实验见“FlashInfer 后端下的 looped 功能”一节的验收四。
- **补位配 `shared` 布局**（FlashAttention 2，8 条短 prompt，用最后的代码重跑）：按轮图、补位阈值 0.5、补位四种设置混着、4 个槽位加停止符的两组，5 组全部逐位相同（512 / 512、512 / 512、512 / 512、200 / 200、200 / 200）。
- **Huginn**（FlashAttention 2，bfloat16，阈值 0.03，全零初始状态，`prompts_huginn.json` 的 8 条；参照里退出轮数从 6 到 32，平均 20.4）：8 条一起交只开轮数控制、8 条一起交按轮录图，对一次交一条都是 512 / 512 逐位相同。这是 Huginn 第一次做逐位比较。
- 每一遍 50 次运行，全部成功，跑的时候卡上没有出现别人的进程。
- 没包括的：TP=2（TP 把矩阵乘拆到两张卡上再求和，和单卡不会逐位相同，没有现成的逐位参照）；编译模式（按轮执行要求不编译）；MoE-Ouro、Loopie、Nanbeige（没有 looped 功能）。

输出在 [tests/final_reg/](tests/final_reg/)，`python tests/final_reg/compare_all.py` 重算上表。重跑的命令和“FlashInfer 后端下的 looped 功能”一节末尾相同：前面加 `VLLM_BATCH_INVARIANT=1` 和一个单独的 `TRITON_CACHE_DIR`；float32 那一列把精度换成 `float32`、加 `TRITON_F32_DEFAULT=ieee`，KV 给 16 GiB（`"kv_cache_memory_bytes": 17179869184`；8,192 的 `max_model_len` 在 float32 下要 12.0 GiB）；批不变模式下 float32 很慢，一次交一条的一组要 2.5 分钟。

## 按轮执行的定形步：退出的行不读历史 KV，和六种自投机（2026-12-17）

**这一节说什么。** 开 `loop_relay` 加 `loop_exit_mode=masked` 时，一次调用只算一轮，所有行一起算，行数固定，所以能整步重放 CUDA 图，主机也不用等 GPU。代价是已经退出的行还留在 batch 里。这一节写两件事：退出的行怎么做到不读历史 KV；在这种步上能用的几种自投机。

代码在 [relay_rounds.py](looped_vllm_plugin/relay_rounds.py)（一步怎么走）、[wave.py](looped_vllm_plugin/wave.py)（流水式）、[flight.py](looped_vllm_plugin/flight.py)（筛选、PackLoop、抄上文、两个候选）、[coread.py](looped_vllm_plugin/coread.py)（共读组）、[step_log.py](looped_vllm_plugin/step_log.py)（每步的遍数、行数、读了几份历史，`llm.collective_rpc("looped_log")` 取）。

### 退出的行不读历史 KV（默认开）

行数固定时，一行退出以后输出不再更新、也不写 KV，但 attention 照样把它那一轮的历史 KV 从显存读一遍。现在在图里按 GPU 上的退出标志把这一行的历史长度改成 1 个 token，形状不变，主机不用读回标志。

- **输出不变。** 批不变模式下，开和关逐 token、逐个 log 概率相同。
- **省多少**（Ouro-1.4B，RTX 6000 Ada，阈值 0.5，最少 2 轮，流水式 $T_d=2$）：和让退出的行照读相比，一遍少花的时间，8 条 × 2,048 是 14%，3 条 × 16,000 是 20%，1 条 × 512 是 1%。照读时，开着提前退出和不开一样慢。
- **关掉**：`hf_overrides={"loop_skip_exited_kv": false}`。12/17 以前的默认就是关。
- **和“挪走退出的行”（`loop_shrink_rows`）的关系**：挪行要主机先等 GPU 算完再读标志。两个可以同开，结果见下表。

流水式 $T_d=2$，一遍的毫秒数（这个仓库的代码，GPU 7，12/17）：

| | 16 × 512 | 32 × 512 | 48 × 512 | 16 × 2,048 | 8 × 4,096 |
|---|---|---|---|---|---|
| 只挪行（`loop_shrink_rows=16`，12/17 以前的用法） | 7.70 | 11.07 | 14.61 | 15.98 | 18.42 |
| 挪行，退出的行也不读 | 7.65 | 11.03 | 14.51 | 15.94 | 15.20 |
| **只是不读（现在的默认）** | 7.48 | 10.85 | 14.42 | 15.64 | 15.20 |

### 六种自投机

`speculative_config={"method": "loop_self", "num_speculative_tokens": K, "speculator_options": {...}}`，都要 `loop_relay`、`loop_kv_layout=folded`、`loop_exit_mode=masked` 和 `VLLM_KV_CACHE_LAYOUT=LBHNC`：

| 做法 | `speculator_options` | `num_speculative_tokens` |
|---|---|---|
| 分块式 | `{"draft_loops": 1}`，可加 `"coread": true` | 一段的草稿数 |
| 流水式 | `{"mode": "wave", "draft_loops": d}` | `4 / d - 1` |
| 筛选 | `{"mode": "screen", "draft_loops": 1, "margin": 0.125}` | 3 |
| PackLoop | `{"mode": "pack", "draft_loops": 1, "block": Q, "least": 1, "margin": 0.125, "copies": k, "coread": true}` | `2Q - 1` |
| 抄上文 | `{"mode": "copy", "draft_loops": 1, "copies": k}`，可加 `"coread": true` | `4(k + 1) - 1` |
| 两个候选 | `{"mode": "two", "draft_loops": 1}`，另要环境变量 `LOOPED_SCRATCH_BLOCKS` 不小于 `4 × max_num_seqs`，和 `enable_extensible_kv_cache=False` | 3 |

- **单卡上总体最快的是 PackLoop，`block=4`、`copies=1`、`coread=true`。** 六类文本、23 种请求数和历史长度的组合上都比流水式 $T_d=2$ 快。完整对比在研究笔记 `自投机-papers/selfspec-comparison-results.md`，不在这个仓库。
- **`coread`（共读组）**：同一条请求、同一轮的几行作为一条序列交给 attention，只读一次历史。一组 4 行以内时，分开交的重复读本来就由 L2 cache 供应，差别很小；请求多时快几个百分点，只有一条很长的请求时反而慢。
- **FlashInfer 0.7.6 的一个错误**：一条序列有多个 query、历史又被切成几段时，只要有一段整个落在真实历史之后，结果就是错的。共读组因此不切历史。最小复现是 [flashinfer_split_history.py](tests/selfspec_modes/flashinfer_split_history.py)。
- 只有贪心、不带结构化输出的请求会自己往下起草，其余请求每步一个 token。
- 几个实例按轮接力长请求时（`LOOPED_COOP=rounds`），短请求只和分块式、流水式一起验过，`flight.py` 的四种没有验。

### 验收

```bash
# 参照和几种做法（FlashAttention 2，批不变模式，10 条 prompt 共 640 个 token），再逐位比
tests/selfspec_modes/run.sh <卡号> <输出目录> none wave2 wave2_keep block4d1 screen0.125 pack4csk1 copy2 two
tests/selfspec_modes/check.py <输出目录> none wave2 wave2_keep block4d1 screen0.125 pack4csk1 copy2 two
# 加 _mix 是四种退出设置混合，_fis 是 FlashInfer 批不变模式，_full 是不提前退出；名字的写法见 config.py
```

**12/17 的结果**（这个提交的代码，Ouro-1.4B）：

| 比什么 | 结果 |
|---|---|
| 单卡，FlashAttention 2 批不变模式：不投机、流水式、分块式、筛选、PackLoop、抄上文、两个候选，退出的行不读 / 照读 / 加挪行，对不投机的参照 | 10 组全部 640 / 640 个 token、退出轮数、前 5 名 log 概率逐位相同；四种退出设置混合的 2 组也是 |
| 单卡，FlashInfer（不开批不变，一次一条） | 只在前两名 log 概率相差不超过 0.12 的位置分叉，和不投机的批组成不同时一样 |
| 两个实例按轮接力长请求（`LOOPED_COOP=rounds`，GPU 6、7，批不变模式），输出回本卡和跨卡接力两种 | 8 组对独立引擎全部逐位相同：长请求 128 / 128，短请求 512 / 512；两个负对照的输出都变了 |
| TP=2（批不变模式），流水式，两种退出设置 | 和 12/15 还照读历史时的输出逐位相同，640 / 640 |

## 计时脚本

`bench/` 下的脚本是为 0.34.0 写的，说明见各脚本开头的注释。0.35.0 上只冒烟跑过 `bench_decode.py`（2026-12-12，Ouro-1.4B，4 轮，bfloat16，GPU 7，不锁频）：7 个配置都跑通，每步时间 14.3 ms（1 条请求、300 个 token 的 prompt）到 47.5 ms（12 条、3,000 个 token），功耗 287–300 W，贴着 300 W 的上限；结果在 `bench/smoke_035/bench_decode_ouro4.jsonl`（12/13 补进仓库）。`profile_step.py`、`fit.py`、`exit_upper_bound.py` 在 0.35.0 上没跑过。`bench_decode.py` 往结果文件里**追加**，重跑同一个配置前先把旧文件挪走。`CUDA_DEVICE_ORDER=PCI_BUS_ID` 不能省：脚本用 `CUDA_VISIBLE_DEVICES` 的数字去查 NVML，只有按总线编号时两边的卡号才保证一致。
