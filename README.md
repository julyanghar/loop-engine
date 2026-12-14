# loop-engine

在 vLLM 上服务 looped transformer（同一组层反复执行多轮的语言模型，如 Ouro、Huginn）的引擎。

依赖固定版本的 **vLLM 0.35.0**。本仓库是装在 vLLM 上面的包，不是 vLLM 的 fork，不修改 vLLM 的文件。

## 两个分支

| 分支 | 内容 | 用途 |
|---|---|---|
| `baseline` | 移植版：原样的 vLLM 加模型插件，再把公开 looped 引擎（loop-sglang、vllm-rlt 等）已有的功能搬进来 | 对照 |
| `main` | 优化版：`baseline` 的全部，加我们自己提出的部分（多卡之间按轮调度等） | 我们的系统 |

规则：对移植版的修改只提交到 `baseline`，再合并进 `main`，不反过来。这样两个分支的差就是我们加的代码。

## 现在的状态

`main` 现在只比 `baseline` 多一个目录：优化版动手前的小测试（`plugins/looped-vllm-plugin/tests/coop_probe/`，12/13 跑完，记录在它的 README 里）。优化版的正式代码还没有开始。

| 目录 | 内容 | 在 0.35.0 上的状态 |
|---|---|---|
| `plugins/looped-vllm-plugin/` | Ouro、Huginn、MoE-Ouro、Loopie 的模型实现，Ouro 和 Huginn 的流水并行（PP）版本；公开 looped 引擎的功能（`loop_state.py`：轮数控制、按轮执行、补位、跨轮次分块 prefill；`self_spec.py`：自投机）；和 HF、原引擎逐 token 比的测试；decode 计时脚本 | 已搬到 0.35.0。Ouro 和 Huginn 单卡 float32 下和 HF 逐 token 相同（各 512 / 512）。Ouro 的 TP=2、TP=2 开 DBO、PP=2 在 float32 下也和 HF 逐 token 相同（各 640 / 640）。Huginn 的 TP 在两张卡上做不了（55 个注意力头）；Huginn 的 PP、MoE-Ouro 和 Loopie 的两卡、计时脚本见第六批末尾。公开 looped 引擎的第一批功能已搬进来并和原引擎比过：每个 token 提前退出（Ouro 的 gate、训练过的 lookahead 头、晚一轮生效、Huginn 的相对变化判据）、每条请求自己的轮数、按记录回放、所有轮共用一份 KV。第二批：按轮执行（已经退出的 token 后面几轮不再算），对应两个参照引擎不补位的模式，decode 步每一轮用一张 CUDA Graph，输出和不按轮执行时逐个相同，TP=2 也验过；为补位准备的 KV 放法 `folded`（每层一个 KV 模块，第几轮折进块号）已做并验过。第三批：自投机的分块式（前几轮起草、剩下的轮验证），注册成 vLLM 的一种投机解码方法，token、每步交的 token 数、被接受的草稿数都和 vllm-rlt 相同；流水式也已做（单条请求时和 vllm-rlt 逐步相同，几条一起跑时没有收益）。第四批：补位（退出的请求不等别人，马上开始下一个 token），输出和不补位时逐个相同，收益不大（每个 token 的时间是不补位的 0.90–1.01 倍）。第五批：跨轮次分块 prefill（vllm-rlt 的 WCPB：一个 prompt 分块每步只算一轮，几个分块的不同轮合在一次调用里），输出和 vllm-rlt 逐个相同，TP=2 也验过；只有 prefill、分块小（每步 16–128 个 token）时把 prefill 时间降到不开的 0.29–0.33 倍，分块到 512 个 token 就没有区别，同时有 decode 请求时收益小（0.53–0.97 倍）而且仍比 vLLM 原样慢。第六批（12/12 下午到晚上）：其余几种自投机里，WaveFront 就是流水式（补了提前退出，改成一拍一轮），CopyLoop 做成了 `chain` 模式，LoopCache 的方法 1 做成了流水式的改稿选项，token 都和不开投机时逐个相同；LoopSpec 的第二读出、LoopCache 的方法 2 和 3、Late Entry 没做；这几个原实现都没有跑（执行新下载的代码被权限检查拒绝），所以只验了输出不变。另外补了分块式自投机的按温度起草、CDB 论文引擎的 `preloop` 退出头和 `first_then_shared` KV 布局，以及 vLLM 自带功能（异步调度、FP8 KV、前缀缓存、Ouro-2.6B、MoE-Ouro 和 Loopie 的单卡和两卡）在 looped 模型上的验收，计时脚本 `bench_decode.py` 在 0.35.0 上冒烟跑通。12/12 晚又补了 PD 分离的 KV 往返（vLLM 自带的测试连接器，一张卡上先 P 后 D，原样模型和 `per_loop` 布局下和不分离时逐个相同，`folded` 布局不兼容；真正两张卡的 PD 要另装 `nixl`）、Huginn 的流水并行（新写 `HuginnPPForCausalLM`，两段放在同一张卡上验，一次交一条时和单段逐位相同）和独立副本（`vllm serve --data-parallel-size 2`，对单卡服务 640 / 640）。第七批（12/13）：vLLM 默认开着的异步调度下，12 组 looped 设置的 token、退出轮数、每步交的 token 数都和关着时相同（`chain` 模式仍要求关着）。请求被抢占、按优先级调度、中途被取消都验过：抢占 47 组设置（其中 2 组没有请求被抢占），取消 8 组。修了一处错：按记录回放退出轮数的请求被抢占恢复后，回放位置从头数起。vLLM 抢占时丢掉请求的 KV，恢复时把已生成的 token 当 prompt 按满轮数重算，所以开了提前退出的请求恢复以后的输出会和不被抢占时不同，恢复之前交出的 token 不变；vllm-rlt 那种“抢占时把状态存到 CPU”没做。两处原来被悄悄忽略的配置现在起引擎就报错：`OuroPPForCausalLM` 配轮数控制、按轮执行或别的 KV 布局，流水式、补位、`chain` 模式配按温度起草。第八批（12/13 晚到 12/14 凌晨）：looped 功能经 `vllm serve` 验过（11 种设置，token 和退出轮数各 640 / 640）；PP 三段、四段和 TP=4 对 HF 相同，查出 PP 三段以上必须开着异步调度（关着时单条请求的输出是错的，已加启动检查）；Huginn 的 PP=2 上了两张卡；Nanbeige4.2-3B 单卡和 TP=2 对 HF 512 / 512（PP 起不来）；五种部署的启动脚本（`launch/`）和“模型 × 功能”总表。夜里：looped 功能在 FlashInfer 后端下原来跑不了（按轮图非法访存、`folded` 布局起不来），修了两处，现在能用。验收换了一个更严的办法：vLLM 的批不变模式下，带功能的路径和原样路径逐位比（token、前 5 名 log 概率、退出轮数）。全部 looped 功能在 Triton（float32）和 FlashAttention 2（bfloat16）下 11 种设置逐位相同；FlashInfer 下 8 种里 6 种逐位相同，另两种的差别来自 FlashInfer 自己的 prefill 随分块变。又查出并修了三处：带结构化输出的请求开着补位、几条请求一起跑时输出会变；TP 开 DBO 时带轮数控制，第一个被切开的步就报错；补位配 `shared` 布局时带 prompt 的步算错。新放开两个组合：补位配 `shared` 布局；跨轮次分块 prefill 和补位同开。补的验收：Ouro-2.6B 的多卡和 looped 功能；MoE 两个模型 float32 下的 TP、EP、PP 和 TP 开 DBO；Huginn、MoE 两个模型上的前缀缓存、PD 的 KV 往返、独立副本；带惩罚项的请求；请求中途停止和槽位复用；Huginn 非默认的最少轮数、整条请求只跑几轮。三件要知道的行为：开着前缀缓存和提前退出时，多轮对话第二轮的输出随缓存命中而变；MoE 模型多卡对单卡的 log 概率可以因为一个 token 换了一个专家差到 0.036；`shared` 布局会把舍入放大，这种布局下要用批不变模式逐位验。细节见[插件的 README](plugins/looped-vllm-plugin/README.md) |
| `plugins/inkling-pp-plugin/` | 给 Inkling 2 Mini 加 PP 支持 | 12/13 夜在 0.35.0 上验了，原样可用，代码没有改。插件原来是为 0.34.1rc1.dev346（nightly）写的。0.35.0 自带的 Inkling 类仍然不支持 PP（读源码：`Inkling2ForConditionalGeneration.__init__` 里断言 `pipeline_parallel_size == 1`），所以 PP 还要用这个插件（`INKLING_PP=1`）。验收：自带的类单卡、插件的 PP=1 和 PP=2，不编译和编译各一组，五种跑法逐位相同，和 11/29 在 nightly 上存下的同名结果也逐位相同。结果在 `plugins/inkling-pp-plugin/tests/results_035/`，说明在[插件的 README](plugins/looped-vllm-plugin/README.md)“Inkling 2 Mini”一节 |

环境：Python 3.12，`uv pip install vllm==0.35.0 --torch-backend=auto`，再以可编辑方式装上面的插件。

## 接下来

移植版计划的 8 步里，第 1–5 步的主体已做完，第 6 步做了一部分，第 7 步还没开始，第 8 步只做完了动手前的小测试。逐项的剩余清单在引擎方案文档（不在本仓库）的 10.8 节。要点：

1. 不用新资源就能做的，大部分已做（见上表第七、第八批）。还剩：Huginn 的 `shared`、`folded` 布局和以 `folded` 为前提的补位、自投机；跨轮次分块 prefill 配其余自投机模式；每个 token 的退出轮数随结果返回（要定走哪条通道）。只影响速度的几项（流水式自投机一步交多个 token、带 prompt 分块的步不走图等）建议这一阶段不做。
2. 等决定或资源的：第 7 步三种 KV 压缩（都有损，验收标准没定）；跑五个自投机原实现和 CDB 论文引擎当参照（执行下载来的代码要放行）；两张卡的 PD 要装 `nixl`；Dory、Late Entry 的权重；抢占时要不要把请求状态存到 CPU（存了以后，开了提前退出的请求输出不受抢占影响）。
3. 第 8 步：从 `baseline` 继续做 `main`（优化版）。结构设计已写（不在本仓库）；动手前的三个小测试 12/13 跑完，都达到了事先写下的判据，只有“关掉一个单元不到 1 秒”一条没达到（脚本、结果和记录在 `main` 分支的 `plugins/looped-vllm-plugin/tests/coop_probe/`）；正式代码还没开始。
