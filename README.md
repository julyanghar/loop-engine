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

两个分支目前相同，还没有开始做优化版。

| 目录 | 内容 | 在 0.35.0 上的状态 |
|---|---|---|
| `plugins/looped-vllm-plugin/` | Ouro、Huginn、MoE-Ouro、Loopie 的模型实现，Ouro 的流水并行（PP）版本；和 HF 参考实现逐 token 比的测试；decode 计时脚本 | 已搬到 0.35.0。Ouro 和 Huginn 单卡 float32 下和 HF 逐 token 相同（各 512 / 512）。Ouro 的 TP=2、TP=2 开 DBO、PP=2 在 float32 下也和 HF 逐 token 相同（各 640 / 640）。MoE-Ouro、Loopie、Huginn 的多卡、仓库里的计时脚本还没跑。公开 looped 引擎的第一批功能已搬进来并和原引擎比过：每个 token 提前退出（Ouro 的 gate、训练过的 lookahead 头、晚一轮生效、Huginn 的相对变化判据）、每条请求自己的轮数、按记录回放、所有轮共用一份 KV。第二批：按轮执行（已经退出的 token 后面几轮不再算），对应两个参照引擎不补位的模式，decode 步每一轮用一张 CUDA Graph，输出和不按轮执行时逐个相同，TP=2 也验过；补位（退出的行马上开始下一个 token）还没做，为它准备的 KV 放法 `folded`（每层一个 KV 模块，第几轮折进块号）已做并验过。细节见[插件的 README](plugins/looped-vllm-plugin/README.md) |
| `plugins/inkling-pp-plugin/` | 给 Inkling 2 Mini 加 PP 支持 | 还没搬。原来是为 0.34.1rc1.dev346（nightly）写的；0.35.0 自带的 Inkling 类支不支持 PP 还没核对 |

环境：Python 3.12，`uv pip install vllm==0.35.0 --torch-backend=auto`，再以可编辑方式装上面的插件。

## 接下来

1. 把其余模型（MoE-Ouro、Loopie、Inkling 2 Mini）搬到 0.35.0 并验收。
2. 移植版：vLLM 自带的部署方式（独立副本、TP、PP、PD）在 looped 模型上逐项验收；再搬公开 looped 引擎的功能（提前退出、按轮组批的 decode、自投机等）。
3. 从 `baseline` 继续做 `main`。
