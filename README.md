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

第一个提交只是把已有的两个 vLLM 插件原样拷进来，两个分支此时相同。

| 目录 | 内容 | 原来对应的 vLLM 版本 |
|---|---|---|
| `plugins/looped-vllm-plugin/` | Ouro、Huginn、MoE-Ouro、Loopie 的模型实现，Ouro 的流水并行（PP）版本；和 HF 参考实现逐 token 比的测试；decode 计时脚本 | 0.34.0 |
| `plugins/inkling-pp-plugin/` | 给 Inkling 2 Mini 加 PP 支持 | 0.34.1rc1.dev346（nightly） |

这些代码还没有搬到 0.35.0。各插件自己的 README 和脚本里的版本号、路径都是原样的，搬的时候再改。

## 接下来

1. 把插件搬到 vLLM 0.35.0，重跑和 HF 逐 token 比的测试。
2. 移植版：vLLM 自带的部署方式（独立副本、TP、PP、PD）在 looped 模型上逐项验收；再搬公开 looped 引擎的功能（提前退出、按轮组批的 decode、自投机等）。
3. 从 `baseline` 继续做 `main`。
