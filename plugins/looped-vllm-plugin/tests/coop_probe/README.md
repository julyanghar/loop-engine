# 优化版动手前的小测试（coop_probe）

优化版（`main` 分支）要让一个引擎进程管几张卡、几张卡合作算一条长请求。结构设计里有几件事在 vLLM 0.35.0 里没有先例，只读源码定不下来。这个目录的脚本各测其中一件：测得通，对应的设计才往下做；测不通，设计要改。

这些脚本只是探针，不是引擎代码：它们从外面调 vLLM 的部件和插件里的层，不改 vLLM，也不改 `looped_vllm_plugin/`。

下面“行”的意思是达到了动手前写下的判据。数字都是实测，机器是 RTX 6000 Ada（每张卡功耗上限 300 W，没有锁频），模型 Ouro-1.4B。

## 做到哪

| 测试 | 回答什么 | 卡 | 状态 |
|---|---|---|---|
| 小测试 1 第 0 部分 | 管长请求的调度器在我们的配置下怎么排；从单卡单元的块池借块有什么影响 | 不用 | 行（12/13） |
| 小测试 1 第 1 部分 | 一个进程里放两套原样的单卡单元会不会互相干扰 | 两张 | 行（12/13）。两个附带条件：每个单元要有自己的编译缓存目录；起 worker 要用 `spawn`。“关掉一个单元不到 1 秒”这条判据没达到（2.6–2.8 秒） |
| 小测试 1 第 2 部分 | 一个引擎线程轮流推进两个单元，主机忙不忙得过来 | 两张 | 行（12/13）。前提是主循环不阻塞 |
| 小测试 2 | 接力的半段能不能直接用单卡模型的层；8 个 head 的模块能不能读写单卡模型 KV 的一半 head；`LBHNC` 排列慢不慢 | 一张 | 行（12/13） |
| 小测试 3 第 1 部分 | KV 池能不能跨进程共享；一半 head 怎么拷最快 | 两张 | 行（12/13）。前提是 KV 显存定死 |
| 小测试 3 第 2 部分 | 两张卡之间的求和多快 | 两张 | 行（12/13）。要自己写一个小类 |
| 小测试 3 第 3 部分 | TP 半份的层一步端到端：输出对不对，和原样 TP=2 差多少 | 两张 | 行（12/13）。前提是半份的层里 RMSNorm 和 RoPE 换成 C kernel |

| FlashInfer 下的补测 | 定了第一版 decode 用 FlashInfer 以后：接力的半段、8-head 模块、合作的 TP 步在这个后端下对不对 | 一张、两张 | 行（12/13 晚） |

两张卡的部分用的是 GPU 4 和 7（FlashInfer 的补测用的是 GPU 6、7）。跑的时候每 5 秒记一次卡上的进程，这几张卡上没有出现过别人的进程。

## 小测试 1 第 0 部分：调度和借块（不用卡）

脚本 [t1_sched_probe.py](t1_sched_probe.py)。在 CPU 上建一个 vLLM 的 `AsyncScheduler`，不加载权重，用假的执行结果驱动它。

**管长请求的调度器。** 配置是一次只收一条请求、每步最多 2,048 个 prompt token、块大小 64。长请求 R 是 16,000 个 token，后面排着同样长的 R2。“在途深度”是允许几步同时还没交回结果，取 1、2、3 各跑一遍。

1. 每次 `schedule()` 最多排一条请求。
2. R 的 prompt 被切成 8 块（7 块各 2,048，最后一块 1,664）。深度 2、3 时，后 7 块每一块都在前一块还没交回结果时就排出去了（7 / 7）；深度 1 时不会（0 / 7）。接力要靠这一点让两张卡同时有活。
3. 最后一块排出去、还没交回时，下一次 `schedule()` 排的就是 R 的第一个 decode token（深度 2、3）。
4. R2 进来的那一次调度输出，就是 R 出现在“已结束”名单里的那一次：不会早，但也不是之后另一步。合作的执行器要在同一步里先放掉 R 的东西，再接 R2。
5. 把块池调到正好放下 R 的 prompt、放不下 decode：排第一个 decode token 时 R 被抢占，已算的 token 数回到 0。之后 R 要的块比池子多一块，再也排不进来，后面 6 次 `schedule()` 都是空的。所以结构设计 7.2 节说的“借来的块另记一本账”是必须的，而且不做的后果是卡死，不只是重算。
6. 对照：把这个调度器配成 vLLM 的 PP 调度（每步预算 16,384、`decode_stagger=2`、`PPMicrobatchCap`），prompt 的块变成 8,000 / 4,096 / 3,904，decode 每两次调度才排一次，20 次调度里 10 次是空的。所以管长请求的调度器不能照 PP 的配法。

**借块。** 单卡单元 A 有 64 块，开着前缀缓存。先跑两条 1,500 token 的假请求，让块带着前缀哈希回到空闲链表（63 块空闲，其中 46 块带哈希）。

1. 借 20 块：空闲块从 63 变成 43。借走的块里有 3 块原来带哈希，借走以后按原哈希查不到了；没被借走的照常查得到。
2. 这时来一条要 47 块的请求，排不进来，状态是等待。
3. 把借的 20 块交给另一个块池的归还接口：块回到 A 的池（43 变回 63），另一个池不变。
4. 额外看到：第 2 步那条请求挡在队头时，后面一条只要 39 块、本来放得下的请求也进不来。等待队列是先来后到，队头放不下，后面的全被挡住。借块以后要算进这一点。

## 小测试 1 第 1 部分：一个进程里放两套原样的单卡单元（两张卡）

脚本 [t1_two_units.py](t1_two_units.py)、[t1_two_units.sh](t1_two_units.sh)、[t1_two_units_extra.sh](t1_two_units_extra.sh)，共用 [coop_harness.py](coop_harness.py) 和 [common.sh](common.sh)。

**做法。** 一个 Python 进程里建两个“单元”。一个单元是 vLLM 的一个 `EngineCore`（调度器和 KV 块池在这个进程里）加一个 `MultiprocExecutor`（它起一个 worker 进程，里面是原样的 GPU worker：整份权重、自己的 KV 池）。单元 A 在 GPU 4，单元 B 在 GPU 7。三组 prompt，每条贪心生成 64 个 token：

- X：8 条短 prompt（5–39 个 token），共 512 个输出 token。
- Y：X 的 8 条再加一条 5,000 和一条 3,300 token 的长 prompt，共 640 个。
- Z：4 条 300–750 token 的 prompt，共 256 个。

四种跑法：

- H2：两个单元在同一个进程里。A 跑 X 的同时 B 跑 Y；然后关掉 A，B 再跑 Z。
- H1：同一个 harness 只建一个单元，单独跑 X、Y、Z。
- R1：仓库的 `tests/gen_vllm.py`，执行器指定为 `mp`。
- R0：`tests/gen_vllm.py`，默认执行器。

H2 对 H1 回答“同一个进程里有另一套会不会干扰”；H1 对 R1 回答“harness 的写法对不对”；R1 对 R0 回答“换执行器有没有影响”。

**输出（bfloat16 和 float32 都是这个结果）。**

- H2 对 H1（同一张卡、同一份编译产物）：X 512 / 512、Y 640 / 640、Z 256 / 256 个 token 相同，每一步前 5 名的 log 概率逐位相同。Z 是关掉 A 以后跑的。
- H1 对 R1、R1 对 R0：用同一份编译产物时 token 和 log 概率逐位相同（H1 对 R1 里，Y 那一组用的是补跑的“Y 在 GPU 4 上单独跑”）。一处例外：float32 下 Z 那一组 R0 对 R1 的 token 256 / 256 相同，log 概率最大差 1.6e-4，原因没查。
- 负对照 1：拿 A 的 X 输出去比 Z 的参照，0 / 256 个 token 相同。
- 负对照 2：拿 bfloat16 的输出去比 float32 的参照，211 / 512 个 token 相同，log 概率没有一步相同。

**统计、日志、清理。**

- 每个单元每一步的“运行数 + 排队数”最多是 8（A 跑 X）、10（B 跑 Y）、4（B 跑 Z），没有超过它自己交的条数，结束时都是 0。H2 里 A 的逐步统计序列和 H1 里 X 那一组相同。
- 六种不该出现的日志行（`We must use the spawn`、`conflicting values`、`Duplicated timeseries`、`sending SIGTERM`、`died unexpectedly`、`Executor failed`）都是 0 次。
- 全部关完以后只剩 Python 自己的 `resource_tracker` 子进程，卡上没有 worker；`/dev/shm` 下 `psm_` 开头的文件是 25 个变 25 个，`/tmp` 下 `vllm_dist_` 开头的是 306 个变 306 个。

**worker 的主线程不被 GPU 上的活堵住**（结构设计 11.2 第 4 条）。让 worker 做一件约 50 ms 的 GPU 活（f1），它不等做完就返回一个 `AsyncModelRunnerOutput` 的子类，这个对象等 CUDA event 完成才交结果；紧接着发第二件（f2）。5 次里：f1 这次调用在 worker 里只用了 0.06–0.18 ms 就返回；f2 进 worker 的时刻比 f1 的 GPU 活做完早 45–50 ms；f1 的结果 46–51 ms 以后才回到引擎进程。

**没达到的一条判据：关掉一个单元要 2.6–2.8 秒，计划写的是不到 1 秒。** `A.shutdown()` 是 2.62 s（bfloat16）和 2.83 s（float32）。worker 是自己退出的（日志里是 `all workers exited gracefully`，宽限期 5 秒），没有被强杀。关掉 A 以后，这个进程里 `gc.get_freeze_count()` 从约 82.4 万变成 375，`vllm.envs` 的缓存从开变成关；这两样是 vLLM 关执行器时顺带改的进程级状态，B 之后跑 Z 的输出没有受影响。

**用 `fork` 起 worker 不行**（跑之前写下的预言：单独关一个单元要 5 秒以上，日志里有 SIGTERM）。只跑“A 跑 X、B 跑 Y、关 A、B 跑 Z”这一段：

| 起 worker 的方式 | `A.shutdown()` | 日志 |
|---|---|---|
| `fork` | 6.47 s | 有 `workers still running after grace period; sending SIGTERM count=1` |
| `spawn`（同一段，当对照） | 2.85 s | 没有 SIGTERM |

**查出的三件事。**

1. **两个单元共用编译缓存目录，第二张卡上的单元一启动就崩。** 报错是 `RuntimeError: CUDA driver error: invalid argument`。原因：vLLM 把编译产物存在 `<缓存根目录>/torch_aot_compile/<配置哈希>/rank_0_0/`，两个单元的 rank 都是 0，所以读到同一份；而编译出来的代码里写死了设备号（生成的文件里是 `torch.cuda._DeviceGuard(0)` 和 `torch.cuda.set_device(0)`）。做法：给不在第 0 张卡上的单元换一个 `VLLM_CACHE_ROOT`（harness 里是 `COOP_CACHE_ROOT_BASE`）。用 `fork` 时这一招第一次没生效：子进程继承了父进程里 `vllm.envs` 已经读过的值。
2. **默认的多进程前端做参照，bfloat16 下跑两次结果不一样。** 默认情况下引擎核心在另一个进程里一直转着，请求是陆续送进去的，第一步里有哪几条不固定。第一轮里 R0 对 R1，X 只有 395 / 512 个 token 在第一次分叉之前相同。把引擎核心放回本进程（`VLLM_ENABLE_V1_MULTIPROCESSING=0`，`LLM.generate` 先把请求全部加进去再开始走步）以后逐位相同。
3. **比 bfloat16 的输出，要对齐两件事。**
   - **每步的 token 预算。** `vllm serve` 的默认是每步 2,048 个 token、图录到 256 行；`LLM` 类的默认是 8,192 和 512。预算不同，长 prompt 怎么分块、几条 prompt 分到哪几步就不同，舍入也就不同。harness 用服务端默认和用 `LLM` 类默认各跑一遍（两边的编译产物都是 worker 进程里编的）：X（8 条加起来 151 个 prompt token，两种预算下都是一步）512 / 512 逐位相同；Y 只有 592 / 640 个 token 在第一次分叉之前相同；Z 的 token 256 / 256 相同，但 log 概率 256 步里只有 2 步逐位相同。所以 harness 改用 `LLM` 类的默认（`usage_context=LLM_CLASS`），和参照一致。
   - **编译产物是哪一份。** 默认缓存目录里那一份是 12/13 第一轮的 R0 编的（默认执行器，模型在引擎核心进程里编译）。worker 进程里另外编过三份：和它同一份配置（同一个配置哈希）的两份，一份是 GPU 4 上换了空目录重编的，一份是 GPU 7 上的；还有服务端默认配置的一份。X 这一组：worker 进程里编的三份之间 512 / 512 逐位相同；它们和默认缓存那一份比只有 425 / 512 个 token 相同，分叉在第 5 条的第 2 个 token 和第 7 条的第 41 个 token。float32 下 token 全部相同，log 概率最多差 1.9e-4（Y）和 1.8e-3（Z）。舍入为什么不同没查；默认缓存那一份是四份里唯一不在 worker 进程里编的，这是目前唯一看得出的区别（推断）。

**和计划不一样的地方。** 负对照 1 原来写的是“A 的 X 输出对 Y 的参照”，但 Y 的前 8 条 prompt 就是 X，改成对 Z。B 跑的 Z 要和“Z 在 GPU 7 上单独跑”比才是同一份编译产物，所以补跑了几次单独的运行（`t1_two_units_extra.sh`）。KV 显存：bfloat16 定 8 GiB，float32 定 16 GiB。

## 小测试 1 第 2 部分：一个引擎线程管两个单元，主机够不够（两张卡）

脚本 [t1_host_overhead.py](t1_host_overhead.py)、[t1_host_overhead.sh](t1_host_overhead.sh)、[t1_host_overhead_report.py](t1_host_overhead_report.py)。

**做法。** bfloat16，每条请求生成 256 个 token，不做 detokenize，关前缀缓存，KV 定死 32 GiB。每种跑法一个新进程，每个负载先跑一遍预热、只记第二遍。四种跑法：

- A1：一个单元，原样的 `step_fn` 循环。
- C：两个单元在一个进程里，一个引擎线程用不阻塞的循环轮流推进。循环把 vLLM 的 `step_with_batch_queue` 拆成两半：“能排就排一步”和“最早那一步的结果到了才取”；两个单元都没有进展时让出 CPU（`os.sched_yield()`）。
- D：两个独立的进程各跑 A1，同时用两张卡，等同一个开始信号。这是“主机完全不共用”的对照。
- B：两个单元在一个进程里，但轮流调原样的、会阻塞的 `step_fn`。只当正对照用。

**每步时间：C 和 D 一样。** 每个单元同时交 $b$ 条短 prompt，齐步 decode 256 步，每步时间 = 总时间 ÷ 256。下表是第 1 次重复的毫秒数（两个数是 A、B 两个单元），最后一列是两次重复 × 两个单元共 4 个“C ÷ D”的范围。

| $b$ | C | D | A1 | C ÷ D |
|---|---|---|---|---|
| 1 | 13.58、13.55 | 13.55、13.59 | 13.60 | 0.997–1.002 |
| 8 | 15.29、15.23 | 15.22、15.20 | 15.28 | 0.999–1.004 |
| 32 | 19.30、19.24 | 19.37、19.30 | 19.39 | 0.996–0.999 |
| 128 | 38.85、37.09 | 38.14、37.36 | 39.42 | 0.993–1.018 |

判据是 $b \le 32$ 时相差不超过 3%，12 个比值都在 0.996–1.004 之间。$b = 128$ 那一档两张卡都顶着 300 W 的功耗上限，各次运行的频率中位数在 2,168–2,588 MHz 之间，不是同频比较，只能说没有看到差别。

**引擎线程很闲。** C 跑法下引擎线程忙的比例 = 两个单元排步、把步交给 worker、取结果、处理结果的时间之和 ÷ 总时间：

| $b$ | 1 | 8 | 32 | 128 |
|---|---|---|---|---|
| 忙的比例（两次重复） | 1.7%、1.8% | 2.6%、2.8% | 4.2%、4.8% | 6.2%、6.6% |

$b = 128$ 时分母是 9.95 s 和 9.94 s，分子是 620 ms 和 654 ms，其中排步（`schedule`）405–432 ms，处理结果（`update_from_output`）169–176 ms，交给 worker 约 45 ms，取结果约 1 ms。判据是不超过 50%。

**这个量法查不查得出主机争用（正对照）。**

- 原定的正对照没翻：每个 token 只跑 1 轮（一步很短，主机压力最大）、$b = 128$ 时，C ÷ D 是 0.985–1.007。这时引擎线程也只忙 27%（2.43 s 里的 658 ms），两个单元的主机活碰不上。
- 看到这个结果以后补了一个更强的（预言写在跑之前）：每处理完单元 A 的一步，让引擎线程再空转 8 ms。C 里单元 B 每步 11.25 和 11.35 ms，D 里是 9.08 和 9.18 ms，C 慢 24%（分母是 D）。D 里 A、B 各有各的引擎线程，B 不受影响。所以这个量法查得出主机争用，前面“C 和 D 一样”不是因为量法迟钝。

**长 prompt 的 prefill 不挡另一个单元。** 单元 A 交一条 16,000 token 的 prompt，同时单元 B 有 8 条在 decode。A 做 prefill 的约 2.4 秒里，B 每步时间的 p90 是 15.25 和 15.27 ms（两次重复），B 单独跑同样 8 条时是 15.25 ms，比值 1.000 和 1.001。判据是相差不超过 10%。

正对照（跑法 B）：A 做 prefill 的 2.38 秒里 B 一步也没走成；之后 B 每步 39.9 ms，单独跑是 15.2 ms。所以主循环必须是不阻塞的，不能轮流调原样的 `step_fn`。

**和计划不一样的地方。** 负载 1 实际的顺序是 D、D、C、A1、C、A1，计划是 A1、C、D、D、C、A1：头两次起跑时输出目录还没建好，没跑成，后来补的。加强的正对照和跑法 B 是看到结果以后加的。

## 小测试 2：worker 一侧（一张卡）

### 第 0 部分（不用卡）

脚本 [t2_cpu_views.py](t2_cpu_views.py)。

- **一半 head 的视图。** 在 CPU 上按 Ouro-1.4B 的形状（每个模块 16 个 KV head、head 大小 128、一块 64 个 token）建 KV 张量，对每个模块取前 8 个和后 8 个 head 的视图，读写都落在该落的字节上，两种排列（vLLM 默认的 `LBNHC` 和 `LBHNC`）都对。区别在于：`LBHNC` 下一个（模块，块）的前 8 个 head 是一段连续的 256 KiB；默认排列下不连续。
- **半份权重。** 用 float64 手写 Ouro 的一层，比“整层算”和“两份各算、在 `o_proj` 之后和 `down_proj` 之后各加一次”：32 个 token 的隐状态最大绝对误差 1.3e-15。负对照（漏掉 `o_proj` 之后那次相加）误差 1.07，说明这个比较查得出错。

### 第 1 部分：接力的半段直接用单卡模型的层

脚本 [t2_relay.py](t2_relay.py)、[t2_relay.sh](t2_relay.sh)。原样的单卡引擎（不开 `enforce_eager`、不带 `hf_overrides`），从它的块池取三组块，在 worker 里自己造 attention 元数据、逐层调单卡模型的层。prompt 是 5,000 个 token，按 2,048 切三块。两条路：

- M：每一块在同一组块上连跑 4 轮（单卡对照）。
- R：每一块先在“卡 A 的块”上跑第 1、2 轮，存下隐状态，再在“卡 B 的块”上从这个隐状态跑第 3、4 轮（接力）。两组块都在同一张卡上，测的是算得对不对，不是速度。

float32 和 bfloat16、两种排列，共 4 组，结果一致：

- M 和 R 三块最后的隐状态逐位相同，最后一个 token 的 logits 逐位相同。
- R 选出的第一个 token 和同一个引擎 `generate` 的相同，也和仓库里 PP=2 的输出相同。float32 下被选 token 的 log 概率和 `generate` 差 3.8e-6 和 2.2e-6。
- 负对照 1：把“卡 A 的块”上第一块第 2 轮的 KV 清零，logits 最大差 6.2，说明接力确实读了前面块的 KV。
- 负对照 2：第 3、4 轮都用第 3 轮的 KV 模块，logits 差 0.157。（计划里原来的写法是“第 3、4 轮读写第 1、2 轮的模块”，那样写和读是同一个错位置，等于换个地方放 KV，结果一位不变，查不出错，所以换了。）
- 不干扰：三条路之前、R 跑到一半、之后各 `generate` 一次 8 条短 prompt，token 和 top-5 log 概率逐位相同。

**一个接力半段要多久**（bfloat16，2,048 个 token 跑两轮，含造元数据，10 次取中位数）：117.4 ms（默认排列）和 118.3 ms（`LBHNC`）。对照是同一个引擎对一条 2,048 token 的 prompt 做 `generate(max_tokens=1)` 的时间的一半（原样 prefill 是 4 轮），103.5 ms。接力半段是它的 1.13–1.14 倍。慢的原因是原样 prefill 走的是编译过的前向，这里是逐层 eager 调用。

### 第 2 部分：8 个 head 的模块读写单卡模型 KV 的一半 head

在同一个进程里另建一个只有 8 个 head 的 attention 模块，它的 KV 不另分配，直接指向单卡模块 KV 张量的一半 head（head 这一维取前 8 个）。测了 4 个（层，轮）。4 组结果一致：

- 8-head 模块的输出和 16-head 模块输出的前 8 个 head 逐位相同。
- 它写进去的前 8 个 head 的 K/V 和单卡模块写的相同，后 8 个 head 没被碰。
- 负对照：指到后 8 个 head、或者指到相邻一层的张量，输出都变了（最大差 1.7–5.8）。
- 多占的显存：float32 约 1 MiB，bfloat16 约 8 KiB，没有另分 KV。
- Triton（float32）和 FlashAttention 2（bfloat16）两个后端都接受这种带步长的视图。

### 第 3 部分（可选）：合作的图能不能用 vLLM 的全局图池

脚本 [t2_graph_pool.py](t2_graph_pool.py)。想复现“往全局图池里录图会改掉单卡步的输出”，没有复现：两种录法下输出都没变。这条规则（合作的图用自己的图池）仍然只有读源码的依据，照样保留。

### 第 4 部分：`LBHNC` 排列对原样路径的速度

脚本 [t2_layout_speed.sh](t2_layout_speed.sh)、[t2_layout_speed_report.py](t2_layout_speed_report.py)。原样模型 decode 每步的时间（bfloat16，1、8、32、128 条请求），每种设置跑两次：

- `LBHNC` 是默认排列的 0.998–1.010 倍（判据是相差 3% 以内）。
- KV 显存定死（不按需扩）是按需扩的 0.999–1.006 倍。
- 同一种设置两次运行之间，128 条请求那一档最多差 4.5%（第二次卡更热、频率更低），其余在 1% 以内。

## 小测试 3：卡和卡之间（两张卡）

脚本 [t3_run.sh](t3_run.sh) 起各部分。

### 第 1 部分：KV 池跨进程共享，一半 head 怎么拷

脚本 [t3_ipc_copy.py](t3_ipc_copy.py)。两个单元，各一个 worker 进程，两个 worker 都看得见两张卡。

**共享。** A 的 worker 把整块 KV 显存用 CUDA IPC 导出，B 的 worker 导入，读回 A 事先写在三处的已知字节。

| 单元怎么起 | 结果 |
|---|---|
| 默认（KV 显存按需扩） | 导出失败：`RuntimeError('invalid device pointer: 0x402000000')`。这时每层各有一块 461 MB 的存储，不是一整块 |
| 定死 16 GiB（给了 `kv_cache_memory_bytes`，341 块，一整块 17.16 GB） | 导出、导入成功，三处字节都读对。默认排列和 `LBHNC` 都是 |

**拷贝。** 模拟结构设计 7.4 节的 KV 转换：16,000 个 token 是 250 块，B 从 A 拉 48 个模块（24 层 × 2 轮）每块的一半 head，$48 \times 250 \times 256\ \text{KiB} = 3.15$ GB。另外量了整页（全部 head，6.29 GB）。每种方法拷之前把目标清零，拷完逐字节和源比，3 次取中位数（秒）：

| 方法 | 默认排列 `LBNHC` | `LBHNC` |
|---|---|---|
| 一半 head，逐段 `copy_`（12,000 段） | 0.313 | 0.318 |
| 一半 head，按字节区间 `copy_` | 不能用（一段在内存里不连续） | 0.302 |
| 一半 head，`swap_blocks_batch`，指针表里放对方的 IPC 地址 | 不能用（同上） | 0.180 |
| 一半 head，发方收拢到中转区，收方一次拉走，再散开 | 0.145 | 0.144 |
| 整页，逐段 `copy_` | 0.421 | 0.421 |
| 整页，`swap_blocks_batch` | 0.301 | 0.302 |
| 整页，收拢、拉、散开 | 0.276 | 0.276 |

- 判据是 3.15 GB 不超过 0.24 s。过的是“收拢、拉、散开”（两种排列都行）和 `LBHNC` 下的 `swap_blocks_batch`。
- “收拢、拉、散开”的三段：收拢 0.014 s，拉 0.123 s，散开 0.009 s。拉的速度是 3.15 GB ÷ 0.123 s，约每秒 25.7 GB。中转区一批 32 块，384 MiB。
- 逐段的方法慢在主机：12,000 次调用光是提交就要 0.24–0.41 s，占了这些方法总时间的绝大部分。
- `swap_blocks_batch` 能用：指针表里放对方 KV 的 IPC 地址，拷完内容相同。
- 负对照：目标清零以后不拷就比，48 个模块里 0 个相同；把块号表错开一位再比，也是 0 个相同。
- 为了只量拷贝，每次调用返回前都 `torch.cuda.synchronize()`，正式做法不会这样。

### 第 2 部分：合作组的求和

脚本 [t3_allreduce.py](t3_allreduce.py)，小类在 [coop_allreduce.py](coop_allreduce.py)。不建 vLLM 引擎，两个进程各用一张卡。每种实现录一张 CUDA Graph，图里对同一个输入连做 192 次 all-reduce（Ouro-1.4B 一个 token 要做 $4 \times 24 \times 2 = 192$ 次），重放 50 次取中位数，每次 all-reduce 的时间 = 一次重放的时间 ÷ 192。输入是 $n \times 2048$ 的 bfloat16。

每次 all-reduce 的微秒数（两张卡都约 2,760 MHz、97 W，没有碰到功耗上限）：

| $n$ | 原样 vLLM 的 `CustomAllreduce` | 原样的 PyNccl | 合作组只用 PyNccl | 合作组加自写的小类 |
|---|---|---|---|---|
| 1 | 3.81 | 8.09 | 8.46 | 3.59 |
| 8 | 4.91 | 11.97 | 11.90 | 4.70 |
| 32 | 9.19 | 27.38 | 26.99 | 9.19 |
| 128 | 26.99 | 58.37 | 57.69 | 27.00 |

- “原样”的两列是两边建一个共同的 torch 分布式组；“合作组”的两列不建，句柄经一个 `TCPStore` 交换，这是合作单元实际能用的做法。
- 判据是 $n = 1$ 时小类比原样的 `CustomAllreduce` 慢不超过 2.4 µs。实际快 0.22 µs。只用 PyNccl 慢 4.65 µs，超出判据，所以这个小类必须做。
- 把无状态组起名叫 `tp`（想让 vLLM 自己给它建 `CustomAllreduce`）：抛 `ValueError: Default process group has not been initialized`。抛的位置在 `FlashInferAllReduce.__init__` 里的 `dist.get_rank`，比结构设计推断的 `CustomAllreduce` 的构造早一步。
- 先到的卡在 GPU 上空转着等：让 1 号卡每次晚 5 ms、15 ms，0 号卡一次重放从 0.73 ms 变成 5.20 ms、14.21 ms（原样和小类一样）；PyNccl 是 1.55 ms 变成 6.05 ms、15.07 ms。
- 所有结果都等于两边输入之和（差 0）。负对照：把 1 号卡的输入换掉，核对报不相等（差 4.86）。

### 第 3 部分：TP 半份的层，一步端到端

脚本 [t3_tp_step.py](t3_tp_step.py)（合作的 TP 步）、[t3_tp_ref.py](t3_tp_ref.py)（原样的单卡和 TP=2 对照）、[t3_tp_diag.py](t3_tp_diag.py)（拆时间）。

**建出来的东西。** 两个原样的单卡单元各在自己的 worker 里再建 24 个半份的层（每层 8 个 head，线性层是 TP=2 时那一份的形状）和 96 个合作的 Attention 模块，KV 指向单卡模型 KV 张量的一半 head。多占的显存：bfloat16 每张卡 1.25 GB（按参数量算是 1.23 GB），float32 是 2.47 GB。录图多占 22 MiB。

**正确性（float32）。** 5,000 token 的 prompt。prompt 的 KV 由两张卡各自用单卡模型的层整份算一遍（不是接力，也没有做 KV 转换），之后的 TP 步只读写自己那一半 head，不录图跑 32 个 token：

- 33 个 token（第一个加后面 32 个）和仓库里单卡 vLLM 的输出、HF 的输出都相同，两张卡各自得到的也相同。
- 负对照 1：去掉 `down_proj` 之后那次求和，33 个里只剩 2 个相同。
- 负对照 2：两张卡都绑前 8 个 head，只剩 1 个相同。
- 绑回去再跑，和第一次相同。把 RMSNorm、RoPE 换成 C kernel 以后（见下）同样全过。

**快慢（bfloat16，1 行，历史 16,000 个 token，每个 token 的毫秒数）。** 合作一侧量的是 GPU 上重放一张图的时间；原样一侧是 `generate` 65 个 token 减去 1 个 token 的时间再除以 64，含调度和主机的时间，所以不是完全同口径。各次运行两张卡的频率都在 2,715–2,760 MHz。

| | 默认后端 FlashAttention 2 | FlashInfer |
|---|---|---|
| 原样单卡 | 39.71 | 27.82 |
| 原样 TP=2 | 34.15、34.21（两次） | 15.66 |
| 合作的 TP 步，RMSNorm、RoPE 用 vLLM 默认选的实现 | 39.55 | 没测 |
| 合作的 TP 步，RMSNorm、RoPE 换成 C kernel | 34.41、34.41（两次） | 15.90 |
| 同上，但求和只用 PyNccl | 35.46 | 没测 |

- **不换 kernel 不过。** 这个小测试的判据是比原样 TP=2 慢不超过 10%（过了才值得做结构设计第 10 节第 4 步那个 3% 的正式比较）。不换时慢 15.8%（分母 34.15 ms）。原因：开着编译的引擎里，RMSNorm 和 RoPE 这几个算子的实现优先级是 `["native"]`（纯 PyTorch 写法，本来靠编译融合掉）；半份的层不经过编译，每步多出 5.2 ms。
- **换成 `vllm_c` 的实现以后过了。** 默认后端下慢 0.6%–0.8%（分母 34.15、34.21 ms）；FlashInfer 下慢 1.5%（分母 15.66 ms）。两个数也都在 3% 以内，但两边量的不是完全同一样东西（见上），正式比较还要在引擎里做。
- **只用 PyNccl 慢 3.7%**（分母 34.21 ms），和第 2 部分“小类必须做”一致。
- **不经过编译本身不是问题。** 单卡整份的层同样不编译、录图以后是 39.82 ms（C kernel），原样单卡是 39.61–39.71 ms。
- **时间花在哪**（C kernel，默认后端，整步 34.45 ms）：去掉求和 33.75 ms；去掉 attention 7.93 ms；两样都去掉 7.25 ms；再去掉 MLP 只剩 3.04 ms。也就是 attention 一项约 26.5 ms，192 次求和一共约 0.7 ms。
- **attention 后端的影响比合作不合作大得多。** 默认后端下，原样 TP=2 每个 token 的时间只是原样单卡的 0.86 倍（34.15 ÷ 39.71）；FlashInfer 下是 0.563 倍（15.66 ÷ 27.82），而且 FlashInfer 的单卡（27.82 ms）已经比默认后端的 TP=2（34.15 ms）快。合作的 TP 步在 FlashInfer 下能跑，它接受一半 head 的带步长视图。这个后端下的正确性只核对了一个 token：计时用的那一步算出的 token 和原样单卡、原样 TP=2 在两种后端下的第二个输出 token 相同（都是 2253）；没有做 33 个 token 的比对，因为 FlashInfer 不支持 float32。

**和计划不一样的地方。** 拆时间、C kernel 的版本、FlashInfer 下的三次运行都是看到“慢 15.8%”以后加的。

## FlashInfer 下的补测（12/13 晚）

12/13 晚定了第一版 decode 用 FlashInfer（理由见下面“这些结果对结构设计意味着什么”的最后一条）。前面的小测试里，接力的半段和 8-head 模块是在 Triton（float32）和 FlashAttention 2（bfloat16）下验的，合作的 TP 步在 FlashInfer 下只比过一个 token。FlashInfer 的 attention 元数据要先做一次 plan，自己造元数据的路径和另外两个后端不是同一段代码，所以这三项在 FlashInfer 下重做。FlashInfer 不支持 float32，都是 bfloat16。

**接力的半段和 8-head 模块**（`t2_relay.py`，环境变量 `COOP_ATTN_BACKEND=FLASHINFER`，默认排列和 `LBHNC` 各一遍）。两遍结果一致：

- 接力和单卡对照三块最后的隐状态逐位相同；接力选出的第一个 token 和同一个引擎 `generate` 的相同，也和仓库里 PP=2 的输出相同。
- 负对照 1（清零一块第 2 轮的 KV）logits 最大差 6.26；负对照 2（第 3、4 轮都用第 3 轮的模块）差 0.19。
- 穿插 `generate` 三次，token 和 log 概率逐位相同。
- 8-head 模块那一部分通过（输出等于 16-head 模块的前 8 个 head，只写自己那一半）。
- 一个接力半段 114.0 ms（默认排列）和 114.6 ms（`LBHNC`），是原样 prefill 一半（99.9 和 100.7 ms）的 1.14 倍，和 FlashAttention 2 下的 1.13–1.14 倍一样。

**合作的 TP 步，33 个 token**（`t3_tp_step.py correct_bf16`，RMSNorm、RoPE 用 C kernel，求和用自写的小类）。5,000 token 的 prompt，TP 步不录图跑 32 个 token。bfloat16 下没有 float32 那样的“必须逐 token 相同”的参照，所以和同一个后端下的两个原样运行比（`tests/gen_vllm.py` 一次交一条），只能比到第一次分叉为止：

| 对比 | 结果 |
|---|---|
| 两张卡各自得到的 token | 相同 |
| 对原样单卡（FlashInfer，bfloat16） | 33 / 33 个 token 相同 |
| 对原样 TP=2（FlashInfer，bfloat16） | 前 12 个相同；第 13 个处原样 TP=2 的前两名 log 概率完全相等（都是 −1.380），两边各选了一个 |
| 负对照 1（去掉 `down_proj` 之后的求和） | 33 个里只剩 2 个和正常输出相同 |
| 负对照 2（两张卡都绑前 8 个 head） | 只剩 1 个相同 |

- 通过标准是跑之前写在 `t3_tp_step.py` 开头的：两张卡相同；对每个参照，要么全同，要么第一次分叉处参照前两名的 log 概率差不超过 0.25；两个负对照和正常输出相同的 token 不到一半。都满足。
- 原样单卡和原样 TP=2 自己也在同一个位置分叉（前 12 个相同）。合作的 TP 步在那里跟的是原样单卡：它的 prompt 的 KV 是两张卡各自整份算的，和原样单卡的算法一样；原样 TP=2 是切开算的，舍入不同。

## 这些结果对结构设计意味着什么

- 接力步可以直接用单卡模型的层，不用另建一套（设计 6.3 节）。代价是每个半段比原样 prefill 的一半慢 13%–14%。
- TP 步的半份模块可以直接读写单卡模型的 KV 张量，不用另分 KV、不用先拷（设计 7.3 节）。排列可以改用 `LBHNC`，对原样路径没有可见的影响。
- 借块要另记一本账，否则长请求会卡死（设计 7.2 节）；借块以后队头的请求会挡住后面的请求。
- 定死 KV 显存时，大小要按负载算：8 GiB 在 float32 下放不下 8,192 个 token，在 bfloat16 下放不下 128 条请求同时 decode。

两张卡的部分补充的：

- 一个进程里放几套原样的单卡单元可行，输出和单独跑逐位相同（设计第 5 节）。每个单元要有自己的编译缓存目录；起 worker 要用 `spawn`；关掉一个单元要 2.6–2.8 秒，不是 1 秒以内。
- 主循环必须不阻塞。这样写的话，一个引擎线程管两个单元，每步时间和两个独立进程相差在 0.4% 以内（$b \le 32$）；每个单元 128 条请求同时 decode 时引擎线程只忙 6%–7%（每个 token 只跑 1 轮的极端情况下是 27%）；长 prompt 的 prefill 不挡另一个单元（设计第 10 节第 2 步）。
- KV 池跨进程共享要求 KV 显存定死（设计 6.2、7.4 节）。拷一半 head 最快的做法是“发方收拢、收方一次拉走、再散开”，3.15 GB 用 0.145 s，两种排列一样快，所以排列不必为了拷贝改成 `LBHNC`。
- 合作组的求和要自己写小类挂上去（设计 6.4 节），不然每个 token 多约 1 ms。
- 半份的层里 RMSNorm、RoPE 要显式换成 C kernel 的实现（设计 6.4 节），不然 1 行时每步多 5.2 ms。
- decode 阶段用哪个 attention 后端：12/13 晚定了第一版用 FlashInfer，接力的半段、8-head 模块、合作的 TP 步在这个后端下都补测过（上一节）。依据：1 行、历史 16,000 个 token、bfloat16、不锁频时，原样 TP=2 每个 token 的时间比同一个后端的单卡少多少：默认的 FlashAttention 2 下少 14%（34.15 对 39.71 ms），FlashInfer 下少 44%（15.66 对 27.82 ms）。FlashInfer 的单卡已经比 FlashAttention 2 的 TP=2 快。
- 比 bfloat16 的输出时，两边每步的 token 预算和编译产物都要是同一份，否则 token 会在平局处分叉；拿不准就在 float32 下比。

## 重跑

在插件目录（`plugins/looped-vllm-plugin`）下跑。`$M` 是 Ouro-1.4B 的权重目录，`$O` 是放输出和日志的目录。

```bash
env CUDA_VISIBLE_DEVICES= ./run035.sh tests/coop_probe/t1_sched_probe.py $M $O/result.json   # 不用卡
env CUDA_VISIBLE_DEVICES= ./run035.sh tests/coop_probe/t2_cpu_views.py $M $O/result.json     # 不用卡
bash tests/coop_probe/t2_relay.sh <卡号> $O            # 一张卡：float32、bfloat16 × 两种排列，共 4 个进程
bash tests/coop_probe/t2_layout_speed.sh <卡号> $O     # 一张卡：8 次计时
bash tests/coop_probe/t2_layout_speed_fix32.sh <卡号> $O   # 补跑：KV 定死 32 GiB 的 32、128 条请求两档
./run035.sh tests/coop_probe/t2_layout_speed_report.py $O
```

两个 `.sh` 起跑前会查那张卡上有没有别的进程，有就跳过、不换卡。

两张卡的部分（`$O` 是输出的根目录，每个测试在它下面有自己的子目录）：

```bash
bash tests/coop_probe/t1_two_units.sh $O/t1_two_units          # 参照、H1、H2，bfloat16 和 float32 各一轮，再加 fork 的区分实验
bash tests/coop_probe/t1_two_units_extra.sh $O/t1_two_units    # 补充的几次单独运行（换卡、换编译缓存目录），最后重算 check
bash tests/coop_probe/t1_host_overhead.sh $O/t1_host_overhead l1 l3 l2 l3x l2b
./run035.sh tests/coop_probe/t1_host_overhead_report.py $O/t1_host_overhead
bash tests/coop_probe/t3_run.sh $O ipc_ext ipc_fixed ipc_fixed_lbhnc      # 第 1 部分
bash tests/coop_probe/t3_run.sh $O allreduce                              # 第 2 部分
bash tests/coop_probe/t3_run.sh $O tp_correct tp_correct_ck               # 第 3 部分，正确性
bash tests/coop_probe/t3_run.sh $O tp_speed tp_speed_ck tp_speed_ck2 tp_speed_pynccl_ck tp_diag   # 第 3 部分，快慢和拆时间
bash tests/coop_probe/t3_run.sh $O tp_ref tp_ref2 tp_ref1 tp_ref1_fi tp_ref_fi tp_speed_ck_fi     # 原样对照和 FlashInfer
bash tests/coop_probe/t3_run.sh $O tp_ref_fi_single tp_ref_fi_tp2 tp_correct_fi                    # FlashInfer、bfloat16 下的正确性：两个参照，再合作的 TP 步
bash tests/coop_probe/t2_relay.sh <卡号> $O/t2_relay bf16_fi bf16_fi_lbhnc                         # 接力的半段和 8-head 模块，FlashInfer
./run035.sh tests/coop_probe/nvml_summary.py $O/t3_tp_step               # 每次运行两张卡的频率、功耗
```

这几个 `.sh` 共用 [common.sh](common.sh)。它里面写的是这台机器的插件目录、权重目录和卡号（默认 GPU 4、7，被别人占了就换 5、6 里空闲的），换机器要改。运行期间每 5 秒记一次卡上的进程，出现过别人的进程的那一次会标成作废。

## 结果文件

12/13 这一轮各次运行写出的 JSON 在 [results/](results/) 下，每个测试一个子目录。两张卡的几个目录里另有 `nvml_summary.txt`（每次运行两张卡的频率和功耗）。两个汇总可以不用 GPU 重算，都会重写目录里的汇总文件，内容应当不变：

```bash
./run035.sh tests/coop_probe/t1_two_units.py check tests/coop_probe/results/t1_two_units bfloat16    # 重写 check_bfloat16.json；float32 同理
./run035.sh tests/coop_probe/t1_host_overhead_report.py tests/coop_probe/results/t1_host_overhead   # 重写 report.json
```

- `check_*.json` 里的 `"pass": false` 来自“关掉一个单元不到 1 秒”那一条，其余各条都过。
- 运行日志没有放进仓库。“六种不该出现的日志行”那一条要有日志才有意义，仓库里的 `check_*.json` 是有日志时算出来的。
- 结果文件里卡的 UUID 换成了卡号（`gpu4`、`gpu7` 是这次用的两张；`gpu1`、`gpu6` 上当时是别人的进程）。别的内容没有动。
- `results/t1_two_units/` 里没有前两轮的输出（第一轮的参照不可重复，第二轮 harness 用的是服务端默认）；上面“查出的三件事”第 2、3 条引用的 395 / 512、592 / 640 来自那两轮，只在本机。
