# 用循环 Transformer（Loop Transformer）实现 agent 的可行性分析（2026-12）

> 本文件回答"**能不能**用 loop transformer 实现 agent、**值不值得**做"，不是"它一定更强"。
> 结论分三档在 §0；可执行的探针与 Go/No-Go 判据在 §6。
>
> 口径：本文件只做**代码事实 + 已有实测读数 + 【外部】文献**的推演；**没有**新跑任何读数
> （新读数留给 §6 的 P0–P3，那里给了命令与验收）。凡"估算"都写明是估算。
>
> **2026-12 追加**：§8 记录了本会话围绕本文档的三个追问与回答 —— 推理时间预计多少、
> 对象棋值不值得实现、循环在象棋里落点在哪与优势是什么（以原话摘要记录，与正文互为索引）。
>
> 相关：`chinesechess/docs/seq_transformer_design.md`（骨干结构）· `chinesechess/docs/token_moe_agent_2026_10.md`
> （本工程结构增量的先验读数）· `chinesechess/docs/behavior_cloning_2026_10.md`（BC 先验口径）·
> `chinesechess/docs/agent_optimization_plan_2026_11.md`（C1–C7 思维链）· `rl/ppo.h`（骨干枚举与预算账）

---

## 0. 一句话结论（分三档）

**(1) 内核与接线：可行，成本小。** `SeqTransformerExpert`（`src/rl/seq_transformer.hpp`）
已经把"按格子 token 化 + Pre-LN 块 + BPTT"全部做好；"循环"= 把同一组块应用 K 次
（**权重共享**），改动集中在一个新类变体 + 一个 `Backbone` 枚举 + 一台测试。按本工程
"加一支不连坐其它"的纪律可以并列实现。估算 **内核 ~1 天、接线与测试 ~1 天**，第一个有
读数的 BC 对照在 **2–3 天**内可出（都是估算，见 §3.3 的清单）。

**(2) 棋力：低预期，需要先过闸门。** 本工程**唯一测出过棋力**的杠杆是**模拟次数**
（40/64/120 模拟 → 42.2% / 50.0% / 62.5%，`rl/ppo.h` 顶部原话）；循环 K 次会把每模拟
代价乘 ~K，与 MCTS 的扩展**抢同一份预算**。而本工程近几轮的结构增量（token 路由、
共享 trunk）在棋力上全部"打平/不可分辨"（`token_moe_agent_2026_10.md` §6.4/§6.5）。
所以默认假设是 **loop 在象棋上大概率打平**；它值得做的价值是 §4.2 列出的**三个可测的
新问题**，而不是"买来棋力"。

**(3) "用 loop transformer 做 LLM agent"：不在本仓库的栈里。** Ouro / Huginn 的收益来自
**大规模预训练**（7.7T / 800B tokens 量级，【外部】）；本工程的 agent 是
"1710 维状态 → 8100 个动作的 RL 策略网 + MCTS"，不是 LLM。这一读法只能借鉴
"循环深度骨干 + 自适应退出"的**形态**，不能当作把本工程改造成 LLM agent 的依据。

---

## 1. 先把"loop transformer"说清楚（本工程要接的是哪一条）

"loop transformer"在文献里至少指四种不同的东西，可行性完全不同。本工程里还有第五种
"循环"，它**不是** loop transformer 但最容易被混进来。

| # | 口径 | 机制 | 状态在哪 | 代表工作 | 本工程现状 |
|---|---|---|---|---|---|
| (a) | **权重共享循环深度** | 同一组块应用 R 次，取末轮输出（可选每轮都算 loss / 学习退出门） | 无显式状态（每轮把同一 token 表示再送一遍） | Universal Transformer（ACT）；Ouro（R=4） | **没有**；`SeqTransformerExpert` 只有 `Blocks=2` 的**堆叠**（d），参数不共享 |
| (b) | **循环潜变量**（recurrent depth） | 循环块把隐状态 h_t 反馈成 h_{t+1}，像"深度方向的 RNN" | 潜状态向量 | Huginn（3.5B / 800B tokens） | **没有**；但 `LSTM/GRU/Mamba/SSM` 层已实现（`rl/lstm.*`、`rl/mamba.*`、`rl/ssm.*`），它们循环的是**跨时间步**，不是单步内 |
| (c) | 循环**当计算机** | 循环结构模拟变量/内存/控制流 | 编程度 | Looped Transformers as Programmable Computers（2023，理论+合成任务） | 无 |
| (d) | 层**堆叠**（对照组，不是循环） | 每层参数不同 | 各层参数 | 标准 Transformer | **已有**（`Blocks=2`） |
| (e) | **外部循环**（最容易被混进来） | 树搜索 / 对局 / 训练轮次 | 树、环境 | MCTS；C1–C7 思维链 | **已有且已实测**（模拟次数；C7 档位） |

本文件主线是 **(a)**；**(b)** 只作为可选臂；(d) 是它的单变量对照；**(e) 不是 loop
transformer** —— 外部循环把算力花在"展开与估值"，循环深度把算力花在"同一局面在网内
多算几遍"。两者可以叠加，但在同一墙钟预算里**互斥**：这就是 §4.3 要算的账。

顺带把"循环层"分开：`LSTM/GRU/Mamba/SSM` 是**跨时间步**的循环，处理的是"一局棋的
历史记忆"；loop transformer 处理的是"**这一手的计算深度**"。象棋是完全信息博弈，
历史记忆不是主要瓶颈（这解释了为什么 DRPG/MPG/QLSTM 那几支只作为历史对照存在，
见 `chinesechess/docs/rl_sync.md`），单步内计算深度才是。

### 1.1 本工程要实现的形态（建议的最小定义）

```
每次 MCTS 叶子估值：
  state (1710) ─ gather ─► X (90×19) ─ embed ─► X₀ (90×64) ─ +pos ─►
      ┌──────────────────────────────────────────────┐
      │  共享块 (attn + FFN + 残差) × K 次            │   ← 唯一的结构变量
      └──────────────────────────────────────────────┘
                                                         ▼
                    outProj ─► 逐格 19 维 ─► scatter ─► state 输出 (1710)
```

- K=1 时 **必须与现 `SeqTransformerExpert<90,4,1>` 逐位相同**（纯重构不变量，见 §3.3 [L1]）；
- K=2 时与现 `Blocks=2`（A1）**同算力、半参数** —— 这是"循环 vs 堆叠"最干净的单变量对照；
- 退出门 / 自适应 K 先**不做**（Ouro 是训练完再学门控的，先固定 K 才可比）。

---

## 2. 外部证据（【外部】，只作设计假设，不作本工程 A/B 依据）

**Ouro：Scaling Latent Reasoning via Looped Language Models**（ByteDance，2025-10，
[官网](https://ouro-llm.github.io/)，arXiv 2510.25741）：

- 共享栈 **R = 4** 次、预训练 **7.7T tokens**；1.4B/2.6B 对齐 4–12B 稠密模型
  （MMLU 67.35 / 74.60；2.6B 在 MATH-500 90.85、GSM8K 81.58）。
- **循环深度与质量的曲线**（官方口径，1.4B，6 基准平均）：T=1 **49.93** → T=2 66.90 →
  T=3 71.55 → T=4 **72.39**（训练深度即最优附近）；T>4 外推**略降**（T=8 69.87）。
  ⇒ 循环不是"越多越好"，**训练深度决定最优深度**。
- 学习到的退出门（熵正则，每轮都算 LM loss、按退出概率加权）在同等平均循环数下
  优于固定深度与未训练的门控；KV 缓存只留**最后一轮**可降到 1/4 内存且几乎无损
  （GSM8K 78.92→78.85、MATH-500 82.40→80.40）。

**Huginn：Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
Approach**（Geiping et al., 2025-02，arXiv 2502.05171）：循环块在**测试时展开任意深度**；
3.5B 参数 / 800B tokens；推理时把计算展开到 **~50B 参数等效**的算力仍能继续变好。
⇒ 循环的价值是"**测试时可买计算**"，不是"同等参数下 gratis 更强"。

**Universal Transformer**（Dehghani et al., ICLR 2019）：每 token 带 ACT（自适应计算
时间）在循环里提前退出 —— 这是"早退"的源头，也是后来"loop 会学成单步"批评的源头之一。

**Looped Transformers as Programmable Computers**（Giannou et al., 2023）：**理论上**
固定大小的循环 transformer 可模拟存储程序计算机（含循环/内存读写）—— 这是"循环能做
算法迭代（如 Bellman/DP 式价值迭代）"的唯一硬证据，但**只在合成任务、小规模**上验证过。

**诚实的边界**：以上没有一条是"在博弈树搜索（MCTS）场景里循环深度带来更强 agent"的
直接证据；而本工程自己的实测（模拟数 40→120 让胜率 42.2%→62.5%）说明在这类任务上，
**外部树搜索仍是更可靠的计算形态**。引用外部读数时按本工程惯例标【外部】。

---

## 3. 本工程里 loop 能接在哪里（结构 / 接口 / 成本）

### 3.1 现有 `SeqTransformerExpert` 的形状（用来算账）

| 量 | 值 | 来源 |
|---|---:|---|
| `SeqLen` = T | 90（每格一个 token） | `PPO_SEQ_LEN` |
| `featDim` | 19 | 1710/90 |
| `tokDim` | 64（`expertHidden`/`seqTokDim`） | 运行时 |
| `Heads` / `dk` | 4 / 16 | 编译期 |
| `Blocks` | 2（堆叠） | `PPO_SEQ_BLOCKS` |
| `dff` | 192 = 3·tokDim | 运行时 |
| 每专家参数 | **91,731**（1 块 ≈ 41,728） | `test_transformer [3]` |
| 每专家前向 MAC | **≈ 9.67 M**（1 块 ≈ 4.72 M） | `seq_transformer_design.md` §5.1 |
| 训练一步 | 反向 = 前向 **2.31×**（2026-10 修 `ikjk` 后） | 同上 §9.2.1 |
| 缓存 | ≈ 1.1 MB/专家；**同实例不并发前向、前向/反向成对** | 同上 §5.2/§9.1 |

### 3.2 四个可 A/B 的臂（一轮只变一个结构变量）

| 臂 | 结构 | 每前向块应用次数 | 专家参数 | 与谁单变量对照 |
|---|---|---:|---:|---|
| **A0** | 1 个块（≈ 现 `SeqPlain`） | 1 | ≈ 50,003 | 基线（最便宜的参照） |
| **A1** | 2 个块**堆叠**（现役骨干） | 2 | 91,731 | A2（同算力、差参数） |
| **A2** | 1 个块**循环 ×2** | 2 | ≈ 50,003 | A1（同算力、半参数） |
| **A3** | 2 个块**堆叠 + 循环 ×2**（共 4 次应用） | 4 | 91,731 | A1（同参数、双算力） |

A2 与 A1 的差别**只有"共享 vs 分开"**；A3 与 A1 的差别**只有"每模拟多算一遍"**。
两者都必须是"加一支"：`Backbone::SeqLoop`（短名 `seq-loop`），不动任何存量结构。

### 3.3 改动清单与验证手段（按 `iLayer` 契约与既有先例）

| 改动点 | 内容 | 落点 | 依据/先例 |
|---|---|---|---|
| 循环本体 | `SeqTransformerExpert` 增加 `LoopK`（编译期模板参数或运行时成员）；缓存按迭代 K 份（或反向重算前向，按 §9.2 的 D8/D9 纪律）；共享块参数的反向**累加**（`+=`，与 `SeqLayerNorm` 的 `dX` 同一条坑） | `src/rl/seq_transformer.hpp` | 现有 `BlockCache`/`backward` 循环同构 |
| 骨干接入 | `Backbone::SeqLoop` + `makeMoeLayer`/`pushBackbone` 分支 + 短名 + 构造参数透传 | `rl/ppo.h` / `ppo.cpp` | `Backbone::SeqPlain`/`ConvDense` 的做法：**不写第二份 iLayer 子类**，只加枚举值 |
| 权重自描述 | 必须写一行 `LOOP:k` 标记（`read` 与当前 K 不一致 ⇒ **响亮失败**），并给循环形态另起权重前缀（`weights/ppomcts_loop_agent.dat_actor/_critic`） | `tensor_codec.hpp` 白名单 + `Net::load` 预校验 | `POS2D`/`#TOKMOE` 两次先例；见下方"为什么必须" |
| 训练入口 | `train_bc` / `train_ppo` / `bench_agent_arena` 加 `--loop-k`（非 loop 骨干上设置 ⇒ 响亮失败，同 tok-moe 的 `--token-e` 纪律） | `test/*_main.cpp` | `token_moe_agent_2026_10.md` §2 同型 |
| 测试 | 新 ctest 目标 `test_loop_transformer`：FD（共享参数在 K 次循环上的梯度 == 中心差分）、K=1 逐位等价、往返与标记拒绝、每迭代增量读数 | `test/` | 复用 `test_transformer` 的 FD 框架 |

**权重自描述为什么必须（这是本工程被咬过两次的同型坑）**：A2 与 A1 的 paramCount
不同（50,003 vs 91,731），会被现有"总元素数 == paramCount"的指纹当场拒绝；但
**A3（2 块循环 2 次）与 A1（2 块堆叠）的 paramCount 完全相同** —— 若不加标记，
存量 A1 权重会被 A3 实例**静默加载并按新语义前向**（前向变贵 2 倍且结果不同，而
载入成功）。这正是 `seq_transformer_encoding_eval_2026_10.md` 修 `POS2D`/`POSROPE`
标记行、以及 `#TOKMOE:` 白名单存在的理由（"存得下、载不回"/"静默错位读入"）。

**接口与接线分寸**：按本工程纪律"加界面 agent 要动十几个构造点，不该和'验证结构假设'
混在一轮里"（`rl/ppo.h` 里 `LayerExperts` 那段原话）—— 建议 **P0–P2 只接库与工具**
（`train_bc` / `train_ppo` / `bench_agent_arena`），界面条目等读数出来再决定。

---

## 4. 四维评估

### 4.1 结构：可行（判断：**能**）

- 计算图没有新层型：循环 = 同一个 `SeqTransformerExpert` 内部把"块应用 1 次"改成"K 次",
  前向/反向/优化器/存盘/诊断全部走现有路径；风险集中在"缓存 ×K"与"共享参数梯度累加"。
- 与现工程"骨干只是 `Net` 链里的层"的架构天然契合（`Backbone::ConvDense` 把整层当一层用、
  `SeqPlain` 只放一层 `PPOSeqExpert` 都是同一做法，见 `ppo.h` 对应注释）。
- 验证手段完备：现有 `test_transformer` 的 FD/往返/子进程退出码框架可直接复用，
  两棵源码树 + 两个二进制的 A/B 纪律（`tb_expert_training_2026_10.md` §10.7）也适用。

### 4.2 训练：可行，但要把三个问题分开回答（这是 loop 真正值得做的理由）

1. **循环是否可学（BC 先验）**：BC 目标 = 对 AB 老师 soft 标签的 CE（`behavior_cloning_2026_10.md`），
   与循环深度无关，天然可训。K=2/4 在 BC 上的留出 CE / top-1 与 A1 对照，
   回答"在 AB 老师上，多轮计算到底学到了什么"。
   - 已知先验：本工程 BC 保真度**不是**棋力代理（`token_moe_agent_2026_10.md` §6.0.1：
     rl5 保真度更好、棋力却退化）；**并且** BC 保真度与参数量的关系在本规模已接近饱和
     （E4/t1 vs E8/t2、seq vs tok-moe 的 CE 差都在 0.03 nats 量级）。
2. **循环是否在做"多步计算"**：这是 loop 的核心假设，必须**自己量**——每迭代输出差
   ‖X_{t+1}−X_t‖ 随 t 的曲线（[L4] 诊断）。若 t≥2 后的增量 < 首轮的 10%，说明模型学到了
   "单步恒等"，循环退化成"K=1 的昂贵版"（文献里 loop 退化成单步是已知失效模式，
   Ouro 要学退出门就是因为默认倾向是"每个 token 都想早退"）。
3. **PPO 微调是否稳定**：`learnFromReplay` 等三条路径结构不变，但梯度路径长度 ×K
   （共享参数上 Σ 迭代），`clipGrad`/lr 需要按 K 重标定。这一步建议只在前两步出信号后做。

### 4.3 算力：线性乘在每模拟上，与搜索预算互斥（这决定"值不值"）

- **结构结论（不依赖机器）**：一次 MCTS 叶子估值 = 网络前向 1 次（现在无共享 trunk 时是
  actor + critic 两次前向，见 README 表）；循环 K ⇒ 每模拟前向 ×K。训练侧反向同理 ×K。
- **本工程数字**：seq 骨干每模拟 **2.07–2.39 ms**（两处口径：`token_moe_agent_2026_10.md`
  §5.3 的 actor+critic 口径 2.39 ms；README 表"1600 模拟 ≈ 5.96 s"折合 3.71 ms ——
  **口径不同，引用时不要混算**）；MLP 骨干 1600 模拟只要 0.23–0.39 s。
  循环 K=2 / K=4 的**估算**：每模拟 ≈ ×1.8~2 / ×3.6~4（块主体线性，固定项 embed/outProj/pos
  只做一次，占比小）。
- ⇒ 等价预算 = "降模拟数"：K=4 下同墙钟只能搜约 1/4 的模拟。而 40/64/120 模拟 →
  42.2%/50.0%/62.5% 这条曲线说明**少搜的代价不小**，所以循环必须靠"每股深度把叶子
  估值/先验做准"来还债 —— 这是 §6 闸门要量的事，而不是能事先论证的事。
- 一个现成的对照：**O17 共享 trunk**（token-MoE 一支）把每模拟前向 2 → 1（`rl/shared_trunk.hpp`），
  相当于"省一半前向"；若循环 K=2 与共享 trunk 组合，每模拟前向回到 1（但计算深度 ×2）。
  B 侧（critic）是否也循环、是否共享 —— 属于 P2 的变量，不要提前混进 P1。

### 4.4 棋力：本维最弱（先验读数反对）

本工程近期"结构增量 → 棋力"的读数（全部来自自家文档，200 局配对口径）：

| 实验 | 读数 | 结论 |
|---|---|---|
| token-MoE vs BC6k（3 臂） | 50.5% / 48.8% / 50.5%，材料差 CI 跨零（`token_moe_agent_2026_10.md` §6.4） | inconclusive |
| seq-plain vs tok-moe（同算力） | 52.8%，材料差 CI [−0.14, +0.08]（§6.5） | 分不出 |
| 结构改动 vs 保真度 | 路由只值 0.031 nats 却要 4 倍 FFN 参数（§6.5） | 参数效率买不到棋力 |
| 共享 trunk | 每模拟 −50%，棋力**未测**（O17） | 未知 |

⇒ 本工程**唯一稳定有效的杠杆是模拟次数**（`rl/ppo.h` 顶部）。loop transformer 大概率
属于"同档"，能读出差别的前提是 §6 的"等算力 vs 等时间"双口径设计，而不是"上就完了"。

---

## 5. 风险与陷阱（每条都给"怎么测出来"）

1. **静默权重语义改变**：A3 vs A1 paramCount 相同 ⇒ 存量权重被新语义静默加载。
   → 对策是 §3.3 的 `LOOP:k` 标记 + 独立前缀 + 子进程退出码测试（先例 `POS2D`/`#TOKMOE`）。
2. **循环退化**（每轮只做同一件事）→ [L4] 每迭代增量曲线；判据：t≥2 的增量 < 首轮 10% 即退化。
3. **BPTT 稳定性**：梯度范数随 K 的曲线；K 课程（1→2→4 递增，别一上来就 8）；注意共享
   参数梯度是**累加**（`+=`），与 `SeqLayerNorm` 的 `dX` 同一条坑（`test_transformer [5c2]`）。
4. **与 C1–C7 重叠**：循环是"网络内 CoT"，C7 是"搜索内 CoT"（PV 抽取 + 定招复核 + 候选带，
   见 `agent_optimization_plan_2026_11.md` §4）。一轮只动一个变量；不要把 loop 与 C7
   默认档混在同一 A/B 里。
5. **缓存纪律 ×K**：同实例不并发前向、前向/反向成对（`seq_transformer_design.md` §9.1）；
   循环把中间量放大 K 倍，内存与"忘了配成对"的坑同步放大。
6. **预算口径**：界面若接这一支，1600 模拟的预算必须按实测重算（同 tok-moe 从 800 提到
   1400 的处理）；不接界面就没有这个问题 —— 这也是建议先只接工具的理由。

---

## 6. 推荐路线（P0–P3，每步带 Go/No-Go）

### P0 概念探针（约半天，不接骨干、不改生产代码）
- 用现成 `SeqTransformerExpert` 手写一个最小 loop（或先写 8–16 个真实局面上的
  `probe` 式读数），验证：K=1 与 `Blocks=1` 逐位相同；K=2/4 的 FD（共享参数梯度）；
  逐迭代增量曲线。
- **Go**：三条都过（K=1 逐位；FD ≤ 1e-4；增量曲线能读出"每轮做了什么"）。

### P1 BC A/B（约 1–2 天，四臂 A0/A1/A2/A3）
- 协议照抄 `behavior_cloning_2026_10.md`：同一 teacher（AB 深度 3 的 soft 标签）、
  同一批局面、同 seed、同更新次数；另加"同墙钟"第二口径（验证"花同样的时间"谁更好）。
- **Go**：A2 或 A3 的留出 CE ≤ A1（≤ +0.01 nats 视为持平）**且** [L4] 曲线非退化。
  若 A2 在 CE 持平的同时参数只有一半，也记录（参数效率本身不是棋力，但值得进报告）。
- **No-Go**：A2/A3 的 CE 显著劣于 A1（> +0.05 nats）或增量曲线在 t≥2 已退化 → **停**，
  把读数写进本文件 §6.3 与本文件头部的状态行（本工程惯例：负面结果同样记账）。

### P2 等预算 arena（约 1–2 天）
- 200 局配对（`bench_agent_arena` / `test_match` 口径）：A2/A3 vs **现役 seq**，
  两组口径分开报：
  ① **等模拟数**（双方同 1600 sims，A2/A3 单局更慢）—— 回答"循环的深度值不值"；
  ② **等墙钟**（A2/A3 按实测降 sims 到 ~1/K，如 400）—— 回答"同样的时间谁更强"。
- **Go**：decisive ≥ 40、得分率 ≥ 55%（Wilson 下界 > 50%）、材料差 95% CI 不含 0；
  只有在这个闸门通过时才继续 P3。**No-Go**：decisive 下打平/不可分辨 → **停**（不追加
  参数、不接界面），结论按"inconclusive"记 —— 与 token-MoE 那一轮的止损一致。

### P3 仅 P2 过关时（约 2–3 天，单独一轮）
- PPO 微调（`train_ppo --backbone=seq-loop --loop-k=...`，lr/clip 按 K 重标定）；
- 自适应 K（Ouro 式退出门）作为**独立**实验臂，不与固定 K 混；
- 权重落盘走 `weights/ppomcts_loop_agent.dat_*`（带 `LOOP:k` 标记）。

### 明确不做（本轮）
- 不把 loop transformer 当作"替代 MCTS 的隐式搜索"来训练（§7 判定：证据不支持）；
- 不动 C7 默认档、不动存量权重、不提前接界面；
- 不在这一轮同时上 (b) 循环潜变量臂（两个循环概念混在一轮 = 无法归因）。

---

## 7. 结论（分档判定表）

| 问题 | 判定 | 依据 | 建议动作 |
|---|---|---|---|
| 内核/接线能否做 | **可行 ✅** | §3：复用现成 BPTT/优化器/存盘；改动集中、可测 | 按 §6 P0–P1 动手（预算 ~3 天） |
| BC/训练能否做 | **可行 ⚠**（需 K 课程与重标定） | §4.2；BPTT 路径长度 ×K | P1 里先 K=1→2→4 课程 |
| 是否提升棋力 | **低预期 ⚠**（默认打平） | §4.4 先验读数：所有结构增量都 inconclusive；唯一杠杆是模拟数 | 先过 P2 闸门，不过就止损 |
| 能否替代 MCTS（no-search agent） | **不推荐 ❌** | 外部证据（Ouro/Huginn）支持"循环=更好的单步推理"，不支持"循环=搜索"；本工程搜索杠杆是实测唯一有效 | 不做；若做也只当离群探针 |
| 是否"用 loop transformer 做 LLM agent" | **不在本栈 ⚠** | §0(3)：收益来自 7.7T tokens 级预训练 | 只借鉴形态（骨干 + 退出门），不承诺 |

**一句话**：**内核可行、便宜，值得做；棋力大概率打平，必须用双口径对照来回答；
"用 loop 替代搜索"不做。**

---

## 8. 问答记录（2026-12 追加）

> 本节把本会话围绕本主题的三个追问与回答收进来（原话摘要，不重写正文；正文口径以 §0–§7 为准）。

### 8.1 Q：分析使用 loop transformer 实现 agent 的可行性

**A（结论摘要，全文见 §0–§7）**

- **分三档**：① 内核/接线**可行且便宜**（在 `SeqTransformerExpert` 上把"块堆叠"换成
  "块循环 ×K（权重共享）"，复用现成 BPTT/优化器/存盘；估算 ~1 天内核 + 1 天接线与测试）；
  ② 棋力**低预期**（本工程唯一测出过棋力的杠杆是模拟次数 40/64/120 → 42.2%/50.0%/62.5%，
  循环 K 次把每模拟代价乘 ~K、与 MCTS 抢同一份预算；近期结构增量在 200 局配对上全部
  inconclusive）；③ **"Ouro 式 LLM agent"不在本栈**（收益来自 7.7T tokens 级预训练）。
- **四个单变量臂**：A0（1 块）/ A1（2 块**堆叠**，现役）/ A2（1 块**循环 ×2**，同算力半参数）/
  A3（2 块**循环 ×2**，同参数双算力）。
- **两个必须提前防的坑**：A3 与 A1 的 paramCount 相同 ⇒ 权重必须自描述 `LOOP:k` 标记
  （否则存量权重被静默按新语义加载，与 `POS2D`/`#TOKMOE` 同型）；循环退化要自己量
  （每迭代输出差）。
- **路线**：P0 探针（半天）→ P1 BC 四臂（1–2 天）→ P2 等预算 arena（1–2 天，**等模拟 vs
  等墙钟双口径**）→ P3 仅过关后做 PPO 微调；明确不做：不替代 MCTS、不动 C7 默认档、不提前接界面。

### 8.2 Q：预计推理时间需要多少？对于象棋游戏是否值得实现？

**A（推理时间估算）**

口径：推理 = 每次 MCTS 叶子估值的前向 ×K；现役 seq 骨干 **1600 模拟 ≈ 5.96 s/手**
（3.71 ms/模拟，含 actor+critic 两遍前向与 MCTS 开销）。绝对值随机器漂 5~6 倍
（`seq_transformer_design.md` §8.4），下表只当量级：

| 配置 | 每前向块应用 | 每模拟（估算） | 一手 @1600 sims | 一手 @等墙钟 |
|---|---:|---:|---:|---:|
| MLP E8/t2（对照） | — | 0.14–0.25 ms | 0.23–0.39 s（实测） | 同左 |
| conv E4/t1（对照） | — | 2.51 ms | ~4.0 s（实测） | 同左 |
| seq 现役 A1（2 块堆叠） | 2 | 3.71 ms（实测） | **~6 s（实测）** | 同左 |
| **A2：1 块循环 ×2** | 2 | ≈ 3.7 ms | **≈ 6 s** | 同左（≈ 与现役同墙钟） |
| **A3：2 块循环 ×2** | 4 | ≈ 7.4 ms | **≈ 12 s** | ≈ 800 sims ≈ 6 s |
| A2 若 K=4（1 块 ×4） | 4 | ≈ 7.4 ms | ≈ 12 s | ≈ 800 sims ≈ 6 s |

- A2 与现役**等算力** ⇒ 每手 ~6 s 不变；**A3 是唯一"每手变贵 2×"的臂**（~12 s，或降 sims
  到 ~800 维持 ~6 s）。
- 参照：MCTS-800 ≈ 1.0 s/手、AB 深度 4 ≈ 90 ms/手 —— 循环骨干本身每步就贵 1~2 个数量级
  （对 MCTS ≈ 6×，对 AB ≈ 50–60×），这不是 loop 带来的新问题。
- 可叠加的省时杠杆：O17 共享 trunk（每模拟前向 2→1）、叶子只跑 critic、自适应 K / 只对
  根节点循环。训练侧同步 ×K（BC 现读数 1000 局面/104 更新 145.1 s，A3 ≈ 290 s，估算）。

**A（对象棋值不值得）——分两种目标**

- **目标"棋力"：不值得优先做。** ① 搜索是唯一测出过的杠杆（40→120 sims：42.2%→62.5%）；
  ② 近期结构增量全部 inconclusive、BC 保真度≠棋力；③ 外部证据（Ouro/Huginn）来自
  预训练 + 推理任务，不是"完美信息博弈 + 强搜索"；④ "同预算买深度"的便宜路径已被 conv
  （2.51 ms/模拟、对 MCTS 61.0%）与 MLP（0.14 ms/模拟）占领，循环的边际价值必须先超过
  "便宜骨干 + 多搜"这个基准。
- **目标"研究/探针"：值得做 1 周的小版本，只做到 P2 闸门。** 它回答本工程没碰过的
  "网内计算能否替代部分搜索"；A2 手时间不变、风险可控；可用现有 2 块权重先做
  "再跑一遍 trunk"的零训练上界探针。
- **正式做的时机**：目标转向低搜索/无搜索场景（实时应用、API 化的 LLM agent 中下棋）时。
- **量化判据**：等墙钟 A3@~800 vs 现役 seq@1600，200 局配对 **decisive ≥ 40、胜率 ≥ 55%
  （Wilson 下界 > 50%）** 才算值得；先验判断达不到（历史结构增量全 inconclusive）。
- **一句话**：推理代价 1–2×、内核便宜；作为棋力路线不值得，作为 latent search 探针值得，
  真正有价值的形态是选择性/自适应循环。

### 8.3 Q：loop transformer 循环结构对于象棋游戏应用在哪里？有什么优势？

**A（落点）**：象棋是完美信息博弈、单手局面内迭代，循环只能落在四个座位（明细见 §1.1 与本节的表）：

| # | 座位 | 循环什么 | 对应传统做法 |
|---|---|---|---|
| (1) | MCTS **叶子估值**（critic） | 价值头下多次应用共享块 = 潜空间"价值精修" | 给叶子更深的网 / 多算 |
| (2) | 扩张节点**先验**（actor） | 策略头下多次应用 = 潜空间"策略改进" | PUCT 先验质量 |
| (3) | **根节点策略** | 根上多循环一次，近似根搜索的分布平滑 | 根搜索 + Dirichlet |
| (4) | **训练前向**（BC/PPO/arena） | 同一条网、同口径 | — |

**明确不是它的位置**：跨手记忆（那是 LSTM/Mamba 的活，工程已有 drpg/mpg/qlstm）、
走法生成/合法性/终局判定（规则引擎的活）。

**A（优势，按可信度排序）**

1. **等算力下"单点深度 vs 搜索广度"的显式旋钮（最实际）**：现有每模拟代价固定，循环 K
   给出"单节点深度"新自由度；配 Ouro 式学习退出门 → 难度自适应 K = **时间管理原语**
   （关键局面多算、简单局面早退）。外部证据：Huginn 训练 4 次、推理可扩到 ~50B 等效算力
   仍变好；Ouro T=4 最优、T>4 仅轻微下降。
2. **"隐式迭代加深"的潜力（最有意思，但只是假设）**：AB 靠迭代加深，循环每轮也是同一
   算子再应用一次；可让**第 r 轮循环对齐 AB 深度 r 的软标签**（BC 的 `--soft-depths` 口径
   天然支持）。理论根是 Giannou et al.（循环 transformer 可执行 DP/迭代）；棋类无直接证据。
3. **参数效率（A2 半参数）**：本工程口径下收益小（seq 专家本来只有 91,731 参数，大头
   529 MB 是已弃用的 TB 专家）——**别拿它当理由**。
4. **与 C7 形成对照**：C7 = **+37.5% 模拟**（1925 次，PV 抽取 + 定招复核 + 候选带）换
   搜索内 CoT；loop = **×K 每模拟**换网内精修。两者可放同一张"等墙钟"表里比。

**A（劣势与边界）**：MCTS 已有迭代且用**真实走法生成**，绝杀/兑子这类硬信号不是残差流
能逼近的；循环有退化风险；外部证据场景错位；A3@1600 = 12 s/手，只能靠降 sims 保 6 s，
届时"循环 vs 搜索"就是同预算硬碰硬（先验大概率打平）。

**A（结论——优势的真实形态）**：对象棋最有价值的不是"整网循环 K 次"，而是**选择性循环**：
① **critic-only loop**（叶子估值精修，最便宜的最小试验，~3 天可出读数）；② **难度自适应 K**
（退出门 / 与 C5 思考头联动）；③ **隐式迭代加深**（研究赌注，BC 口径天然支持）。
前两条是工程增强、第三条是研究赌注；只有第一条投入产出比说得过去。

**一句话**：循环在象棋里只能落在"单手局面内的计算深度"上 —— 优势是"把每节点深度变成
可调旋钮 + 潜在的隐式迭代加深"，不是精度或参数效率；MCTS 的真实搜索始终压它一头，
值得做的只是 critic-only + 自适应 K 这一小步验证。

---

## 9. 实现状态（2026-12 落地记录）

### 9.1 已实现（对应 §3.3 的改动清单）

| 层 | 文件 | 内容 |
|---|---|---|
| 内核 | `src/rl/seq_transformer.hpp` | `SeqTransformerExpert` 增加循环深度：`loopK` / `enableLoop(K)`（缓存按"块×迭代"重建，**不碰权重、不画随机数**）、`slotOf/cacheSlotCount/hasLoop/loopDepth/loopDescribe`、forward/backward 的 K 次权重共享应用（反向按块降序+迭代降序，共享参数梯度**累加**）、权重自描述 `#LOOP:<k>`（K>1 才写）+ `read` 的 `failLoop` **响亮失败**、`copyTo`/`softUpdateTo` 的循环深度不一致警告、`recordLoopSnapshots`（逐迭代残差流快照，退化读数）；与 token-MoE **互斥**（双向拒绝） |
| 编解码 | `src/rl/tensor_codec.hpp` | `isMetaMarkerLine` 白名单加 `#LOOP:` 前缀（负载只允许数字/冒号，截断/乱码行仍被拦） |
| 骨干 | `src/rl/ppo.h` / `ppo.cpp` | 新枚举 `Backbone::SeqLoop`（短名 `seq-loop`）；`PPOSeqLoopExpert = SeqTransformerExpert<90,4,1>`（**A2 形态：单块**）；构造参数 `loopK`（默认 0，SeqLoop 上 <1 **响亮 abort**）；`backboneName/backboneKey/parseBackbone` 接线 |
| Agent | `src/ppomcts_agent.h` / `.cpp` | 构造参数 `loopK_` 透传 + 只读 `loopDepth()` |
| 工具 | `test/train_bc_main.cpp` / `test/train_ppo_main.cpp` / `test/bench_agent_arena_main.cpp` | `--agent=ppo-seqloop` + `--loop-k`；`--backbone=seq-loop` + `--loop-k`；`--backbone-ppo-a/b=seq-loop` + `--loop-k-ppo-a/b`（默认 2 = A2 并打印；非该骨干上显式给 ⇒ **响亮失败**） |
| 测试 | `test/test_loop_transformer_main.cpp` + `CMakeLists.txt` | `test_loop_transformer` 进 ctest（见 9.2 的六节） |

### 9.2 测试读数（`test_loop_transformer`，2026-12）

构建：`cmake --build <build> --target test_loop_transformer`（RL_CORE 重编后约 3 min，目标本身 ~10 s）；
运行：`ctest -R test_loop_transformer` 或直接跑 exe。**结果：34 断言 0 失败**（同一二进制，2026-12-05）。

| 节 | 钉住的行为 | 读数 |
|---|---|---|
| [L1] | `loopK=1` 与堆叠**逐位相同**（同一份权重，前向输出 + 全部参数组梯度 + 输入梯度） | 全部逐位 0 偏差（`memcmp` 比较，无容差） |
| [L2a] | A2（1 块×2）共享参数解析梯度 == 中心差分；**累加**语义 | 25 项参数组最差相对误差 **3.4e-3**（`pos[45][60]`）；输入梯度（\|ei\| 最大 8 坐标）最差 **1.2e-4** |
| [L2b] | A3（2 块×2，共 4 次应用）同上 | 最差相对误差 **7.9e-3**（`embed.w[31][jnz]`）；输入梯度最差 **1.4e-4** |
| [L3] | 往返逐位一致；`#LOOP:2` 标记在；**错配两种方向都响亮失败** | 往返 0 偏差；`--loop-wrong-k` 与 `--loop-stacked-file` 子进程退出码均 = **3**（abort） |
| [L4] | 每迭代残差流增量；`FIN == 最后一次快照` | ‖X1−X0‖² = **8.30e+02**、‖X2−X1‖² = **1.23e+03**、‖FIN−X2‖² = **0.0**（逐位相同） |
| [L5] | `withGrad=false` 循环前向可用且不分配梯度 | 通过（wq/LN 的 g 大小 = 0） |
| [L6] | 参数量与 K 无关；`paramBreakdown` 之和 == `paramCount` | A2 = **50,003**、A3 = **91,731**（K=1/2/4 都不变） |

> 【口径】[L2] 的坐标选择按 `|梯度|` 最大项取（第一版 `wk` 用了固定下标 `[5][9]`，
> 恰好落在 5e-3 的小梯度上，相对误差 2.4e-2 —— 量到的是 float32 差分的噪声地板而不是实现，
> 与 `test_transformer` §8 的"输入梯度挑大坐标"是同一条教训）。
> 回归：`test_transformer`（33 断言）与 `test_ppo_backbone`（79 断言）在同一轮均 0 失败。

### 9.3 P1 冒烟（BC 三臂，小规模）【2026-12 实测】

协议（三臂完全相同）：`train_bc --positions=300 --depth=3 --soft=1 --soft-depths=3
--epochs=4 --batch=64 --lr=0.002 --seed=20240901 --holdout=5`，teacher = AB 深度 3 的软标签。

| 臂 | 结构 | 训练段 | 留出 top-1 | 留出 CE | 留出 KL (CE−H(t)) |
|---|---|---:|---:|---:|---:|
| **A0** `ppo-seqplain` | 1 块 ×1 次 | 2.9 s | **25.00%** | 3.0107 | 2.5807 |
| **A2** `ppo-seqloop --loop-k=2` | 1 块 ×2 次（权重共享） | 2.9 s | 21.67% | **2.9378** | **2.5078** |
| **A1** `ppo-seq` | 2 块堆叠（现役） | 2.9 s | 21.67% | 3.0225 | 2.5925 |

读数（诚实口径，60 条留出样本）：
1. **A2 vs A1**（同算力、半参数，这是主对照）：留出 CE **2.9378 vs 3.0225（−0.085 nats）**、
   top-1 相同（21.67%）。方向对 A2 有利，但 0.08 nats 在 60 条留出上**不足以分出差别**
   （与 token-MoE §6.5 的"0.03 nats 量级"同档）——**inconclusive，不出结论**。
2. **A0（最便宜）top-1 反而最高、CE 最差**：典型的小样本噪声/口径摆动，不能当"1 块一遍更好"。
3. 三臂训练段墙钟都是 **2.9 s**（算力确实同档：A2 的 2 次应用 == A1 的 2 块）——
   界面口径下"等墙钟"与"等算力"在 A2/A1 上是同一件事。
4. 结论与 §4.4 的先验一致：**小规模 BC 上 loop 打平**；是否值得继续只看 P2（等预算 arena
   200 局）这一道闸门，读数出来之前不接界面、不动 C7 默认档。

### 9.4 P2 等模拟 gate（200 局配对）【2026-12 实测】

协议：`bench_agent_arena --mode=match --a=ppo --b=ppo --backbone-ppo-a=seq-loop
--loop-k-ppo-a=2 --backbone-ppo-b=seq --games=200 --sims=200 --temp=1.0
--paired-openings --seed=41`；两侧权重都由同一份 BC300（seed 20240901）各自存盘后载入
（`--load-a=build/_loop_p2_A2 --load-b=build/_loop_p2_A1`）。即 §6 P2 的**口径 ①（等模拟数）**。

| 项 | 读数 |
|---|---|
| 比分 | A2（seq-loop K=2）**67 胜** / A1（seq 2 块堆叠）**64 胜** / **和 69**（将杀 131，台架截断 69 = 34.5%） |
| 得分率 | **50.7%**，Wilson [43.9%, 57.6%] → **inconclusive**；排除截断 51.1% [42.7%, 59.5]（n=131） |
| 配对检验 | 100 对 / 每对得分均值 **1.015**（H0=1.000）/ t=+0.26 / p=0.7986 不显著 |
| 终局材料差 | A−B 平均 **−0.0**，95% CI **[−0.13, +0.05]**（n=200, sx=0.65）→ **材料上分不出差别** |
| 每步耗时 | A 213.4 ms vs B 214.0 ms（**1.00x**）；搜索节点 1,556,200 vs 1,556,000 |
| 总耗时 | 3369.8 s（**16.85 s/局**） |

**判定（按 §6 的 Go/No-Go）**：decisive = 131 ≥ 40 **通过**；但得分率 **50.7% < 55%**、
材料差 CI **跨零** ⇒ **No-Go**。按计划：**停** —— 不接界面、不动 C7 默认档，
结论记为 **inconclusive**（与 P1 BC 冒烟 A2 vs A1 −0.085 nats inconclusive 同向）。

**为什么这个"打平"本身就是答案**：A2 与 A1 是**同算力、半参数**的一组对照（1 块×2 vs
2 块堆叠，P1 三臂墙钟同为 2.9 s）。200 局上两者在得分率与材料差上都分不出 ⇒
"循环深度（权重共享）在本规模/本任务上**不产生可测的棋力差别**"，与 §4.4 的先验一致
（结构增量在 200 局配对上普遍 inconclusive、模拟数才是唯一测出过的杠杆）。

**未跑（时间预算内不做）**：
- 口径 ②（等墙钟：A2 降 sims）：本轮 A2 与 A1 每步耗时 1.00x，在"等模拟 = 等墙钟"的
  A2/A1 对照上没有额外信息；只有 A3（2 块×2，每步 ~2×）才需要单开这一口径。
- A3 的 200 局 gate、P3 的 PPO 微调与自适应 K（退出门）—— 按 §6 只有 P2 过关才做，
  本轮 No-Go ⇒ 不触发。

**复现命令**（本机实测 56.2 min，逐局 CSV 在 `build/loop_p2_200_games.csv`）：
```bat
:: 1) 两个臂各自 BC300 并存盘 (同 seed, 同协议)
train_bc --agent=ppo-seqloop --loop-k=2 --positions=300 --depth=3 --soft=1 --soft-depths=3 ^
         --epochs=4 --batch=64 --lr=0.002 --seed=20240901 --holdout=5 --save=build/_loop_p2_A2
train_bc --agent=ppo-seq --positions=300 --depth=3 --soft=1 --soft-depths=3 ^
         --epochs=4 --batch=64 --lr=0.002 --seed=20240901 --holdout=5 --save=build/_loop_p2_A1
:: 2) 200 局等模拟配对
bench_agent_arena --mode=match --a=ppo --b=ppo --backbone-ppo-a=seq-loop --loop-k-ppo-a=2 ^
         --backbone-ppo-b=seq --load-a=build/_loop_p2_A2 --load-b=build/_loop_p2_A1 ^
         --games=200 --sims=200 --temp=1.0 --paired-openings --seed=41 ^
         --csv=build/loop_p2_200.csv --games-csv=build/loop_p2_200_games.csv
```

---

### 9.5 接入 chess 程序（2026-12，用户口径："接入 chess 程序"）【已实现】

> ⚠ 决策口径：P2 gate 是 **No-Go**（§9.4，50.7% < 55%），按 §6 的默认动作是"停、不接界面"。
> 用户随后明确要求"接入 chess 程序" ⇒ **按用户口径执行**，并在界面名字/文档里写清楚
> "这是对照臂，不是更强"——不让 P2 的读数被这条接线掩盖。

**新界面 agent：`AGENT_PPOMCTS_SEQLOOP`**（下拉框名 **"PPO+MCTS (seq主干/循环深度)"**，
与 seq 的 2 块堆叠、seqplain 的无路由并排，三者共用同一套搜索/训练/评估）。

| 项 | 口径 |
|---|---|
| 骨干 | `Backbone::SeqLoop` = 1 块 seq transformer 应用 **loopK=2** 次（权重共享），E=4 top-1 的棋盘级 MoE |
| 与谁单变量对照 | `AGENT_PPOMCTS`（seq，2 块堆叠）：**同算力、半参数**；`AGENT_PPOMCTS_SEQPLAIN`（1 块一遍）：**同参数、双算力** |
| 权重前缀 | `weights/ppomcts_seqloop_agent.dat_actor` / `_critic`（带 `#LOOP:2` 标记；与 seq/seqplain **互不通用**，错配载入**响亮失败**） |
| 临时前缀 | `weights/_temp_train_ppomcts_seqloop`（命中 `weights/_temp` 前缀检查） |
| 位置编码 | 2d（`PPOMCTS_POS_MODE`，与 seq/seqplain 同口径；`POS2D` 与 `#LOOP:2` 两个标记行同时存在） |
| 模拟预算 | `PPO_SIMS`（与 seq 同档；P2 实测每步 213 ms @200 sims，与 seq 的 214 ms 同量级） |
| 奖励 / 档位 / 融合 | 奖励 = 类默认（None）；**不拿** C7 思维链档位；不做叶子融合 —— 这一支要回答的是"循环深度值不值"，多挂一个开关就多一个变量 |

**接线落点（按 `kPpoVariants[]` 表 + 9 处 switch 的既有结构逐项补）**：

1. `chessboard.h`：枚举 `AGENT_PPOMCTS_SEQLOOP`（追加在末尾）+ 常驻指针
   `m_sfPPOMCTSSeqLoop` + `valueProbeOfSupported` + `bgThink/bgDecide` 声明；
2. `chessboard_agentprofile.cpp`：`kPpoVariants[]` 加一行（新列 `loopK=2`）+
   `makePpomctsSeqLoopAgent()` 唯一构造点 + `kTmpWeightsTable` 一行；
3. `chessboard_agentfactory.cpp`：`kWeightAgents[17]`（+`chessboard_internal.hpp` 的
   `extern ... [16]` 同步改成 17）+ `weightFilesOf` 的两文件分支；
4. `chessboard_agentinstance.cpp`：实例获取 / 构造 / save / load / 带权路径表 / hasInstance /
   loadModel 的按需构造（7 处）；
5. `chessboard_agentmeta.cpp`：显示名 / canExplore / 学习口径奖励 / 模拟预算表 / 非参数复位（5 处）；
6. `chessboard_lifecycle.cpp`：静态指针定义 + `startupLoad` 预加载块（+ `chessboard_weightio.cpp`
   的临时路径前缀检查）；
7. `chessboard_bgtrain.cpp`：跨轮池 `isPpo` 名单 / 训练轮 dispatch + `bgTrainRound_PPOMCTS_SEQLOOP`
   / `kBgTrainableAgents[]` / 种子权重写盘 / 权重同步回主 agent（+ `AGENT_COUNT` 哨兵 27→28）；
8. `chessboard_think.cpp`：终局回填名单 / 人机终局广播名单 / `aiThinkRawLocked` 与
   `decideOnEnvRawLocked` 的 dispatch + 两个分支函数（6 处）；
9. `chessboard_bc.cpp`：BC 学生名单 + 采集 dispatch（2 处）；`chessboard_diagnostics.cpp`：
   自检面板 / MoE 负载面板（与 seq 同口径，有棋盘级 MoE）/ 值校准（3 处）；
10. `mainwindow.cpp`：下拉框一条 + 可存权重名单 + "全部模型自检"名单（3 处）；
11. `test/gui_seq_wiring_main.cpp`：显示名表 / 预算表 / 元数据表（加进"新类型必须登记"的两张表）。

**验证读数（同一轮构建后）**：

| 检查 | 读数 |
|---|---|
| 构建 | `chess` / `train_bc` / `train_ppo` / `bench_agent_arena` 全部通过（第一次挂在 `kWeightAgents[16]` 定长声明 → 改 17 后过） |
| `test_gui_seq_wiring` | **89 条断言 0 失败**（显示名两两不同 / 预算与 seq 同档 / canExplore / 前缀 / 文件清单 / 档位不落在这一支） |
| 回归 | `test_loop_transformer` 34/0、`test_ppo_backbone` 79/0、`test_transformer` 89/0 |
| 2d + loopK 往返 | `train_bc --agent=ppo-seqloop --loop-k=2 --pos=2d --save=...` 存盘 → `bench_agent_arena --pos-ppo-a=2d --load-a=...` **载入成功**（`POS2D` 与 `#LOOP:2` 并存）；两局对局正常跑完 |
| GUI 启动 | `chess.exe` 启动后存活 10 s 无崩溃（新 agent 未预载 —— `weights/` 下还没有它的权重文件，属预期；自检/日志无异常） |

**已知边界**：这一支在界面上的**棋力结论仍是 P2 的 inconclusive**（§9.4）；接界面只代表
"可对弈/可训练/可读数的通道已通"，不代表它更强。要让它在界面上有强度，就得先有训练轮
（BC 先验 + 后台训练会写 `weights/ppomcts_seqloop_agent.dat_*`）。

---

## 10. 参考

**本仓库**
- `chinesechess/docs/seq_transformer_design.md`（骨干结构、FD 验证、代价分解、计时口径 §8.4）
- `chinesechess/docs/token_moe_agent_2026_10.md`（结构增量 → 棋力的先验读数 §6.0/§6.4/§6.5）
- `chinesechess/docs/behavior_cloning_2026_10.md`（BC 口径与 `A − P` 读数）
- `chinesechess/docs/agent_optimization_plan_2026_11.md` §4（C1–C7 思维链；C7 默认档）
- `chinesechess/docs/seq_transformer_encoding_eval_2026_10.md`（权重自描述标记的两次事故）
- `src/rl/ppo.h`（骨干枚举、预算账、`SeqPlain`/`LayerExperts` 的"加一支"纪律）
- `src/rl/shared_trunk.hpp`（O17 共享 trunk：每模拟前向 2 → 1）

**【外部】**
- Ouro：[ouro-llm.github.io](https://ouro-llm.github.io/) · arXiv 2510.25741
- Huginn（Recurrent Depth）：arXiv 2502.05171
- Universal Transformers：Dehghani et al., ICLR 2019
- Looped Transformers as Programmable Computers：Giannou et al., 2023
