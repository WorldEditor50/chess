# Tjong 风格训练：AWR + fan backward + 和棋稠密化 + 辅助任务（2026-12-18）

> 规则 10 的评估文档（现状测绘 / 落点与契约 / 分阶段计划+验收 / 风险与待决策）。
> 参考对象：麻将 agent **Tjong**（CAAI Trans. Intell. Technol. 9(4), 2024）——
> 分层决策 + **fan backward 奖励回溯**（`r = Σ_i (hand_hu_i − d_i)·score_i`）+ FSP 对手池。
> 本工程要移植的不是它的网络结构，而是**三件训练口径**：
> (1) AWR 的加权回归更新；(2) 终局奖励按"赢得多彻底"加权（fan backward）；
> (3) 和棋稠密化（本游戏特有的那一条：**和棋占训练局 87%**）。
> 外加一条辅助任务：**站在对方位置思考决策**（预测对手的决策分布）。

---

## 1. 现状测绘（全部是实测数字，不写印象）

| 事实 | 读数 | 出处 |
|---|---|---|
| 训练局里判和的占比 | **87%** | `src/rl/ppo.h` 顶部（判和是训练局大头） |
| 和棋的终局值 | 恒 **0**（`drawRewardFraction=0`；`KILL_DRAW_REWARD_FRACTION=0.0f`） | `chessboard_agentprofile.cpp`、`ppomcts_agent.h` |
| 终局值的可能取值 | 只有 **+1 / 0 / −1** ×`terminalRewardScale()`；"碾压"与"对手送将"在价值目标上无差别 | `ppomcts_agent.cpp::commitEpisode` |
| 策略更新口径 | `learnFromReplay` = PPO ratio + clip（信任域 `p_old` 在入库时算） | `src/rl/ppo.cpp` |
| 已有监督路径 | `bcGradSparse`（合法列掩码 + `p−t` 的解析梯度，被 `test_bc` 的解析/差分闸门钉住） | `src/rl/ppo.cpp`、`test/test_bc_main.cpp`（167 断言） |
| 已有的辅助头 | 只有共享口径的 **think 头**（2 个标量信号：目标熵、\|价值目标\|），且**只在 `Heads::Shared` 骨干上建** | `src/rl/ppo.cpp` 507–520、1628–1648 |
| 训练流程 | SFT 50 轮 → vs mcts-800 50 轮 → vs ab-1..4 50 轮 → 混合 50 轮；rollout 64 手；SFT 用软目标 | `docs/agent_training_flow_2026_12.md` §1 |
| 棋力天花板 | vs mcts-800 **96.9%**；vs ab-4 只有 **31.2% @sims=20000**（等时打不过，缺口在搜索结构） | `docs/agent_strength_eval_2026_12.md` §11–§13 |
| ab-5 软目标 SFT | r25 vs ab-2 43.8% → **r50 0.0%**（退化，已停） | `docs/agent_training_flow_2026_12.md` §5 |
| CoT loss 差异的真因 | 不是"思维链更聪明"：plain-mlp 的 V 均值 **+0.1286**（偏置），mlp-cot **−0.0008** ⇒ 那条"loss 减半"有 ≈0.017 来自均值偏置 | 同上 §7-bis |

**结论（为什么现在做这件事）**：
1. 终局信号**只有三个取值**，而池子里 87% 的样本落在值 0 上 —— 这些样本的 MC 目标全是常数，
   critic 学不到东西，策略项也分不出"优势守和"与"劣势侥幸和"。这是**训练信号层面的天花板**，
   不是网络或搜索容量的问题；
2. PPO 的 ratio/clip 在**跨轮陈旧样本**上很脆（`p_old` 是入库那一刻算的）；
   AWR 用一个**纯监督**的目标替代它，且完全可以复用已被闸门钉死的 `bcGradSparse` 数值路径；
3. 现有辅助头（think 头）只吃两个标量，没有"对手视角"的任何监督，
   而**对手建模**恰恰是这类不完全信息/强对抗游戏里最便宜的先验（对手下一步的分布我们**已经采到了**）。

---

## 2. 落点与契约

### 2.1 S1 · 奖励层（已实现）

| 旋钮 | 默认 | 生效点 | 语义 | 回退 |
|---|---|---|---|---|
| `PPOMCTSAgent::drawDenseScale` | **0.0f** | `commitEpisode` 的 `terminalIsDraw` 分支 | 和棋终局值 `= drawTerminalValue() + scale × scoreLastMover` | 设 0 |
| `PPOMCTSAgent::fanBackwardScale` | **0.0f** | `commitEpisode`，入口处（`applyPotentialShaping` 之前） | 真终局值 `+= scale × scoreLastMover` | 设 0 |
| `PPOMCTSAgent::finalScoreLastMover(traj)` | — | 上面两处的**唯一**写法 | `= −trajectory.back().potential`（最后一步走子方视角，∈(−1,1)） | — |

* **视角**：`potentialOf(colorToMove)` 是**走子方视角**；`trajectory.back().potential` 记的是
  **落子后**局面 = 轮到对手走 ⇒ 取负才是**最后一步走子方**的价值。`finalOutcome` 也是这个视角。
  视角错不会报错，只会把"优势但和棋"学成"该庆幸" ⇒ 所以只留一个函数、两处都读它。
* **默认逐位不变**：`0.0f * x == 0.0f` 且 `v + 0.0f == v`。
* **fan backward 只在"分胜负的真终局"生效**，两个闸门：
  1. `!terminalIsDraw` —— 和棋已由 `drawDenseScale` 用**同一个** `scoreLastMover` 稠密化，
     两个一起开就变成 `(d+f)·scoreLastMover`（同一个量乘两遍，调参时会以为两个旋钮各自有效）；
  2. `!outcomeAlreadyShaped` —— 那是截断局自举（`bootstrapOutcome()` 返回 ±V），
     在自举局上再按局面加分 = 把价值算两遍。
* **顺序**：fan 项加在 `terminalRewardScale()` 缩放**之前** ⇒ 贪婪杀敌口径下同比例缩小。
* 两个系数**不进权重文件**（与 `drawRewardFraction` 同类：它们是训练口径）。
* 解析闸门（`test_reward_diag` §[9]，**6 条**检查，1 步手工轨迹 p=−0.6、γ=0.99）：

| 场景 | 解析值 | 实测 |
|---|---|---|
| 默认全 0，和棋 | 0 | **+0.000000** |
| 默认全 0，胜局 | γ·1 = 0.99 | **+0.990000** |
| 和棋 + d=0.5 | `−γ·d·p` = +0.297 | **+0.297000** |
| 胜局 + f=0.4 | `γ·(1−f·p)` = +1.2276 | **+1.227600** |
| 和棋 + d=0.5 + f=0.4 | 同上（fan 不碰和棋） | **+0.297000** |
| 截断自举 + f=0.4 | `γ·(p+0.5)` = −0.099 | **−0.099000** |

### 2.2 S2 · AWR（已实现）

```cpp
// src/rl/ppo.h
bool RL::PPO::awrLearnFromReplay(std::size_t batchSize, int epochs, float lr,
                                 float beta, float weightClip);
BcOutcome bcGradSparse(state, legalIdx, targetIdx, targetProb, float weight = 1.0f);
```

* 目标：`max_θ E[w(s)·CE(π_target(s), π_θ(s|·))]`，`w = exp(clamp((G − V(s))/β, ±clip))`；
* 梯度：`dlogit[i] = w·(p_i − t_i)` —— 只有**一个乘号**，`weight == 1.0f` 时
  `1.0f * x == x` ⇒ BC/DAgger 的既有路径**逐位不变**（`test_bc` 167 断言复跑通过）；
* 优势口径：`A = s.valueTarget − value(s.state)`（**同一视角**：都是走子方）；
  代价是**每样本多一次 critic 前向**（AWR 的固定成本）；
* 无完整合法集的样本**跳过并计数**（`awrSkippedNoLegal`）：加权在稠密口径里表达不出来，
  静默按 1.0 学会让"批平均权重"变成假读数；
* **整批都被跳过时不调优化器**（RMSProp 拿零梯度也会走一步，`bcSteps` 会涨 ⇒ 读数撒谎）；
* 优化器/裁剪/RMSProp 口径**复用** `bcApplyGradients`（只动 actor，只写 `lastActorLoss`）；
* 读数：`awrSamples / awrSkippedNoLegal / awrWeightSum / awrWeightMin / awrWeightMax / awrLossSum`；
* **唯一分派口** `PPOMCTSAgent::learnFromReplayDispatch()`：`awrBeta > 0` ⇒ AWR，否则老口径。
  三个学习调用点（决策收尾 + 两条在线口径）全部走它 —— 各写一遍 `if` 必然漏一处；
* 环境变量（默认全关 ⇒ 逐位不变；生效时 stderr 响亮报告一行）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `CHESS_PPO_AWR_BETA` | 0（关） | AWR 温度 β，>0 才生效 |
| `CHESS_PPO_AWR_CLIP` | 5.0 | exp 指数端点裁剪 |
| `CHESS_PPO_DRAW_DENSE` | 0 | 和棋稠密化系数 |
| `CHESS_PPO_FAN_BACK` | 0 | fan backward 系数 |
| `CHESS_PPO_AUX_OPP` | 0（关） | 辅助任务（对手决策预测）系数；**必须在构造前设** |
| `CHESS_PPO_AUX_EVAL` | 0（关） | 辅助任务（局面评估预测）系数；**必须在构造前设** |
| `CHESS_PPO_AUX_DANGER` | 0（关） | 辅助任务（危险棋子预测 = 我方将要被吃的棋子）系数；**必须在构造前设** |
| `CHESS_PPO_AUX_DANGER_HORIZON` | 4（手） | 危险棋子的预测视野（单位 = 半手 / ply） |
| `CHESS_PPO_AWR_BETA_START` | 0（不退火） | SFT→RL 退火的 β 起点（建议 1e6 = 纯监督） |
| `CHESS_PPO_AWR_ANNEAL_EPISODES` | 0（不退火） | 在这么多局内线性退到 `CHESS_PPO_AWR_BETA` |

### 2.3 S3 · 辅助任务"站在对方位置思考决策"（已实现：对手决策预测）

**口径**（`RL::PPO` 的 §T5 段，`ppomcts_agent.h/.cpp` 填目标）：
* **输入** = 策略头之前的那层特征 `h(s_t)`（与策略头**同一份**特征 —— 才是"辅助任务塑造
  表示"；自带独立 trunk 的辅助头对主策略毫无作用）；
* **目标** = **对手**在该轨迹**下一步**（s_{t+1}）的决策分布 `trajectory[t+1].action`，
  合法集 = `legalPerStep[t+1]`（掩码 softmax 的分母必须是**完整**合法集）；
* **头** = 一层 `Linear(h → actionDim)`，**只在训练时用**（推理零成本）；
* **损失** = 掩码交叉熵 ×`auxOppCoef`；dL/dh 与策略头的 dL/dh **相加后反传一次**
  （分两次反传 = 骨干反向成本翻倍）；
* **优化器** = 辅助头走**自己的** RMSProp（同一个 lr/rho/clip），批内无辅助样本时**不动它**
  （与"整批跳过不动优化器"同一条纪律）；不这样做的话头会停在初始化、损失不降，
  而"辅助任务无效"的结论就会被这个 bug 冒充；
* **不变量**：头**不在** actorP/critic 里 ⇒ `paramCount()` 不变 ⇒
  **权重文件格式不变**，头**不存盘**（训练用的头，训完就丢 —— 这是刻意的）；
* **开关**：`CHESS_PPO_AUX_OPP=f`（>0 才开）。⚠ 头是**建网时**决定的层 ⇒
  环境变量必须在**进程启动前**设好（构造之后再设 = 哑的，会响亮报一行）。
* **已知噪音**（写在契约里，不是缺陷）：目标 π_opp 是**以 a_t 已发生为条件**采到的分布，
  而输入 h(s_t) 在 a_t 之前 ⇒ 这个任务学的是"对手在这个局面下通常怎么应"，
  不是"对手在我任何走法之后怎么应"。
* **镜像增广**那一支**不**带辅助目标（对手着法在镜像后的下标要另算；半份目标比没有更糟）。

### 2.3-bis S5 · 另外两个辅助任务（局面评估预测 / 危险棋子预测）

用户口径："辅助任务可以加入棋局局面评估预测、危险棋子预测"。两者都只增一个头 + 一条损失，
**同一个 `h`**、同一次骨干反向、同样**不进 `paramCount()`**（权重格式不变）、同样默认关。

| 任务 | 头 | 目标 | 损失 | 开关 |
|---|---|---|---|---|
| **局面评估预测** | `Tanh(h → 1)`（**17** 参数 @h=16） | 走子方视角的势能 **Φ(s_t)** ∈ (−1,1) = `Chess::evaluatePositional()` 的 tanh 归一 | `coef·(y−t)²`，`dL/dz = 2·coef·(y−t)(1−y²)` | `CHESS_PPO_AUX_EVAL` |
| **危险棋子预测** | `Linear(h → 90)` + **逐格 sigmoid**（**1530** 参数 @h=16） | **我方将要被吃的棋子**在 s_t 时站的格子集合（可多个、可空；视野 `dangerHorizon`=4 手） | 90 格**平均** BCE，`dlogit = coef·(p−y)/90` | `CHESS_PPO_AUX_DANGER` |

**两条都必须是"自监督"**（目标都在轨迹/状态编码里，不需要额外搜索）：

* Φ 目标的位置与 `applyPotentialShaping` 读 `phiBefore` **同一处来源**：t=0 是 `m_phiInit`，
  之后是上一步记下的 `potential`（`potential` 记的是"落子后、轮到对手"那一刻的势能 =
  **下一步走子方**视角）。视角搞反不会报错，只会教出一个符号相反的评估头。
* 危险格子的推导（**2026-12-18 按用户澄清重做过一次**，见 §2.3-bis-rev）：
  动作索引 = `from*90 + to` ⇒ `to = idx % 90`（对手视角）；
  该格上是否站着我方子**在 s_{t+1} 的张量里判**（`isMine=1` 平面 = 我的子，因为 s_{t+1}
  的走子方是对手）；报出去时再 `ChessState::mirrorCell` 一次换回**我的视角**（头吃 h(s_t)）。
  ⚠ **用 s_t 判是错的**：a_t 已经走过了，被吃掉的常常是**刚被我送到那一格**的子
  （最常见的送子）。**没有下一步（最后一步）时不带这个目标** —— 不能把"未知"当成"不丢子"。
* 为什么用 91 类分类而不是"每格一个 sigmoid"：对手**一手里只能吃一个子**；多标签会把
  "同时悬三个子"这种错误答案也算合法，而我们要的正是"哪一枚"。
* ⚠ 口径噪音（和对手决策预测同类）：标签是**以 a_t 已发生为条件**采到的，输入在 a_t 之前。

**验收**（`test_bc` 新增的 [12] 段，**17 条断言**；全套 **232 断言 / 0 失败**）：
头参数 17 / 1530（与解析值一致）、`paramCount()` **1,127,333 不变**；
`局面评估 MSE` 前 5 批均值 **0.15236 → 后 5 批 0.10656**；
`危险棋子 BCE` 前 5 批均值 **0.13230 → 后 5 批 0.00385**；
NaN 的 Φ / 越界格子（200）被**跳过并计数**。
⚠ 判据必须是**窗口均值**：每批只有 3 条样本而骨干同时在动 ⇒ 单批读数实测在
0.04~0.33 之间抖（第一版用"首批 vs 末批"判就是假红）。

### 2.3-bis-rev · 危险棋子预测的口径修订（用户 2026-12-18 澄清）

用户口径："**危险棋子预测是指预测我方将要被吃的棋子**"。

第一版标的是**对手的落点**（"对手下一手会吃我哪一格"，91 类 softmax）—— 那预测的是
对手的动作；现在改成**预测我方的子**：

| | 第一版 | 现在（rev） |
|---|---|---|
| 头 | `Softmax(h→91)`（90 格 + "不丢子"类），1547 参数 | `Linear(h→90)` + **逐格 sigmoid**，**1530** 参数 |
| 标签 | 对手下一手的**落点**格（1 个或"无"） | **我方将要被吃的棋子**在 s_t 时站的格子集合（可多个、可空） |
| 损失 | 91 类 softmax CE | 90 格**平均** BCE（`dlogit = coef·(p−y)/90`） |
| 视野 | 1 手 | `dangerHorizon` = **4 手**（`CHESS_PPO_AUX_DANGER_HORIZON`） |

**标签怎么算**（全部自监督：只读轨迹里的张量 + 着法，不需要棋盘）：
1. 从 s_t 的 14 个棋子平面解出"我方每个子站在哪一格"（`isMine=0` 平面 = 我方）；
2. 沿轨迹**逐手推进 H 手**，每步取 `trajectory[u].action` 的 argmax 作为实际走的那一手；
   帧变换：`u−t` 为奇数 ⇒ 走子方是对手 ⇒ 它的规范视角是我的镜像（`from/to` 各
   `mirrorCell` 一次），偶数 ⇒ 同一视角；
3. 谁的格子落在对手的落点上 ⇒ 这个子被吃，记下它在 **s_t 时的格子** 进标签集合。
4. ⚠ 窗口内任何一步采不到 argmax ⇒ **整条样本不给这个目标**（宁可不带，也不能把
   "看不全"当成"不丢子"）；标签集合**为空是一等公民**（这个窗口内不丢子）。
5. ⚠ **用"90 格平均" BCE 而不是求和**：求和会让这条损失的梯度是单格 CE 的 90 倍，
   同批反传时把共享 trunk 的梯度压过去 —— 实测（求和版）`局面评估 MSE` 的窗口均值
   从"降到 0.1066"变成"升到 0.0620"，**另一个头的判据被这个量纲挤坏**。平均之后
   loss 量级与旧版 CE 同阶（≈0.69 起步）。

**读数**（`test_bc`，同轮）：
* 头 **1530** 参数、`paramCount` **1,127,333 不变**；
* 危险棋子平均 BCE 前 5 批均值 **0.13230 → 后 5 批 0.00385**；
* 端到端自对弈 2 局：池内危险目标 38 条，其中**"将会丢子" 10 条、共 10 枚**，
  一次丢多枚 0 条；只开 DANGER 那一臂：38 条里 **12 条非空**、危险头样本 10。
* 全套 **232 断言 / 0 失败**。

### 2.3-ter S6 · SFT 预热 → RL 的**退火**切换

用户口径："SFT 预热或许可以以退火方式切换到 RL 训练"。

在 AWR 里 **β 就是"监督 ↔ RL"的插值参数**：

* β → ∞ ⇒ `w = exp(A/β) ≡ 1` ⇒ 目标退化成**纯监督交叉熵**（= SFT 那一套）；
* β → 小 ⇒ 只有优势大的样本权重大 ⇒ 激进 RL。

于是"平滑切换"就是让 **β 从 `awrBetaStart` 线性降到 `awrBeta`**，
退火写法与 `shapingAlphaEffective()` 完全一致（按 `totalEpisodes`，
这样"一局里调两次"的两条路径退火速度相同 —— 那是上一轮踩过的坑）。

* `awrBetaEffective()` 是 β 的**唯一读取口**（`learnFromReplayDispatch()` 只读它）；
* 开关：`CHESS_PPO_AWR_BETA_START`（建议 1e6 = 纯监督那一端）+ `CHESS_PPO_AWR_ANNEAL_EPISODES`；
* **默认不退火**（起点 ≤0 或局数 ≤0）⇒ `awrBetaEffective() == awrBeta` ⇒ 逐位不变；
* `awrBeta <= 0`（AWR 关）时该函数原样返回 ≤0 ⇒ 仍走老的 `learnFromReplay`。
* 验收（同 [12] 段）：ep0 ⇒ **1,000,000.000**、ep50 ⇒ **500,000.250**（线性中点）、
  ep100 ⇒ **0.500**、ep250 ⇒ **0.500**（夹住不越界）；不提退火起点 ⇒ 恒等于 `awrBeta`。

### 2.4 S4 · 统一训练流程（已实现：`chinesechess/tools/train_pipeline_tjong_2026_12_18.ps1`）

```
stage 0  seed   : 基线检查点 → 工作前缀（可续跑：已存在就不覆盖）
stage 1  SFT    : train_bc.exe --soft=1（多深度投票，最多到 --soft-depths）
                  ⚠ 这一段走 `bcGradSparse` ⇒ AWR / 和棋稠密化 / fan backward **都不生效**
                    （BC 没有回报）——它只塑形先验
stage 2  RL     : bench_agent_arena --mode=train --a=ppo --b=ppo（自对弈）
                  **Tjong 的三个旋钮只在这一段生效**（环境变量）
stage 3  eval   : vs mcts-800（sims 1600/800）+ vs ab-2，每段一张读数
```

**为了这个流程修的两处工具缺陷（都在同一个提交里）**：

| 缺陷 | 症状 | 修法 |
|---|---|---|
| `--mode=train` **不载入** `--load-a/--load-b`（只有 match 模式载入） | "从上一段检查点接着练"在这条路上**做不到**，只能从随机初始化练 | train 分支里载入；**载入失败直接退出**（否则"接着练"变成"从头练"而读数上看不出来） |
| `--a=ppo --b=ppo` 两个 agent 的 `kindName` 相同 ⇒ 存盘**同一个文件** | A 先存、B 后存 ⇒ **A 的训练成果被静默覆盖** | 两侧 kind 相同时存盘前缀加 `_a_` / `_b_`（不相同时逐字不变） |

**两个实测的坑（写在脚本注释里，别再踩）**：

1. **池子必须 ≥ `replayBatchSize`(=64) 才有更新**：2 局 × 20 手 ≈ 40 条样本 ⇒
   `awrLearnFromReplay` 直接返回 false、**一步优化器都不走**，而日志每一行看起来都"成功"。
   实测判据 = 训练前后 `_actor` 的 **SHA256**（相同就是没学）。脚本在每轮 RL 后比对哈希，
   相同就响亮报 `WARN ... BIT-IDENTICAL`。
2. **PowerShell 变量大小写不敏感**：脚本里写 `$out = & tool.exe …` 会把参数 `$Out`
   （工作检查点前缀）**覆盖成工具的输出文本** ⇒ 下一条命令变成
   `--load-a=<整段 BC 日志>`，报"权重载入失败"。判据就是那条错误信息里居然印着日志正文。
   现在捕获变量叫 `$toolOut`。
3. ⚠ **本轮我自己犯过规则 1 一次**：用 `Get-Content -Raw` + `[IO.File]::WriteAllText` 改这个
   脚本的变量名，PS 5.1 按 ANSI 读 BOM-less UTF-8 ⇒ 把脚本里唯一一处中文字面量写成了乱码
   （顺带说明它本来就不该有中文：PS 5.1 会把中文字面量读成乱码并吞掉引号）。
   已用 `edit` 工具改回 ASCII 匹配（脚本现在 **0 个非 ASCII 字节**）。
   —— 这条正是 AGENTS 规则 1 那条"读全文 → 内存里改 → 原地截断写回"的老病灶，别再用。

**验收（本轮实测，冒烟配置 `SftRounds=1 SftPositions=4 SftDepth=2 RlGames=4 RlSims=64 RlPlies=60`）**：
四段全通、`rl round 1` 之后 `_actor` 哈希**变了**（真的学了）、无 `WARN`、
日志里能读到三行口径报告：
`[PPO] 辅助头（对手决策预测）已建: h=64 -> 8100, 526500 参数`、
`[PPOMCTS] Tjong 风格训练口径: AWR β=0.500 (clip 5.00) / 和棋稠密化=0.300 / fan backward=0.150 / 辅助任务(对手决策)=0.500`。

**待做**：用这套流程跑真正的三臂对照（老口径 / AWR / AWR+辅助），每臂 ≥50 轮自我对弈，
再各自对 mcts-800 与 ab-2 出读数表。

---

## 3. 分阶段计划与验收

### S1（已做）
* 改动：`ppomcts_agent.h` 两个系数 + `finalScoreLastMover`；`ppomcts_agent.cpp` `commitEpisode` 两处。
* 验收：默认逐位不变 —— `test_gui_seq_wiring` **107/107**、`test_bc` **167/167**（复跑通过）；
  新解析闸门 `test_reward_diag` **27/27**（其中 §[9] 的 6 条是本次新增，见 §2.1 的表）。

### S2（已做）
* 改动：`rl/ppo.h`（`weight` 参数 + `awrLearnFromReplay` + 6 个读数）、`rl/ppo.cpp`
  （加权 dlogit、加权 CE 账本、AWR 实现）、`ppomcts_agent.h/.cpp`（分派口 + 三个调用点）、
  `chessboard_agentprofile.cpp`（4 个环境变量）。
* 验收（`test_bc` 新增的 [10] 段，**22 条断言**；全套 **189/189**）：
  1. `dlogit(w=4) == 4×dlogit(w=1)`（解析，最大差 **0.000e+00**）；`weight` 默认值
     ⇒与改动前逐位相同；
  2. `w=0` 判 `TargetMissed` 且**不计**进 `bcSamples / bcTargetMisses`；
  3. β=1e6（120 条样本）⇒ 权重 min **0.999999** / max **1.000001** / 均值 **1.000000**
     （AWR 退化成 BC）；β=0.001+clip=3 ⇒ 权重 min **0.049787** = exp(−3)、
     max **20.085537** = exp(+3)、均值 **10.7355**（两端**真的**被打到）；
  4. 无合法集样本逐条跳过（计数 1×8=8）、`awrSamples==0`、**`bcSteps` 不变**；
  5. 端到端：β=1e6 下 200 步把 `P(老师)` 从 **0.02155 → 1.00000**、CE **3.8375 → 0.0000**；
     加权账本 `Σ(w·CE)=9.8950, Σw=200.0`（加权批平均 CE 0.0495、平均权重 1.0000）。
* **待做（下一步）**：棋力 A/B —— 训练一个 AWR 臂（β 先取 0.3 / 1.0 两档），
  对手仍是 mcts-800 与 ab-2，量"vs mcts-800 胜率 / 和棋率 / 终局材料差"。

### S3（已做）

* 改动：`rl/ppo.h/.cpp`（`auxOppHead` 构造开关 + `headBackwardSparse` 内核 +
  `auxOppGradSparse` + `ReplaySample` 三个对手目标字段 + `addReplay` 三个默认参数 +
  `bcGradSparse` 三个默认参数与融合反向 + `bcApplyGradients` 里的辅助头优化器）、
  `ppomcts_agent.h/.cpp`（`auxOppCoef` + `commitEpisode` 填目标 + `CHESS_PPO_AUX_OPP`）。
* 验收（`test_bc` 新增的 [11] 段，**12 条断言**；全套 **201/201**）：
  1. 默认 ⇒ 头**不建**、`auxOppParamCount()==0`、agent 侧系数 0；
  2. `CHESS_PPO_AUX_OPP=0.5` ⇒ 头建出来（`h=16 → 8100`，**137,700** 参数 = 16×8100+8100），
     agent 侧与 PPO 侧系数都 = 0.5；
  3. **`paramCount()` 与不开头时完全相同（1,127,333 vs 1,127,333）** ⇒ 权重文件格式不变；
  4. 目标没落在对手合法集里 ⇒ `auxOppSkipped` 0→**4**、`auxOppSamples` 仍为 **0**；
  5. 端到端 30 步：辅助 CE 首批 **1.8250** → 末批 **0.0002**（头在自己学，不是空账）；
  6. 系数 0 ⇒ `auxOppSamples==0 && auxOppLossSum==0`（与改动前同一条路径）。
* **待做**：棋力读数（`CHESS_PPO_AUX_OPP` 开/关的等时对局）。

### S4（已做）
* 改动：`chinesechess/tools/train_pipeline_tjong_2026_12_18.ps1`（四段流程 + 哈希守卫）、
  `bench_agent_arena` 的 train 模式载入权重 + 同名 kind 的分名存盘。
* 验收：见 §2.4 末尾（四段全通、RL 段哈希**变了**、三行口径报告可读、无 `WARN`）。
* **待做**：三臂对照的长跑（老口径 / AWR / AWR+辅助，各 ≥50 轮）。

### S5 + S6（已做）
* 改动：`rl/ppo.h/.cpp`（两个新辅助头 `Tanh(h→1)` / `Softmax(h→91)` + `BcAuxTargets`
  结构 + `auxEvalGrad/auxDangerGrad` + `bcGradSparse` 的辅助重载）、
  `ppomcts_agent.h/.cpp`（两个新系数 + Φ/危险格子的目标推导 + `awrBetaEffective()` 退火
  + 4 个新环境变量）、`tools/train_pipeline_tjong_2026_12_18.ps1`（新旋钮）。
* 验收：`test_bc` **218/218**（新增 [12] 段 17 条，读数见 §2.3-bis / §2.3-ter）。

---

## 4. 风险、边界与待决策点

**风险**
1. **fan backward 会改变最优策略**（它不是 PBRS：和 `Φ` 的势能差不同，它是"只看终局"的加项）。
   表现可能是"刷分不刷胜率"（赢的局赢得更漂亮、该赢的局反而去赌）。⇒ 必须做 **β 剂量扫描**，
   并且**只把它当终局加权**，别指望它单独提胜率。
2. **和棋稠密化可能与叶子手工评估形成回路**：`scoreLastMover` 用的是 `Φ`（含
   `evaluatePositional()` 的将安全/空间/机动性），而推理期叶子值已经混了同一份手工评估
   （`leafHandBlend=1.0`）。⇒ 先量"和棋局的 `|scoreLastMover|` 分布"，若长期偏小则这条
   信号几乎为零，需要换成"纯材质差"版本再比。
3. **AWR 的 β 与和棋占 87% 的池子冲突**：优势 ≈0 的样本权重 ≈1 ⇒ AWR 与 BC 无差别；
   只有配上 S1 的和棋稠密化，权重才有分辨力。⇒ **S1 与 S2 必须一起 A/B**，不要单独判 AWR 无效。
4. **AWR 的固定成本**：每样本多一次 critic 前向（批 × epochs 次）。等时比较时要把它算进去。
5. **不混用**：AWR 与 PPO ratio 是**二选一**（`awrBeta > 0` 就整条路换掉），
   混用会产生"两条目标函数相加、系数没人知道"的黑箱。
6. **辅助头改形状**：⚠ 更正 —— 实现下来头**不进** `paramCount()`（见 §2.3），所以
   **权重文件格式没有变**、头也不存盘；代价是"训完把辅助头丢了"，它只能通过
   **特征塑形**影响主策略。若将来想让辅助头随权重存盘，那才是"改形状、不能与旧权重互载"。

**待决策（需要拍板，本轮不擅自决定）**
* **D1**：`drawDenseScale` / `fanBackwardScale` 是否要进**界面默认**？
  当前建议：**不进**（先出棋力读数）。
* **D2**：AWR 是否**替换**训练流程里的 `learnFromReplay`（即 `awrBeta` 常态化）？
  还是只作为 SFT/预热段的更新口径？
* **D3**：辅助任务取哪一种：
  (a) **预测对手决策**（上面 S3 的草案，监督已在轨迹里，零额外搜索）；
  (b) **换位思考**（把同一盘面按对手视角重新编码再喂同一策略头）——
      需要"棋盘 → 规范视角状态"的重编码通道，代价高得多，收益未知（自对弈里两侧本就共用 π）。
  当前建议：先做 (a)，把 (b) 留作后续对照。

---

## 5. 复跑清单（本轮改动）

```
python chinesechess/tools/safe_replace.py ...（本轮未用脚本改文件，走 edit 工具）
chinesechess\tools\build_targets.bat test_bc test_reward_diag test_gui_seq_wiring
chinesechess\build\...\test_bc.exe                         → 断言 231 项, 失败 0 项
chinesechess\build\...\test_reward_diag.exe --games=1 ...  → 27 项检查, 0 项失败
chinesechess\build\...\test_gui_seq_wiring.exe             → 断言 107 条, 失败 0 条
powershell -NoProfile -ExecutionPolicy Bypass -File chinesechess\tools\verify_tjong_2026_12_18.ps1
                                                           → 16 项全过（见 §6）
powershell -NoProfile -File chinesechess/tools/check_text_encoding.ps1 -Root .   （硬门禁）
```

> ⚠ `chinesechess\tools\build_targets.bat` 是**本轮新增**的：`cmake --build` 直接跑会
> 报 `C1083: “iostream”: No such file or directory`（MSVC 的 INCLUDE 只有 vcvars64.bat
> 才设）。`build_main.bat` 会调 vcvars，但它永远构建**全部**目标；这个 bat 只构建指定的
> 几个目标，省十几分钟。

台架 A/B（M1 轮，待跑）：

```
set CHESS_PPO_AWR_BETA=0.3   (另一臂 1.0 / 关)
set CHESS_PPO_DRAW_DENSE=0.3 (另一臂 0)
set CHESS_PPO_FAN_BACK=0.15  (另一臂 0)
bench_agent_arena.exe --mode=train --a=ppo --b=mcts --sims-a=1600 --timebox-b=1056
```

---

## 6. 逐项验证（2026-12-18，用户口径："逐项验证优化内容"）

一条命令跑完所有项：`chinesechess/tools/verify_tjong_2026_12_18.ps1`
（日志 `%TEMP%\verify_tjong_2026_12_18.log`）。四种证据，缺一不可：

* **A 回归套件**（把**旧行为**钉住的那几条）—— 本轮所有新旋钮默认都是关的，所以它们通过
  就等于"默认 = 与改动前逐位相同"；
* **B 新闸门**（解析 / 有限差分 / 端到端自对弈）；
* **C 旋钮冒烟**：每个环境变量必须被**真的读到**（响亮报告那一行出现）且跑完 exit 0
  —— "旋钮被静默忽略"是本工程反复栽的坑；
* **D 零值 == 不设**：把全部旋钮显式设成 0，对局结果必须与不设**完全相同**
  （同种子、同开局对，确定性）。

### 6.1 16 项结果（**16 项通过 / 0 失败**）

| # | 项 | 类别 | 结果 |
|---|---|---|---|
| 1 | `test_bc`（S1/S2/S3/S5/S6 + 端到端自对弈） | A+B | **231 断言 / 0 失败**（5.1 s） |
| 2 | `test_reward_diag --games=1 --sims=8 --moves=20` | B（S1 解析） | **27 项检查 / 0 失败**（14.8 s） |
| 3 | `test_conv_resnet` | B（P26 空间注意力） | **47 断言 / 0 失败**（0.7 s） |
| 4 | `test_ppo_backbone` | A（ConvExperts 回归） | **79 断言 / 0 失败**（5.5 s） |
| 5 | `test_gui_seq_wiring` | A（界面默认值未变） | **107 断言 / 0 失败**（1.9 s） |
| 6 | `test_ppomcts`（全量搜索套件） | A（最重那条） | **PASS / exit 0**（694.4 s） |
| 7 | 旋钮：`AWR β=0.5` | C | exit 0，报告 `Tjong` 行 |
| 8 | 旋钮：`draw-dense=0.3 + fan-back=0.15` | C | exit 0，报告 `Tjong` 行 |
| 9 | 旋钮：`aux-opp=0.5` | C | exit 0，报告 `Tjong` + `[PPO] 辅助头…` 行 |
| 10 | 旋钮：`aux-eval=0.25` | C | 同上 |
| 11 | 旋钮：`aux-danger=0.25` | C | 同上 |
| 12 | 旋钮：退火 `β 1e6→0.5 @12 局` | C | exit 0，报告 `Tjong` 行 |
| 13 | 旋钮：`CHESS_CONV_SPATIAL_ATTN=1` + `--backbone-ppo-a=conv` | C | exit 0，报告 `[ConvResNetExpert]` 行 |
| 14 | 基线（什么都不设） | D | exit 0，**没有任何**报告行（默认路径一声不响） |
| 15 | 全部旋钮显式设 0 | D | exit 0 |
| 16 | **零值 == 不设**（同种子同开局对） | D | 得分行**完全相同**：`0/0/2 得分率=50.0% Elo-0` |

### 6.2 这次逐项验证**抓到并修掉的两个真 bug**

1. **只开 `AUX_DANGER` 时一条目标都填不出来（静默）**
   —— 危险目标要用"对手的着手列表"，而那份列表原来只在 `auxOppCoef != 0` 时摊开。
   症状会很像是"危险棋子这个辅助任务没用"（头收不到样本，读数全 0，**不报错**）。
   修：`if (auxOppCoef != 0 || auxDangerCoef != 0)`。闸门：`test_bc [13]`(b) 专门跑
   "只开 DANGER"那一臂（修复前池内危险目标 = **0**，修复后 **38**）。
2. **危险标签用错了状态张量**
   —— 判"这一格上站着我方子"原来查 **s_t**，但 a_t（我这一手）已经走过了：被吃掉的常常是
   **刚被我送到那一格**的子（送子是最该学的一类）。用 s_t 判会把这类局面标成"不丢子"（假负例）。
   修：改查 **s_{t+1}** 的 `isMine=1` 平面（它的走子方是对手 ⇒ 那是我的子），落点直接用
   对手视角的 `toOpp`、不必镜像；**报出去的值**再过一次 `mirrorCell` 换回我的视角
   （头吃的是 h(s_t)）。判据：同一批自对弈里"真会丢子"的标签从 **13 → 12**
   （正好是那一类局面被改对）。

### 6.3 本轮新增的端到端闸门（`test_bc [13]`，13 条断言）

走**生产线**（真 `trainSelfPlay` → 真 `commitEpisode` → 真学习），盯的是"目标有没有从
commitEpisode 一路填进 PPO 的辅助损失"这条链 —— 单元测试全绿而这条链断掉最难查。

实测读数（2 局 × 8 模拟/步 × ≤20 手，`replayBatchSize=8`）：

* 池子 **80** 条，`totalEpisodes=2`；
* 池内目标：对手决策 **38** / 局面评估 **40** / 危险棋子 **38**（其中"真会丢子" **12**）；
* 学习读数：AWR 样本 **16**，辅助样本 对手 **4** / 评估 **4** / 危险 **4**；
* 只开 DANGER 那一臂：池内危险目标 **38**、危险头样本 **5**；
* 退火（起点 1e4 → 0.5，4 局）在真训练里：**10000.0 → 5000.2**（ep=2）。

### 6.4 仍未做的验证（老实写明）
* **棋力读数**：全部新旋钮的等时对局 A/B（第一屏 base/reward/awr/both 在跑；
  第二屏 aux-eval / aux-danger / 退火 / 全开的脚本已就绪）。
* **`bench_vs_mcts.exe` 这一轮没法重建**：后台 A/B 正在用它 ⇒ 链接 `LNK1104 无法打开文件`。
  其余 763 步里除它以外全部构建通过（`build_main.bat` exit 1 的唯一原因就是它）。
* 空间注意力的 A/B、以及"开了注意力后权重必须重训"的端到端载入拒绝，只在**专家级/Net 级
  单元闸门**里验过，还没有真跑一次"用旧检查点开注意力"的失败路径（目录里那份
  `weights/ppomcts_conv_agent.dat` 可以用来补这条，下一轮做）。

---

## 7. 棋力读数（第一轮 screen，2026-12-18）

### 7.1 第一屏：训练 12 局（对手 = MCTS-800）前后的**退化幅度**

工具 `bench_vs_mcts --train=12 --pairs=6 --mcts-sims=800 --ppo-sims=1600 --seed=20261218`
（训练前后**同一批 12 局**，所以看的是 Δ，不是绝对值；各臂训练前基线本身有 ±10 pp 抖动）。

| 臂 | 训练前 | 训练后 | Δ |
|---|---|---|---|
| base（老口径 PPO） | 91.7% | 41.7% | **−50.0 pp** |
| reward（和棋稠密化 0.30 + fan backward 0.15） | 81.8% | 54.5% | **−27.3 pp** |
| **awr（β=0.5）** | 83.3% | **81.8%** | **−1.5 pp** |
| both（AWR + reward） | （在跑） | | |

**结论**：12 局 RL 训练把老口径从 91.7% 打到 41.7%，**AWR 几乎不掉（−1.5pp）** ——
这是"自我对弈 / RL 训练不破坏检查点"的第一个正面读数；reward（和棋稠密化 + fan）
自己也能把退化幅度减半（−50 → −27.3）。三者叠加（both）在跑。

### 7.2 第二屏：自我对弈 8 局之后对 **SFT 教师 ab-4** 的差距

协议：`bench_agent_arena --mode=train --a=ppo --b=ppo --games=8 --sims=400`（**纯自对弈**）
→ 用**同一批开局对**测 vs ab-4 / ab-3（各 8 局，PPO 1600 模拟/步）。
⚠ 比分列是 **胜/负/和**；得分率 = (胜 + 0.5·和)/局。

| 臂 | vs **ab-4（教师）** | vs ab-3 |
|---|---|---|
| 未训练（基线） | **37.5%**（2/4/2） | 31.2%（1/4/3） |
| base 老口径 | 6.2%（0/7/1） | 50.0%（2/2/4） |
| awr β=0.5 | 25.0%（0/4/4） | 43.8%（2/3/3） |
| awr + reward | 0.0%（0/8/0） | 25.0%（2/6/0） |
| anneal（β 1e6→0.5 @8 局） | 12.5%（0/6/2） | 25.0%（1/5/2） |
| all（anneal + reward + 三个辅助头） | 18.8%（1/6/1） | 43.8%（3/4/1） |

**结论**：**自我对弈目前不能超越教师** —— 每一臂训练后对 ab-4 都低于基线 37.5%
（0~25%），更谈不上 >50%。AWR 仍是退化最少的（25.0%）。

### 7.3 辅助头的逐头消融（教师侧）

协议同上（纯自对弈 8 局 → 测 ab-4 / ab-3，各 8 局 @1600 模拟，同一批开局对）。
比分列是**胜/负/和**；得分率 = (胜 + 0.5·和)/局。
`aux_danger` / `aux_all` 跑了**两遍**：旧口径（对手落点）与新口径（**我方将要被吃的棋子**，
§2.3-bis-rev）。

| 臂 | vs ab-4（教师） | vs ab-3 |
|---|---|---|
| 未训练（基线） | **37.5%**（2/4/2） | 31.2%（1/4/3） |
| aux_opp（0.5） | 0.0%（0/8/0） | 25.0%（2/6/0） |
| aux_eval（0.25） | 12.5%（0/6/2） | 18.8%（1/6/1） |
| aux_danger（**旧口径**） | 31.2%（2/5/1） | 31.2%（0/3/5） |
| aux_all（**旧口径**） | 6.2%（0/7/1） | 43.8%（1/2/5） |
| aux_danger（**新口径**） | 18.8%（1/6/1） | **56.2%**（3/2/3） |
| aux_all（**新口径**） | 12.5%（1/7/0） | **50.0%**（3/3/2） |

**结论（三条，都不夸大）**：

1. **对 ab-4（教师）：没有一个辅助头臂超过基线 37.5%**（最高是旧口径 danger 的 31.2%，
   在噪声内）。辅助头单独**不能**把棋力顶到教师之上。
2. **对 ab-3：新口径 `aux_danger` 是第一支出现正信号的**（56.2% vs 基线 31.2%）。
   逐局配对（同一批 8 个开局对，A 视角得分 A=1/和=0.5/B=0）：

   | 局 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|
   | 基线 | 0 | 1 | 0 | 0 | .5 | .5 | .5 | 0 |
   | aux_danger（新） | .5 | 1 | .5 | 0 | .5 | 1 | 1 | 0 |
   | 差 | +.5 | 0 | +.5 | 0 | 0 | +.5 | +.5 | 0 |

   **4 局变好 / 0 局变差 / 4 局持平** ⇒ 符号检验单侧 p = 0.0625；
   配对 t = **+2.65**（df=7，双侧 p≈0.03）。**方向是对的，但 n=8 只有暗示力度**。
   `aux_all`（新）对 ab-3 是 3 好 / 1 差 / 4 平（不显著）。
3. 目前**唯一在"训练后不掉棋力"上明确有效的是 AWR**（§7.1：−1.5pp vs base −50pp）。

> ⚠ 操作记录：复跑 `-Only aux_danger` 时第一版脚本用 `Out-File`（默认覆盖）把旧口径
> 那批原始日志截断了（读数以本表为准），脚本已改成 `-Append`。
> ⚠ `aux_ablation_mcts` 那条 screen（MCTS-800 协议）在**旧二进制**上跑，
> 它的 `aux_danger` / `aux_all` 两臂仍是**旧口径**，读数同样作废（`bench_vs_mcts.exe`
> 当时被第一屏占用，未能重建）。
