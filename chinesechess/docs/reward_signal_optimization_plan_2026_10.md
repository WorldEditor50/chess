# 奖励信号优化方案（2026-10）：PPO 支的回报口径审计 + 可落地的改动清单

> 对象：`PPOMCTSAgent`（界面现役 `AGENT_PPOMCTS`）训练时用的**即时奖励 → 塑形 → 折扣回报 → critic/actor 目标**
> 这条链路，以及它与 **MCTS 备份口径**、**混合对手池**、**截断/和棋判定** 的相互作用。
> 代码：`src/stone.h`（奖励常量 / `stepReward` / PBRS 推导）· `src/ppomcts_agent.cpp`（`computeReward` /
> `potentialOf` / `applyPotentialShaping` / `commitEpisode` / 自对弈与混合对局循环）·
> `src/rl/ppo.cpp`（`discountedReturns` / critic 目标 / `clampValue`）· `src/rl/ppo.h`（`gamma` 等
> 结构旋钮）· `src/chessboard.h`（界面口径）· `src/sacazagent.h`（SAC 侧的 `rewardShape` 系列旋钮）。
> 口径：**本文是方案，本轮没有改任何 `src/` 代码，也没有跑任何实验**；
> 每个读数都标了出处，没标"实测"的都是算术或推理。
>
> 分工：特征编码在 **`chinesechess/docs/encoding_optimization_plan_2026_10.md`**；
> 专家形态 / AlphaZero 结构 / rollout 在 **`chinesechess/docs/expert_search_optimization_plan_2026_10.md`**；本文只管**奖励与回报口径**。
>
> **[2026-10-14 实现状态]** 本轮落地：**R-2**（新开关 `mixedOpponentMaterialDelta`，默认关）、
> **R-5**（把 `RL::PPO::criticDiag` 接到自检面板 —— 此前注释声称"GUI 自检读它"但代码零引用）、
> **R-6 的读数部分**（面板印出材质补齐开关与 critic 夹断读数）。
> **R-3/R-4 早就实现为开关**（`materialRewardEnabled` / `truncationBootstrap`，见 §0 的实现记）；
> **R-1（γ 与搜索口径对齐）与 R-3/R-4 的默认值选择仍是待定决策** —— 它们改的是数值口径，
> 按本工程纪律必须"两棵树两个二进制 + 100 局配对开局"地做，不在本轮硬改默认值。

---

## 0. 结论速览

| # | 判定 | 严重度 | 是否可只读判定 |
|---|---|---|---|
| **R-1** | **训练用 γ=0.99 的折扣回报，而搜索的备份完全不折扣** ⇒ V 的尺度随"离终局还有多远"衰减（`γ^60=0.55 / γ^120=0.30`），PBRS 的 telescoping 在搜索里**不成立**（残差 `(1−γ)×深度`），"训练目标 == 搜索要用的量"这条前提破了 | ★★★ **理论最硬、影响面最大** | 判据存在（V-vs-z 按 ply 分组） |
| **R-2** | **混合对手池下学习方的回报缺了"对手吃我的子"**（只有学习方的手进轨迹，而材质项是单边的）⇒ 稠密回报系统性偏高 ⇒ 叶子 V 高估 ⇒ 搜索低估对手威胁 | ★★★ **本轮新引入的偏差** | **✅ 已实现（开关）** 见 §2.2 |
| **R-3** | **显式材质项不是势能形式** ⇒ 不受 PBRS 策略不变性保护（仓库自己记过这条），偏置方向是"现在就吃、被反吃不罚" | ★★☆ 理论成立，**但只占 5%** | **✅ 早就实现为开关** `materialRewardEnabled`（默认 true）见 §2.3 |
| **R-4** | **界面 300 手到顶"判和"是假和棋**（真规则的两条和棋判定本身是对的）⇒ 截断局面应当 bootstrapping，而不是当成 z=0 | ★★☆ 需核实影响面 | **✅ 自对弈路径早已实现** `truncationBootstrap`（默认 true）见 §2.4 |
| **R-5** | **塑形后 `\|r'\|` 上界 ≈2.34，而未塑形的量级是 0.35** ⇒ critic 的 `clampValue`（默认 2.0）可能频繁触发、目标被截断 | ★★☆ 零成本检查 | **✅ 已实现读数**（自检面板）见 §2.5 |
| **R-6** | **PPO 的奖励是编译期常量**（材质系数 / 每步代价），自检面板只印塑形的开关与 α | ★☆☆ 工程侧 | **部分实现**（读数已补，系数仍为常量）见 §2.6 |

> **[2026-10-14 实现记]** 本文件初版把 R-3/R-4 写成了"缺口"，**这是错的** ——
> 落地时读代码发现 `materialRewardEnabled`（`src/ppomcts_agent.h:516`）与
> `truncationBootstrap`（同文件 `:799`，实现见 `ppomcts_agent.cpp` 的 `bootstrapOutcome`）
> **早在 2026-09 就已经实现**，只是默认值分别是"开"（材质重复计账）与"开"（截断自举）。
> 本轮实现的是 **R-2**（新增 opt-in 开关）、**R-5**（把 `criticDiag` 接到自检面板）、
> **R-6 的读数部分**；R-1 与 R-3/R-4 的**默认值选择**仍是待定的 A/B 决策，不改默认。

**一句话**：奖励的**骨架是对的**（终局 ±1 + PBRS + negamax 号翻转，且修过一个真 bug）；
值得动的是**两处口径不一致**（γ 不匹配、材质非势能）与**一处新偏差**（混合池下的单边回报），
而"调材质系数/每步代价"这件事在本工程**几乎没有收益空间**（§3）。

---

## 1. 现状：这条链路到底是什么（代码事实，可逐行复核）

```
                 ┌─ 非终局 ────────────────────────────────────────────────┐
r_i = computeReward(step, color) = 0.1×被吃子价值 + (−0.001)      ppomcts_agent.cpp:337 / stone.h:895-900
      │   （吃将**不给**材质奖励：那必然是终局，避免同一事件有 100 与 1 两种量级）
      ▼
applyPotentialShaping:  r'_i = r_i + α·Φ_i + γ·α·Φ_{i+1}          ppomcts_agent.cpp:410-428
      │   Φ = tanh(evaluatePositional()/2) ∈ (−1,1)，**走子方视角**            :381-393 / stone.h:936-950
      ▼
commitEpisode(traj, finalOutcome):
      finalOutcome = ±1（最后走子方视角） − α·Φ_last                  :3341（finalPhiScaled）/ chess.h:232
      returns[i] = r'_i − γ·returns[i+1]        ← negamax 号翻转       rl/ppo.cpp:1141
      critic 目标 = returns[i]                                        rl/ppo.cpp:1093-1112
      actor  目标 = 根节点 MCTS **访问分布**（与奖励无关，AlphaZero 口径） :2655-2661
                 └──────────────────────────────────────────────────────┘
```

### 1.1 当前生效的参数值（默认值，不是"可调范围"）

| 量 | 值 | 位置 |
|---|---|---|
| `REWARD_TERMINAL` | `1.0` | `src/stone.h:853` |
| `REWARD_MATERIAL_COEF` | `0.1` | `src/stone.h:852` |
| `REWARD_STEP_COST` | `−0.001` | `src/stone.h:854` |
| `REWARD_MAX_PLIES` | `120`（**只是 tempo 归一化的分母**，不是硬截断） | `src/stone.h:855`、`src/chessstate.h:104-109` |
| `REWARD_POTENTIAL_SCALE` | `2.0`（`Φ = tanh(x/2)`） | `src/stone.h:936-941` |
| `potentialShaping` | **`true`（默认开）** | `src/ppomcts_agent.h:467` |
| `shapingAlpha` | **`1.0`（满强度）** | `src/ppomcts_agent.h:478` |
| `gamma` | `0.99` | `src/ppomcts_agent.h:922`、`src/rl/ppo.h:793` |
| 塑形后单步上界 | **`\|r'\| ≲ 2.34`** | `src/rl/ppo.h:897`（仓库自己算过） |
| 未塑形的即时上界 | `0.35`（= 0.1 × 一方满子） | `src/sacazagent.h:757` 的同一条算法 |

### 1.2 三条已经做对的地方（先说清楚，避免把对的也改掉）

1. **终局值按"最后一步走子方"视角给**，而不是按红/黑固定视角 —— `src/ppomcts_agent.cpp:2643-2650` 记着
   原来的错法会让"红方赢的棋对红方反而成了在输"（不报错、只是学不动）。
2. **negamax 号翻转是 `−γ·V`**，仓库修过一个真 bug：写成 `+γ·r` 会让 critic 退化成材质计数器
   （`src/rl/ppo.cpp:1081-1088`）—— 而"MCTS 的叶子估值正是靠它"。
3. **终局判定走 `chess.getResult()`**，一次覆盖将杀/困毙/吃将/三次重复/60 回合判和
   （`src/chess.cpp:1051-1074`），而不是只认"将不在了"。

---

## 2. 值得优化的六处

### R-1 ★★★【口径不一致，可算】训练用 γ=0.99 的折扣回报，搜索的备份**完全不折扣**

| | 用的量 | 位置 |
|---|---|---|
| **搜索** | `totalValue += reward; reward = -reward;` —— **没有 γ** | `src/ppomcts_agent.cpp:2102-2106` |
| **训练** | `V_target = r'_i − γ·V_target(next)`，γ=0.99 | `src/rl/ppo.cpp:1141` |
| **AlphaZero** | V 学的是**终局结果 z**（无折扣、无塑形） | — |

**三条可算的后果**

1. **V 的尺度随"离终局还有多远"衰减**：距离 N 手时目标被压到 `γ^N` ——
   `N=60 → 0.547`、`N=120 → 0.297`。而搜索**直接把这个 V 当叶子值来比较**。
   ⇒ 叶子的 `|V|` 是**深度相关**的，PUCT 里 Q 项与 U 项的相对权重成了位置相关的
   （开局的 Q 变化幅度只有残局的三分之一），**一个常数 `c_puct` 补不回来**。
2. **PBRS 的抵消在搜索里不成立**：不变性 `Q'(s,a) = Q(s,a) + αΦ(s)`
   （推导见 `src/stone.h:912-926`）要求"塑形用的 γ"与"价值递归用的 γ"**是同一个**。
   搜索用的是 γ=1 的递归，训练用的是 0.99 ⇒ telescoping 残差 ≈ `(1−γ)·ΣΦ ≈ 0.01 × 深度`，
   在 5~10 手的叶子深度上是 **0.05~0.1 量级** —— 不等于 0，**而且比材质项（0.1）与步长项同量级**。
3. **"训练目标 == 搜索要用的量"这条前提破了**：V 里混进了"还剩多远"（γ 衰减）与
   "手工评估好不好"（Φ）两个与胜负无关的分量，而搜索会把这些分量当成价值来比较。

**修法（两个口径二选一，都要一次重训）**

* **(a) 对齐 γ**：把训练 γ 提到 `1.0`。PBRS 的 telescoping 对任意 γ 成立
  （把 Φ 换成 αΦ 即可 —— `src/ppomcts_agent.cpp:416-417` 自己写了这条），
  所以**只要 α 与 γ 一起改**，γ=1 不会破坏塑形不变性。保留稠密信号，只去掉"距离"这一维。
* **(b) 回到 AlphaZero 口径**：目标 = 纯终局 z（关塑形、材质系数 0、步长 0）。
  信号变稀疏，但"训练的量 == 搜索用的量"严格成立。
* **代价/作废范围**：只改常量与目标口径 ⇒ **不作废任何骨干结构**，但**权重语义变了 ⇒ 建议重训**
  （`ppo.cpp` 的 `Net::load` 参数量守卫不会拦这种改动，这一点要在方案里显式记：
  **奖励口径变更不会让旧权重载入失败，所以"重训"必须由人显式决定**）。

**判据（现成工具）**

* `rl/diag.h` 的 **EV / 校准**（`valueOfPosition` + `zFromGameResult`）**按 ply 分组**
  看 V 与 z 的关系：若"离终局越远、V 被系统性压小"，则第 1 条成立。
* 两臂（(a) vs (b)）比 **EV / gap / corr / vStd**（尺子与口径见 `chinesechess/docs/agent_dqnab_design.md` §7.3-7.5）
  + `bench_agent_arena --games=200`（100 局 / 50 配对开局才有 ±10pp 分辨率）。

---

### R-2 ★★★【本轮新引入的偏差】混合对手池让学习方的回报**缺了"对手吃我的子"**

**代码事实**

* 混合对局（`MCTS 50% + AB-L1..L4 各 12.5%`）里，**只有学习方自己的手进轨迹**：
  `src/ppomcts_agent.cpp:2662` 与 `:2705` 两处都写着"对手走的不计"（`m_learnerPlies`）。
* 材质项是**单边的**：`stepReward(capturedSomething, capturedJiang, victimValue)`
  只按"**我这手**吃了什么"给奖励（`src/stone.h:895-900`），被吃**没有任何即时惩罚**。
* 自对弈里这没问题：对手那一手也在轨迹里，经 negamax 号翻转后等价于我方的 `−0.1v`，两边平衡。
  **混合池下这一项直接消失。**

**后果**：学习方轨迹的稠密回报**系统性偏高**（缺了对手吃子的负项）——
缺口大约 = `0.1 × 学习方在混合对局里丢掉的子力价值`。
而 V 正是 MCTS 的叶子估值 ⇒ **搜索会低估对手的威胁**（"对手刚吃掉我一个车"的局面被高估）。

⚠ 这一条**不在**混合池那一轮的账里：`chinesechess/docs/mixed_opponent_training_2026_10.md:32-41`
只讨论了"off-policy 却打着 on-policy 标签"的策略面偏差，**没有讨论奖励面**。

**修法（三条，都不改搜索）**

> **[2026-10-14 已实现]** 取修法 1（"两次学习方决策之间的材质差"）+ 同一区间重测势能，
> 落在**新开关** `PPOMCTSAgent::mixedOpponentMaterialDelta`（`src/ppomcts_agent.h`，
> **默认 false = 与改动前逐位相同**）：
> * 帮手 `materialOfColor(color)`（`src/ppomcts_agent.cpp`，口径与 `ChessState::materialPhase`
>   一致：跳过将、价值取 `Stone::value`）；
> * 对手走完那一手之后，把 `REWARD_MATERIAL_COEF × (我的材质_后 − 我的材质_前)`
>   折进学习方**上一手**的 `trajectory.back().reward`，并把它的 `.potential` 重测到
>   "对手应完"之后的局面 ⇒ **奖励与势能覆盖同一区间**（两次学习方决策之间）；
> * 只在混合对局那一支有对手 ⇒ **纯自对弈的读数不受影响**；
> * CLI：`train_ppo --mixed-material-delta`（`test/train_ppo_main.cpp`），
>   自检面板也印这个开关与判读。
> 未做的是修法 3（给对手的手记"只用于回报的影子步"）—— 工程量最大、收益未必更好。

1. **材质项改成"两次学习方决策之间的材质差"**（而不是"这一手吃了什么"）
   ⇒ 对手的吃子自动通过状态差进入学习方的回报。这是最小改动、且同时修掉
   "被反吃不罚"这个 R-3 的方向性偏置。
2. **把材质也写成势能形式**（见 R-3）⇒ 对手的吃子自动通过 `Φ` 的变化进入目标，
   根本不需要对手的手进轨迹。两条一起做最干净。
3. 给对手的手记一条**只用于回报、不进策略目标**的影子步（`src/aiagent.h` 的
   `OpponentPolicy` 讨论过同类口径）—— 工作量最大，收益未必比 1 好。

**判据**：同一 seed，**纯自对弈 vs 混合池**两臂，比 `diag` 的 **EV / gap / corr**，
并**按 ply 与"最近是否丢子"分组**看偏差方向。

---

### R-3 ★★☆【理论成立、量级小】**显式材质项不是势能形式** ⇒ 不受 PBRS 保护

**仓库自己记过这条**：`src/ppomcts_agent.h:483` —— "PBRS 的不变性只覆盖**势能那一半**；
显式材质项是不受保护的额外稠密奖励"。

**可算清的代数**：设材质势 `Φ_mat = 0.1·(我方 − 对方)`，PBRS 在 negamax 口径下要求
`r_mat = Φ_i + γ·Φ_{i+1}`。一次吃子（价值 v）：

```
Φ_i + γ·Φ_{i+1} = 0.1·diff + γ·(−0.1·(diff + v))  ≠  0.1·v        （diff = 吃子前的子力差）
```

⇒ **材质项确实会移动最优策略**。偏置方向：**"现在就吃"被奖励，而"吃了被反吃回来"没有任何即时惩罚**
⇒ 在"贪吃被反吃"这类战术上，稠密信号是**反向**的。

**但它在数值上很小（这是本节的诚实结论）**：0.1 相对塑形后的 `|r'| ≲ 2.34` 只占约 **5%**，
而搜索的选择性主要由 Q 的差异决定 ⇒ **不值得为它单独开一轮**，应当在 R-1/R-2 的改动里顺手消掉。

**一个有力的事实**：`potentialOf` 用的是 `Chess::evaluatePositional()`（`src/ppomcts_agent.cpp:381-393`），
它**本来就含子力项** ⇒ 材质信息已经在 `Φ` 里了 ⇒ 显式材质项**既冗余又不受保护**，
**删掉它的代价比想象的还小**（甚至可以把腾出来的强度直接加在 α 上）。

**顺带一条不对称**：SAC 支有运行时旋钮 `rewardShape = 0/1/2/3`（`src/sacazagent.h:888-924`，
其中 `1` 就是"去掉材质"），**PPO 支没有**（常量写死在 `src/stone.h:852-855`）——
而 PPO 才是界面现役（见 R-6）。

---

### R-4 ★★☆【需核实影响面】"300 手到顶判和"是**假和棋**

* **真规则的两条和棋判定是对的**：三次重复 + 60 回合无吃子，由 `chess.getResult()` 精确判定
  （`src/chess.cpp:1051-1074`），并且 `src/chess.h:26` 明确本工程**没有长将/长捉判负**
  ⇒ 规则的充分统计量是 2 个标量（已在 19 平面里）。
* **但界面单局上限 300 手"到顶判和"**（`src/chessboard.h:584` `DEFAULT_MAX_PLIES = 300`、
  `:1775` 的注释"单局手数上限, 到顶判和"）⇒ 达到上限的一局被当成**真和棋**（z=0）。
  RL 的标准做法是**截断局面 bootstrapping**（`z_eff = V(s_T)`），而不是当成终局；
  否则"优势但推进缓慢"的对局被系统性标成 0 ⇒ 教出"优势不用着急"。
* ⚠ **需要核实**：这条上限作用在 `ChessBoard` 的**对局循环**上；工具侧训练走 `trainSelfPlay`
  （无手数上限，靠规则收局）。**界面后台训练那一轮是否也吃这个上限**要看 `chessboard.cpp`
  的训练循环 —— 这一点本文**没有逐行核**。核实结果决定它是"训练 bug"还是"仅评测口径问题"。
* 注意区分：`REWARD_MAX_PLIES = 120` **只是 tempo 归一化的分母**（`src/chessstate.h:104-109`），
  不是硬截断 —— `src/stone.h:841-846` 说"一局最长约 120 手 (60 回合规则)"指的是规则，不是截断。

---

### R-5 ★★☆【零成本检查】塑形后的目标量级 vs `clampValue`

* **未塑形**的即时奖励上界只有 **0.35**（= 0.1 × 一方满子，`src/sacazagent.h:757` 就是这么算的）；
  **塑形后** `|r'|` 上界 ≈ **2.34**（`src/rl/ppo.h:897`）。
* critic 对 **target** 做 clamp（`src/rl/ppo.cpp:422-423`），并且**已经有一个计数器**
  `criticDiag.clamped`（`:434-435`）。
* ⇒ **读一下这个计数器**：如果塑形开着以后它经常非零，说明 clamp 阈值是按"未塑形量级"定的，
  目标被截断、critic 学不动。**这条不改代码就能判定**，也是本次审计里最便宜的一个动作。

> **[2026-10-14 已实现]** 计数器一直在 `RL::PPO::criticDiag` 里，但**自检面板此前没有读它**
> （`src/rl/ppo.h:908` 的注释写着"调用方 (train_ppo / GUI 自检) 读 `criticDiag()`"，
> 而 `src/ppomcts_agent.cpp` 里对 `criticDiag` **零引用** —— 注释与实现漂开了）。
> 现在自检面板新增一段：
>
> ```
> critic 目标: clampValue=2.00 | 夹断 N/M (x.xx%) | |target| 均值 ... 最大 ... | |V| 均值 ...
>   判读: 夹断比例 >1% -> 这些样本的价值目标被换成了常数, critic 学不到区分度;
>         要么抬 clampValue, 要么降 shapingAlpha
> ```
>
> 位置：`src/ppomcts_agent.cpp` 的 `selfCheckReport()`（紧挨 `先验缓存 (★Z1)` 那一段）。

---

### R-6 ★☆☆【工程侧】奖励的可配性与自检缺口

* PPO 的奖励全是**编译期常量**（`src/stone.h:852-855`），没有 SAC 那样的 `rewardShape` 运行时 A/B 旋钮；
  自检面板目前只印 `potentialShaping 开/关 + α`（`src/ppomcts_agent.cpp:1249-1253`）。
* ⇒ 至少应把 **材质系数 / 每步代价 / γ / 是否对截断局面 bootstrapping / 混合池下的回报补齐口径**
  印进面板与训练日志 —— 本工程"设了却没生效"是记录在案的事故类型
  （与 `PPO_MOE_LOSSFREE` / `PPOMCTS_POS_MODE` 同一条纪律：**结构/口径只允许有一个来源**）。
* **必须同步的既有断言**：`test/test_reward_diag_main.cpp:218-223` 现在钉着两条不变量
  （`src/stone.h:848-850`）：
  * `|REWARD_TERMINAL| > 一方全部非将子力 × REWARD_MATERIAL_COEF`
  * `|REWARD_TERMINAL| > 120 × |REWARD_STEP_COST|`
  ⇒ 任何奖励改动都要**改这两条（连同它们的理由）**，而不是放松它们。

> **[2026-10-14 已实现（读数部分）]** 自检面板现在会印这一整套有效口径：
> `奖励 (PBRS)` 行加上 **混合池材质补齐**，并新增
> **`critic 目标`**（clamp 比例 / `|target|` 均值与最大 / `|V|` 均值）与
> **`先验缓存 (★Z1)`** 两段。
> **材质系数与每步代价仍是编译期常量**（`src/stone.h:852-855`）—— 之所以没有把它们做成成员：
> ① 按 §2.3 的算术它们只占 ~5%，收益空间小；② `stepReward()` 是**全 agent 共用**的
> （`test_reward_diag` 的 [1] 段会断言各 agent 的 `computeReward` 一致），
> 拆成本地系数会让那条一致性断言失去意义。要做也应该**先改公共件、再动各 agent**。

---

## 3. 不值得动的（先说清楚，免得把预算花在错的地方）

| 项 | 为什么不动 |
|---|---|
| `REWARD_MATERIAL_COEF = 0.1` **调参** | 相对 `\|r'\| ≈ 2.34` 只占 5%；而且它的信息已经在 `Φ` 里（R-3）⇒ 要动就动 α，不是动 0.1 |
| `REWARD_STEP_COST = −0.001` **调参** | `src/stone.h:841-846` 已经算过：−0.005 会把"200 手判和"压到与"快速输棋"同价（诊断实测到过这个数）。而且 **γ 的折现本身已经强烈偏好早赢** ⇒ 真正该统一的是 γ（R-1），不是步长 |
| 给和棋加"**贴目**"来破和棋 | 这是**有偏**手段（会改变最优策略），只能当训练期课程，且必须与真值口径**分开记账**。先用 `rl/diag.h:792`（"重复占比高 = 裁判问题"）与 `ppomcts_agent.cpp:2630-2637`（和棋**按原因**分桶）归因，再谈 |
| 换掉"**访问分布**"这个 actor 目标 | 那是 AlphaZero 口径且已经对齐，与奖励无关 |
| 用**更大**的塑形强度 α 去"加快收敛" | α 已经 = 1.0（满强度），`\|r'\|` 已到 2.34（终局 ±1 的 2 倍多）—— 再加会让"手工评估"压过"胜负"，方向与 R-1 相反 |

---

## 4. 推进顺序（每步可独立验证、可单独回退）

| 步 | 做什么 | 为什么这个顺序 |
|---|---|---|
| **0** | **只读三件事**：① 读 `criticDiag.clamped`（R-5）；② 按 ply 分组看 V-vs-z 校准（R-1 的判据）；③ 核实 300 手上限是否进训练路径（R-4） | 三件都不用改代码；第 ③ 件决定 R-4 是"训练 bug"还是"评测口径问题" |
| **1** | **R-1 口径对齐**：γ → 1（保留塑形）**或** 走纯 z 口径；两臂 A/B | 影响面最大、判据最清楚（EV 校准 + 100 局配对开局） |
| **2** | **R-2 修材质项的单边性**（推荐"材质改成两次决策之间的势能/状态差"，顺带把 R-3 一起消掉） | 混合池已经在界面后台训练里跑着，偏差在持续产生 |
| **3** | **R-6 把旋钮与读数接出来**（含 `test_reward_diag` 的两条不变量同步更新） | 让后面每一步都能被面板/日志看见 |
| **4** | **R-4 截断口径**（若核实到训练受影响 ⇒ 改成 bootstrapping） | 需要改对局循环，影响面要单独评估 |

**每一步的 touch list 与代价**

| 步 | 落点 | 作废权重？ | 需要重训？ |
|---|---|---|---|
| 1 | `src/rl/ppo.cpp:1141`（γ）或 `src/stone.h:852-854` + `src/ppomcts_agent.h:467`（目标口径） | 结构不变 ⇒ **守卫不会拦** | **是（由人显式决定）** |
| 2 | `src/stone.h:895-900`（`stepReward` 口径）· `src/ppomcts_agent.cpp:2661/2703`（记奖励的位置）· 混合对局的回报补齐 | 同上 | **是** |
| 3 | `src/stone.h`（常量 → 可配）· `src/ppomcts_agent.cpp:1249`（面板）· `test/test_reward_diag_main.cpp:218-223` | 否 | 否 |
| 4 | `src/chessboard.cpp` 对局循环（`m_maxPliesPerGame` 命中时的处理）· 训练 clone 的口径一致性 | 否 | 是（若进训练路径） |

---

## 5. 验收与复现

```bat
:: ---- 奖励口径的断言 (秒级) ----
cmake --build <build> --target test_reward_diag test_diag test_ppo_backbone
<build>\test_reward_diag.exe     :: 即时奖励一致性 / 两条不变量 / 终局视角
<build>\test_diag.exe            :: 诊断读数的口径 (含 zFromGameResult)

:: ---- 校准与 EV: R-1/R-2 的主判据 ----
<build>\bench_diag.exe                                  :: V-vs-z 校准 (按 ply 分组看趋势)
:: 尺子口径与"三个数一起看"的纪律见 chinesechess/docs/agent_dqnab_design.md §7.3-7.5
::   (只看 corr 会骗人: 实测 corr 0.951 但 vStd 只有 0.0072 ⇒ 叶子几乎常数)

:: ---- 两臂对局 (100 局 / 50 配对开局) ----
<build>\bench_agent_arena.exe --mode=match --a=ppo --b=ppo ^
      --backbone-ppo-a=seq --backbone-ppo-b=seq --games=200 --sims=1600

:: ---- 训练侧的 A/B (同一命令, 空目录) ----
<build>\train_ppo.exe --backbone=seq --games=20 --sims=64 --moves=60
```

**口径纪律**（沿 `chinesechess/docs/tensor_optimization_plan.md` §5.1 与第 18 条）：
计时/对局读数只信"同一进程、同一轮"的成对量；训练 A/B 在**新建空目录**里做；
奖励口径变更**不会**被 `Net::load` 的参数量守卫拦住 ⇒ **"必须重训"要靠人判断并写进证据**。

---

## 6. 诚实边界

* **本文是方案：本轮没有改任何 `src/` 代码，也没有跑任何实验。**
* **代码事实**（可逐行复核）：§1 的整条链路与参数当前值；R-1 的两个递归
  （`rl/ppo.cpp:1141` vs `ppomcts_agent.cpp:2102-2106`）；R-2 的"只有学习方的手进轨迹"
  （`:2662` / `:2705`）；R-3 的"材质项非势能形式"（含 §R-3 的代数）；R-4 的真规则判定与界面上限；
  R-5 的 `clamped` 计数器；R-6 的面板读数与 `test_reward_diag` 的两条不变量。
* **算术**：`γ^60 = 0.547`、`γ^120 = 0.297`、塑形残差 `(1−γ)×深度`、材质项占比 ~5%、
  `|r'| ≲ 2.34` vs 未塑形 0.35。
* **推理/判断**（需要读数才能定论）：R-1 三条后果各占多少、R-2 的偏差量级
  （= 对手吃子频率 × 0.1）、"γ→1"与"纯 z"哪个更好、R-4 的影响面。
* **我**没有**说"现在的奖励是错的"**：它的骨架（终局 ±1 + PBRS + negamax 号翻转）理论上是干净的，
  仓库还修过一个真 bug（`rl/ppo.cpp:1081-1088`）。本文指的是**两处口径不一致**与**一处新偏差**；
  在本工程"小数据 + 强折现"的现状下，它们**未必是当前的瓶颈** ——
  但它们是**有据可查、可判定**的，而不是风格偏好。
* **没有做的事**：没有做超参搜索、没有比较过 α 的取值、没有量过和棋率与截断率的分布
  （这些都需要实验，本轮不做）。

---

## 7. 参考

* 奖励定义：`src/stone.h:830-855`（四个常量与步长说明）· `:880-900`（`stepReward` 的三种情形）·
  `:904-950`（PBRS 的推导、`REWARD_POTENTIAL_SCALE`、`potentialReward`、`shapedStepReward`）·
  `src/rl/rl_basic.h:52-62`（`Step` 的 `reward` / `potential` 字段）。
* PPO 的回报与目标：`src/rl/ppo.h:409-434`（`discountedReturns` / `...FromRewards`）·
  `src/rl/ppo.cpp:1081-1145`（号翻转的 bug 记账 + 折扣回报实现）· `:386-443、:820-850`
  （critic 的 MSE 目标、`clampValue`、`criticDiag`）。
* 塑形与势能：`src/ppomcts_agent.cpp:337-393`（`computeReward` / `potentialOf`）·
  `:402-428`（`finalPhiScaled` / `applyPotentialShaping`）· `:1249-1253`（自检面板读数）·
  `src/ppomcts_agent.h:435-444、467、478、483`（塑形的语义与"材质项不受保护"的记账）。
* 训练循环与混合对手：`src/ppomcts_agent.cpp:2620-2710`（终局值与轨迹、对手不进轨迹）·
  `chinesechess/docs/mixed_opponent_training_2026_10.md`（§2.1 的边界与 §9 的对局侧）。
* 规则与终局：`src/chess.cpp:1029-1074`（`isRepetition` / `isDraw`）· `src/chess.h:26`（无长将/长捉判负）·
  `src/chess.h:232`（`outcomeForMover` 的 ±`REWARD_TERMINAL`）。
* 对照口径：`src/sacazagent.h:888-924`（`rewardShape = 0/1/2/3` 与动态权重）· `:757`（0.35 上界）·
  `chinesechess/docs/sacmoetb_pos_reward_2026_09.md` · `chinesechess/docs/sac_learn_reward_2026_09.md` ·
  `src/dqnabagent.h:98-100`（**DQNAB 为什么刻意不做 PBRS**："用户要求'叶子是纯终局预期，
  不要把 Φ 混进去'"—— 与本工程 PPO 支默认开塑形形成对照）。
* 诊断尺子：`src/rl/diag.h`（`GameEndKind`、EV/校准、`:690` 的"PBRS/符号"提示、`:792` 的和棋归因）·
  `chinesechess/docs/agent_dqnab_design.md` §7.3-7.5（gap / corr / vStd 三个数一起看）。
* 断言：`test/test_reward_diag_main.cpp:218-223`（两条不变量）。
* 姐妹文档：`chinesechess/docs/encoding_optimization_plan_2026_10.md` · `chinesechess/docs/expert_search_optimization_plan_2026_10.md`。
