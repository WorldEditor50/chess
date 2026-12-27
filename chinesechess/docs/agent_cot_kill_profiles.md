# Agent 设计：**CoT / 贪婪杀敌 两组「口径档位型」agent**（同一份 `PPOMCTSAgent` + 换档位/换奖励）

> 覆盖 6 个枚举值（都是 PPO 家族，**实现是同一份 `PPOMCTSAgent`**，差别只在构造点套用的**配置档**）：
>
> | 枚举 | 名字（下拉框 / 启动预加载表）[2026-12-25 起为「组件清单」格式] | 骨干 | 差别项 | 预算 |
> |---|---|---|---|---|
> | `AGENT_PPOMCTS_TOKMOE` | `ppo + mcts + alphazero + seq + tokmoe` | `SeqTokenMoe` | **CoT 完整档**（2026-12-26 起：复核开 + 候选带 k=4；`cotMainSimsTokMoe()`） | 1273（总 1750） |
> | `AGENT_PPOMCTS_TOKMOE_SHARED` | `ppo + mcts + alphazero + seq + tokmoe + shared` —— **仅预加载表里有，GUI 下拉框里没有**（`kAgents` 无此项） | `SeqTokenMoeShared` | **CoT 完整档** + 共享 trunk（见 `agent_tokmoe_shared_design.md`） | 2000 |
> | `AGENT_PPOMCTS_MLP_COT` | `ppo + mcts + alphazero + moe + mlp + cot` | `MlpExperts` | **CoT 完整档** | `cotMainSims()` |
> | `AGENT_PPOMCTS_CONV_MOE_COT` | `ppo + mcts + alphazero + moe + convres + cot` | `ConvExperts` | **CoT 完整档** | `cotMainSims()` |
> | `AGENT_PPOMCTS_MLP_KILL` | `ppo + mcts + alphazero + moe + mlp + kill` | `MlpExperts` | **贪婪杀敌奖励** | 1600 |
> | `AGENT_PPOMCTS_TOKMOE_KILL` | `ppo + mcts + alphazero + seq + tokmoe + kill` | `SeqTokenMoe` | **贪婪杀敌奖励** + **CoT 完整档**（2026-12-26 用户口径加上） | 1273（总 1750） |
>
> 索引见 `agents_index.md` §1 第 12/15/16/17/18/10 行。骨干本身的文档见各自那一篇
> （`token_moe_agent_2026_10.md`、`agents_design.md` §21.6、`conv_resnet_agent_2026_10.md`、
> `agent_tokmoe_shared_design.md`）。

---

## 1. 为什么要"同一份实现 + 档位/奖励"而不是各写一个类

这两组 agent 要回答的问题都很窄，而且**必须与基座逐位可比**：

* **CoT 组**："同一骨干、同一搜索、同一预算，**只换'档位开不开'**" ⇒ 所以 `AGENT_PPOMCTS_MLP`
  这个最常用的对照臂**没有**被打上档位（它的历史读数必须保持可用），而是新开一个
  `AGENT_PPOMCTS_MLP_COT`（同骨干，只换档位）。
* **Kill 组**："同一骨干、同一搜索、同一预算，**只换奖励口径**" ⇒ `AGENT_PPOMCTS_MLP_KILL`
  与 `AGENT_PPOMCTS_TOKMOE_KILL` 分别对应 `MLP` / `TOKMOE` 两支的同一档奖励。

三条纪律（写在 `chessboard_agentprofile.cpp` 的注释里）：

1. **类默认必须是老口径**：`verifyPass` / `candidateBand` / `greedyKill` 的类默认全部关；
   只有界面构造点（`applyCotProfile` / `applyGreedyKillProfile`）才打开 ⇒ 既有读数逐位不变。
2. **单一算法两处使用**：档位有 `cotProfileCompute()`（唯一算法）+ `applyCotProfile()`
   （写进实例）+ `cotProfileValuesOf()`（给测试/面板读）；奖励同构
   （`greedyKillProfileCompute` / `applyGreedyKillProfile` / `greedyKillValuesOf`）。
   **三处共用一个算法** ⇒ "面板说 A、实际跑 B" 不可能发生（本仓库踩过假状态文字）。
3. **只对自己那一支生效**：其余 PPO 骨干一个数都不读。

---

## 2. CoT（Chain-of-Thought）档位

**档位是什么**（细节与读数：`agent_optimization_plan_2026_11.md` §4 的 **C1–C7**）：

| 代号 | 机制 | 谁在跑 |
|---|---|---|
| C1 | **PV 抽取**（best line） | 完整档 |
| **C2** | **定招后复核**（`verifyPass`：选定那一手之后再自查一次） | **完整档 + 实测档** |
| C3 | **候选带宽**（`candidateBand`：只在前 k 个候选里再搜） | 完整档 |
| C6 | **决策说明**（把"为什么走这一手"写成读数） | 完整档 |
| C4/C5 | 分层 from 头 / 思考头（**改权重布局**的自监督小头） | 只有共享 trunk 那一支带（`hierPolicy` / `thinkingHead`） |

**两档口径（`chessboard.h` 的 `setCotTier` 注释 + 文档 §12）**：

* **实测档**：只开 **C2 复核**（`verifyPass = true`）、**候选带恒 0**。`cotMainSims()` 的算术是
  `1280 = 1280 + 2×160`（只复核）。**当前四个 GUI 变体拿的就是这一档**。
* **旧档**：`1160 = 1160 + 145 + 290`（含候选带）。**C3 候选带被实测否掉**
  （`agent_optimization_plan_2026_11.md` §12：C3 单独开 52.5%（27/22/51），"14 个和棋换 14 个输局"）。
* [2026-12-26] **两个"加深"旋钮**（默认值 ⇒ 与改动前逐位相同）：`verifyCands`（复核候选数，
  含定招，默认 2、夹 [2,8]）与 `verifySims`（每候选模拟数，0 = 自动 `simulations/8` 夹 ≤256，
  显式给 >0 时**不夹**）。台架侧 `--cot-verify-cands-ppo-a/-b`、`--cot-verify-sims-ppo-a/-b`，
  并印等总模拟账 `[CoT 预算]`、`[verify-A]/[verify-B]` 读数；**给了旋钮却没开复核对 ⇒ 报错退出**。
  读数见 §4 那一行（**两轴都 No-Go**，`opt_ledger_2026_12.md` §11）。

**谁拿 CoT**（`cotProfileAppliesTo`，默认 `s_cotEnabled = true`）：
`TOKMOE` / `TOKMOE_SHARED` / `MLP_COT` / `CONV_MOE_COT` —— **四支**。
⚠ 刻意**不给** `AGENT_PPOMCTS` / `_MLP` / `_SEQMLP` / `_SEQPLAIN` / `_SEQLOOP` /
`_CONV`（ConvDense）/ `_MLP_KILL` / `_TOKMOE_KILL`：
* 前者（除 kill 两支）是对照臂，档位一开就多 ~37.5% 模拟（warm-up + 复核）= 换了一个实验条件；
* kill 两支要单独量"奖励"这一个变量，再叠档位就动了两样。

**回退开关**：`ChessBoard::setCotEnabled(false)`（进程内总开关，**没有环境变量**）
⇒ 四支的 `verifyPass` 归零、预算回到静态初始值，与 `--cot-ppo-a=0` 同义。

---

## 3. 贪婪杀敌（`greedyKill`）奖励口径

用户口径（2026-11）："增加新的 PPO + MOE + MLP agent 实现**贪婪杀敌策略**，强调多吃对方棋子优先，
弱化短期杀将能力"。四条机制（单位是 `stone.h` 的 `Stone::value`，一方全部非将子力 = 3.5）：

| 项 | 默认口径 | 贪婪杀敌 |
|---|---|---|
| 材质系数 | 0.1 | **0.2**（車 0.13 / 兵 0.05） |
| 每吃一个子 | — | **+0.03**（"多吃"按个数记账） |
| 终局 | ±1 | **±0.15**（赢一盘 < 吃車+吃馬 ⇒ 弱化短期杀将） |
| 势能 Φ 的位置 / 将安全权重 | 1.0 | 保留同一份 Φ，但**位置权重 → 0**（Φ 退化成纯材质势能） |
| 势能强度 α | 1.0 | **2.0**（α·Φ 仍是状态函数 ⇒ 不改最优策略） |

材质 / 终局之比因此从 **0.35 → 7.67（22 倍）** —— "吃子优先"在数字上成立。

**代价与规格（不是缺陷）**：这一支会**明显偏爱多吃子、牺牲短期杀将**（吃一个車 ≈ 0.87 个赢盘，
吃車+吃馬 = 1.5 个赢盘）。要看棋力请拿它与 `AGENT_PPOMCTS_MLP` 对打，**不要单看胜率**。

⚠ **奖励口径不进网络** ⇒ 同一份权重下它与基座**走子逐手相同**；要比出奖励的差别只能靠**训练**
（比对局比分本身没有信息量）。
**回退开关**：`s_greedyKillEnabled`（默认开；关掉后这一支的奖励与基座逐位相同）+ 台架的贪婪旋钮。

---

## 4. 读数与状态（截至 2026-12-21）

| 项 | 读数 |
|---|---|
| 权重 | 六支**都有检查点**（`ppomcts_tokmoe_agent.dat` / `ppomcts_tokmoe_shared_agent.dat` / `ppomcts_mlp_cot_agent.dat` / `ppomcts_conv_agent.dat` / `ppomcts_mlp_kill_agent.dat` / `ppomcts_tokmoe_kill_agent.dat`） |
| 界面口径一致性 | `test_gui_seq_wiring [12]`：**10 个 PPO 变体**逐个断言 `b=1.0 & K=2.0 & 局面项 & c_puct=0.7`；另有断言钉住"档位只给四支、**不给 `AGENT_PPOMCTS_CONV` 对照臂**"、"`CONV_MOE_COT` 的预算是 `cotMainSims()` 且随档位走（`dyn`，不是静态常量）" |
| 对 mcts-800（等时 1056 ms，8 局/支） | `mlp-cot` **100%**（+1.5 材料、Elo +800）、`mlp-kill` **100%**（+2.5）、`tok-moe` **87.5%**（+2.65）、`tok-moe-kill` **87.5%**（+2.5）、`CONV_MOE_COT` **100%**（8-0-0、+2.1） |
| 完整思维链**值不值** | 记录在 `agent_training_flow_2026_12.md` §7-bis：80 局并账（同一权重两侧、只差 `--cot-ppo-a=2`）**34 胜 12 负 34 和 = 63.75%** —— ⚠ **那是等输入模拟口径**（A 侧每步多吃 `2×(S/8)` 次模拟）；**2026-12-26 等总模拟重测（`opt_ledger_2026_12.md` §11）**：同检查点 120 局/臂、对 ab-3，**生产档 −1.7pp（总预算 1600, t=−0.42）/ +5.4pp（总预算 2000, t=+1.25，不显著）** ⇒ 收益基本来自模拟数；**C3 候选带已被否决** |
| 思维链**加深**值不值 | **No-Go（两轴都否）**：等总模拟 1600 下，每候选加深 ×1.5/×2/×4 = 39.6 / **32.9** / **30.4%**（对照 `off` 40.8%；×4 对对照 **−10.4pp, t=−2.52**），候选 2→4 = 38.8% —— `opt_ledger_2026_12.md` §11 |
| 贪婪杀敌的棋力 | 见 `kill_reward_densification_2026_11.md` 的读数（判定标准是"与基座对打 + 材料/吃子分布"，不是单看胜率） |

---

## 5. 常见的误读（踩过的）

1. **"这一支变强了"**：`MLP_KILL` 与基座在同一份权重下**走子完全相同**（奖励不进网络）；
   没训练过的 KILL 与 MLP 逐手相同。
2. **"档位是白给的"**：完整档比关档多 **~37.5% 模拟**（warm-up + 复核）⇒ 比棋力必须
   **等总预算**，否则量的是"模拟数"（`agent_optimization_plan_2026_11.md` 有这段算术）。
3. **`--cot-ppo-a/-b` 的档位号曾经被静默折叠成布尔**（2026-11-23 撤回 §7 的单项消融读数）——
   用台架扫档位时注意那段历史（`agent_optimization_plan_2026_11.md` §12）。
4. **`AGENT_PPOMCTS_TOKMOE` 拿 CoT、`AGENT_PPOMCTS_SEQMLP` / `_SEQPLAIN` 不拿**：不要因为
   "都是 seq 家族"就假设它们同档。

---

## 6. 相关文档

* 档位 C1–C7 的设计与逐项读数：`agent_optimization_plan_2026_11.md` §4（+ §12 的撤回记录）
* 贪婪杀敌奖励：`kill_reward_densification_2026_11.md`
* CoT 值不值的并账读数：`agent_training_flow_2026_12.md` §7-bis
* `CONV_MOE_COT` 这一支的接入与读数：`agent_strength_eval_2026_12.md` §14
* 共享 trunk（带 from 头 / 思考头）：`agent_tokmoe_shared_design.md`
* 索引：`agents_index.md` §1
