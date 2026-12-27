# Agent 索引：**每个 agent → 实现类 → 权重 → 设计文档**（2026-12-21 整理）

> 这份文档的唯一职责：**回答"这一支 agent 的设计文档在哪"**。
> 逐个枚举 `ChessBoard::AgentType`（`chinesechess/src/chessboard.h`，共 **29 个**值）对到
> 实现类 / 骨干口径 / 每步预算 / 权重前缀 / 设计文档。
>
> 数据来源（都以实测为准，本文只做索引，不重复读数）：
> * 实现与常量：`src/chessboard.h`（枚举注释）、`src/mainwindow.cpp` 的 `kAgents`（下拉框清单）、
>   `src/chessboard_agentinstance.cpp` 的 `weightFilesOf`（权重前缀单一来源）、
>   `src/chessboard_agentmeta.cpp` 的 `kAgentSimsTable`（预算单一来源）、`src/agentbudget.h`（预算数值）；
> * 读数：`agent_strength_fixes_2026_12.md`（问题表 + 无效方向 + 遗留）、
>   `agent_strength_eval_2026_12.md`（原始读数）、`tjong_style_training_2026_12.md` §12。
> * 盘上权重：2026-12-21 在本机 `chinesechess/weights/` 实测（见 §3）。

---

## 1. 全部 29 个 `AgentType`（一个不落）

**列说明**：`界面` = 是否在 GUI 下拉框里（`mainwindow.cpp` 的 `kAgents`；2026-10 按用户口径摘掉了
PG / DQN / SAC 行为还原版两支 / DQN+AB，**类与权重前缀都还在**）；`预算` 取自 `agentbudget.h`；
`权重前缀` 取自 `weightFilesOf`；`检查点` = 该前缀在本机盘上**有没有文件**。

> **[2026-12-25] 界面模型名已统一成「组件清单」格式**：小写 token、` + ` 连接，
> 例如 `ppo + mcts + alphazero + moe + mlp`（用户口径）。单一来源是
> `src/chessboard_agentmeta.cpp` 的 `agentDisplayName()`（enum → 名字），下拉框
> `kAgents[]` 与它**逐字相同**；**旧名 → 新名的完整对照表在
> `opt_ledger_2026_12.md` §10.4**。本文与其它设计文档里出现的旧名（"PPO+MCTS (…)"、
> "SAC+AZ-MoE"…）是**当时那一轮的历史读数**，不再逐个回改 —— 要查"现在叫什么"以 §10.4 为准。

| # | `AgentType` | 界面 | 实现（类 · 文件） | 骨干 / 口径 | 预算 | 权重前缀（`weights/` 下） | 检查点 | **设计文档** |
|---|---|---|---|---|---|---|---|---|
| 1 | `AGENT_ALPHABETA` | ✔ | `ABAgent`（`src/abagent.h/.cpp`） | α-β + 静态搜索（`quiescenceSearch`），深度 4 | `kAbDepth=4`（≈90 ms/手） | 无（纯搜索） | — | `agents_design.md` **§1** |
| 2 | `AGENT_AB_L1` | ✔ | 同上，深度 1 | 同一套搜索的三档"陪练/标尺"之一 | `kAbL1Depth=1`（≈0 ms） | 无 | — | `agents_design.md` **§1** |
| 3 | `AGENT_AB_L2` | ✔ | 同上，深度 2 | 同上 | `kAbL2Depth=2`（≈3 ms） | 无 | — | `agents_design.md` **§1** |
| 4 | `AGENT_AB_L3` | ✔ | 同上，深度 3 | 同上 | `kAbL3Depth=3`（≈34 ms） | 无 | — | `agents_design.md` **§1** |
| 5 | `AGENT_MCTS` | ✔ | `MCTS`（`src/mcts.h/.cpp`） | UCB1 + **随机模拟**（无模型基线） | `kMctsSims=800` | 无 | — | `agents_design.md` **§2** |
| 6 | `AGENT_MIXED_POOL` | ✔ | `RL::MixedPool`（`src/rl/mixed_opponents.hpp`） | **伪 agent**：每局抽一个真对手（MCTS 50% + AB-L1..L4 各 12.5%），抽中整局固定 | 取决于抽中谁 | 无（无实例/无权重） | — | `mixed_opponent_training_2026_10.md`（§9 是对局侧接线） |
| 7 | `AGENT_PPOMCTS` | ✔ | `PPOMCTSAgent` + **`Backbone::SeqExperts`**（`src/ppomcts_agent.*`、`rl/seq_transformer.hpp`） | AlphaZero 风格：访问分布监督 actor；2d 位置编码 | `kPpoSims=1600` | `ppomcts_seq_agent.dat` | **有** | `agents_design.md` **§5**（+ **§18**、`rlcore/docs/seq_transformer_design.md`） |
| 8 | `AGENT_PPOMCTS_MLP` | ✔ | `PPOMCTSAgent` + `Backbone::MlpExperts`（E=8 top-2） | 同一算法，**便宜骨干**（本文件最常用的对照臂） | `kPpoSims=1600` | `ppomcts_mlp_agent.dat` | **有** | `agents_design.md` **§21.6** |
| 9 | `AGENT_PPOMCTS_CONV` | ✔ | **`PPOMCTSConvAgent`**（独立类，`src/ppomctsconvagent.h`）+ `Backbone::ConvDense` | 状态当图像看：23 通道 × 10×9；**无 MoE**、**6 个残差块**（MoE 版 4 块） | `kPpoConvSims=1600` | `ppomcts_conv_dense_agent.dat` | **有** | **`agent_conv_dense_design.md`** ← 本轮新写 |
| 10 | `AGENT_PPOMCTS_CONV_MOE_COT` | ✔ | `PPOMCTSAgent` + **`Backbone::ConvExperts`**（E=4 top-1）+ **CoT 实测档** | MoE conv 专家 + 思维链（只开 C2 定招后复核） | `cotMainSims()`（跟档位走，`dyn`） | `ppomcts_conv_agent.dat` | **有** | `conv_resnet_agent_2026_10.md`（ConvExperts）+ **`agent_cot_kill_profiles.md`** ← 本轮新写 + `agent_strength_eval_2026_12.md` §14 |
| 11 | `AGENT_PPOMCTS_SEQMLP` | ✔ | `PPOMCTSAgent` + `Backbone::SeqThenMlpExperts` | seq 提特征 → `SeqSummaryAdapter`（FiLM 式）→ 稀疏 MoE(MLP 专家) | `kPpoSeqMlpSims=1600` | `ppomcts_seqmlp_agent.dat` | **有** | `seqmlp_agent_2026_10.md` |
| 12 | `AGENT_PPOMCTS_TOKMOE` | ✔ | `PPOMCTSAgent` + `Backbone::SeqTokenMoe` | seq trunk，**FFN 换成每 token 各自 top-k 路由**（E=4/K=1/只换最后一层） | `kPpoTokMoeSims=1400` | `ppomcts_tokmoe_agent.dat` | **有** | `token_moe_agent_2026_10.md` + `rlcore/docs/token_moe_design.md` |
| 13 | `AGENT_PPOMCTS_SEQPLAIN` | ✔ | `PPOMCTSAgent` + `Backbone::SeqPlain` | **无路由对照臂**：单 trunk + 共享 FFN | `kPpoSeqPlainSims=1600` | `ppomcts_seqplain_agent.dat` | **有** | `token_moe_agent_2026_10.md` **§6.5** |
| 14 | `AGENT_PPOMCTS_SEQLOOP` | ✔ | `PPOMCTSAgent` + `Backbone::SeqLoop` | 1 个块应用 `loopK=2` 次（权重共享）；**检查点是 2d** | `kPpoSims=1600` | `ppomcts_seqloop_agent.dat`（带 `#LOOP:2`） | **有** | `loop_transformer_agent_2026_12.md` |
| 15 | `AGENT_PPOMCTS_MLP_COT` | ✔ | `PPOMCTSAgent` + `Backbone::MlpExperts` + **CoT 第一档** | 同 mlp，只换"档位开不开"（C1/C2/C3/C6） | `cotMainSims()`（`dyn`） | `ppomcts_mlp_cot_agent.dat` | **有** | **`agent_cot_kill_profiles.md`** + `agent_optimization_plan_2026_11.md` **§4（C1–C7）** |
| 16 | `AGENT_PPOMCTS_MLP_KILL` | ✔ | `PPOMCTSAgent` + `Backbone::MlpExperts` + **贪婪杀敌奖励** | 同 mlp，只换奖励口径（材质×0.2 + 每吃子+0.03 / 终局 ±0.15 / α=2） | `kPpoSims=1600` | `ppomcts_mlp_kill_agent.dat` | **有** | `kill_reward_densification_2026_11.md` + `agent_cot_kill_profiles.md` |
| 17 | `AGENT_PPOMCTS_TOKMOE_KILL` | ✔ | `PPOMCTSAgent` + `Backbone::SeqTokenMoe` + 贪婪杀敌奖励 | 同 tok-moe，只换奖励 | `kPpoTokMoeSims=1400` | `ppomcts_tokmoe_kill_agent.dat` | **有** | `kill_reward_densification_2026_11.md` |
| 18 | `AGENT_PPOMCTS_TOKMOE_SHARED` | ✘（**不在下拉框**，见下方注） | `PPOMCTSAgent` + **`Backbone::SeqTokenMoeShared`**（新类 `RL::SharedTrunkNet`，`rl/shared_trunk.hpp`）+ **完整 CoT 档** | actor/critic **共用一份 trunk**（每模拟只一次骨干前向）；带 from 头 + 思考头 | `kPpoTokMoeSharedSims=2000` | `ppomcts_tokmoe_shared_agent.dat` | **有**（2026-12-20 才训出来） | **`agent_tokmoe_shared_design.md`** ← 本轮新写 |
| 19 | `AGENT_DQNMCTS` | ✔ | `DQNMCTSAgent`（`src/dqnmcts_agent.*`） | DQN + MCTS（旧类，90 维表示） | `kDqnmctsSims=200` | `dqnmcts_agent.dat` | **无** | `agents_design.md` **§21** |
| 20 | `AGENT_DQNMCTS_MOE` | ✔ | **`DQNMCTSMOETbAgent`**（独立类，`src/dqnmctsmoetbagent.*`） | 稀疏 MoE + 序列专家（`DQNMCTS_MOE_EXPERT_SEQ=1`，19×90=1710）；Double DQN + clampTarget/Huber | `kDqnmctsMoeSims=120` | `dqnmcts_moe_agent{_trunk,_q,_q2}`（类自己的 `defaultWeightPrefix()`） | **有**（3 文件，153,546,910 B） | `dqnmcts_moe_mcts800_2026_09.md`、`dqnmcts_moe_sac_port_2026_09.md` |
| 21 | `AGENT_EVAB` | ✔ | `EVABAgent`（`src/evagent.*`） | 学会评估的 Alpha-Beta：TT/迭代加深/排序 + 学习价值网 `blend` | `kEvabDepth=6` + `kEvabBudgetMs=800` | `evab_agent*` | **无** | `agent_evab_design.md`（+ `agents_design.md` §14 的三个 bug 与修复） |
| 22 | `AGENT_SACAZ` | ✔ | `SACAZAgent`（`src/sacazagent.*`） | 最大熵 SAC critic 给 PUCT 搜索当叶子值；每次真实决策还从自己搜索里学一次 | `kSacazSims=256` | `sacaz_agent*`（3 文件） | **无** | `agents_design.md` **§11** |
| 23 | `AGENT_SACAZ_MOE` | ✔ | `SACAZMoETbAgent`（独立类，`src/sacazmoetbagent.*`） | 共享骨干 + 三头；稀疏 MoE（E=4 top-1）+ 序列专家 | `kSacazMoeSims=40` | `sacaz_moe_seq_shared_agent*`（4 文件） | **无** | `dev_sacmoetb_2026_09.md`、`dev_sacmoetb_architecture.md`、`sacmoetb_independent_classes_2026_09.md` |
| 24 | `AGENT_SACAZ_MOE_MLP` | ✔ | **`SACAZMoEMlpAgent`**（独立类，`src/sacazmoemlpagent.*`） | 共享骨干 + 稀疏 MoE（**E=8 top-2**，MLP 专家）；2.90 M 参数 / ~2.9 ms/模拟 | `kSacazMoeMlpSims=256` | `sacaz_moe_mlp_shared_agent*` | **无** | **`agent_sacaz_moe_mlp_design.md`** ← 本轮新写 |
| 25 | `AGENT_SACAZ_OLD` | ✘（2026-10 摘掉） | `SACAZLegacyAgent`（独立实现，`src/sacazlegacyagent.*`，MLP 骨干） | 59e5233 **行为还原版**（默认值/实现与 `SACAZAgent` 刻意分开） | `kSacazSims=256` | `sacaz_old_agent*` | **无** | `sac_regression_2026_09.md`、`sacmoetb_independent_classes_2026_09.md` |
| 26 | `AGENT_SACAZ_OLD_MOE` | ✘（同上） | `SACAZLegacyAgent` 的 MoE+TB（seq）骨干 | 同上 | `kSacazSims=256` | `sacaz_old_moe_seq_agent*` | **无** | 同上 |
| 27 | `AGENT_DQNAB` | ✘（2026-10-16 摘掉） | `DQNABAgent`（`src/dqnabagent.*`） | 把 Alpha-Beta 当 DQN 的 **planning head**（Dueling 双头） | `kDqnabNodes=256` | `dqnab_seq_agent*`（`DQNAB_MOE_EXPERT_SEQ=1`） | **无** | `agent_dqnab_design.md` |
| 28 | `AGENT_PG` | ✘（2026-10 摘掉） | `PGEagent`（`src/pgagent.*`） | REINFORCE（教科书基线） | — | `pg_agent*`（`weights/pg_agent.dat`） | **无** | `agents_design.md` **§3** |
| 29 | `AGENT_DQN` | ✘（2026-10 摘掉） | `DQNAgent`（`src/dqnagent.*`） | DQN（教科书基线） | — | `dqn_agent*`（`weights/dqn_agent.dat`） | **无** | `agents_design.md` **§4** |

> **思维链（CoT）四支的棋力记账（2026-12-26 更新）**：表里第 10 / 12 / 15 / 18 行拿的"完整 CoT 档"
> = 只开 **C2 复核**（实测档 `verifyPass=true, candidateBand=0`），每步多吃 `2×(S/8)` 次模拟。
> **等总模拟口径下（同检查点 120 局/臂对 ab-3）生产档是 −1.7pp（总 1600）/ +5.4pp（总 2000，
> 不显著），"加深"两轴（每候选 ×1.5/×2/×4、候选 2→4）四臂全 ≤ 对照、最深一臂 −10.4pp（t=−2.52）
> ⇒ No-Go**（`opt_ledger_2026_12.md` **§11**、`agent_cot_kill_profiles.md` §4）。
> ⇒ 这四支**默认仍开着档位**（既有读数与界面口径不动），但**不要再把它当成棋力来源**；
> 要纯对照就用同骨干的非 CoT 那一支（`AGENT_PPOMCTS_MLP` / `_TOKMOE`）。
>
> **[2026-12-26 再更新：token-MoE 那一格补上了，且档位换成"完整档"]**：
> ① token-MoE 上做了一次等总模拟 1750 的 A/B（`tools/ppo_tokmoe_cot_2026_12_26.ps1`）——
> off **25.4%** vs c2 **31.7%**，配对 **+6.3pp（SE 3.5pp, t=+1.79）**：方向为正、不显著
> ⇒ 复核在 token-MoE 上不吃亏也不加分；② **token-MoE 家族（第 12 / 17 / 18 行）的档位
> 改成「完整档」**（复核开 **+ 候选带宽 k=4**，预算 `cotMainSimsTokMoe()=1273`、总仍 1750），
> 且 `AGENT_PPOMCTS_TOKMOE_KILL` 现在**也**拿档位（用户口径；它不再是"只差奖励"的单变量对照）；
> ③ 台架/训练工具按骨干取默认档（tok-moe ⇒ 2 实测档）。⚠ 带宽轴在 §11.5 是 No-Go
> ⇒ 完整档是**用户口径**要求，不是量到有用。详见 `opt_ledger_2026_12.md` **§13**。

**界面下拉框当前是 23 项**（2026-12-21 实测：数 `mainwindow.cpp` 的 `kAgents`，
跳过块注释后**去重**得 23 —— AB 四档 + MCTS + 混合池 + 11 支 PPO + DQNMCTS 2 支 + EVAB +
SACAZ 3 支；`#if` 分档里 `AGENT_SACAZ_MOE` / `AGENT_DQNAB` 各写了两行，只算生效的那一行，
而 `DQNAB_MOE_EXPERT_SEQ` 那条分支**默认关闭** ⇒ DQNAB 实际不生效）。

**不在下拉框的 6 个枚举**（29 − 23）：
`AGENT_PG`、`AGENT_DQN`、`AGENT_SACAZ_OLD`、`AGENT_SACAZ_OLD_MOE`（以上 4 支 2026-10 按用户口径摘掉）、
`AGENT_DQNAB`（2026-10-16 摘掉，且只在 `DQNAB_MOE_EXPERT_SEQ` 打开时才在表里）、
**`AGENT_PPOMCTS_TOKMOE_SHARED`**（2026-11 新增，**从来**没进过 `kAgents`，也不在
`mainwindow.cpp` 的 `kAll`「全部模型自检」里 ⇒ **GUI 两条路都够不到它**；目前只能走
bench / 训练工具：`--backbone-ppo-a=tok-moe-shared`、`train_bc --agent=ppo-tokmoe-shared`）。
⚠ 但它**在启动预加载清单里**（`chessboard_agentfactory.cpp` 的 `kWeightAgents`；启动扫描按这份
清单探测文件并预加载，`chessboard_lifecycle.cpp` 里给它挂的名字是
`ppo + mcts + alphazero + seq + tokmoe + shared`（2026-12-25 前写作「PPO+MCTS (token级MoE/共享trunk)」））
⇒ 这正是 `mainwindow.cpp` 注释反复警告的"**预热了但选不到**"形状：启动要花时间读它，界面上却没有对应项。
想让它可选，按 §4 第 2 条把一行加进 `kAgents` 即可（它是 29 个枚举里**唯一**这种状态的）。

---

## 2. 本轮新写的四份设计文档（覆盖 7 支之前文档对不上的 agent）

| 文档 | 覆盖的 agent | 为什么之前缺 |
|---|---|---|
| **`agent_conv_dense_design.md`** | #9 `AGENT_PPOMCTS_CONV`（`PPOMCTSConvAgent` / `ConvDense`） | 2026-10-17 枚举被**改指向** ConvDense，而 `conv_resnet_agent_2026_10.md` §6 写的是当时那个 MoE 版 `AGENT_PPOMCTS_CONV` ⇒ 口径对不上了；本轮补一份 ConvDense 自己的设计文档，并在那篇 §6 加口径更正 |
| **`agent_tokmoe_shared_design.md`** | #18 `AGENT_PPOMCTS_TOKMOE_SHARED`（`SeqTokenMoeShared` / `RL::SharedTrunkNet`） | 设计要点只散在 `chessboard.h` 枚举注释与 `rl/shared_trunk.hpp` 头注释里（`agent_review_2026_11.md` §1.1 只是把"合轨"列为建议） |
| **`agent_sacaz_moe_mlp_design.md`** | #24 `AGENT_SACAZ_MOE_MLP`（`SACAZMoEMlpAgent`） | 只有 `sacmoetb_independent_classes_2026_09.md` §1 的四类清单提到它，没有自己的文档 |
| **`agent_cot_kill_profiles.md`** | #10 / #15 / #16 / #17（四支**没有各自文档**的档位型 agent；该页顺带把 #12 `TOKMOE` 与 #18 `TOKMOE_SHARED` 一起列进"哪几支开 CoT"，共 6 支） | 它们是"同一份 `PPOMCTSAgent` + 换档位/换奖励"，细节散在 `agent_optimization_plan_2026_11.md` §4（C1–C7）与 `kill_reward_densification_2026_11.md` 两处；本轮补一页把"哪几支、差在哪一项、回退开关"讲清 |

这 4 份文档覆盖 **7 支** agent（#9 / #10 / #15 / #16 / #17 / #18 / #24），其余 **22 个**枚举值
在既有文档里有对应章节（§1 最后一列）。

---

## 3. 盘上权重实测（2026-12-21，`chinesechess/weights/`）

**有检查点**（共 **14** 组前缀，全部是 PPO 家族 + DQNMCTS-MoE）：

| 前缀 | 文件数与体积 |
|---|---|
| `ppomcts_agent.dat`（seq） | 2 个文件，1,108,057,908 B |
| `ppomcts_conv_agent.dat` | 2 个，10,974,860 B |
| `ppomcts_conv_dense_agent.dat` | 2 个，4,646,884 B（actor 3,727,269 / critic 919,615） |
| `ppomcts_mlp_agent.dat` / `_mlp_cot_` / `_mlp_kill_` | 各 2 个，各 23,308,971 B |
| `ppomcts_seq_agent.dat` | 2 个，7,776,389 B |
| `ppomcts_seqloop_agent.dat` | 2 个，5,993,278 B（**2d 位置编码**） |
| `ppomcts_seqmlp_agent.dat` | 2 个，24,248,620 B |
| `ppomcts_seqplain_agent.dat` | 2 个，4,908,322 B |
| `ppomcts_tokmoe_agent.dat` / `_tokmoe_kill_` | 各 2 个，各 5,706,350 B |
| `ppomcts_tokmoe_shared_agent.dat` | 2 个，4,289,411 B（`_critic` 只有 **438 B**：共享 trunk ⇒ 只有价值头） |
| `dqnmcts_moe_agent` | 3 个，153,546,910 B（`_trunk` 153,458,018 + `_q` 44,446 + `_q2` 44,446） |

**没有检查点**（**9** 组前缀 ⇒ 这 9 支**没有棋力读数**，属 rlcore 台账 **P5 / R9**）：
`dqn_agent`、`dqnab_seq_agent`、`dqnmcts_agent`、`evab_agent`、`pg_agent`、
`sacaz_agent`、`sacaz_moe_seq_shared_agent`、`sacaz_moe_mlp_shared_agent`、`sacaz_old_agent`
（`sacaz_old_moe_seq_agent` 同属 SACAZ_OLD，一并算作缺）。

核对：29 个枚举 = 6 支**纯搜索/无权重**（AB 四档 + MCTS + 混合池）+ 23 支带权重前缀，
其中 14 组有文件 + 9 组缺 ⇒ 14 + 9 = 23 ✔。

* 其中 PG / DQN / SACAZ_OLD / SACAZ_OLD_MOE / DQNAB 已不在界面下拉框里；
* **在下拉框里但盘上没有检查点的有 5 支**：`AGENT_DQNMCTS`、`AGENT_EVAB`、`AGENT_SACAZ`、
  `AGENT_SACAZ_MOE`、`AGENT_SACAZ_MOE_MLP`（选中后是**空网/随机权重**，自检面板会报"没有已加载的模型"）；
* 反向的一支：`AGENT_PPOMCTS_TOKMOE_SHARED` **有**检查点（2026-12-20 训练）却**不在下拉框**
  ⇒ 见 §1 脚注，GUI 选不到。

**有棋力读数（对 ab / mcts）的**只有 PPO 家族：
* 对 **mcts-800**（等时）：七支 PPO 并账 97.9%（48 局，见 `agent_strength_fixes_2026_12.md` §7）；
* 对 **ab-1 / ab-2 / ab-3 / ab-4**（1600 模拟、`b=1.0`、`cot=2`、120 局/档）：
  87.5% / 71.2% / 34.2% / 11.7%（基准检查点 `ppomcts_mlp_agent.dat`，同文件 §8.2）；
* conv 支 300 局：`_t41_conv_attn` 37.2% / `_t41_conv_noattn` 39.3%（`tjong_style_training_2026_12.md` §12.1 R16）。
* ⚠ **`AGENT_PPOMCTS_CONV`（ConvDense）至今没有任何一局棋力读数**（只验过"载入成功"与形状），
  见 `agent_conv_dense_design.md` §5。`tok-moe-shared` 同理（`agent_tokmoe_shared_design.md` §5）。

---

## 4. 维护纪律：加 / 改一个 agent 时要同步的五处 + 两件事

**五处代码**（缺一处就会"能选中但没预热 / 预热了但选不到 / 面板报错骨干"这类静默错）：

1. `src/chessboard.h` 的 **`AgentType` 枚举**（**只能追加在末尾** —— 值会经下拉框 `userData` 传出去）；
2. `src/mainwindow.cpp` 的 **`kAgents`**（下拉框名与顺序）—— 想"不在界面上但保留"就只删这一处；
3. `src/chessboard_agentinstance.cpp` 的 **`weightFilesOf`**（权重前缀的单一来源）+ `saveWeightsFrom` /
   `loadWeightsInto` 两个 switch；
4. `src/chessboard_agentprofile.cpp` 的 **`kPpoVariants`**（PPO 家族）或工厂分派（独立类）；
5. `src/chessboard_agentmeta.cpp` 的 **`kAgentSimsTable`**（预算）+ `agentDisplayName` / `agentSimsOf`。

**两件事**：

6. **设计文档**：给这一支一篇（或指向既有文档的章节），并**在这份 `agents_index.md` §1 加一行**
   —— 这张表就是"有没有漏文档"的检验单（数行数 = 29）；
7. **回归闸门**：加进 `test_gui_seq_wiring`（PPO 家族）或对应的 `test_*` / `test_match` 枚举表，
   否则"接线对不上"只能靠肉眼看（本仓库踩过：新枚举落到 Alpha-Beta 兜底而"看起来像通过"）。

**复跑核对**（三条，秒级）：

```bat
cd chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release
:: ① 下拉框清单（对照 §1 的"界面"列）
findstr /n "AGENT_" ..\..\src\mainwindow.cpp
:: ② 权重前缀（对照 §1 的"权重前缀"列）
findstr /n "weights/" ..\..\src\chessboard_agentinstance.cpp
:: ③ 预算（对照 §1 的"预算"列）
type ..\..\src\agentbudget.h
```

---

## 5. 相关文档的分工（别读错哪一篇）

| 想知道什么 | 去哪一篇 |
|---|---|
| 每个 agent 的设计文档在哪、权重前缀、预算 | **本文（`agents_index.md`）** |
| 各 agent 的**算法设计**（老的四支 + PPO + SAC + DQN+AB + DQN+MCTS + EVAB） | `agents_design.md`（§1–§21；注意它是**编年体**，最新几支在 §17–§23） |
| 2026-12 **棋力线**的问题 / 优化方法 / 无效方向 / 遗留 / 开关 / 闸门 | `agent_strength_fixes_2026_12.md`（一页速查） |
| 棋力**原始读数**（口径 / CI / 配对检验 / 命令） | `agent_strength_eval_2026_12.md` §9–§13 |
| 训练侧：奖励层 / AWR / 辅助任务 / AB 阶梯 / 2026-12-20~21 读数 | `tjong_style_training_2026_12.md`（§12 是台账回填） |
| conv（MoE 版 ConvExperts）这一支 | `conv_resnet_agent_2026_10.md`、`conv_resnet_moe_analysis.md` |
| conv **Dense**（无 MoE，`AGENT_PPOMCTS_CONV`） | **`agent_conv_dense_design.md`** |
| token-MoE / seq-plain / seq-mlp | `token_moe_agent_2026_10.md`、`rlcore/docs/token_moe_design.md`、`seqmlp_agent_2026_10.md` |
| **共享 trunk**（`AGENT_PPOMCTS_TOKMOE_SHARED`） | **`agent_tokmoe_shared_design.md`** |
| 循环深度（`AGENT_PPOMCTS_SEQLOOP`） | `loop_transformer_agent_2026_12.md` |
| **SACAZ_MOE_MLP**（独立类） | **`agent_sacaz_moe_mlp_design.md`** |
| **CoT / 贪婪杀敌**四支档位型 agent | **`agent_cot_kill_profiles.md`** |
| **还没落地**的 agent 设计稿（不在 29 个枚举里，`src/` 里搜不到实现） | `agent_piecemoe_design.md`（`PieceMoEAgent`，备忘：稿里写的 GUI 名 `Piece-MoE + MCTS (AZ)` 是**计划值**，下拉框里没有这一项）、`jepa_agent_feasibility_2026_12.md`（可行性评估） |
| rlcore 侧的分层/迁移/遗留 | `rlcore/docs/architecture.md`、`rlcore/docs/unfinished_2026_12.md` |

---

## 6. 已知的文档口径陷阱（读的时候留神）

1. **`AGENT_PPOMCTS_CONV` 在旧文档里指的是 MoE 版**：`conv_resnet_agent_2026_10.md` §6 是 2026-10-15
   写的，那时这个枚举 = `ConvExperts`（稀疏 MoE）`；2026-10-17 之后它 = **`ConvDense`**（独立类、
   无 MoE），MoE 版改由 `AGENT_PPOMCTS_CONV_MOE_COT` 承载。那篇 §6 已加更正框。
2. **`AgentBudget` 的注释与旧文档不一致**：`mainwindow.cpp` 的旧注释说 `SACAZ_MOE_MLP_SIMS = 40`，
   实际 `agentbudget.h` 里是 **256**（`kSacazMoeMlpSims`）；`kDqnmctsMoeSims = 120`（README 里
   写过的 40 已过期）。**以 `agentbudget.h` 为准**。
3. **`AGENT_PPOMCTS_SEQLOOP` 的检查点是 2d 位置编码**：台架载入要 `--pos-ppo-a=2d`，否则报的
   "形状指纹不匹配"看起来像权重不兼容。
4. **`AGENT_PPOMCTS_TOKMOE_SHARED` 的载入形状**：台架要带 `--pos-ppo-a=2d --hier-ppo-a=1
   --think-ppo-a=1`（不带 hier/think 建出来是 797,947，而盘上是 `paramCount()` = 803,992）。
5. **`AGENT_PPOMCTS_CONV`（conv-dense）的通道数是 32**：`--backbone=conv-dense` 曾经取 64
   ⇒ 与盘上检查点（32 通道/6 块）对不上（2026-12-20 R15 已修，`test_gui_seq_wiring [12]` 钉住）。
6. **别把"出现在 `chessboard_lifecycle.cpp` 的名字"当成"界面可选"**：那份名字只在
   **启动预加载**里用。判断"界面能不能选"只认 `mainwindow.cpp` 的 `kAgents`（§1 的"界面"列
   与 §4 的复跑命令 ①）。`AGENT_PPOMCTS_TOKMOE_SHARED` 就是反例：名字有、权重会读、下拉框里没有。
