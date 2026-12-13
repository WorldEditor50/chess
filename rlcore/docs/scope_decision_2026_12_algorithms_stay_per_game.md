# 范围决策（2026-12）：RL 算法留在各游戏，rlcore 只做共用框架

> 这是**用户口径的落纸**（规则 10 的"待决策点"收口），也是 `backlog_2026_12.md`
> 里 C3 / C3-pre / A5b / C8 / D1b / D2 几条重排的依据。
> 原始计划见 `c3_alg_replication_plan_2026_12.md`（A1/A2 已按它完成，A3–A5 作废）。
>
> ⚠ **本节之后有一次再评估**：`algorithm_scope_reassessment_2026_12.md`（实测发现
> "算法一律留游戏"已被仓库自身实践部分否定 —— `alg/selfplay` 就是 PPO/AZ 本体且是
> 国际象棋唯一生产训练入口）。结论是改成**三层判据**（骨架→rlcore / 装配→游戏 /
> 特化变体→游戏）+ 硬约束"rlcore 算法类必须有生产调用点"。**本文其余部分仍然有效**
> （作废条目、C8/D1b 的改写、R1–R4 的记录），只有 §2 的"RL 算法 → 各游戏"这一行要
> 按三层判据读。

---

## 0. 决策（用户原话，2026-12）

1. **继续实现 rlcore 未完成项，但不打算迁移 RL 算法到 rlcore**；每个游戏维护自己的
   RL 算法 —— 理由：**每个游戏的 RL 算法都深度绑定场景**。
2. **国际象棋只保留**：PPO / MCTS / AlphaZero / MoE / SeqTransformer 与 MLP agent、
   mcts agent、alpha-beta agent、evab agent；**其他 RL 算法 agent 一律不迁移**。

---

## 1. 现状测绘（实测，2026-12 本轮）

| 事实 | 读数 / 来源 |
|---|---|
| rlcore 已有算法类 | `alg/`：`i_algorithm.h`、`sample.h`、`batch.h`、`bc.h`（A1，89 闸门）、`dqn.h`、`double_dqn.h`（A2，154 闸门）、`td.h`、`selfplay.{h,cpp}` |
| `alg/selfplay.cpp` 是**被国际象棋实际使用**的 | `intlchess/docs/agent_design.md` §0.1：`PpoTrainer`/`AzTrainer` 都在 `rlcore/src/alg/selfplay.cpp`，入口 `intlchess_train --trainer ppo|az` |
| 国际象棋**已经接上 rlcore**（D2 的原描述已过期） | `intlchess/CMakeLists.txt:60-63`：`add_subdirectory(../rlcore)` + `target_link_libraries(intlchess_core PUBLIC rlcore)`；`intl_rl_player.h:23` include `nn/nn_net.h`，用 `rlcore::nn::INet` / `rlcore::searchPuct` / `rlcore::NetEvaluator` |
| 国际象棋实际用的网络类 | `rlcore::nn::INet`（= `src/nn/legacy/nn_net.*`，老棋 Net，配置驱动：MLP / Transformer / MoE 三种骨干） |
| 国际象棋**没有** EVAB | `intlchess/README.md:62` 与 `docs/agent_design.md:50` 都写着"不做 SAC/DQN/EVAB" ⇒ 用户口径里的 evab agent 是**待补**项，不是"保留" |
| chinesechess 的 RL 算法 | `src/rl`：`ppo.h`+`ppo.cpp` 4735 行、SAC 785、DQN 家族约 1.2k、BC/BCQ 约 460、PG 家族 820 行 —— 全部**留在原地** |
| 循环单元（GRU/LSTM/Mamba/SSM） | 2103 行，属于**骨干/组件**（`c3_alg_replication_plan_2026_12.md` §4 R5 已定），因此**仍在 rlcore 范围内** → 本轮已落地 GRU/LSTM（见 §4） |

## 2. 落点与契约：谁留在哪儿

| 层 | 归属 | 依据 |
|---|---|---|
| `data/` `linalg/` `backends/` `layers/` `evaluate/` `nn/`(装配) `loss/` `policies/` `optim/` `search/` `env/` | **rlcore**（共用框架） | 规则 9：这些层不许含游戏语义 |
| `layers/recurrent/`（GRU / LSTM，后续 Mamba / SSM） | **rlcore** | 同上；Mamba/SSM 是"选择性状态空间"，要 conv1d + 离散化，留作后续切片 |
| RL 算法（PPO / SAC / DQN / PG 家族 / BC / BCQ / QLSTM / VAE） | **各游戏** | 用户口径 1：深度绑定场景（动作空间、编码、奖励、诊断口径） |
| 国际象棋的 agent 组合（PPO / MCTS / AZ / MoE / SeqTransformer / MLP / mcts / alpha-beta / **evab**） | **intlchess** | 用户口径 2 |
| 象棋的 agent 组合（PPOMCTS / DQNMCTS / EVAB / …） | **chinesechess** | 同上 |

**因此 rlcore 的 `alg/` 定位改变**：不再追求"唯一权威算法实现"，而是
① `selfplay.h/.cpp`（自对弈循环 + 供国际象棋用的 Ppo/Az trainer，**已被使用，保留**）；
② `bc.h` / `dqn.h` / `double_dqn.h` / `td.h` / `sample.h` / `batch.h` 作为
"算法该怎么写在 rlcore 积木上"的**参考实现与契约样本**（已各有 89/154/147 项闸门，
质量有据）——**不再扩展**（不补 A3/A4/A5）。

> **[2026-12 C12 执行] 上表 ② 已按 R1(b) 落地**：`bc/dqn/double_dqn/td/batch/sample/
> i_algorithm`（**1 676 行**）从 `src/alg/` 搬到 **`test/fixtures/alg/`**，`src/alg/`
> 只剩 `selfplay.{h,cpp}`（772 行）。理由（实测）：这七个文件在 `src/` 侧
> **0 个 include**，只有 `rlcore/test/test_rlcore_{bc,dqn,td}.cpp` 在用 ——
> "框架里有 DQN"与"框架里有一份只有测试在用的参考实现"是两件事，`src/` 应该只说后者。
> 闸门跟着搬（`test_rlcore_bc` [F] 扫 `src/alg` + `test/fixtures/alg`、
> `test_rlcore_td` [F]、`test_rlcore_dqn` [I]），三个套仍 **89/154/147 项全绿**，
> rlcore `ctest` **46/46**。见 `test/fixtures/alg/README.md`。

## 3. 由此作废 / 改写的条（与 `backlog_2026_12.md` 对应）

| 原条 | 新状态 | 说明 |
|---|---|---|
| C3 A3（PG 家族）/ A4（SAC）/ A5（PPO） | **⏸ 按用户指示作废** | 算法留各游戏；rlcore 不再复刻 |
| C3-pre（`iAlgorithm` 扩契约 + 参数分组 + `actGreedy` + `batch.ret/adv/oldLogp` + `alg/replay.h`） | **⏸ 大部分作废** | 其中"参数分组"与"重放池"只服务于 A3–A5；**只有**"`Batch` 的逐行权重/`ret/adv/oldLogp`"这类**纯数据契约**若将来有游戏要复用再单独评估 |
| A5b（与旧 `ppo` 直接对拍） | **✗ 取消** | 没有"rlcore 版 PPO"可对拍了 |
| E5（旧实现口径差异待补对拍） | **口径记录保留，对拍取消** | `bc` 的 `π·Σt−t`、`dqn` 在全部 actionDim 上 argmax、`convdqn` 已是 Double DQN —— 三条读数留着（对游戏侧自查有价值），但不再做"新旧对拍" |
| C8（删 `nn/legacy/`） | **🟡 前置条件改了** | `nn/legacy` 现在是**国际象棋在用的网络**（`rlcore::nn::INet`）。要删它，必须先把国际象棋保留集（MLP/Transformer(+MoE)/SeqTransformer agent）迁到 `layers/composite` + `evaluate` 的装配上，并做完对拍。**不能直接删** |
| D1b（`ppo.cpp` / `seq_transformer.hpp` 交给 A5 重写） | **改写** | A5 作废 ⇒ 这两文件不再有"重写"这条出路；要么继续按 D1 的分批手工迁到新 Tensor API，要么就**保持现状不迁**（它们仍在 chinesechess 内部，rv 只要编译得过即可）。**建议后者优先**：先用最小改动让 `RL_CORE` 编译通过，把 A5 时期的"顺带重写"从计划里摘掉 |
| D2（intlchess 未接 rlcore） | **✅ 已达成（原描述过期）** | 实测已接（§1）。剩的是"收窄保留集 + evab agent 待补"两项，另立条目 |

## 4. 剩余工作的落点（按"阻塞面 × 成本"重排）

0. **D2' 已完成**（2026-12 本轮之后）：三骨干迁到 `layers/composite` 并逐项对拍、`nn/legacy`
   删除（C8）、国际象棋的 **evab agent** 补齐（推理侧；训练侧 TD-leaf 另立条目）。
   读数见 `backlog_2026_12.md` 的 C8 / D2' 行。
1. ~~C9 循环单元~~ **✅ 已收口**：GRU + LSTM + SSM + Mamba（139 项闸门）。
2. **D1 剩余 13 文件**（chinesechess 编译）：小文件 → `net.hpp` → `conv2d.hpp` →
   `attention.hpp`；`ppo.cpp` / `seq_transformer.hpp` 只在"编译不过"时做最小改动。
4. **B4/B5/B6**（设备侧对应物补齐）、**C5/C6**（策略标签）、**C11**（诊断读数）。
5. **E2**（编码闸门放过双编码文件）、**D5**（文档台账同步）。

## 5. 风险与待决策

| # | 事项 | 现状 | 需要拍板 |
|---|---|---|---|
| R1 | `nn/legacy` 同时被国际象棋与 rlcore 自己的测试/搜索用 | 删除需先迁移保留集 | 是否按 §4-2 的"先迁后排"节奏走 |
| R2 | chinesechess 的 `src/rl` 与 rlcore 出现**两套同类实现**（Moe/TokenMoE/ConvResNet/Transformer 各一份） | 这是用户口径的直接后果，**不是缺陷**；但边界要写清楚：游戏侧只允许"算法 + 场景装配"，几何/数值一律用 rlcore | 是否接受"两套并存一段时间"，直到游戏侧按需切换（D3 试点） |
| R3 | 国际象棋要补 evab agent | 目前明确"不做" | 是否本轮之后排期 |
| R4 | `alg/` 里已完成的 BC/DQN/DoubleDQN 是否保留 | 建议保留（有闸门、是契约样本），不再扩展 | 若要精简可删（会掉 243 项闸门） |

---

## 6. 本轮已落地的读数（供后续对照）

- `ctest`：33 → **34**（新增 `rlcore_recurrent`），连跑 3 轮全绿（见台账）
- `rlcore_recurrent`：**76 项闸门**（参数量 4 / 前向-独立 double 参考 4 / T=1 与单步逐位 4 /
  批独立 1 / 状态延续 6 / 全零退化 2 / FD 45 / 响亮失败 6 …）
- GRU/LSTM 前向 vs 独立 `double` 标量参考：最坏点 err ≤ **2.95e-03 tol**
- FD（输入梯度 + **全部**参数张量）：GRU 最坏 **1.68e-03 tol**、LSTM 最坏 **7.65e-04 tol**
