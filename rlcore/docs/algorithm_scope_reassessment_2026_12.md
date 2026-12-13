# 评估：RL 算法是否应该"只留在游戏工程"？（2026-12 重评）

> 本文是对 `scope_decision_2026_12_algorithms_stay_per_game.md`（2026-12 用户口径）的
> **再评估**。结论先说：**方向对，但原口径太粗，且已被仓库自身实践部分否定**——
> `rlcore/src/alg/selfplay.{h,cpp}` **就是** PPO / AlphaZero 的算法本体，而且是国际象棋
> **唯一的生产训练入口**。建议把它改写成"三层判据"（下 §2），而不是一句"算法一律留游戏"。
>
> **2026-12 复核**（用户第二轮的题目："C12 这条判据是否成立 —— 只评估未改码"）：
> §1–§5 的结论**仍然成立**，本轮只把关键读数**重测了一遍**并标注漂移（§1.1 / §1.3 的表
> 与 §6 的复核清单）。没有改任何代码 —— `rlcore/src/alg/` 仍是 2 448 行、still 一个
> `selfplay` 有生产消费者。

---

## 1 现状测绘（实测，全部为命令读数）

### 1.1 rlcore 的 `alg/`（2 448 行）—— 一半在生产，一半只有测试

| 文件 | 行数 | 生产消费者 | 结论 |
|---|---|---|---|
| `selfplay.h` + `selfplay.cpp` | 161 + 611 = **772** | `intlchess/src/intl_train_main.cpp`（`--trainer ppo\|az`）、`intlchess/test/test_intl_train.cpp`、`intlchess/test/test_intl_search_common.cpp`、**`chinesechess/test/test_xiangqi_env_main.cpp`** | **生产在用**（PPO/AZ 训练循环 + PUCT 自对弈） |
| `bc.h` / `dqn.h` / `double_dqn.h` / `td.h` / `batch.h` / `sample.h` / `i_algorithm.h` | 230+544+69+126+370+264+73 = **1 676** | **0 个**；只有 `rlcore/test/test_rlcore_{bc,dqn,td}.cpp`（243 项闸门） | **零生产消费者**，现状定位是"契约样本" |

**2026-12 复核的计数**（`Select-String '#include "alg/<f>"'`，扫
`rlcore/{src,test}` + `intlchess/{src,test}` + `chinesechess/{src,test}`）：

| 头文件 | 引用处数 | 引用者 |
|---|---|---|
| `alg/selfplay.h` | **6** | `intl_train_main.cpp`（生产）、`test_intl_train.cpp`、`test_intl_search_common.cpp`、**`test_xiangqi_env_main.cpp`**、`test_rlcore_alg.cpp`、`test_rlcore_dqn.cpp` |
| `alg/bc.h` | 3 | 只有 `test_rlcore_bc.cpp` |
| `alg/dqn.h` | 4 | 只有 `test_rlcore_dqn.cpp` |
| `alg/double_dqn.h` | 3 | 只有 `test_rlcore_dqn.cpp` |
| `alg/td.h` | 6 | `test_rlcore_dqn.cpp` / `test_rlcore_td.cpp` |
| `alg/batch.h` / `alg/sample.h` | 4 / 3 | 三个自家测试 |
| `alg/i_algorithm.h` | 2 | `test_rlcore_bc.cpp` / `test_rlcore_dqn.cpp` |

⇒ **除 `selfplay` 外，`alg/` 的其余 1 676 行在 `src/` 侧一个消费者都没有**（只有测试）。
这正是 §2 那条硬约束要治的"名不副实"。

⇒ "RL 算法留在各游戏"对 `selfplay` 这条**不成立**：它在 rlcore 里，且是国际象棋的训练入口。
真正"留在游戏"的只有中国象棋那棵树。

### 1.2 中国象棋 `chinesechess/src/rl`（77 文件 / 25 365 行）—— 活着，但编不过

| 分块 | 行数 | 存活度（自身文件外的引用处数） |
|---|---|---|
| 算法本体（ppo 4 735 / sac 785 / dqn+convdqn 618 / dpg+ddpg 470 / bc 253 / bcq 260 / qlstm 204 / bc_auto 93 / samplebank 268） | ≈ **7 690** | `PPOMCTSAgent` **597 处 / 90 文件**、`DQNMCTSAgent` 101、`EVABAgent` 90、`DQNAgent` 59、`BCAgent` 32 |
| 骨干/层（seq_transformer 2 070 / concat 1 184 / attention 1 047 / layer.h 1 037 / sparse_moe 982 / token_moe 925 / shared_trunk 834 / net.hpp 819 / conv_resnet 573 / conv2d 569 / transformer 417 / moe 305 / expert 254 / ilayer 251 / activate 205） | ≈ **11 500** | 同样在用（GUI/bench/probe 全挂在这棵树上） |
| 其它（util 541 / diag 884 / weightio 252 / mixed_opponents 223 / seq_adapter 211 / tensor 门面 …） | ≈ **6 200** | — |

**这棵树不是死代码**：`PPOMCTSAgent` 被 90 个文件引用（GUI、bench、probe、train main）。
它现在的状态是**编不过**（D1 剩余 13 文件，可见错误 938 行），不是没人用。

**但其中有 6 个 agent 类在自身文件外 0 处引用**：`ConvDQNAgent` / `BDQAgent` / `DDPGAgent` /
`DPGAgent` / `BCQAgent` / `QLSTMAgent`（对应算法本体外部引用 `BCQ` 1、`QLSTM` 1、`DDPG` 2、
`ConvDQN` 9）⇒ 约 **1.2k 行没有 agent 出口**。**本轮不下删除结论**（需逐个确认是不是被
某个 agent 以别的方式借用）。

### 1.3 "算法深度绑定场景"——这句理由要分两半看

同一类"走法/规则耦合"关键词计数（`legalIdx|legalMoves|moves::|generateMoves`、
`8100|ACTION_DIM`、`Board`、`RESULT_*`、`Fen|encodeState`）：

| 代码 | 走法/规则 | 硬编码动作维 | Board | 结果常量 | 编码 |
|---|---|---|---|---|---|
| 象棋 `ppo.h` + `ppo.cpp` | **61**（2026-12 复核；原表写 57） | **25**（复核；原表写 21） | 1 | 0 | 0 |
| rlcore `alg/selfplay.{h,cpp}` | **0** | **0** | 0 | 0 | 0 |
| rlcore `alg/` 其余 6 个类 | 2（注释） | 4（注释） | 0 | 0 | 0 |

> 复核读数与 §1.3 原表差 4/4 处：这几个月 `ppo.cpp` 又加了几处走法/维度引用（D1 的编译
> 修复与 G21 的骨干切换都往这里写过）。**结论方向不变，量级不变**（0 vs 几十）。

⇒ 象棋的 PPO **确实**绑死了规则（61 处走法符号 + 25 处硬编码维度）；但 rlcore 的同一类算法
**一处都不绑**。差别不在"算法"，在**有没有 adapter 边界**：

- 契约面：`env/ienv.h` **97 行**（复核；原表 86）+ `actions/action_space.h` **93 行** = **190 行**；
- 每游戏 adapter 实测成本：intlchess `intl_chess_env.{h,cpp}` **67 + 163 = 230 行**（复核对上）；
  象棋 `chinesechess/test/test_xiangqi_env_main.cpp` **384 行**（含 `XiangqiEnv : rlcore::IGameEnv`，
  已经在跑 rlcore 的 selfplay 训练器）。

**结论**："深度绑定场景"是**缺少 adapter 的症状**，不是算法的固有属性。象棋那棵树绑定，
是因为它选择直接下棋、不设边界（历史原因：它比 `IGameEnv` 早存在很多年）。

### 1.4 变更频率（最近 150 次提交内触及次数）

| 文件 | 次数 |
|---|---|
| `chinesechess/src/rl/ppo.cpp` / `ppo.h` | 2 / 3 |
| `chinesechess/src/rl/sac.cpp` / `dqn.cpp` | 1 / 1 |
| `rlcore/src/alg/selfplay.cpp` / `dqn.h` / `bc.h` / `batch.h` | 2 / 1 / 1 / 3 |
| `intlchess/src/intl_rl_player.cpp` | 6 |

⇒ 两边算法代码都**很稳定**。所以"两份实现会漂移"的风险目前**不是主要成本**；
主要成本是**没有对拍证据**——同一条口径在两边可能算得不一样而没人知道。已有实例：
E5（`bc` 的 `π·Σt−t` vs `π−t`，差 2.44e-02）、E9（legacy Transformer 反向本身错，最坏 2.899e-01）、
`vae.hpp` 里三处静默零梯度（F5）。

### 1.5 真正的重复面其实是**骨干**，不是算法

| 组件 | 象棋 | rlcore | 比例 |
|---|---|---|---|
| SeqTransformer | 2 070 | 283（`layers/composite/seq_policy_value.h`） | 7.3× |
| TokenMoE FFN | 925 | 413 | 2.2× |
| ConvResNet | 573 | 294 | 1.9× |
| Transformer | 417 | 209 / 286 | 1.5–2× |
| Net（装配 + 编解码） | 819 | 110（`nn/nn_net.h` 适配层） | 7.4× |
| Concat / Attention | 1 184 / 1 047 | rlcore 有 `layers/mha.h`，**无 Concat 对应物** | — |

⇒ 按规则 9，骨干**应当**在 rlcore（已经在）；象棋那 11.5k 行是"两套并存"（台账 R2）。
**评估算法归属时如果只盯算法，会漏掉这块大得多的账。**

---

## 2 落点与契约：把"一律留游戏"换成三层判据

判据要**可执行**（能对着代码判，不靠感觉）：

| 层 | 内容 | 归属 | 判据（三条全满足才下沉 rlcore） |
|---|---|---|---|
| **L1 算法骨架** | 训练循环、PUCT 树、π/值目标、GAE、优化器调用、落盘；`alg/selfplay`、`search/mcts` | **rlcore** | ① 只依赖 `IGameEnv` + `iActionSpace`（+ `Evaluator`）；② 自身**0 处**走法/结果/编码符号（实测 selfplay = 0）；③ ≥1 个生产调用点 |
| **L2 场景装配** | 奖励、状态编码、合法动作、对手池、课程、诊断口径、搜索预算策略 | **各游戏** | 形态是 adapter（实测 200–400 行/游戏）；允许 include 游戏头文件 |
| **L3 特化变体** | 依赖游戏特有动作语义或特有目标函数的算法变体（例：象棋 8100 格 + 将杀/困毙裁决 + 走法生成 61 处耦合的 `PPOMCTSAgent`） | **各游戏** | ① 有 L1 层没有的目标/裁决语义；② 换游戏必须重写。**不搬，也不在 rlcore 里复制一份** |

**新增一条硬约束（治当前死重）**：**rlcore 的每个算法类必须有 ≥1 个生产调用点**，
否则不算"框架能力"，只能算"测试夹具"。按此条，`bc/dqn/double_dqn/td/batch/sample`
（1 676 行 / 243 闸门）当前**不合格**——需要在 §4 的 R1 里拍板。

### 2.1 为什么不选"全量回收算法进 rlcore"（反方案）

- 象棋 PPO 的 61 处走法耦合 + 1 953 行 `ppo.h` 里混着 MCTS 编排、价值校准、诊断、GUI 通道，
  拆开等于重写（A5 已经作废过一次，就是因为这个成本）；
- 1976 行实验性算法（SAC/BCQ/PG/QLSTM）**不在保留集**，回收它们没有消费者；
- 反方案的收益是"一份实现"，但当前两边都稳定（§1.4），收益小于成本。

### 2.2 为什么不选"连 selfplay 也退回游戏"（反方案二）

`alg/selfplay` 是 **0 耦合**（§1.3）且已被 intlchess 生产使用、象棋 test 也在跑；
退回游戏等于**把 772 行已验证的零耦合代码复制两份**，与 §1.5 的重复面问题同型。

---

## 3 分阶段计划与验收（若要执行 §2 的判据）

| 阶段 | 动作 | 验收读数 |
|---|---|---|
| P1 | 把三层判据写进 `architecture.md`（规则 9 的一节）+ 台账 C 段 | 文档落地；不动代码，`ctest` 仍是 42/42 |
| P2 | 给 `alg/` 的 1 676 行做"生产调用点"审计并落结论（R1） | 每个类一张表：消费者 / 闸门 / 处置 |
| P3 | 象棋 D1 清零后，评估 `PPOMCTSAgent` 按 L1/L3 拆分（先只拆"能零耦合的部分"：GAE、π 目标、落盘） | 拆分前后**逐位对拍**（现有 bench 锚点：`bench_ppo_*` 系列） |
| P4 | 象棋 `src` 侧接 `IGameEnv`（现在只有 test 侧有 `XiangqiEnv`） | adapter 行数 + 与 test 版逐位一致 |

**注意**：P3/P4 都排在 D1 之后，且都要"逐位对拍"才算出结论（规则 2）。
本轮**不执行**任何 P 阶段——这是评估，不是施工。

---

## 4 风险与待决策点（需要人拍板）

| # | 事项 | 现状读数 | 选项 |
|---|---|---|---|
| **R1** | `alg/` 里 1 676 行零生产消费者的算法类 | 只有 `test_rlcore_{bc,dqn,td}` 这类自家闸门（`bc` 89 + `dqn` 154 + `td` 147） | (a) 保留为"契约样本"（现状）；(b) 移到 `test/` 当夹具，`src/alg` 只留 selfplay；(c) 删除。**推荐 (b)**：既不丢契约样本，也不让 `src/` 显得比实际能力强 |
| **R2** | 象棋 7 690 行算法是否按三层判据拆 | `PPOMCTSAgent` 597 处引用、编不过（D1） | (a) 永久冻结、只修编译；(b) D1 后按 L1/L3 拆。**推荐 (a) 先冻结**，理由：churn 极低、无对拍基线，拆了没有读数支撑 |
| **R3** | `alg/selfplay` 只有 intlchess 一个生产消费者 | 772 行 / 4 个消费文件 | (a) 接受单点风险；(b) 要求象棋 `src` 也接（P4）。**推荐 (a)+P4 排期**：让第二个消费者先存在于 `src` 而非只有 test |
| **R4** | 6 个 0 引用的 agent 类（≈1.2k 行） | `ConvDQNAgent`/`BDQAgent`/`DDPGAgent`/`DPGAgent`/`BCQAgent`/`QLSTMAgent` | (a) 逐个确认后删；(b) 留着。**本轮不下结论**（需先确认是否被间接借用） |
| **R5** | 骨干的"两套并存"（R2 原条） | 象棋 ≈11.5k 行 vs rlcore ≈1.5k 行 | 保持"游戏侧只许写装配、几何/数值一律 rlcore"，切换按 D3 试点逐个来 |

### 4.1 什么时候该重开这个问题（触发条件，别靠记忆）

1. 出现**第三个**游戏（重复面从 2 份变 3 份，复制成本过了临界点）；
2. 象棋 D1 清零、且 PPO 的训练/推理能在 rlcore 上跑出**同一批读数**（有对拍基线了）；
3. 某条算法口径在两边**已经分叉并造成损失**（例如 E5/E9 那种）。

三条都不满足时，"保留三层判据 + 不动大手术"是当前成本最低的选择。

---

## 5 一句话结论

**"RL 算法留在游戏"只对"场景装配"和"特化变体"成立，对"算法骨架"不成立**——
仓库自己已经按这个方式做了（`alg/selfplay` 772 行零耦合、两个游戏在用/在测）。
建议把口径改写成 §2 的三层判据 + "rlcore 算法类必须有生产调用点"这条硬约束，
并先处理 R1（1 676 行零消费者）这一处**名不副实**。

---

## 6 2026-12 复核清单（用户问"C12 这条判据是否成立"，只评估、未改码）

| 复核项 | 原读数 | 本轮复测 | 判据是否成立 |
|---|---|---|---|
| `rlcore/src/alg/` 总行数 | 2 448 | **2 448**（batch 370 / bc 230 / double_dqn 69 / dqn 544 / i_algorithm 73 / sample 264 / selfplay.h 161 / selfplay.cpp 611 / td 126） | — |
| `selfplay` 是算法本体且有生产消费者 | 772 行 / `intl_train_main.cpp` | **772 行**；`#include "alg/selfplay.h"` 命中 **6** 处（含 `intl_train_main.cpp` 与象棋 `test_xiangqi_env_main.cpp`） | **"算法一律留游戏"被证伪** |
| 其余算法类零生产消费者 | 1 676 行 | **1 676 行**；`bc/dqn/double_dqn/td/batch/sample/i_algorithm` 的 include **全部只落在 `rlcore/test`**（`src` 侧 0） | 成立（需要 R1 拍板） |
| 象棋 PPO 的规则耦合 | 走法 57 / 硬编码维 21 | **61 / 25**（几个月来又有小增） | 成立（量级不变） |
| rlcore selfplay 的规则耦合 | 0 / 0 | **0 / 0** | 成立 |
| 契约面 | `ienv.h` 86 + `action_space.h` 93 = 179 | **97 + 93 = 190** | 成立（adapter 200–400 行/游戏不变） |
| 三层判据是否可执行 | 是 | **是** —— 每层都有可数的判据（0 处耦合符号 / 生产调用点数 / adapter 行数） | **建议按此改写口径** |
| `alg/` 类是否有生产调用点这条硬约束 | 新提 | 按此条 `bc/dqn/double_dqn/td/batch/sample` **不合格** | 待拍板 R1 |

**复核结论**：C12 的原判断**成立**——"RL 算法只留游戏"这条粗口径不成立（`selfplay` 772 行
是算法本体且在两个游戏里跑），应换成三层判据 + "算法类必须有生产调用点"。
本轮**没有改任何代码**（`rlcore/src/alg/` 与两个游戏的算法侧都未动），
上面所有数字都是命令读数。
