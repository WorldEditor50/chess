# 自我对弈"训不动"的定位 + 当前 PPO 到底在做什么（2026-12）

> 用户口径（两条）：
> 1. **参考 `E:\home\github\AlphaXiang` 与 `E:\home\github\ChessRL` 解决自我对弈无法提升的问题**；
> 2. **分析当前 agent 的 PPO 算法有没有发挥作用**。
>
> 本文是这一轮的唯一台账。结构按 AGENTS.md **规则 10** 的四段写：现状测绘（§1/§2，含新读数）→
> 落点与契约（§3 的分阶段方案）→ 每阶段验收 → 风险与待决策点（§4）。
> **§1 是问题 2 的答案，§2 是问题 1 的诊断，§3 是优化方法（未执行，等确认）。**
>
> 相关：`chinesechess/docs/agent_strength_fixes_2026_12.md`（棋力线一页速查，问题 16–19 与本文件同源）·
> `chinesechess/docs/tjong_style_training_2026_12.md` §11–§12（R1–R17 台账、AWR、critic 塌陷）·
> `chinesechess/docs/ppo_online_advantage_2026_12.md`（在线路径"越训越差"）·
> `rlcore/docs/unfinished_2026_12.md` P16–P26（台账行）

---

## 0. 一句话结论（三档）

1. **PPO 的"RL 那一半"在本仓库的自对弈路径上不起作用，而且不是"效果弱"而是"结构性不在".**
   自对弈训练路径的策略目标是**对搜索访问分布的监督交叉熵**：没有 GAE、没有优势估计、
   **没有任何回报进入 actor 的梯度**（`chinesechess/src/rl/ppo.cpp:2080-2084` → `k_i = t_i` ⇒
   梯度就是 `p − t`）。代码里唯一的"PPO 机制"是信任域裁剪，而它裁剪用的"优势"被定义成
   `A_a = t_a − p_old,a`（`ppo.cpp:2058`）—— **那就是旧策略处的 CE 梯度本身**，不是任何回报信号。
   所以 ρ=1（同批新样本）时它的梯度与交叉熵**逐位相同**；ρ 跑出 `1±ε` 时该坐标梯度记 0
   ⇒ 实际作用是"**把太老的样本丢掉**"（读数：clip 坐标 8.6%（mlp）/ 27.7–28.8%（seq），
   池里 `R=4.27` 时 38.4%，见 `ppo.h:1388-1392`）。**它的净作用是把老样本变成白花的算力。**
2. **棋力增益不来自 PPO，来自叶子估值与"训练侧叶子口径".** 本工程的两次"变强"都是搜索侧：
   叶子 `leafHandK` 量纲（41.7% → 87.5% 对 mcts-800）、`c_puct=0.7`、`evaluatePositional()`
   （→ **96.9%**）—— **一次训练都没做**；训练侧唯一的正读数是把自对弈搜索的叶子口径
   与界面拉齐（`--leaf-protocol=prod`，对 ab-3 **+8.7pp、合并 t=4.72**）。
   另有一条机制性事实钉住了这条：**价值侧的任何监督都到不了策略**
   （改 `--value-mix-search` 后 actor 文件 MD5 逐字节不变，`37a853d`）。
3. **自我对弈"训不动"的地板是标签源，不是 PPO。** 本轮新量具 `bench_teacher_gap`
   （AlphaXiang 的 filter 装置，见 §2）给出第一组读数：
   **策略先验里几乎不含强老师（AB-d4）的首选着法** —— 先验 top-1 **2.5%** / top-3 **8.5%**；
   而搜索在 1600 模拟下能选对 **46.2%**、80 模拟下 29.6%。
   ⇒ 自对弈的"自蒸馏"只能在搜索**已经找到**的着法里重新排列，**产不出搜索找不到的知识**；
   同时"搜索把一个本来正确的先验推掉"只有 **2.0–2.5%** ⇒ 瓶颈**不在**叶子/PUCT 把好先验弄坏，
   而在"**先验从来没有那个候选**"（真知识缺口 **51.3–68.3%**）。
   这正好是 AlphaXiang 的 filter 判据那句话的命中率（他们实测 40%）。

---

## 1. 问题 2：当前 PPO 的机制审计（哪些在跑、哪些不在）

### 1.1 机制表：声明 vs 实际接线

| PPO 的机制 | 代码里有吗 | 自对弈训练路径 (`train_ppo` → `trainSelfPlay` → `commitEpisode` → `learnFromReplay`) 真的在跑吗 | 证据 |
|---|---|---|---|
| 策略目标 = 搜索访问分布 π_visit | ✅ | ✅ **唯一在跑的策略项** | `ppomcts_agent.cpp:5467-5473`、`5517-5523`（`visitDistribution`） |
| 监督交叉熵 `dL/dz = p − t` | ✅ | ✅ 恒走这支（`clipEps` 分支不成立时 `k_i = t_i`） | `ppo.cpp:2079-2084` |
| 信任域 `clipEps` | ✅ 默认 0.2 | ⚠ 只在 `clipEps>0 && oldProb.size()==n` 时走（`ppo.cpp:2052`）；`oldProb` 入库时算（`ppomcts_agent.cpp:3613-3618`） | 见 §1.2 |
| 熵奖励 `entropyCoef` | ✅ | 默认 0（同一个 `policyDlogit` 里 `if (entropyCoef > 0)`） | `ppo.cpp:2092-2102` |
| critic MSE（价值头） | ✅ | ✅ 在跑，但**只喂自己**，不回头影响策略 | `ppo.cpp:2350-2373` |
| **advantage / 回报加权** | ✅ `advantagePolicy` | ❌ **默认 false，且只在界面在线路径 `learnSelfPlay` 里成立** | `ppo.h:866`；`ppo.cpp:3493-3504`；接线只在 `chessboard_internal.hpp:536`（且只对 MLP 一支） |
| **GAE / λ-return 用于策略** | ❌ | ❌ `lambdaReturn` 只进**价值目标**（`ppomcts_agent.cpp:3301-3310`），不进策略 | 同上 |
| **ratio ρ = p_new/p_old 用在"真正采样过的动作 a"上** | ❌ | ❌ 本实现是在**全部合法坐标**上定义 `A_a = t_a − p_old,a` ⇒ 等价于监督 | `ppo.cpp:2053-2065` |
| **KL / anchor 约束** | ❌ | ❌ | 无 |

### 1.2 那"裁剪"到底做什么：三行算术

`ppo.cpp:2058-2064` 的写法是（`t` = 访问分布，`p_old` = 入库时的策略）：

```
A_a   = t_a − p_old,a                (不是回报，是监督的残差)
ρ_a   = p_new,a / p_old,a
k_a   = ρ_a·A_a   if   ρ_a·A_a ≥ clip(ρ_a, 1±ε)·A_a     else 0        (被裁 = 0)
dL/dz_i = p_new,i·Σ_a k_a − k_i
```

* ρ = 1（同批的新样本）时 `k_a = t_a − p_old,a`，而 `p_new = p_old` ⇒ 与纯 CE 的 `k_a = t_a`
  差一个常数项 `Σ(t_a − p_old,a) = 1 − 1 = 0` ⇒ **梯度逐位相同**。
  （训练侧 test 也钉着这一点：`rlcore/test/test_rlcore_alg.cpp:568-632` ——
  "PPO 的第一次更新之前 ratio 必须恒为 1（clipFrac == 0）"，非 0 只可能是 `p_old` 不同源。）
* ρ 跑出 `1±ε`（老样本）时每个坐标被裁成 0 ⇒ **这一步没有任何梯度**（`ppo.h:1388-1392`
  记着 `R=4.27` 时 clip 坐标 38.4%）。
* ⇒ 它既不是信任域（因为"优势"不含回报，不会阻止朝好方向走），也不是正则
  （因为不含 KL）；它是一道**陈旧度闸门**。

### 1.3 价值侧到不了策略（这是"PPO 没用"的最硬一条）

* 代码：`learnFromReplay` → `accumulateGradSparse(state, legalIdx, actionIdx, actionProb,
  valueTarget, oldProb)`（`ppo.cpp:3401-3404`）—— `valueTarget` 只进 critic，策略那一支
  **不读它**。
* 读数（仓库既有，`37a853d`）：`--value-mix-search=1.0` 跑出来的 `_actor`/`_critic` 与
  不带该参数 **MD5 逐字节相同**（actor `A0EAFE46…`）—— 价值目标改了，策略**一个比特都没动**。
* 结论（`agent_strength_fixes_2026_12.md` §8.2 最后一条已经写了同一条）：任何价值侧的监督
  都到不了策略 ⇒ "提升棋力"只能从**搜索标签与叶子估值**下手。

### 1.4 界面那条在线路径（另一个口径，不要与本节的训练路径混读）

`exploreAndTrain` → `learnSelfPlay`：策略目标是**被采样那一步的 one-hot**、advantage ≡ 1
（`ppo.h:842-853`）⇒ 合法集口径下期望梯度恒为 **0**；而 RMSProp 逐坐标归一 + `clipGrad`
逐张量单位化让**每步位移恒等于 ~lr** ⇒ 每走一手就推一次"方向与回报无关、幅度恒定"的步子。
读数（`ppo_online_advantage_2026_12.md` §3.2，4 局 × 在线训练 → 打自己的起点）：
**得分率 40.6%、材料差 −0.24 ± 0.29、critic 输出标准差 0.0220 → 0.0043（塌到 1/5）**；
按回报加权（`advantagePolicy=true`）后同一协议材料差 **+0.47 ± 0.17**（这是"回报第一次进了
actor 的梯度"的读数）。**这个开关默认关，界面只对 MLP 一支开。**
⇒ **两条路径都是"监督式"，没有一条是真正的 PPO。**

### 1.5 如果真要让 PPO 发挥作用，需要什么（以及为什么现在不值得先做）

正确的公式本仓库**已经有了**一份被测过的参考实现：
`rlcore/src/alg/selfplay.cpp:76-120`（`ppoPolicyGrad` = 在**走过的动作 a** 上的裁剪代理，
`computeAdvantagesGae` = GAE）。缺口不是公式，是**能排搜索 Q 的 critic**：

* 现有 critic 与搜索 Q 的秩相关只有 **ρ ≈ 0.176 → 0.224**（`bench_value_rank`），
  未训练的起点是 0.511；把 critic 蒸馏到对 ab-4 静态分 R²=0.78 之后 ρ 仍然只有 0.18–0.22
  （`tjong_style_training_2026_12.md` §11.8）。
* ⇒ 拿这样的 V 算 GAE，优势符号基本是噪声；而**用 critic 当叶子更差**：
  叶子 b（手工评估占比）实测 **1.0 → 16.7% / 0.5 → 6.2% / 0.25 → 0.0% / 0.0 → 2.1%（对 ab-4）**。
* AlphaXiang 用了 20+ 个 brief 得出同一条方向性结论（`PROJECT_BRIEF_selfplay_d20_failure_loop.md:11-15`）：
  value-head finetune 让 MAE 好 **26~40%** 但**符号更差**（d6 0.417 vs 0.542）、
  `q_weight↑` 也退（0.333 vs 0.542）—— **"Value tweaks don't move play"**。

**⇒ 推荐：不把预算投在"把 PPO 做成真 PPO"上。** 本仓库的真实处境是
**"用一个被手写评估绑住的搜索做自蒸馏"**，缺的不是 RL 机制，是**更强的标签源**。

---

## 2. 问题 1：自我对弈为什么训不动 —— 新量具 + 两组对照

### 2.1 新量具 `bench_teacher_gap`（AlphaXiang 的 filter 装置，本轮新增）

**判据逐条抄自** AlphaXiang（`PROJECT_BRIEF_selfplay_d20_failure_loop.md` §Settled design knobs）：
> Filter: **d20 best move ∉ model top-3 (at 12800-MCTS) → real knowledge gap, keep**

他们用它两件事：① 判"失败是真知识缺口还是搜索产物"；② 决定**闭环留下多少样本**
（首轮实测 15 个输家局面 → **6 个缺口 = 40%**）。本仓库把那里的 Pikafish-d20 换成
**现成的 `ABAgent` 深度 D**（全仓无 FEN 接口，接外部引擎要先写局面交换桥）。

它量四件事（每个局面）：
1. 老师首选着法 `aT`（`ABAgent::getBestMove(color, depth)`）；
2. `aT` 在**学生先验**（合法集上归一，与搜索同一口径）里的名次 → hit@1/@3/@5；
3. `aT` 在**学生搜索访问分布**（= 训练标签本身）里的名次 → hit@1/@3；
4. 交叉表四格 → **真知识缺口**（先验没中、搜索也没中）= AlphaXiang filter 的**产出率**。

工具：`chinesechess/test/bench_teacher_gap_main.cpp`，CMake 目标 `bench_teacher_gap`
（**不进 ctest**，同 `bench_policy_agreement` 的纪律）。

### 2.2 读数（本机，200 个局面 = 随机开局 6 手、seed=20240901；权重
`weights/ppomcts_mlp_agent.dat`、`--backbone=mlp`、`c_puct=0.7`；老师 = AB 深度 4）

| 口径（叶子手工混入 b × 搜索模拟） | 先验 top-1 / top-3 | 搜索 top-1 命中 | **真知识缺口** | 搜索能补上 | 搜索把好先验推掉 |
|---|---|---|---|---|---|
| **b=0（类默认 = `bench_policy_agreement` 与 `--leaf-protocol=legacy` 的口径）**、80 模拟 | 2.5% / 8.5% | **10.6%** | **82.9%** [165/199] | 8.5% | 6.5% |
| **b=1.0（生产口径）、80 模拟** | 2.5% / 8.5% | **29.6%** | **68.3%** [136/199] | 23.1% | 2.0% |
| **b=1.0（生产口径）、1600 模拟（= 生产训练预算）** | 2.5% / 8.5% | **46.2%** | **51.3%** [102/199] | 40.2% | 2.5% |

* 老师着法上的**平均先验份额 0.0290**；平均**访问份额** 0.1114（80 模拟）/ 0.3305（1600 模拟）。
* 代价：AB-d4 **≈200 ms/局面**，先验前向 0.6 ms，搜索 4.8 ms（80）/ 83.7 ms（1600）。
* **口径交叉校验（必须做，本轮做了）**：`bench_policy_agreement --positions=200 --sims=80
  --depth=4 --backbone=mlp` 在同一批局面上报 **11.0%**（它**不设** `leafHandBlend`，走类默认
  b=0）；本工具同一口径（`--hand-blend=0`）报 **10.6%** ⇒ 两个工具在各自口径上对得上
  （差 0.4pp 来自"完整着法相等"与"访问名次 = 1"的定义差别）。
  ⚠ **两份口径不能混着比**（见 `agent_strength_fixes_2026_12.md` 问题 14）：
  历史上"先验一致率 8.0% → 22.5%"是**搜索**那一栏，不是先验那一栏。

### 2.3 三条读法

1. **瓶颈在先验，不在搜索把好先验弄坏**：先验 top-3 只有 **8.5%**，而"先验命中但搜索推掉"
   只有 **2.0–2.5%**。⇒ 修叶子/PUCT 不会救"模型没有那个候选"这件事。
2. **搜索明显强于先验**（1600 模拟 46.2% vs 先验 2.5%）⇒ 自蒸馏**有**东西可学，
   这也是为什么 `--leaf-protocol=prod` 那一改能拿到 +8.7pp。
3. **但标签的天花板就是那次搜索**：46.2%（1600 模拟）已经是"自对弈标签能表达的上限"，
   而它的先验只吃进去了 8.5%–22.5% 那一档。**再多跑自对弈轮次不能抬高这个上限** ——
   这与仓库既有读数一致：DAgger 6 轮的师生一致率 **23.1 → 10.5 → 16.2 → 16.2 → 8.8 → 18.8%
   不随轮次上升**（`e989350`），300 局自对弈后先验从 8.0% → 1.0%（legacy 口径，`bef0a43`）。
4. **真知识缺口的产出率高（51.3–68.3%）** ⇒ "换更强老师打标签"这条路有**足够多**的下手点；
   AlphaXiang 的对应读数是 40%（15 → 6）。⚠ 另一面：**用低预算挖掘会造出假缺口**
   （他们的原话 "1600 sims is crippled = fake failures"：对 d5，1600 = 0.281 / 3200 = 0.594 /
   12800 = 0.625）—— 本表三行正是同一现象（80 模拟 68.3% vs 1600 模拟 51.3%），
   **所以 filter 的搜索预算必须 ≥ 生产预算**。

### 2.4 与两个参考仓库的对照（哪些同病、哪些本仓库已经避开）

| 失败模式（AlphaXiang / ChessRL 实测） | 本仓库现在的状态 |
|---|---|
| **自对弈噪声目标毒化价值头，而策略其实在变好**；包级闸门只能看到"总和" ⇒ 每次晋级都退（`AlphaXiang/README.md:42-56`）。修法 = **policy/value chimera**（策略用候选、价值用冻结参考网）+ **policy-only 损失** ⇒ 首个策略在 ≥... 之前决定性胜出自己的种子网，对外部引擎阶梯 **≈ +100 Elo**；同一件事的读数：纯 z 值训练把 d20 蒸馏出来的价值头**打崩**，首个闸门 **0–24 全负**（`xiangqi_closed_loop.py:735-739`） | ✅ **已在无意中实现**：叶子用**冻结的手写评估**（b=1.0），critic 不参与搜索。⇐ 这既是好消息（不用再打价值头这一仗），也意味着**下一步的收益必须从"策略标签 + 搜索结构"拿** |
| **裁决/重复规则的错判把价值目标写成 0**（`v13_repetition_rule_audit.md`：重放后 `rep 295→99`、`longcheck 29→225`，**196 局标签被改**） | 需自查：和棋占 87%、三条重复/60 回合无吃子各有独立计数（`RL::Diag::END_DRAW_*`）；AlphaXiang 的"长将判负"本仓库**没有**（中国象棋规则里长将需判负）—— 列进 §4 待决策点 |
| **失败挖掘用被削弱的搜索 ⇒ 挖到的是搜索产物**（1600 = 假失败） | 本仓库历史上正是这样：`train_ppo` 一直在 `b=0 + c_puct=1.414` 上造标签（问题 16）。**已修**（`--leaf-protocol=prod`），但**挖掘工具要显式印出预算**（`bench_teacher_gap` 已印） |
| **一次性蒸馏全部局面会退化已有能力**（`--train-only-policy-head` 窄切片被证"poisonous"，d6 掉到 p=0.006；全老师 CE 把 top1 拉到 43.9% / regret 0cp 但 arena **16.7%**） | 本仓库独立复现了同一条：ab-5 软目标 BC **50 轮后对 ab-2 从 62.5% → 0.0%（0-8-0）**（`agent_training_flow_2026_12.md` §5.1）；⇒ **必须带 filter + 带锚（anchor KL / 混入原分布）+ 带难度阶梯闸门** |
| **一个梯度步 / 一局 + 无回放池**（ChessRL `selfplay.py:98-108`：`epochs=1`、`batch_size=1`、每局一更新、原地覆盖权重、连记录都不落盘） | 本仓库**在线路径就是这条**，而且量化过：每手一次固定幅度步 ⇒ 4 局就能把 agent 训到打不过自己的起点（40.6%） |
| **策略目标是"被走过那一步的 one-hot"** 而不是访问分布（ChessRL `netencoder.py:172-176`） | 训练侧 ✅ 已避开（用 `visitDistribution`）；**在线路径 ❌ 正是 one-hot**（`ppo.h:842-853`） |
| **搜索预算被别的修复顺手砍掉 9 倍**（ChessRL `6e9aa0d` 修 worker 失步时把 `max_iters` 900→100；`8511961` 又补回 900） | 需自查：`train_ppo --sims` 训练侧默认 400，而评测 1600（问题 19 已修：1600 → 47.5%） |
| **离线指标（验证损失/一致率/regret）与棋力反相关**（val 3.0558 最好时 arena d5 只有 32.5%；`v13_022d_overnight_results.md:170-188`） | 本仓库同病：先验一致率在 sims 400/800/1600 三档都是 22.0–22.5%，而棋力是 43.3/42.1/47.5%（§8.0-bis 第 6 条）⇒ **结论一律用配对对局** |
| **便宜且巨大的搜索侧一票**：叶子看不出"马上有杀"（AlphaXiang 的 `tactical_mate1_extension` + 根层 mate-1 护栏，**零训练**把 d5 从 16.7% 抬到 47.5%，且根护栏只触发 7/100 局 ⇒ 收益主要来自 leaf 的 mate-1 扩展） | **本仓库没有做**。已排除的是"吃子静态搜索 quiescence"（Q1 九配置全 No-Go）—— **两者不是一件事**，见 §3 的 P2 |

---

## 3. 优化方法（分阶段，每阶段都有验收读数）

> 下面 P1/P2 是**建议**，未执行；本轮只落了 P0。按规则 10，等用户拍板 §4 的四个点再动手。

### P0（**本轮已完成**）· 把 filter 装置建起来

* 代码：`chinesechess/test/bench_teacher_gap_main.cpp` + CMake 目标 `bench_teacher_gap`。
* 验收：本文件 §2.2 的表（三条口径）+ 与 `bench_policy_agreement` 的口径交叉校验（10.6% vs 11.0%）。
* 回退：新工具，不影响任何既有默认路径（不建进 ctest、不被任何 agent 引用）。

复跑：

```bat
cmake --build <build> --target bench_teacher_gap
<build>\bench_teacher_gap --positions=200 --sims=1600 --depth=4 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7
:: 对照臂（类默认 b=0，与 bench_policy_agreement 同口径）
<build>\bench_teacher_gap --positions=200 --sims=80 --depth=4 --hand-blend=0 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7
```

### P1 · 过滤式老师蒸馏（**最高性价比**，AlphaXiang 的 closed loop 本体）

**做法**（每一条都对应一个已量的坑）：

| 步 | 做什么 | 现成零件 |
|---|---|---|
| ① 挖掘 | 学生（当前检查点、**生产叶子口径**）自对弈若干局，取**输家一侧**的局面 | `train_dagger` 的采样段已经是"学生自走 + 老师标注"（`test/train_dagger_main.cpp:12-19`） |
| ② 过滤 | 只留 **老师首选 ∉ 学生先验 top-K**（K=3）、**且 ∉ 搜索 top-K**（= §2.2 的"真知识缺口"那一格） | 本轮 `bench_teacher_gap` 的判据，移进采样循环 |
| ③ 标注 | 老师 = **AB 深度 4 或 5**（d4 ≈ 200 ms/标签、d5 ≈ 1.1 s/标签，`agent_training_flow_2026_12.md` §2）；软目标 `BC::softTargetFromAB` | 已有 |
| ④ 训练 | **只动策略头**（`bcGradSparse`），**不碰 critic**（= 本仓库的"chimera"），并**加锚**：混入 α·π_学生自身（或 anchor-KL）保已有能力 | `bcGradSparse(weight)`、`train_bc`/`train_dagger` 的既有路径 |
| ⑤ 闸门 | **难度阶梯**：ab-2 / ab-3 / ab-4 + mcts-800，**≥100 局/档、同开局集、配对 t、红黑分列** | `bench_agent_arena`、`run_round_robin.ps1` |
| ⑥ 闭环 | 过了闸门才晋级，再回到 ① 重新挖掘 | 需新增一小段脚本 |

**为什么历史上那几发都是 0，而这一发不一样**（这四点是**必须同时满足**的清单）：

1. **没过滤**：DAgger/BC/AWR 在全量局面上学 ⇒ 大半样本是"老师与模型本来就一致"或"老师自己也不确定"的，
   信号被稀释；AlphaXiang 的产出率只有 40%，本仓库测到 51.3%（1600 模拟）。
   更危险的是**反向**：ab-5 SFT 把对 ab-2 的能力磨掉（62.5% → 0%）。
2. **剂量太小**：`--positions=32` × 50 轮 = 1600 个标签。AlphaXiang 专门写过一条：
   小池探针**只能**证明"小池失败了"，不能证明这条路不通
   （`V128_FULLBLOOD_D20_DATA_SCALING.md:49-59`：581/10000 formal roots、453 roots/h、20.8 h 到 10k）。
3. **没有锚**：窄切片 + 只训策略头被他们证成 **"poisonous"**（d6 掉到 p=0.006）；
   他们的修法是 anchor-KL + 退火（`--anchor-anneal-steps`）与"**value+policy 同时训 + 全分布 + 退火老师**"。
   本仓库等价物是"策略头 + 锚向学生自身分布（α 可扫）"。
4. **闸门口径**：只对 mcts-800 或单个对手的点估计（DAgger 那批的 n=8/24 局分辨率不足；
   同模型同对手的两半开局集互差 **8.5pp**）。

**验收**（缺一条不算过）：
* 过滤产出率（保留 / 采样）≥ 30%（由 P0 的读数预期 51%）；
* **闸门**：对 ab-3 的配对 +Δ ≥ **+5pp 且 t > 2**（沿用 `--leaf-protocol=prod` 那批的记账口径，
  基线 34.2% / 47.5%）；
* **不退化**：对 ab-2 与 mcts-800 的读数在噪声内（`--leaf-protocol=prod` 那批的 87.5% / 71.2% / 96.9% 不得掉）；
* **回退**：`--gap-only=0` ⇒ 退化成现在的 DAgger（逐位相同）；检查点另存不覆盖。

**风险**：① 老师的着法不等于最优（AB-d4 的根分是下界估计，`abagent.h:55-65`）⇒ 可能"学歪"；
② 只训策略头可能容量不够（AlphaXiang 的升级路径是"解冻 trunk"）；
③ 剂量上去之后算力：d4 200 ms/标签 ⇒ 1 万个标签 ≈ 33 分钟（可接受），d5 是 3 小时。

### P2 · 叶子战术终止态扩展（**零训练**，AlphaXiang 最便宜的一票）

**动机**：AlphaXiang 最大的后期收益**不是训练**：叶子加 mate-in-1 扩展 + 根层 mate-1 护栏，
同一份检查点把 d5 从 **16.7%（1胜5负0和/6 局）** 抬到 **47.5%（36胜41负23和/100 局）**；
根护栏事件只有 **7/100** ⇒ 收益主要来自**叶子**（`v131_weekend_detox_results.md:118-127`）。
他们的诊断原话：**"V13 已经有足够的全局策略强度，但 MCTS 的叶子评估在'临近立即战术终止态'时太瞎"**。

**为什么与已否掉的 Q1（叶子吃子静态搜索）不是一件事**：
* Q1 = 叶子做**吃子**静态搜索（9 个配置全 No-Go，`agent_strength_fixes_2026_12.md` §8.1）；
* P2 = 叶子只判**"这一格是不是马上有杀/被将死"**（终止态的**精确裁决**，不是估值近似）。
  本仓库的叶子目前只在**传入的叶子局面已经终局**时才读 `chess.getResult()`
  （`ppomcts_agent.cpp:1321-1329`）—— **对手下一手就能杀**这种局面会被手写评估当成普通局面。

**做法**：叶子多花 **1 层**，只做合法着法里的"给将/将死"判定（不算分、不改估值口径）；
开关默认关、读数计数（"叶子 mate-1 命中率"与"根层护栏改招次数"）。**验收**：等时 150 ms、
配对开局、≥50 局/臂、红黑分列；闸门同样是"对 ab-3 的配对 t"。
**回退**：`CHESS_PPO_LEAF_MATE1=0`。

### P3 · 闭环 + 闸门脚本（P1 过了才做）

把 P1 的 ①–⑥ 串成一个可跑的循环，并把"过不了闸门就停"写成脚本级硬约束
（AlphaXiang 的原话："If no → STOP and diagnose (never roll blind)"）。

---

## 4. 风险与边界 + 待决策点（需要人拍板，不替用户决定）

| # | 待决策 | 选项 / 代价 | 本文的建议与依据 |
|---|---|---|---|
| D1 | **老师选谁** | ab-2（2.8 ms/标签）/ ab-3（12 ms）/ ab-4（152–200 ms）/ **ab-5（2657.9 ms/局面，本轮实测）** / 接外部引擎（需先做 FEN 桥，全仓 0 处 FEN 接口） | ⚠ **本轮 A6 的读数改了这条建议**：AB-d4 与 AB-d5 的首选一致率只有 **58.3%**（60 局面，SE 6.4）⇒ 42% 的局面上两位老师各有各的看法 ⇒ **不能直接拿 d4 的着法当标签**。建议改用 **d5**（2.66 s/标签；1 万标签 ≈ 7.4 h），或 d4 先用 d5 复核一遍再入库 |
| D2 | **要不要动 critic / 做真 PPO** | ① 保持现状（叶子 = 冻结手写评估，critic 只做辅助）② 修 critic 目标（蒸馏搜索 Q）③ 上 GAE + 裁剪代理（`rlcore/src/alg/selfplay.cpp` 已有公式） | 建议 **①**；②③ 的先决条件是 critic 的 ρ(V,Q) 从 0.18 抬到 ≥0.5，而那需要"会搜 Q 的老师"—— 目前唯一有 ρ≥0.5 的是**未训练的起点**（0.511），这条线已被判"价值侧到不了策略" |
| D3 | **过滤判据的搜索预算** | 80 / 400 / 1600 模拟（本文三行读数：68.3% / — / 51.3% 缺口率） | **≥ 1600**（生产预算）；低预算会把搜索产物当缺口 |
| D4 | **锚（防退化）用哪种** | 无锚 / 混入 α·π_学生（α 扫 0.1–0.5）/ anchor-KL | 无锚已被自己与 AlphaXiang 各证一次会退化；建议 α 扫三档，先 0.3 |
| D5 | **规则侧**：长将判负 | 现在没有（和棋占 87%；`src/chess.h:26` 写明"本工程没有长将/长捉判负"，见 `rl_plan_optimized.md` §0.2） | 列进待办；AlphaXiang 用 196 局标签被改的代价换来了这条教训（`v13_repetition_rule_audit.md`） |
| D6 | **闸门局数/成本** | ≥100 局 × 3 档（ab-2/3/4）× 3 seeds | 按本仓库铁律（≥100 局 / 3 seeds 才写结论）；同一批参数下 120 局/档 ≈ 每档 108 ms × ~60 手 × 120 ≈ 13 分钟，可并行 |

**没做的（照实写）**：
* 没有跑任何新的训练/对局读数 —— 本轮只落 P0（量具）与本文的分析；
* P1/P2 的收益**尚未验证**（AlphaXiang 的 +30pp 是他们那个网络/搜索的口径，不能平移）；
* `bench_teacher_gap` 的局面集是**随机开局 6 手**，**不是** AlphaXiang 的"输家局面"；
  后者是本仓库下一版要加的模式（`--selfplay=G`：学生自对弈，取输家一侧），
  因为"自己真的会走到的分布"才是失败挖掘的正确采样分布。

---

## 5. 复跑清单

```bat
:: 1) 本文的两张表 (§2.2) —— 三条口径
bench_teacher_gap --positions=200 --sims=80   --depth=4 --hand-blend=0 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7
bench_teacher_gap --positions=200 --sims=80   --depth=4 --hand-blend=1 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7
bench_teacher_gap --positions=200 --sims=1600 --depth=4 --hand-blend=1 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7

:: 2) 口径交叉校验 (§2.2 末) —— 同一批局面的"搜索选点一致率"
bench_policy_agreement --positions=200 --sims=80 --depth=4 --backbone=mlp ^
    --cpuct=0.7 --load=weights/ppomcts_mlp_agent.dat

:: 3) §1.3 的"价值侧到不了策略"（actor 文件逐字节不变）
train_ppo --games=2 --sims=200 --moves=120 --backbone=mlp --seed=424242 --value-mix-search=0
train_ppo --games=2 --sims=200 --moves=120 --backbone=mlp --seed=424242 --value-mix-search=1
:: 比较两次的 _actor 文件 Get-FileHash

:: 4) 回归（本轮没动任何生产路径，只需确认新目标不影响既有套件）
ctest -R "ppo_backbone|grad|bc|reward_diag"
```

---

## 6. 一句话

**当前这个"PPO"在自对弈路径上不是 PPO：策略项是对搜索访问分布的监督交叉熵（`p − t`），
所谓的优势是"目标 − 旧策略概率"这个监督残差，裁剪只会把太老的样本记成 0 梯度，
而回报从来没有进过 actor 的梯度**；棋力增益全部来自叶子估值与训练侧叶子口径。
自我对弈抬不动棋力的地板在**标签源**：新量具实测**策略先验 top-3 命中强老师（AB-d4）首选
只有 8.5%**、搜索在 1600 模拟下能选对 46.2%、"搜索把好先验推掉"仅 2%，**真知识缺口占 51.3%**
—— 也就是 AlphaXiang 那条闭环的 filter 判据有**一半以上**的存活率。
下一刀应当是**过滤式老师蒸馏（只留真缺口、只动策略头、带锚、按难度阶梯配对过闸门）**，
配套一票几乎免费的搜索侧改动（叶子 mate-1 扩展），**而不是**继续调 PPO 的开关。
---

## 7. 两仓库**还能**借的优化（按性价比；本轮只登记，未执行）

> 口径说明：下面每条都标了出处（`E:\home\github\AlphaXiang` / `E:\home\github\ChessRL` 的
> 文件与行号，来自本轮对两个仓库的通读；本文作者逐字读过的是 AlphaXiang 的
> `PROJECT_BRIEF_selfplay_d20_failure_loop.md` 与 ChessRL 的 `selfplay.py` / `agent.py` /
> `dataset.py` / `netencoder.py` / `model.py` + `git log`）。**那是"对方的口径与读数"，不等于
> 在本仓库成立** —— 所以每条都写了"本仓库现状"（有/没有，有没有被量过）与最小落点；
> 真要做之前按规则 10 再补一段评估。

### A 档 · 直接对着本仓库已经量到的病灶，成本低（建议排进下一轮）

| # | 优化 | 参考仓库的读数（出处） | 本仓库现状 | 落点 / 成本 |
|---|---|---|---|---|
| A1 | **锚式防退化三件套**：anchor-KL + 退火；batch 里留 **20–25% 的锚定数据地板**；新数据目录的采样比例封顶 | 窄切片只训策略头被证 **"poisonous"**（d6 掉到 p=0.006，`v15_207m_geo.md:11`）；anchor-KL 权重在他们不同 run 里 0.07–4.0 并退火到 0（`xiangqi_train.py:2959-2996`）；`_compute_mix_ratios` 的 `human_floor` 0.20 / 0.25（`xiangqi_train.py:964-969`）；`--selfplay-dir-sampling-ratios` —— 不加它时"一个很小的新目录会被当成唯一 shard 抽中，把整个 batch 灌满"（`v128IJK_balanced_refutation_results.md:22-26`） | **没有**。策略 KL / 锚 0 处（本仓库里 `anchor` 的命中全是"锚点对局"与 DQN 系的手工评估锚）；回放池是 FIFO deque，只有 `recentShare` / `infoWeight` / `reuseCap` 三个**抽样侧**旋钮（`ppo.h:1386-1444`），**没有"数据来源份额"这个概念**；`mixed_opponents.hpp:148` 的 `mctsFloor` 是**对手池**的地板，不是**混批**的地板 | 先做最简版：`learnFromReplayDispatch` 按来源（本批新样本 / 锚定切片）分配抽批份额，锚向"训练前的自己"用混入 α·π_自身（复用 `bcGradSparse` 的加权 dlogit）。1–2 天 |
| A2 | **按"师生分歧"挖硬样本**（而不是按目标绝对值） | v11 的硬样本挖掘（top-10% 老师与模型之差，重权 **3×**）是他们 +123 Elo 的一腿（`FOR_DISCUSSION.md:74-79`） | `infoWeight` 是**按 valueTarget 绝对值**拒绝采样（`ppo.h:1432`）；`sampleFilterTop1Share` / `sampleFilterValueAbs` 滤掉的是"没有选择余地 / 一边倒"的局面（`ppomcts_agent.cpp:3624-3647`）—— 都**不是**师生分歧 | 把 P0 的师生命次差接成抽样权重（与 P1 的 filter 正交、可叠加）。成本低 |
| A3 | **自对弈数据质量闸门 + 主动避开立即和棋** | `selfplay_run_quality_gate`：`rep_draw_rate ≤ 60%`、`decisive ≥ 25%`（bootstrap 模式降级成软告警）（`xiangqi_train.py:52-55`）；`avoid_immediate_draw_moves` 带五个扫描阈值（`xiangqi_selfplay.py:112-117`） | **只有报告没有闸门**：`rl/diag.h:537` 已经把和棋分三类、`bench_draw_stat` 可量，但训练/自对弈流程**不读它**；和棋 87%（`--moves=60` 时 70% 是截断和棋，已用 `--moves=200` 压到 9%，但那只是默认值，不是闸门） | `train_ppo` 加"本批和棋/截断超阈值即告警或拒收"；自对弈加"一眼三次重复 / 自然限着的着法回避"。成本中低 |
| A4 | **失败轨迹只取"第一次明显掉分"** | "44 次损失下降里 23 次发生在局面已经很差之后"；只留 first clear drops（≥−250cp 之前、单次掉幅 ≥250cp），排除尾巴（<−700cp）与 deep-12 复核后缩水的假失误（`v13_failure_analysis.md:70-76, 124-146`） | P1 的第 ② 步目前写的是"取输家一侧的局面" —— **粒度太粗**，会大量收进"早就输定"的局面 | 改成"只取老师视角单次掉分 ≥ X 的第一手"。零新架构（复用 P1 的挖掘循环） |
| A5 | **闸门必须同时要求"分胜负的局数 ≥ N"** | 晋级判据 = `winrate ≥ 0.55` **且** `non_draw ≥ 10`（`xiangqi_arena.py:794-795`）；同源读数：12 局的标准误 ≈ **14pp**、10 局筛出 80% 而 50 局只有 62.0% | `bench_agent_arena` 只报胜/和/负与得分率。我们和棋 87% ⇒ **得分率这个指标本身几乎没有分辨力**，这正是 16 局/臂读数一直 inconclusive 的根源 | 给闸门加一条"non-draw < 10 ⇒ 判 inconclusive"。只改判据，~10 行 |
| A6 | **老师强度的自证** | `root_depth ≥ 20 and child_depth ≥ 20` 写死进 runner，且**不可用环境变量下调**（`V128_FULLBLOOD_D20_DATA_SCALING.md:71-77`）；V14V 用 depth4→depth10 验证"老师不够强就读数失真"（37.5% → 50.0%，`V14V_TOPK_VERIFIER.md:224-230`）；depth-7 判出来的"blunder"在 depth-12 下缩到 102cp / 40cp | `bench_teacher_gap --depth` 是自由参数（默认 4），**没有"老师够不够强"的自证** | 同一批局面 d4 / d5 各算一次缺口率（d5 ≈ 1065 ms/标签，100 局面 ≈ 100 s），两栏差别大 ⇒ 那批标签不可用。现有工具直接支持 `--depth=5` |

### B 档 · 便宜的口径 / 旋钮（低风险，顺手可加）

| # | 优化 | 参考仓库的读数 / 做法 | 本仓库现状 | 落点 |
|---|---|---|---|---|
| B1 | **目标温度与行为温度解耦** | `pi_target ∝ (visits + 1e-12)^(1/target_T)`，`target_T` 默认 1.0、≤1e-6 退化成 one-hot；**选点用另一个温度** ⇒ 标签锐度与行为锐度分开调（`xqcpp_ext_hist8_115.cpp:1796-1844`） | `visitDistributionSparse` 是原始访问数归一（固定 T=1），**"标签有多尖"这个旋钮不存在** | 加 `targetTemperature`（默认 1.0 ⇒ 逐位不变） |
| B2 | **Arena 汇总按红黑分列** | "aggregate score hides the bottleneck"：d5 20 局 **红 8-0-2 / 90% vs 黑 0-6-4 / 20%，合计 55%** ⇒ 之后把红黑分列做成强制（`v132_black_defense_followup.md:10-24`） | 逐局 CSV **已经有 `a_color` 列**，但汇总不拆 | 只改打印，~10 行 |
| B3 | **策略漂移监控（相对冻结参考）** | `policy_repair_drift_diagnostic.py` 盯 **KL(anchor‖current) / top-1 变化率 / value drift**：KL 0.35→1.21、top1 变化 15.5%→47.7% 的同时"已知坏着名次仍是 1.0→1.0"（`v13_bottleneck_last_try.md:51-131`） | 有 `bench_policy_agreement`（与 AB 的一致率，绝对量）与面板里一处 `priorKl`，但**没有"相对冻结起点"的 KL / top1 变化率** —— 而"修好了指标、弄坏了模型"我们已经被咬过一次（ab-5 SFT 把 ab-2 从 62.5% 打到 0%） | 给 `bench_policy_agreement` 加参考检查点 + 两列 |
| B4 | **"训练侧 sims / 叶子口径 / filter 开关"进回归断言** | ChessRL 两次事故都是"修别的 bug 时顺手砍了搜索预算"（`6e9aa0d` 900→100、`0434a0e` 10→900）；我们自己的问题 16 / 18 也是"旋钮静默没接上" | `train_ppo` / `bench_agent_arena` 启动横幅已经印叶子口径；sims 各自散落 | 照 `test_gui_seq_wiring` 那样加一条断言 |
| B5 | **自对弈数据落盘 + 进度记录** | ChessRL 把"每局写 `gameplays.json`"的实现删了，于是**连回归都没法发现**（README 描述了、代码里 0 处命中） | 我们有 `chess_games.db` + `RL::Diag::GameStat` 逐局记录 ✅（已避开） | 无需动作，只提醒别再丢 |

### C 档 · 记下来但**不建议现在做**

| # | 项 | 为什么不 |
|---|---|---|
| C1 | **DPO 式成对损失 + 坏着抑制** | AlphaXiang 给的是**否决读数**：regret 从 23cp → 0cp，但坏着名次 **1.0→1.0 没动**；一旦强到能改动坏着，KL 0.35→1.21、top1 变化 15.5%→47.7%，arena 反而更差（`v13_bottleneck_last_try.md:155-159`）。他们的结论是"anchor 不够，必须显式压低已知坏着"，而那需要先有 A1 / B3 的护栏 |
| C2 | **chimera 头对头竞技场**（A 的策略 + B 的价值 打 B） | 我们价值侧已经冻结成手写评估（b=1.0），"哪个头退化了"这个问题暂时不存在；等真上 critic 再说 |
| C3 | **换更大容量 / 更多数据（V15 207M）** | 与"自我对弈训不动"不是同一个问题，且我们在 CPU 侧 |
| C4 | **把 ChessRL 的缺陷清单当"别退回去"的防御表** | 它 7 条致命缺陷（one-hot 策略目标 / 白方视角价值不复号 / 每局一个梯度步 / 无回放池 / 随机翻转不改标签 / 三条重复不裁决 / benchmark 只测原始策略）逐条对照：我们**除"在线路径是 one-hot 目标"外都已避开**。那份清单本身就是这两个仓库里最值钱的借鉴 |

### 已经吃到手的（不用再借一遍）

* **"自对弈标签值不值得学"的自检**（他们的 `tools/aprime_mcts_vs_rawpolicy.py`）⇒ 本轮 P0 已回答：
  搜索 46.2% vs 先验 2.5%，**值得学**。
* **训练侧 sims 要跟上评测**（他们 256 → 800 提策略锐度）⇒ 我们已经量过（400/800/1600 → 43.3/42.1/47.5%）。
* **开局集 + 配对 + 变化源**（他们修 100% 重复和棋）⇒ `bench_agent_arena --paired-openings` + 开局集 FNV 指纹已有。
* **合法着法掩码 / 老师标签的坐标系一致性**（他们踩过 52/100 的灾难）⇒ 我们的稀疏合法列口径 R2 已修。
* **离线指标与棋力反相关** ⇒ 已写进我们的方法学（`agent_strength_fixes_2026_12.md` §8.0-bis 第 6 条）。
---

## 8. 逐项验证台账（2026-12-22 · "列出优化项 + 逐项验证"这一轮）

> 口径：每一项都给 **改了什么 → 怎么验的 → 读数 → 结论**。
> **仪器类**（A5 / B2 / B3 / A6）的验证 = **自检**（该响的时候响、不该响的时候不响、
> 相同输入逐位为 0）；**训练侧旋钮**（A3 / B1）的验证 = **默认逐位不变 + 读数确实随旋钮动**。
> ⚠ **棋力级验证（配对对局 ≥100 局 × 3 seeds）一项都没做** —— 本轮这六项**都不宣称棋力**。

### 8.1 做完了并验证过的

| # | 改了什么（文件） | 怎么验的 | 读数 | 结论 |
|---|---|---|---|---|
| **B2** 红黑分列 | `test/bench_agent_arena_main.cpp`：加两个本地 `ScoreStat aRed/aBlack`（`st` 一个字段不动），汇总多印两行 + 分胜负局数；汇总 CSV 末尾追加 `a_red_wdl,a_black_wdl` | (a) 两侧之和对得上总数；(b) 与逐局 CSV 的 `a_color` 列**逐局**核对 | 12 局 arm（ppo-mlp vs mcts、64 模拟、`--temp=0.3`、配对开局）：`执红 2胜/4和/0负` + `执黑 2胜/4和/0负` = 总数 `4 胜 / 0 负 / 8 和` ✅；逐局 CSV 里 `a_color=1` 的 6 局得分 `1,0,0,0,1,0` ⇒ 2 胜 4 和 0 负，`a_color=0` 同 ⇒ 与汇总**逐项一致** ✅ | 完成 |
| **A5** 闸门要求 non-draw | 同上：`--min-decisive`（默认 **10** = AlphaXiang 的 `min_non_draw_games`）；汇总多一行「闸门」；VERDICT 行**行尾**追加 `闸门:ok/INCONCLUSIVE(分胜负N,阈值M)`；汇总 CSV 末尾追加 `decisive,gates_ok` | (a) 同一批 12 局里闸门必须报不足；(b) 两个既有解析器（`run_ladder.ps1:76`、`run_round_robin.ps1:84`）的正则不受影响 | 12 局：闸门 `分胜负 4 局 (要求 >= 10) -> **INCONCLUSIVE**`；**同一批里旧口径的「得分率(排除截断)」印的是 `100.0% decisive (n=4)`** —— 正是旧仪器会误读的形状，闸门拦住了 ✅；VERDICT 新 token 无斜杠、无 `=数字%` ⇒ 两个解析器的 `(\d+)/(\d+)/(\d+)` 与 `=(\d+(\.\d+)?)%` 仍抓原来那一段 | 完成（默认开；只加打印与 CSV 列，退出码不变） |
| **B3** 策略漂移监控 | `test/bench_policy_agreement_main.cpp`：`--reference=PREFIX`，量 `KL(π_ref‖π_cur)`（**先验**、合法集上归一）与 `top-1 变化率` | (a) **自检**：`--reference` 与 `--load` 同一份权重 ⇒ KL 必须逐位为 0；(b) 换一份权重 ⇒ 必须非 0 | (a) `--load=mlp --reference=mlp`（40 局面）：`KL = 0.000000`、`top-1 变化率 0.0% [0/40]`，工具自印「两份权重同一份」✅；(b) `--load=mlp --reference=mlp_cot`：`KL = 2.272800`、`top-1 变化率 87.5% [35/40]` ✅ | 完成（只加读数，既有列一列不改） |
| **A6** 老师强度自证 | `test/bench_teacher_gap_main.cpp`：`--depth2=D2` 再跑一个更深老师，量两档首选的**一致率** + 深老师缺口率 + 判定行 | 60 局面、AB d4 vs d5（同批局面、同一条先验判据） | **两位老师首选一致率 58.3%**（SE 6.4，35/60）；深老师真缺口率 **86.7%** vs 浅老师 **63.3%**；d5 耗时 **2657.9 ms/局面** ⇒ 工具自印「一致率 < 70% ⇒ 不少缺口只是两位老师的分歧」。**这条直接改掉了 §4 的 D1 建议** | 完成；**并且是一个真发现**，不只是仪器 |
| **A3** 自对弈数据质量闸门 | `test/train_ppo_main.cpp`：`--quality-gate`（默认 1）/`--max-draw-rate`（60）/`--min-decisive-rate`（25）/`--quality-gate-strict`（默认 0），闸门块紧跟 `agg.print` | (a) 短手数必须报超阈；(b) 长手数必须通过；(c) strict 必须非零退出 | (a) `--moves=30`：和棋率 **100.0%**、分胜负率 **0.0%**、截断率 100.0%（截断占和棋 100%）⇒ `**超阈**` + WARN ✅；(b) `--moves=200`：和棋率 **0.0%**、分胜负率 **100.0%** ⇒ `判读: 通过` ✅；(c) `--moves=30 --quality-gate-strict=1` ⇒ 退出码 **2** ✅ | 完成（默认只告警；历史读数与脚本不受影响） |
| **B1** 目标温度解耦 | `src/ppomcts_agent.h` 加 `targetTemperature`（默认 1.0）；`src/ppomcts_agent.cpp` 的 `visitDistributionSparse` 在 1.0 时**走原来的循环**（不是"算完 pow 再归一"）；`bench_teacher_gap` 加 `--target-temp` | (a) 默认路径逐位不变；(b) 锐化要看得出来，而**名次类读数不许变**（单调变换不改次序） | (a) 改代码**前后**同一命令（60 局面、200 模拟）的「老师着法上的平均访问份额」都是 **0.2053**、搜索 top-1 都是 **35.0% [21/60]**、真缺口都是 **63.3% [38/60]** ⇒ 默认路径未受影响 ✅；(b) `T=0.5`：平均访问份额 0.2053 → **0.3192**，top-1 / 缺口率**一位不变** ✅ | 完成（默认 1.0；`<1` 更尖、`>1` 更平） |

### 8.2 有意推迟的（不是漏了）

| # | 为什么这一轮不做 | 需要什么才算做完 |
|---|---|---|
| **A1** 锚式防退化三件套 | 它不是"加个开关"：要给回放池加**数据来源**这个概念（`ReplaySample` 现无来源字段，池是 FIFO deque，只有 `recentShare/infoWeight/reuseCap` 三个抽样侧旋钮）⇒ 属规则 10 的**结构性改动**，先写评估 | `ReplaySample` 加 `source` 标签 + `learnFromReplayDispatch` 按来源份额抽批（锚定地板 20–25%）+ 锚项（α·π_自身 或 anchor-KL 退火）；验收 = `--anchor-share=0` 逐位不变 + 「训练毁先验」那条读数的 A/B |
| **A2** 师生分歧重加权 | 它要**老师在同一批局面上的答案**，而那正是 P1 挖掘循环里才有的东西；单独接进抽样会多一次 AB 前向 | 与 P1 一起做：A6 的深度自证 + A4 的掉分裁剪 + 本项权重都收进同一个循环 |
| **A4** 只取第一次明显掉分 | 同上（需要老师视角的逐手分数序列） | 同上 |
| **P1** 过滤式老师蒸馏 | ⚠ **A6 的读数改了它的前提**：d4 与 d5 只有 58.3% 一致 ⇒ 必须先定"用哪个老师"，这不是可以边跑边定的参数 | 先跑 `bench_teacher_gap --depth=5 --depth2=6` 定老师；再按 §3 的 P1 六步走；闸门按 A5 的新判据（non-draw ≥ 10） |
| **P2** 叶子 mate-1 扩展 | 改的是搜索叶子估值（生产路径），需要配对对局验收，本轮没有那个时间片 | 把 mate-1 判定接在 `evaluateLeaf`（开关默认关）+ 等时 150 ms、配对 ≥50 局/臂 |

### 8.3 回归与验收

* 回归套件（本轮改了 `ppomcts_agent.cpp` / `ppomcts_agent.h` / 3 个台架工具）：
  `test_ppomcts`（24 节全 PASS，679 s）/ `test_grad`（15 项）/ `test_bc`（278 项）/ `test_ppo_backbone`（79 项）/ `test_decision_channel`（32 项）/ `test_gui_seq_wiring`（112 条）—— **全部 0 失败**。
* `check_text_encoding.ps1 -Root .` 通过。
* 两个 arena 解析脚本的正则兼容性：**构造保证**（VERDICT 新 token 无斜杠、无 `=数字%`），
  并用同一批 12 局的实际输出核对了三段式与百分比仍是原来那两个（见 8.1 的 A5 行）。

### 8.4 一句话

**六项里四项是"让仪器说真话"（B2 红黑分列 / A5 非和棋闸门 / B3 漂移 / A6 老师自证），
两项是"多一个以前没有的旋钮"（B1 标签温度 / A3 数据质量闸门）；六项都当场跑了自检或
A/B 读数，且默认路径逐位不变。** 其中 A6 给出了一个会改方案的读数：
**AB-d4 与 AB-d5 只有 58.3% 一致 ⇒ 过滤式蒸馏的标签源必须先换成 d5。**


