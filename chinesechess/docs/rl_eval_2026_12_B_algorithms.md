# 代表性 RL 算法的实现正确性与训练性审计（2026-12 · B 批 · 算法族）

> 审计对象：`src/rl/`（`ppo.*` / `sac.*` / `dqn.*` / `optimize.h` / `layer.h` / `net.hpp` / `diag.h`）
> 与 `src/` 下的 agent（`ppomcts_agent.*` / `sacazagent.*` / `dqnagent.*` / `dqnmcts_agent.*` / `mcts.*`），
> 以及 `stone.h` / `chess.h` 的奖励与终局口径。
>
> 方法：**只读**代码（不修改任何生产代码）；行号均来自本轮真实读过的文件段落。
> 另外**跑了一个仓库里已有的探针二进制**（见 §1.2），没有重新编译。
> 凡本轮没有量到、只能由代码推断的，一律标注 "未验证"。

---

## 0. 一页结论（5 条，按严重度排序）

1. **【高】"PPO" 是两套不同的目标，GUI 在线那套根本不是 PPO**：`accumulateGrad` 只有
   `CE(π_visit,π_net)+MSE(v,target)`，无 ratio/clip/熵/GAE/return-advantage
   （`src/rl/ppo.cpp:1020-1034`、`1053-1059`）；带 ratio+clip+熵 的只有稀疏路径
   `policyDlogit`（`src/rl/ppo.cpp:1434-1501`，`src/rl/ppo.h:1962-1964`），其"A"是
   `π_visit−π_old`（搜索修正量），**不是回报优势** ⇒ 实为"带信任域的蒸馏"。

2. **【高】GUI 在线路径（每手一次更新）目标是自采样 one-hot** ⇒ 期望梯度为 0（合法集口径），
   叠加 RMSProp 逐坐标归一（步长恒 `~lr`，`src/rl/optimize.h:133-145`）＝纯随机游走。
   这是"越训越差 / V 塌平"第一因：V 标准差 0.0220→0.0043 等逐骨干复现
   （`src/ppomcts_agent.cpp:5109`、`5295`；`chinesechess/docs/ppo_online_advantage_2026_12.md:20-21`、`337-339`）。

3. **【高】DQN+MCTS（界面在产）搜索三处错**：① UCB1 用 `+Q`（`src/dqnmcts_agent.cpp:320`）
   而 `src/mcts.cpp:43`/`src/ppomcts_agent.cpp:775` 用 `−Q`，备份又翻号（`471-475`）⇒ 在最大化
   对手价值；② 叶子非终局给黑方视角、终局给走子方视角（`250-300` vs `255-256`）；
   ③ 终局判 `isGameOver()`（`253`），不认将杀/判和。

4. **【中-高】两个 SAC 的温度目标熵口径互相矛盾且都无不动点**：`RL::SAC` 取 `−log|A|`
   （负值，`src/rl/sac.cpp:90`、`408-410`）⇒ α 单调下跌；`SACAZAgent` 取 `log(lc)`（可达上确界，
   `src/sacazagent.cpp:2041`、`2159-2161`）⇒ α 顶到上界，`α·H≈1.9~4.8` 进 TD 目标
   （`src/sacazagent.h:595`）。另：目标网 τ=1e-3 × 每 64/256 步 ⇒ 时间常数放大 64~256 倍
   ≈冻结（`src/rl/sac.cpp:471-479`、`src/sacazagent.cpp:2200-2210`、`src/sacazagent.h:456`）。

5. **【中】值塌平是当前目标下的正确拟合，不是优化器 bug**：和棋/截断占大头 ⇒ 目标≈常数
   （`src/rl/ppo.h:833-836`、`src/rl/diag.h:534-555`）；由此 π_visit≈π_prior ⇒ 学习信号消失
   （B19/B24）。优化器本身（RMSProp/Adam 的 bias correction、`g.zero()`）**实现正确**
   （`src/rl/optimize.h:133-163`、`src/rl/net.hpp:421-424`、`src/rl/layer.h:225`、`254`）。

---

## 1. 审计方法

### 1.1 读代码的纪律

- 每条结论都落到"函数 + 行号"，并且优先引用**生产调用点**（GUI 实际会走的那条路），
  而不是库里的可选分支；两者不同时明确区分。
- 对"某机制到底有没有生效"，先找调用链再判断：`accumulateGrad` vs `accumulateGradSparse`
  由 `maskedTrainHead` + `legalIdx` 是否为空决定（`src/rl/ppo.cpp:2440-2453`）。
- 数值/收敛性质的判断尽量转成"不动点在哪里 / 梯度期望是多少"，因为这些可以纯代码推出；
  需要实测的（收敛速度、棋力）一律标 "未验证"。

### 1.2 本轮唯一跑过的探针（如实记录）

- 二进制：`E:\home\code\chess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\probe_dqnmcts_aliasing.exe`
  （仓库**已存在**的构建产物，未重新编译）
- 命令：直接执行，无参数
- 与本报告相关的输出（原文摘录）：

```
STATE_DIM = 90, ACTION_DIM = 128
[1] 合法走法总数 2426 (64 个局面 x 走子方), 被用到的下标 128/128 (跨局面)
    同局面内碰撞率: 平均 0.0352 | 至少有一对走法撞槽: 62/64 (96.9%)
    平均被挤掉的走法数: 4.92 | 单局面内最挤槽位: 3 个不同走法共用一个下标
[2](a) 同一棋子分布, 轮红 vs 轮黑: 编码 **完全相同 (不可分)**
[2](d) 已判和的局面: isGameOver()=2 (COLOR_NONE) vs getResult()=3 (RESULT_DRAW)
      <== 判和不会被 evaluateLeaf 当成终局
[3] 自对弈 6 局: isGameOver() 看见 0/6; getResult() 看见 1/6; 撞 200 手上限 5/6
```

这也是本报告 B10/B11/B12（DQN 家族）三个发现的独立复核口径 —— 探针量的是**同一份**
`stepToActionIdx` 与 `encodeState` 公式（见 `src/dqnagent.cpp:105-111`、`62-78`）。

---

## 2. ① 各算法实现矩阵

| 算法（声称） | 实际实现（核心损失 / 机制） | 缺什么 | 生效路径 |
|---|---|---|---|
| **PPO**（`AGENT_PPOMCTS*`，字面名 PPO+MCTS/AlphaZero） | 稠密：`L = CE(π_visit, π_net) + MSE(V, G_t)`（`rl/ppo.cpp:1020-1059`）；稀疏：`L = −min(ρA, clip(ρ,1±ε)A) + λ_ent·H + MSE`（`rl/ppo.cpp:1434-1501`），`A_a = π_visit(a) − π_old(a)` | **无 GAE、无 return-based advantage、无价值目标网络、无 advantage 归一化、无 KL 早停**；稠密路径**连 ratio 都没有** | GUI 在线＝稠密（`ppomcts_agent.cpp:5109/5295`）；后台自对弈＝稀疏（`ppomcts_agent.cpp:2801/3251`） |
| **PPO 的"熵项"** | 只在稀疏路径里，`entropyCoef=0.01`（`rl/ppo.h:1963`），中心化项 `hTilde`（`rl/ppo.cpp:1487-1498`） | 稠密路径完全没有熵项 ⇒ 同一支 agent 两条路径的探索正则不一致 | 同上 |
| **SAC**（`RL::SAC`，库内） | 离散 SAC：双/四 Q（`QNET_NUM=4`，`rl/sac.h:114`）、目标网、软备份 `y = r − γ(1−done)V(s')`、`V = Σπ(min Q − α log π)`、α 自动调节 | **无任何生产调用方**（`test/test_sac_main.cpp:4` 自述"在这之前没有任何调用方"）；α 目标熵符号错（B7）；τ 与同步节拍叠加错（B8） | 仅测试 |
| **SAC+AZ**（`SACAZAgent` 及三支 MoE 变体） | 自己写的一套：2 Q + 目标网、最大熵软值给 PUCT 当叶子、策略损失 = SAC 软 Q 项 + `azWeight·CE(π_MCTS, π)`（`sacazagent.cpp:1979-1991`） | AZ 蒸馏项的梯度口径错（B9）；α 无不动点（B6）；τ 冻结（B8） | 界面在产（`chessboard_agentfactory.cpp:390/395`） |
| **DQN**（`RL::DQN` + `DQNAgent`） | 标准 DQN：`y = r + γ(1−done)·max_a' Q_tgt(s',a')`，目标网 Polyak | **bootstrap 的 max 未掩码**（`rl/dqn.cpp:163-167`）；周期同步退化（B13）；状态缺侧/规则通道（B11）；128 槽动作别名（B10） | 库 + `DQNAgent`（**已移出界面**，`chessboard_agentfactory.cpp:332-338`） |
| **DQN+MCTS** | MCTS + UCB1，叶子 = `max_a Q` 代替 rollout | UCB 符号反（B3）、frame 混用（B3）、终局漏判（B3） | **界面在产**（`chessboard_agentfactory.cpp:380`） |
| **纯 MCTS**（`MCTS`） | UCB1 + 均匀随机 rollout，200 ply 截断当和 | rollout 在象棋上几乎无信号；无重复/限着判和；无树复用 | 基准/对手 |
| **Alpha-Beta / EVAB** | minimax + 手工评估 | （本轮未审计，见 §7） | 基准/对手 |

---

## 3. ② 发现清单

> 每条格式：**现象 / 代码证据 / 数学或理论后果 / 建议**。严重度标在编号后。

### 3.1 PPO 家族

#### B1【高】`accumulateGrad` 的策略项是纯交叉熵蒸馏，与 PPO 无关

- **现象**：`RL::PPO` 的稠密训练入口只做两件事：对 MCTS 访问分布做交叉熵、对回报做 MSE。
- **证据**：
  - `src/rl/ppo.cpp:1020-1034`：`Tensor &policy = actorP.forward(state);` →
    `ce -= t·log(p)` → `Loss::CrossEntropy::df(policy, actionTarget)` → `actorP.backward(state, ceLoss)`。
  - `src/rl/ppo.cpp:1053-1059`：`critic.forward` → `Loss::MSE::df(v, valueTargetTensor)` → `critic.backward`。
  - 该函数体内**没有** `oldProb`/`ratio`/`clip`/`entropy` 的任何读入 —— 这三个词只出现在
    `accumulateGradSparse` 的 `policyDlogit` 里（`src/rl/ppo.cpp:1434-1501`）。
- **后果（数学形式）**：稠密路径的更新是
  `dL/dz = p − t`，`dL/dV = 2(V − G)`。
  即 **监督蒸馏**（teacher = 搜索，student = 网络）+ 价值回归。
  它没有 `E[∇log π·A]` 这一项，因此**不是**策略梯度，也不需要 on-policy；
  它等价于 `min_θ KL(π_visit ‖ π_θ)` 的随机梯度下降（`π_visit` 固定时）。
- **建议**：要么把名字改成"AlphaZero 蒸馏"（并在面板/文档里禁止把它与 PPO 的样本效率、
  信任域性质做类比），要么真的补上 `ratio`（库里已经有，见 B2）并把两条路径统一。

#### B2【中-高】稀疏路径的 ratio/clip 语义是"样本陈旧度过滤器"，不是信任域

- **现象**：`policyDlogit` 里 `ρ = p_new / p_old`，`A = t − p_old`，`k = [未裁剪]·ρ·A`，
  裁剪支置 0（`src/rl/ppo.cpp:1449-1461`），并有 `clipCoords_/clipSamples_` 计数（`1471-1474`）。
- **证据**：`src/rl/ppo.cpp:1448` `const bool useRatio = (clipEps > 0.0f) && (oldProb.size() == n);`；
  `src/rl/ppo.h:1949-1953` 的自述；`src/rl/ppo.h:1299-1305` 自己写下的那句
  "在当前每批一步的设定下，刷新 p_old 等价于关掉信任域"。
- **后果**：`learnFromReplay` 无论抽多少批**只做一次优化器更新**（`src/rl/ppo.cpp:2456-2457`），
  所以同一批内 `ρ ≡ 1`，裁剪**永不触发**；能触发裁剪的只有"跨批的老样本"
  （`oldProb` 是入库时算的，`src/ppomcts_agent.cpp:3243-3246`）。
  于是这个机制的真实含义是"老样本 → 零梯度"（实测 seq 支 28.8% 坐标被裁，
  `chinesechess/docs/ppo_online_advantage_2026_12.md:273-275`），而不是 PPO 的"限制策略移动距离"。
  数学上 `A = t − p_old` 也**不是优势**：它是"搜索相对先验的修正量"，
  与回报的符号/大小无关（`t` 只依赖搜索，`p_old` 只依赖网络）。
- **建议**：把字段/读数改名（`staleClipFraction`），或在文档里明确它服务于"复用衰减"；
  真要做 PPO 需要 `A` 来自回报且 `ρ` 来自同一条轨迹内多次更新。

#### B3【高】GUI 在线路径：目标 = 自采样 one-hot，梯度期望为 0，只剩固定幅度随机游走

- **现象**：GUI 每走一手都走 `exploreAndTrain → learnSelfPlay`，而这条路的策略目标是
  "被采样那一手"本身。
- **证据**：调用点 `src/ppomcts_agent.cpp:5109`（`endOnline`）、`5295`（`exploreAndTrain`）；
  `learnSelfPlay` 的策略项就是 `accumulateGrad`（`src/rl/ppo.cpp:2522-2526`），
  `Step::action` 是稠密 one-hot ⇒ `t = e_a`；`advantagePolicy` 默认关（`src/rl/ppo.h:760`）、
  `onlineAccumMoves` 默认 1（`src/rl/ppo.h:804`）；既有推导与实测见
  `chinesechess/docs/ppo_online_advantage_2026_12.md:36-45`、`20-21`。
- **后果（偏差/方差）**：期望梯度 `E_{a∼π}[p − e_a] = 0`（合法集口径）；全量 8100 口径下
  `= −(1−Z)·π_legal`，一条**与回报无关的常力**（Z 为合法集质量）。方差来自采样、非零。
  优化器把方差放大成满幅步子：`clipGrad` 逐张量单位化（`src/rl/optimize.h:137-139`）+
  RMSProp 逐坐标归一（`141-142`）⇒ 每坐标每步位移 ≈ `lr`。于是**偏差≈0、方差=常数**，
  即纯随机游走；这正是"V 标准差塌到 1/5、对自身起点得分率 40.6%"的机制。
- **建议**：P0 —— 在线路径默认改为"只记录样本、按 K 手/固定样本数批量更新"
  （`onlineAccumMoves>1`，开关已存在，`src/rl/ppo.h:804`），或启用 `advantagePolicy`
  （`w=G_t−mean(G)` 乘在 `p−e_a` 上，等价于带批内均值基线的 REINFORCE，
  `src/rl/ppo.cpp:2503-2520`，方向正确）。注意它**替换**而非叠加 CE 信号（`t` 本就是被
  采样动作），仍需 A/B。

#### B4【中】`advantagePolicy` 是"轨迹内均值基线"的 REINFORCE，不是 GAE

- **证据**：`src/rl/ppo.cpp:2510-2520`：`mean = Σ G_t / n`，`w = G_t − mean`，
  `accumulateGrad(state, action, returns[t], w)`；`w` 只乘策略项
  （`src/rl/ppo.cpp:993`、`1033`），价值项不乘。
- **后果**：`dL/dz = w·(p − e_a) = −w·∇log π(a)` ⇒ 是 `−w·log π(a)` 的下降方向，
  即 REINFORCE（无折扣内基线）。基线只降方差、不改期望 —— 数学上成立；
  但 `G_t` 是**整局 MC 回报**（`src/rl/ppo.cpp:2564-2569` 的 negamax 递推），
  60 手轨迹上方差仍很大，所以实测只在大效应尺度上可分（`chinesechess/docs/...:22-26`）。
- **建议**：把它当作"补上方向"的最小改动保留；若要与 GAE 对齐，需要 `λ` 混合，
  库里已有 `lambdaReturns`（`src/rl/ppo.cpp:2581-2603`，默认 `lambdaReturn=0.0`，
  `src/rl/ppo.h:853` 是纯 MC）但**在线路径并未调用它**（只在自对弈/回放路径可选）。

#### B5【中】价值目标：自举 + 自指，且 `|V|` 与 `|target|` 尺度失配

- **证据**：在线单步目标 `valueTarget = shapedReward + gamma*finalOutcome`，其中
  `finalOutcome = clamp(−ppo.value(nextState), −1, 1)`（`src/ppomcts_agent.cpp:3216-3227`）
  —— 自举用的是**正在被训练的同一张 critic**，没有目标网络；回放样本存的是**采集时**的
  `valueTarget`，之后不再重算（`src/ppomcts_agent.cpp:3251`）；`clampValue=2.0` 与夹逼
  比例读数在 `src/rl/ppo.cpp:1037-1052`、`src/rl/ppo.h:1985-2000`；尺度失配见
  `src/rl/ppo.h:833-836`（`|target|均值 0.50` vs `|V|均值 1.27`）与读侧
  `L·tanh(raw/L)`（`src/rl/ppo.cpp:663-670`，默认 `valueBound=0`，`src/rl/ppo.h:867`）。
- **后果**：单步自举 + 自指 ⇒ 回归目标是"当前函数的 1 步不动点"而非真值；若真值近似常数
  （高和棋率下确实近似），MSE 的最优解**就是常数**（见 §5）。`|V| 1.27 > |target| 0.50`
  说明输出尺度没有约束（读侧 tanh 只压显示），而 PUCT 把 `Q` 与先验项直接相加
  （`src/ppomcts_agent.cpp:765-781`）⇒ 价值尺度会改变探索/利用的实际配比。
- **建议**：P1 —— 上"有界价值头"（`boundedCriticHead`，已实现，`src/rl/ppo.h:901`）或
  目标网络；并把 `|V|/|target|` 做成准入读数（≤1.2）。

#### B6【低-中】诊断口径自相矛盾：`diag.h` 说"没有 importance ratio"，`ppo.cpp` 已在用

- **证据**：`src/rl/diag.h:521-527`（`clipFraction = -1.0`，注释写"actor 损失是纯交叉熵
  (AlphaZero 蒸馏口径)，没有 importance ratio"）；而 `src/rl/ppo.h:1171-1180` 有真实的
  `clipFraction()/fullyClippedShare()`，`src/ppomcts_agent.cpp:2121` 也确实在打印它们。
- **后果**：`TrainDiag` 这条曲线永远读不到裁剪率（恒 -1），而同一进程里另一个读数在报
  17.7%~38.4%（`src/rl/ppo.h:1294`、`chinesechess/docs/...:273-275`）⇒ 看曲线的人会得出相反结论。
- **建议**：把 `TrainDiag` 的注释改成"本结构体只服务在线稠密路径"，或直接删除该字段并
  指向 `PPO::clipFraction()`。

### 3.2 SAC 家族

#### B7【中-高】`RL::SAC` 的目标熵符号反了 ⇒ α 单调下跌；与 `SACAZAgent` 的方向相反

- **证据**：`src/rl/sac.cpp:90`（`H0 = -std::log((float)actionDim)`，**负值** ≈ −9.0）、
  `408-410`（`Hbar = (useMask && nLegal>1) ? -std::log((float)nLegal) : H0`）、
  `411`（`batchAlphaGradSum += H - Hbar`）、`466-467`（`alpha.RMSProp(...)` + `clamp`）；
  对照 `src/sacazagent.cpp:2041`（`Hbar = entropyRatio * std::log((float)lc)`，**正值**）。
- **后果**：`H ≥ 0` 而 `H̄ = −log(nLegal) < 0` ⇒ `H − H̄ = H + log(nLegal) > 0` **恒成立**
  ⇒ `α ← α − lr·(H−H̄)` 单调下降，α 永远认为"熵过高"，被推到下界（再叠上
  `GradValue::clamp(0.25,0.64,1.0)` 的"越界置中值"语义，`src/rl/parameter.hpp:27-34`
  ⇒ α 在 0.25/0.64 之间跳）。正解是 `H̄ = +log(nLegal)`，此时 `H−H̄ ∈ [−log n, 0]`，
  α 才会在熵低时上升。
- **建议**：`H0/Hbar` 一律取正号；在 `test_sac_main` 加断言"π 均匀时 `αGrad ≈ 0`"
  （现实现下它等于 `log n > 0`）。

#### B8【中-高】目标网络：`τ=1e-3` × 每 64/256 步 ⇒ 有效时间常数 6.4k~25.6k 次更新（≈冻结）

- **证据**：`src/rl/sac.cpp:471-479`（`learningSteps++; if (learningSteps % replaceTargetIter==0) { tau=1e-3；softUpdateTo(...); tau+=2e-3f; }`）、
  默认 `replaceTargetIter=256`（`src/rl/sac.h:180-183`）；`src/sacazagent.cpp:2200-2210`
  同形态（`targetTau=1e-3`，`src/sacazagent.h:456`；每 64 步，`src/sacazagent.cpp:398`）。
  语义核对：`src/rl/layer.h:274-282` → `lerp`，`src/rl/util.hpp:393-399`
  `x=(1−r)x+r·xi` ⇒ 方向正确（dst 向 src 靠）。
  仓库读数：`src/sacazagent.cpp:2193-2195`（"20 局只移动 2~4%，目标网一直停在随机初始化尺度"）、
  `src/sacazagent.h:447`（实测最好的是 `--target-tau=1 --target-iter=256`，即**硬拷贝**）。
- **后果**：标准 SAC 用 `τ≈0.005` **每步**同步；这里 `τ_eff ≈ 1e-3/64 ≈ 1.6e-5`，慢 ~300 倍
  ⇒ 软备份项 `V_target(s')` 停在随机初始化尺度 ⇒ critic 学的是"r + 噪声"而非自举价值。
- **建议**：P0（SAC 家族）—— `targetTau=1.0 / replaceTargetIter=1`（每步硬拷贝）或
  `τ=0.005/每步`；用既有 `bench_sac_learn` 对照臂复核。

#### B9【中-高】`SACAZAgent` 的 AlphaZero 蒸馏项把 "dCE/dlogit" 当成 "dJ/dπ" 喂给 softmax 雅可比

- **证据**：策略项组装 `src/sacazagent.cpp:1979-1990`
  （`gi = a*(log π_i+1) − min(q1,q2); if (tr.hasSearch) gi += azWeight*(pi[i] − tr.pi[i]);`）；
  雅可比 `src/sacazagent.cpp:960-974`（`dz_c = π_c·(g_c − Σ_a g_a π_a)`）。
- **后果（数学）**：SAC 软 Q 项 `g_i = α(log π_i+1) − Q_i` 确是 `∂J/∂π_i`，正确；
  但 CE 项 `∂CE/∂π_i = −t_i/π_i`，代码给的是 `(π_i − t_i) = ∂CE/∂z_i`（logit 梯度）。
  代入雅可比后实际梯度为
  `dz^{AZ}_i = π_i(π_i − t_i) − π_i·c`，`c = Σπ(π − t) = Σπ² − Σπ t`，
  而正确值是 `π_i − t_i`。两者相差约一个 `π_i` 因子：在接近均匀的策略上
  （`π_i ≈ 1/n_legal`）蒸馏信号被压低 **~n_legal 倍**（中局 ~40 倍），
  且"搜索更想要的着法"与"网络更想要的着法"之间的相对权重也被扭曲。
  这不是缩放问题（无法用一个常数补偿），而是**方向口径**错。
- **建议**：改成 `gi += azWeight * (−tr.pi[i] / (pi[i] + 1e-8))`，或（更稳）
  让它走独立的一条 logit 梯度通路 `dz += azWeight·(π_i − t_i)`（与
  `src/rl/ppo.cpp:1434-1501` 的 `policyDlogit` 同口径）。改完用中心差分核一次
  （仓库已有 `gradProbe` 钩子，`src/rl/ppo.h:2016`）。

#### B10【中】critic 的输入含 π ⇒ 非平稳输入；无 tanh 压缩因此**不需要** log_prob 校正（这点是对的）

- **证据**：`src/rl/sac.cpp:283` `Tensor nextIn = Tensor::concat(0, x.nextState, piNext);`、
  `312` 同型；actor 头是 `Layer<Linear>`（logits），softmax 在类内自己做（`src/rl/sac.cpp:117-118`、`172-225`）。
  动作是**离散**的（掩码 softmax），没有 tanh/Gaussian ⇒ 不存在 tanh 校正问题。
- **后果**：`Q(s, π(s))` 的输入随 actor 更新而漂移（双重非平稳：对手策略 + 自己策略）；
  但离散 SAC 的 log_prob `log π_a` 与熵 `−Σπ log π` 都定义在**同一支撑集**上
  （掩码后的合法集，`src/rl/sac.cpp:349-361`），口径自洽 —— 这一条**没有**缺陷。
- **建议**：无需改；但"critic 吃 π"应在文档里写明是设计选择（它把 Q 变成
  `Q(s, π)` 的泛函，破坏了"贪心改进"的单调性证明前提）。

### 3.3 DQN 家族

#### B11【高】DQN / DQN+MCTS 的值是"对黑方的价值"，但落子一律 `argmax` ⇒ 红方在替黑方选棋

- **证据**：编码为红子取负（`src/dqnagent.cpp:62-78`，`STATE_DIM=90/ACTION_DIM=128`，
  `src/dqnagent.h:35-38`），仓库自己也写明"网络表达的是**对黑方的价值**"
  （`chinesechess/docs/agents_design.md:2421-2422`）；落子一律掩码后 `qValues.argmax()`
  （`src/dqnagent.cpp:169-188`，`training=false` 相同），**没有任何按走子方的翻号/argmin 分支**；
  自对弈双方共用同一网络与同一份 argmax（`src/dqnagent.cpp:416-428`）。
- **后果**：`Q` 训练成 `E[黑方回报 | 走这一手]`。黑方执子时 argmax 正确；**红方执子时
  argmax 等价于"选出对黑方最有利的着法"** ⇒ 红方在自我毁灭，且自对弈里 50% 的落子在
  最大化对手价值，训练数据本身被污染（不是"学得慢"，是目标与走子方不一致）。
  注意 `chinesechess/docs/agents_design.md:2446-2448` 只审查了"奖励的 frame"，把 `trainVsRandom`
  （AI 只执黑）判为"本来就对"，**漏掉了 `trainSelfPlay` 与 GUI 两色都执子的情形**。
- **建议**：P0 —— 要么把编码换成规范视角（`ChessState::canonicalCell` 一族，
  DQNAB/PPOMCTS 已是这样），要么在 `selectMove/trainSelfPlay` 里
  `color==RED` 时对 Q 取反（argmin）。两者都需要重训；先做"红方 argmin"补丁可以
  立刻验证（同一权重、只换方向）。

#### B12【高】DQN 的 bootstrap `max_a' Q(s',a')` 未按合法集掩码

- **证据**：`src/rl/dqn.cpp:158-167`：`int k = QTargetNet.forward(x.nextState).argmax();`
  → `qTarget[i] = x.reward + gamma * v[k];`
  `Transition` 明明有 `legalMask / nextLegalMask` 字段（`src/rl/rl_basic.h` 的 Transition），
  但 `RL::DQN::perceive` 只构造五元组（`src/rl/dqn.cpp:91-99`），`experienceReplay` 从不读掩码。
- **后果**：`max` 扫过 128 个哈希槽位，其中大量是**别的局面**留下的值（跨局面累计桶大小
  达 65，探针输出 §1.2）⇒ 典型的"max 算子 + 函数近似误差"高估，而且被高估的动作
  在 `s'` 处根本不可走。这与 §1.2 的"同局面内平均挤掉 4.92 个走法"叠加，
  使 `max` 既不可解释也不可修。
- **建议**：`perceive` 传入 `nextLegalMask` 并在 bootstrap 里 `-inf` 掉非法槽位
  （`RL::SAC` 的 `nextLegalMask` 已经是这样做的，`src/rl/sac.cpp:277-301`，可直接照抄）。

#### B13【中】`RL::DQN` 的目标网"每 N 步同步"退化成"每次 learn 都软更新"

- **证据**：`src/rl/dqn.cpp:191-195`：
  `if (learningSteps % replaceTargetIter == 0) { QMainNet.softUpdateTo(QTargetNet, 0.01); learningSteps = 0; }`
  随后 `learningSteps++`（`src/rl/dqn.cpp:223`）。
- **后果**：`learningSteps` 每次都被清零 ⇒ 下一次仍然 `0 % N == 0` ⇒ **每个 learn 都做一次
  τ=0.01 的 Polyak**。两个副作用：
  ① `replaceTargetIter` 与"硬更新"语义完全失效（调用方以为在调周期）；
  ② `learningSteps` 对外读数恒为 0/1（`getLearningSteps()` 一族的面板数字无意义）。
  数值上"每步软更新 τ=0.01"其实是**标准做法**，所以这条的实际危害是
  "配置项静默失效 + 读数失真"，而不是训练变坏。
- **建议**：删掉 `learningSteps = 0;`，并把 `QMainNet.softUpdateTo` 的方向/字段名与
  `SAC` 那边统一（`softUpdateTo(dst, α)` 是 `dst←(1−α)dst+α·src`，`src/rl/util.hpp:393-399`）。

#### B14【中】128 槽哈希动作空间：同局面内 4.92 个走法拿不到自己的槽位

- **证据**：`src/dqnagent.cpp:105-111`（`(id*37 + x*13 + y*7) % 128`）、
  `src/sacazagent.cpp:654-662`（同一公式，`ALIGNED_REPR=false` 时 `ACTION_DIM=128`，
  `src/sacazagent.h:129-131`）；`src/dqnagent.h:160-163` 的自述。
  实测：见 §1.2（平均挤掉 4.92，最挤 3 个走法共用一槽，96.9% 局面有碰撞）。
- **后果**：Q 头对"同槽的两个走法"只能给一个值 ⇒ 梯度被平均，argmax 选中后
  `selectMove` 按"第一个下标相同的走法"落子（`src/dqnagent.cpp:190-196`）——
  **落哪一个不由网络决定**。这是表示层的天花板，与训练预算无关。
- **建议**：已有正解 `AGENT_DQNAB` 的 `fromCell*90+toCell`（8100，`chinesechess/docs/agents_design.md:2908-2910`）；
  若要保留 128 槽，至少要报"每局被挤掉的走法数"作为准入读数（面板已有，`src/dqnagent.cpp:795-815`）。

#### B15【高】DQN+MCTS 的 UCB1 符号与仓库其它 MCTS 相反

- **证据**：
  - `src/dqnmcts_agent.cpp:320-322`：`double exploitation = child.totalReward / (double)child.visitCount;`
  - 备份逐层翻号：`src/dqnmcts_agent.cpp:471-475`（`reward = -reward;`）
  - 对照：`src/mcts.cpp:43` `double exploitation = -totalReward / (double)visitCount;`
    （并在 `26-38` 写明了为什么必须取负）；`src/ppomcts_agent.cpp:775` `const double q = -child.getQ();`
- **后果**：由备份可知 `child.totalReward/N` 是**孩子走子方视角**的值；父节点选点时应当
  最大化自己的值 = 最小化孩子的值。DQN+MCTS 直接用 `+`，等于**最大化对手价值**
  ⇒ 与 `mcts.cpp` 的注释里描述的那种失败模式（"搜索专挑对自己最差的着法"）完全一致。
  这与实测"DQM+MCTS 对 AB 0 胜 2 负 2 和、纯 Q-argmax 0 胜 4 负"
  （`chinesechess/docs/agents_design.md:2945-2947`）方向吻合。
- **建议**：P0 —— 改成 `-totalReward/visitCount`（一行），然后跑 `bench_dqnmcts_moe`
  的既有对照。**注意**：必须先修 B16（叶子 frame），否则单改符号会把错误方向"修正"
  到一个新的错误组合。

#### B16【高】DQN+MCTS 的叶子值 frame 混用（终局走子方视角、非终局黑方视角）

- **证据**：
  - `src/dqnmcts_agent.cpp:253-256`：终局 `return (gameResult == color) ? 1.0 : -1.0;`（走子方视角）
  - `src/dqnmcts_agent.cpp:259-300`：非终局 `maxQ = max_{合法 a} Q(s,a)`（**黑方视角**，
    因为 `encodeState` 是红负黑正，`src/dqnmcts_agent.cpp:163-178`），再夹到 [−1,1]
  - 备份从叶子起逐层翻号：`src/dqnmcts_agent.cpp:471-475`
- **后果**：同一条备份链上，终局叶子是"叶子走子方的值"，非终局叶子是"黑方的值"。
  当叶子轮到红方走时两者符号相反 ⇒ 每个模拟的回报符号取决于"叶子离终局多远"，
  树上的 Q 是两种量的加权平均，**没有可解释的最优点**。
  修法：叶子值一律换成叶子走子方视角（`color==RED ? −maxQ : maxQ`），或把编码换成规范视角。
- **建议**：与 B15 一起改，并加一条单测："同一局面、同一权重，`color=RED` 与 `color=BLACK`
  的叶子值必须互为相反数"（可以用现成的 `evaluateLeaf` 直接钉）。

#### B17【中】DQN+MCTS 的终局判定用 `isGameOver()`，看不见将杀/判和

- **证据**：`src/dqnmcts_agent.cpp:253`；仓库自己后来在训练路径上改用
  `terminalOutcomeOf(chess, outcomeMover)`（`src/dqnmcts_agent.cpp:593-596`），
  但 `evaluateLeaf` 那一处没改。
- **实测**（§1.2）：自对弈 6 局中 `isGameOver()` 只看见 0 局，`getResult()` 看见 1 局，
  另有 5 局撞 200 手上限。
- **后果**：叶子永远不会因为"对方被将死"返回 ±1 ⇒ 搜索看不见一步杀
  （PPOMCTS 那边专门为此改过，见 `src/ppomcts_agent.cpp:917-930` 的事故记录）。
- **建议**：`evaluateLeaf` 开头改用 `chess.getResult(chess.sideToMove)` + `outcomeForMover`
  （`src/chess.h:246-257`），并复用 `winnerOfResult` 避免 `Chess::Result` 与
  `Stone::Color` 的数值错位（`src/dqnmcts_agent.cpp:605`）。

### 3.4 MCTS / AlphaZero 搜索

#### B18【中】`MCTS`（纯 rollout 版）在象棋上几乎没有信号，且 200 ply 截断当和

- **证据**：`src/mcts.cpp:219-276`（均匀随机 rollout；`229` `maxPlies = 200` 截断 → `return 0.0`）、
  `src/mcts.cpp:153`（展开时均匀随机挑未试走法）、`src/mcts.cpp:26-46`（UCB1，`C` 默认 1.414，
  `src/mcts.h:85`），`src/agentbudget.h:39`（800 模拟）。
- **后果**：象棋是高度战术、几乎无随机性的博弈，均匀 rollout 的回报方差极大且系统性偏向
  "活到 200 手"（rollout 里没有重复/60 回合判和，所以随机对局几乎必然被截断成和）
  ⇒ 800 次模拟的平均回报 ≈ 常数 ⇒ 树的选择≈随机 + 访问计数噪声。
  这条不是 bug，而是**方法选择**：它只适合当"零知识的弱对手/基准"。
- **建议**：保留当基准，但不要用它的胜率当"agent 有进步"的证据（分辨率不足）；
  若需要更强的基准，用 `ABAgent`（`chinesechess/docs/agents_design.md:2945-2947` 已这么做）。

#### B19【中】PUCT 的实现是对的，但"自指"在结构上无法避免 —— 需要在文档/读数里承认

- **证据**：
  - PUCT：`src/ppomcts_agent.cpp:765-781`（`q = -child.getQ()`；`puct = c_puct·P·√N_parent/(1+n)`）
    —— 与 AlphaZero 一致，`getQ()` 是 `totalValue/visitCount`（`src/ppomcts_agent.h:299-300`）。
  - 先验来自**正在被训练的策略网**：`src/ppomcts_agent.cpp:628-660`（`actionMasked` + 先验缓存）。
  - 叶子值来自**正在被训练的价值网**：`src/ppomcts_agent.cpp:957-1046`（`evaluateLeafAtNode`）。
  - 价值目标又来自叶子值：`src/ppomcts_agent.cpp:3216-3217`。
- **后果**：搜索质量 = f(网络)，网络的目标 = f(搜索)。这是 AlphaZero 的设计（自博弈 + 搜索增强），
  但**它要求搜索严格优于网络**。判据是"搜索修正量" `π_visit − π_prior` 的
  KL/熵（`src/rl/diag.h:483` 的 `priorKl`）。当 V 塌成常数时 `Q` 无区分度 ⇒
  `π_visit ≈ π_prior` ⇒ 修正量为 0 ⇒ 蒸馏目标 = 自身 ⇒ 学习信号消失，
  但优化器仍在每手走一步（B3）⇒ 纯漂移。
  **换句话说：V 塌平不是"训练失败的现象"，它是"这套自指闭环在 V 无区分度时的不动点"。**
- **建议**：把 `priorKl` / `|π_visit − π_prior|₁` 做成门控读数（例如 <1e-3 时停止在线更新），
  并给 `c_puct`、先验温度做一次标定（`c_puct` 现在是构造参数，
  见 `src/ppomcts_agent.h:125`）。

#### B20–B21【低-中】搜索侧的两处低严重度观察（Dirichlet 噪声；π 目标的温度口径）

- **Dirichlet 噪声实现正确**：`src/ppomcts_agent.cpp:3085-3136`（`ε` 按 `ply/rootNoiseMoves`
  线性退火），`RL::Random::dirichlet` 是 Marsaglia-Tsang 的 Gamma 采样 + 归一化 + 零兜底
  （`src/rl/util.hpp:169-240`），`rootNoiseAlpha=0.4`（`src/ppomcts_agent.h:470`），
  只在自对弈取根时开（`src/ppomcts_agent.cpp:4388`）。唯一可议处：退火是**线性到 0**，
  而 AlphaZero 用固定 ε。
- **π 目标恒为 temp=1**：`src/ppomcts_agent.cpp:791-822`（`π ∝ N`）、落子才用温度
  `N^(1/temp)`（`852-915`）；`SACAZAgent` 同口径（`src/sacazagent.cpp:1320-1348`）。
  这在 AlphaZero 里可接受（探索靠噪声而非温度），但一旦把温度引入采样就必须同步改目标，
  否则策略目标会系统性偏离行为策略。
- **建议**：不修；但把"π 目标恒为 temp=1"与 ε 曲线写进头文件，做探索度 A/B 时一并记录。

### 3.5 奖励与价值目标（PBRS）

#### B22【中】PBRS 的形式是 `r + Φ(s_t) + γΦ(s_{t+1})`，与 negamax 递推自洽，但**边界项没有清零**

- **证据**：`src/stone.h:948-951`（`shapedStepReward = baseReward + phiBefore + gamma*phiAfter`）；
  推导在 `src/stone.h:912-935`（negamax 口径 `V(s_i) = r_i − γV(s_{i+1})` 下
  `r' = r + Φ(s_i) + γΦ(s_{i+1})`，且 `Q'(s,a) = Q(s,a) + Φ(s)` ⇒ 排序不变）；
  势能是**走子方视角**（`src/ppomcts_agent.cpp:513-550`：`moverFrame = (colorToMove==BLACK) ? e : -e`），
  落子后的势能记在 `potentialOf(chess.sideToMove)`（**对手**视角，`3202`、`4298`、`4546`）；
  边界项 `finalPhiScaled = traj.back().potential * alpha`（`579-588`）与
  `finalOutcome = z − phiAfterScaled`（`3207-3214`）。
- **核对结论**：**形式是对的**。把 `V'=V+Φ` 代进 negamax 递推可逐项验证
  `r'_t = r_t + Φ(s_t) + γΦ(s_{t+1})` ✓；沿轨迹求和时 `+γΦ(s_{t+1})` 与下一步的
  `−γΦ(s_{t+1})` **逐项相消**，`G_t` 只整体平移 `Φ(s_t)` ✓ ⇒ 内部步上"任意 α 不改变最优策略"成立。
- **但**：完全不变性要求 `Φ(terminal) = 0`。这里终局那一手仍带 `+γΦ(s_T)`（`s_T` 为对手视角），
  残留 `γ^{T−t}·α·Φ(s_T)`：`γ^60 ≈ 0.55`、α=0.1~0.3 时可达 `|0.03~0.16|`，相对
  `|target|≈0.5` 不可忽略，且**动作相依**（不同杀法留下的对手势能不同）⇒ 末步排序可能被改变。
  **未验证**：本轮没量该残留对终局着法选择的实际影响（需固定局面 + 逐杀法比较）。
- **建议**：终局把 `phiAfter` 置 0（`Φ(terminal)≡0`），或显式记录 `phiTerminal` 并在文档里
  承认这是有意的偏置；补一条断言"同一局面、两条都将杀的路径，末步 target 之差 = 0"。

#### B23【低-中】奖励口径（引擎 vs 学习）已显式隔离，但仍有 2 处"字面正确、语义易错"的地方

- **证据**：
  - `src/stone.h:790-816`：`moverRewardToBlackFrame()` 两个重载，并说明
    "老一代 PG/DQN/DQN+MCTS 用黑方视角，新一代 PPOMCTS/SACAZ/EVAB 用走子方视角"。
  - 终局唯一出口：`src/chess.h:246-257` `outcomeForMover()`（和棋/未终局 → 0）。
  - `src/stone.h:895-901` `stepReward()`（吃将不给材质奖励、每步代价 -0.001），
    常量在 `852-855`。
  - `src/dqnmcts_agent.cpp:596`：`moverRewardToBlackFrame(outcomeMover, Stone::COLOR_BLACK)`
    —— 把常量 `COLOR_BLACK` 当"走子方"传进去，等价于**不换算**。
    在 `trainVsRandom`（AI 只执黑）里这是对的，但如果这条路径被复用到红方就是静默错口径。
- **后果**：`stepReward` 的口径本身正确且与 `Chess::moveForward` 的黑方记账显式分离
  （`chinesechess/docs/agents_design.md:2426-2436` 记过这一处）。风险在于**同名的
  "黑方/走子方"两个 frame 只靠调用点纪律区分**，没有类型区分。
- **建议**：给 `moverRewardToBlackFrame` 的第二个重载加 `assert(moverColor != COLOR_NONE)`；
  对 `dqnmcts_agent.cpp:596/773` 这类"常量颜色"调用加注释说明其成立前提（AI 只执黑）。

#### B24【中】和棋 / 截断口径决定了价值目标的"常数化"（这是 B19/B5 的输入端）

- **证据**：`src/rl/diag.h:534-555`（`GameEndKind` 四分类，其中 `END_TRUNCATED`
  明确写着"不是规则结果，是台架产物"，并说明它走的是 critic 自举而不是 z）；
  `src/rl/ppo.h:833-836` 的自述（"87% 和棋 + 60 ply 截断"）；
  `src/ppomcts_agent.cpp:3207-3220`（done 走 `outcomeForMover`，未 done 走 `−V(s')` 自举）。
- **后果**：在大头和棋 + 大量截断的情形下，样本的 `|target|` 大多趋近 0（和棋 z=0，
  自举值又依赖一个同样趋近 0 的 V）⇒ **MSE 的最优解是"V ≡ 常数"**。
  也就是说"价值头塌平"在**当前目标与当前对局分布下是正确的拟合结果**，
  不是优化器/结构 bug（这与 `chinesechess/docs/ppo_online_advantage_2026_12.md:337-339` 的
  "逐骨干复现"一致：换骨干不改变目标）。
- **建议**：**先治输入端**，再谈 V：
  ① 提高决胜率（开局多样性、`AGENT_*` 的开局池 `--opening`）；
  ② 截断样本不要用自举（用 `λ`-return 或直接丢弃/降权）；
  ③ 把"决胜率 / 规则和 / 截断"三分类作为**准入读数**（`bench_draw_stat` 已存在）。
  不改这三条而只改网络/优化器，预期无效。

### 3.6 优化器与数值

#### B25【中】RMSProp / Adam 的数学实现是**正确的**；问题在"逐坐标归一 ⇒ 步长恒定"这一性质

- **证据**：`src/rl/optimize.h:133-145`（RMSProp：`v = ρv+(1−ρ)dw²`、
  `w = (1−γ)w − lr·dw/(√v+1e-9)`，eps 位置正确，RMSProp 不需要 bias correction）；
  `src/rl/optimize.h:147-163`（Adam：`m=αm+(1−α)dw`、`v=βv+(1−β)dw²`、`m̂=m/(1−α_t)`、
  `v̂=v/(1−β_t)`、`w=(1−γ)w − lr·m̂/(√v̂+1e-9)`）；偏置修正幂 `alpha_=β1^t / beta_=β2^t`
  由 `src/rl/net.hpp:65-66,74` 起步、`421-424` 每步 `*= α/β` 后逐层传入（t=1 时
  `1−α_ = 1−β1` 正是标准写法）；层内参数顺序 `src/rl/layer.h:242-256` 与声明
  `src/rl/optimize.h:147-150` 对齐；梯度清零在 `src/rl/layer.h:225`、`254`，
  且 `scaleGrad` 的就地缩放发生在优化器之前 ⇒ **没有跨步梯度污染**。
- **后果（性质，不是 bug）**：`clipGrad` 实际是 `dw /= |dw|+1e-8`（整张量单位化，
  `src/rl/optimize.h:137-139`），对 RMSProp 而言任何整张量等比缩放都被逐坐标归一抵消
  （`src/rl/optimize.h:20-27` 的自述，本轮核对成立）⇒ **每坐标每步位移 ≈ lr，与梯度大小无关**：
  "信号 1e-2"与"噪声 1e-4"走同样大的步子。首步还有 `1/√(1−ρ) ≈ 3.16` 的冷启动放大
  （`v` 从 0 起），对应实测"一步 |dV|=1.05 过冲"（`chinesechess/docs/ppo_online_advantage_2026_12.md:269-272`）。
- **建议**：能改这一条的只有"按样本信息量缩步长"（按 `|A|` 或梯度范数门控）或换更新族；
  **换 clipGrad 三种模式无效**（仓库已实测，`src/rl/optimize.h:24-33`），不要重复该实验。

#### B26【低】权重衰减与冻结的语义陷阱（已被处理，列在这里防止回退）

- **证据**：`src/rl/optimize.h:142`（`w = (1−γ)w − ...` ⇒ `lr=0` 不够，必须 `decay=0`）；
  `src/rl/ppo.cpp:1162-1197`（`freezeCritic` 分两支：RMSProp 走 `(lr=0, decay=0)`，
  Adam 走 `scaleGrad(0)` 以免污染 `m/v/α_t`）。说明见 `src/rl/ppo.h:1314-1336`。
- **后果**：这是一处**已经修对**的细节（注释与实现一致）。风险只在"以后有人把 Adam 的
  冻结也写成 lr=0"。建议在 `test_ppomcts` 里给 Adam 冻结补一条权重校验和断言
  （现在只有 RMSProp 那条，见 `src/rl/ppo.cpp:1168-1174`）。

---

## 4. ③ 理论适配结论（两人零和完全信息 vs 单智能体 MDP）

前提：象棋是 **双人零和、完全信息、确定性** 博弈。`AgentBase` 的单智能体抽象
（`Step getBestMove(int color)` + 可选 `exploreAndTrain`）把对手折进了"环境"，
这在数学上只在**对手策略固定**时才是 MDP；自对弈时对手就是自己，非平稳性不可消除。

| 算法 | 声称的角色 | 理论上是否成立 | 需要的额外条件 | 仓库是否满足 | 判定 |
|---|---|---|---|---|---|
| **AlphaZero**（PPO+MCTS 实际形态） | 主训练器 | **成立**（这是该博弈的正确算法族：PUCT + 自博弈 + 策略/价值蒸馏） | ① 搜索严格优于网络（足够模拟 + 有区分度的 V）；② 价值目标无偏（不能只自举 1 步）；③ 探索（Dirichlet/温度）与数据覆盖；④ 决胜样本足够（否则 V 目标≈0） | ① 不满足（V 塌平，B19/B24）；② 部分（`λ`-return 存在但默认 0）；③ 满足（B20）；④ 不满足（和棋/截断为主，B24） | **族正确，实现与目标不达前提** |
| **PPO**（作为 on-policy PG） | "PPO" 的名字 | **在自博弈下不严格成立**：重要性采样只对"固定行为策略"成立，而对手在变、数据跨多轮复用 | 需要"每轮策略固定 + 数据只用一次 + 对手固定/轮换快照"，或者改用 league/自博弈的近似 | 不满足：回放池跨轮（`replayCapacity=20000`，`src/rl/ppo.h:1027`），`clipEps` 只对陈旧度起作用（B2） | **只在"蒸馏"意义上成立**；叫 PPO 会误导 |
| **DQN** | 单智能体 Q-learning | **不成立**（两个原因叠加）：① 对手策略是环境的一部分且非平稳 ⇒ 收敛条件破坏；② `max` 算子 + 函数近似 ⇒ 高估，且这里 max 未掩码（B12） | 需要固定对手池（如 PFSP/league）当"环境" + 掩码 max + 规范视角编码（否则 B11） | 不满足（B11/B12/B14） | **仅可当"评估器/先验"用**（如 DQNAB 给 AB 排序），不适合作主策略 |
| **SAC** | 最大熵 off-policy | **不成立**：最大熵目标在零和两人博弈里没有对应的"最优软价值"定义（熵项是单主体正则，会把"让对手选择更多"当成收益）；且软备份的 `V(s')` 用对手视角（`−γV`）后，熵项符号也随视角翻转 | 需要改成 negamax 版软价值（己方熵 vs 对方熵要分开），且 critic 不能吃 π（B10） | 不满足（B7/B8/B9） | **算法族选错了**；SAC 适合单主体连续控制 |
| **MCTS（UCB1 + 随机 rollout）** | 基线 | 成立但**方差极大**：象棋随机 rollout 几乎必然被截断成和（B18） | 需要 rollout policy（如轻量评估）或截断处用价值函数 | 不满足 | **只能当弱基线** |
| **Alpha-Beta / EVAB** | 强基线 | **完全成立**（零和完全信息 + minimax 有严格上界；手工评估 + 深度可调） | 无额外假设 | 满足（仓库里 AB 是最强参照） | **唯一有理论保证的路线** |
| **DQN+AB（DQNAB）** | 混合 | 成立（AB 展开 + 学出来的叶子/排序 ⇒ 接近 AlphaZero 的离散化版本） | 需要叶子值准（否则深搜放大误差，`chinesechess/docs/agents_design.md:2954-2956` 已实测） | 已移出界面 | **方向正确**，但依赖 V 的精度 |

**一句话**：在这个环境里，"学出来的值 + 显式搜索"是唯一正确的组合（AZ / DQN+AB / EVAB），
**纯策略梯度（PPO）与纯 Q 学习（DQN）都只是"值/先验的估计器"**，
而 SAC 的最大熵目标与零和博弈没有对应的理论对象。

---

## 5. ④ 与已观察现象的因果链（价值塌平 / 和棋率 / 越训越差）

### 5.1 主链（在线路径，GUI 每手）

```
[输入] 和棋率 ~87% + 60 ply 截断（rl/ppo.h:833-836；rl/diag.h:534-555）
   ↓ 绝大多数样本 z=0、bootstrap 也≈0
[目标] |target|≈0.5 但方差极小 ⇒ MSE 的最优解 = 常数 V（B5/B24）
   ↓ critic 塌成常数（实测 V 标准差 0.0220→0.0043，chinesechess/docs/ppo_online_advantage_2026_12.md:20-21）
[搜索] PUCT 的 Q 无区分度 ⇒ π_visit ≈ π_prior（B19）⇒ 修正量 A ≈ 0
[梯度] policy 项期望梯度 ≈ 0（合法集口径精确为 0；全量口径剩常力，B3）
   ↓ 但 RMSProp 逐坐标归一 ⇒ 每步位移 ≈ lr（B25）
[结果] 每手一次固定幅度随机游走 ⇒ 对自身起点 40.6% 得分率、材料差 −0.24（同文档 20-21）
```

**关键点**：**"V 塌平"是原因也是结果** —— 它既是当前目标（高和棋 + 1 步自举）下的正确拟合，
又让搜索失去区分度、从而让策略目标退化成"自身"。所以"改网络/换骨干"预期无效；
仓库已逐骨干验证（`chinesechess/docs/ppo_online_advantage_2026_12.md:337-339`：起点 0.015~0.094 →
0.000~0.018，seq 家族三支直接到 0.0000）。

### 5.2 后台自对弈路径（稀疏、带信任域）为什么也不涨棋

```
[A] 每局只有一次优化器更新（rl/ppo.cpp:2456-2457）⇒ 同一批内 ρ ≡ 1 ⇒ 裁剪永不触发（B2）
[B] 优势 A = π_visit − π_old 与回报无关 ⇒ 只教"模仿搜索"，上限 = V 的质量
[C] 价值目标 = 采集时的 1 步自举（ppomcts_agent.cpp:3216-3227），永不重算 ⇒ 追移动靶
[D] 老样本被裁掉 28.8%/38.4% 的坐标 ⇒ 近一半算力白花（chinesechess/docs/...:273-275）
```

⇒ "损失在降、棋力不动"是可预期的：它优化的是"用搜索分布蒸馏策略 + 用陈旧自举拟合价值"
的联合目标，而两项上限都由**同一个正在塌平的 V** 决定。

### 5.3 为什么"和棋率高"在这套目标下是**稳定不动点**

和棋 z=0 ⇒ `G ≈ −0.001·剩余手数` ⇒ 目标 ≈ 常数 ⇒ V ≈ 常数（5.1）⇒ PUCT 的 Q 项失去
区分度 ⇒ 选点由先验主导，而先验来自同一条链 ⇒ 策略趋于"最保守/最少改变"⇒ 更易重复局面/
磨到截断 ⇒ 和棋率↑ ⇒ V 更平：一个**正反馈**。这解释了 `src/rl/ppo.h:1954-1955` 那句
"熵项缺失 ⇒ 容易收敛到求稳/求循环（和棋率 87%）"—— 但要注意：**在线稠密路径至今没有熵项**
（B1），熵项只存在于稀疏路径。

---

## 6. ⑤ 建议与优先级

| 优先级 | 动作 | 触及的发现 | 预期收益 | 风险/代价 |
|---|---|---|---|---|
| **P0-1** | 修 `dqnmcts_agent.cpp` 的 UCB1 符号（`+` → `−`）与叶子 frame（红方取反），并把 `isGameOver()` 换成 `getResult()+outcomeForMover` | B15/B16/B17 | 三处都是一行级改动；DQN+MCTS 是唯一"有搜索但零成本"的 agent（UCB1 不需要网络），修好它立刻可测 | 需要重跑 `bench_dqnmcts_moe`；不要在没有对照的情况下改权重 |
| **P0-2** | GUI 在线路径默认关掉"每手一次更新"：`onlineAccumMoves` 设 K（如 8）或直接禁用在线更新，只记录样本 | B3 | 立刻止住"越训越差"（这是本轮唯一有正信号的动作，`chinesechess/docs/...:22-23`） | 面板损失曲线点变稀（已在 `src/rl/ppo.h:796-798` 写明） |
| **P0-3** | 目标网络：SAC 家族 `targetTau=1 / iter=1`（硬拷贝每步）或 `τ=0.005/每步` | B8 | 让"目标网"真的成为目标网（现默认等于冻结） | 已等价于仓库自己实测过的最好配置（`src/sacazagent.h:447`） |
| **P1-1** | 治输入端：提高决胜率（开局池/温度）、截断样本不用自举、把"规则和/截断/决胜"作为准入读数 | B24 | V 只有在这三条改善后才有非平凡最优解 | 需要 ≥100 局 × 3 seeds 才可下结论（仓库纪律） |
| **P1-2** | 修 `RL::SAC` 的目标熵符号 + `SACAZAgent` 的 AZ 蒸馏项梯度口径 | B7/B9 | SAC 家族才有正确的温度与蒸馏 | `RL::SAC` 无生产调用方 ⇒ 只影响库与测试；SACAZ 需重训 |
| **P1-3** | DQN bootstrap 按 `nextLegalMask` 掩码；`learningSteps` 自复位删掉 | B12/B13 | 消除非法槽位的 max 高估 | 需要重训 DQN 家族（已移出界面，优先级可降） |
| **P2-1** | DQN 红方 argmin 或改规范视角编码（B11）；128→8100 动作（B14） | B11/B14 | 表示层地板抬高 | 换表示 = 旧权重作废 |
| **P2-2** | 统一"PPO"的命名与文档：稠密路径叫"蒸馏"，稀疏路径叫"带陈旧裁剪的蒸馏"；`diag.h` 的 `clipFraction=-1` 改为指向真实读数 | B1/B6 | 消除"名字带来的错误类比"（本轮审计的头号混淆源） | 纯文档/读数，无训练影响 |
| **P2-3** | 终局 `Φ≡0`（或显式承认 PBRS 边界偏置）；把 `priorKl` 做成"停止学习"的门控 | B22/B19 | 消除末步着法排序的隐性偏置；给自指闭环一个刹车 | 需要固定局面的小实验 |

**不建议做的事**（仓库已实测为负收益，重复会浪费预算）：
- 换 `gradClipMode` 的三种模式（`src/rl/optimize.h:24-33`：几乎同一条轨迹）。
- 靠换骨干/加深网络修 V 塌平（`chinesechess/docs/ppo_online_advantage_2026_12.md:337-339` 已逐骨干否证）。
- 加大回放池容量（探针 [4]：去重率 99.1%，容量不是瓶颈）。

---

## 7. ⑥ 未覆盖范围（本轮**没有**验证的事项）

1. **没有任何训练/对局实验**：关于收敛速度与棋力的结论全部是 *引用仓库既有读数* +
   *代码推导*；本轮只跑了 §1.2 那一个探针。
2. **`AGENT_DQNAB`（`dqnabagent.*`）未读**：它是"规范视角 + 8100 动作 + AB 展开"的一支，
   理论上最接近正确形态；本报告的 B11/B14 不适用于它，需要单独审计。
3. **`evagent.*` / `pgagent.*` / `convdqn.*` / `dqnmctsmoetbagent.*` / 三支
   `sacaz*agent`（MoE 变体）未逐行读**：本报告关于 SACAZ 的结论基于基类
   `sacazagent.cpp`，MoE 变体只在 `learnBatch` 的公共段做了抽样核对。
4. **GPU 学习路径**（`CHESS_ENABLE_OPENCL`）未审计：`src/rl/gpu/ppo.cpp` 与
   `learnFromReplayGpu`（`src/rl/ppo.cpp:2116-2273`）只在阅读层面确认了
   "口径闸门会回退 CPU"（`src/rl/ppo.cpp:2140-2145`），设备侧优化器的等价性只信
   `src/rl/ppo.cpp:2234-2248` 的注释（自述 3.67e-08），**未独立复核**。
5. **`shared_trunk.hpp` 的分层策略（`hierPolicy`）/思考头（`thinkingHead`）**未做
  梯度核对：本报告只确认了它们在默认关闭时逐位不变。
6. **MoE 负载均衡辅助损失**（`addAuxGradient`）与 `loss-free bias` 的收敛性未审计
   （属"路由"而非"算法目标"，且仓库有 `test_sparse_moe` 的有限差分验证）。
7. **PBRS 边界偏置的实际影响**（B22 标为未验证）需要"同一局面 + 多条杀法"的小实验；
   `RL::SAC` 与 `SACAZAgent` 的 α 口径是否还有第三处（MoE 变体是否覆盖 `alphaHBudget`）
   未穷尽检索。
8. **数值稳定性**：没做 NaN/Inf 注入测试（只读了 `std::isfinite` 守卫）；
   **simd/ 内核正确性**不在本批范围（性能轮另有逐位对拍台账）。

---

## 附录 A · 本报告引用的关键行号索引

| 主题 | 位置 |
|---|---|
| PPO 稠密目标（CE+MSE） | `src/rl/ppo.cpp:1020-1034`、`1053-1059` |
| PPO 稀疏目标（ratio/clip/熵） | `src/rl/ppo.cpp:1434-1501`；默认值 `src/rl/ppo.h:1962-1964` |
| PPO 训练入口分派 | `src/rl/ppo.cpp:2440-2453`；`learnFromReplay` 只更新一次 `2456-2457` |
| 在线路径（one-hot 目标） | `src/ppomcts_agent.cpp:5109`、`5295`；`advantagePolicy` 默认关 `src/rl/ppo.h:760` |
| 价值目标（单步自举） | `src/ppomcts_agent.cpp:3216-3227`、`3251` |
| 稀疏样本（legalIdx/oldProb） | `src/ppomcts_agent.cpp:3243-3251` |
| SAC 目标熵 / α | `src/rl/sac.cpp:90`、`408-412`、`466-467`；对照 `src/sacazagent.cpp:2041` |
| SAC 目标网同步 | `src/rl/sac.cpp:471-479`；`src/sacazagent.cpp:2200-2210` |
| SACAZ 蒸馏项梯度口径 | `src/sacazagent.cpp:1979-1991` + `960-974` |
| DQN bootstrap / 目标网 | `src/rl/dqn.cpp:158-167`、`191-195` |
| DQN 编码 / 动作哈希 | `src/dqnagent.cpp:62-78`、`105-111`；`src/dqnagent.h:35-38` |
| DQN+MCTS UCB1 / 叶子 / 终局 | `src/dqnmcts_agent.cpp:312-322`、`250-300`、`253` |
| 纯 MCTS | `src/mcts.cpp:26-46`、`199-206`、`219-276` |
| 奖励与 PBRS | `src/stone.h:852-855`、`895-901`、`912-951`；`src/ppomcts_agent.cpp:513-550`、`590-609` |
| 终局统一口径 | `src/chess.h:246-257` |
| 优化器 | `src/rl/optimize.h:133-163`；`src/rl/net.hpp:401-425`；`src/rl/layer.h:219-256` |
| 诊断自述 | `src/rl/diag.h:521-527` |
