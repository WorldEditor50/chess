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

### 2.3 S3 · 辅助任务"站在对方位置思考决策"（计划，未实现）

**契约草案**：
* 目标分布 = 该轨迹**下一步**的对手决策分布 `trajectory[t+1].action`（稀疏目标，
  合法集 = `legalPerStep[t+1]`）—— 这份监督**已经在轨迹里**，不需要额外搜索；
* 输入 = `h(s_t)`（策略头之前的那层特征）；头 = `h → 8100`（线性，配合法集掩码算 CE）；
* 损失系数 `auxOppCoef`（默认 0 = 不建这个头、不改任何路径）；
* **推理零成本**（头只在训练时用），所以它对棋力的作用只能来自"特征被这个任务塑形"；
* 形状/参数计数进权重文件的指纹 ⇒ 开了它就不能与旧权重互载（与其它结构开关同规矩）。

### 2.4 S4 · 统一训练流程（计划）

一套脚本把三段串起来，**每段结束都落 checkpoint + 读数**：

```
SFT 预热 (软目标, 50 轮)                       ← 已有：sft_ab5_soft_100_rounds_2026_12.ps1 的框架
  ↓  (可选) AWR 预热: CHESS_PPO_AWR_BETA=β 的加权监督
RL 自我对弈 (vs mcts-800 → vs ab-1..4 → 混合, 各 50 轮, rollout 64 手)
  ↓  同一套奖励口径 (drawDense/fanBack 全段一致, 不许混)
辅助任务混入 (auxOppCoef > 0, 与上面两段同时开)
```

验收：每段一张"vs mcts-800 / vs ab-2 / vs ab-4(等时与等模拟) + 材料差 + t 值"的表。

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

### S3（计划）· S4（计划）
* S3 验收：新头建/不建两种构型的参数计数与梯度（"不开=不改任何路径"必须可断言）；
  开了之后**等时**对局读数（对手 mcts-800 / ab-2）。
* S4 验收：脚本跑通 + 每段 checkpoint；三条臂（老口径 / AWR / AWR+辅助）各一张读数表。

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
6. **辅助头改形状**：开了 `auxOppCoef` 就不能与旧权重互载（指纹保护会响亮失败，不会串权重）。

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
chinesechess\build\...\test_bc.exe                         → 断言 189 项, 失败 0 项
chinesechess\build\...\test_reward_diag.exe --games=1 ...  → 27 项检查, 0 项失败
chinesechess\build\...\test_gui_seq_wiring.exe             → 断言 107 条, 失败 0 条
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
