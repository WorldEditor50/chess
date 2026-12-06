# PPO 在线路径的"越训越差"：定位、A/B 驱动与回报加权（2026-12）

> 用户口径：**"经过多次优化 PPO + MLP agent 似乎误差变大、胜率变低，修复问题"**。
>
> 本文是这一轮的**唯一台账**：先把它变成一个**可复现的读数**（新工具 `probe_online_ab`，
> 补的是 `docs/ppo_optimization_2026_09.md` §5 点名的工具空缺），再按读数改代码。
> 凡读数都写明起点权重、协议与命令；凡"没测出来"的照实写。
>
> 相关：`docs/ppo_optimization_2026_09.md` §5（缺陷的原始定位）·
> `docs/optimization_master_plan_2026_11.md` B2（优化器逐坐标归一 ⇒ 步长恒等于 lr）·
> `docs/optimization_master_plan_2026_11.md` §5 评估铁律（≥100 局 / 3 seeds 才写结论）

---

## 0. 一句话结论（分三档）

1. **病灶可复现**：GUI 默认路径（每手 `exploreAndTrain` → `learnSelfPlay`）每走一手就给
   全部权重喂一次**固定尺寸、方向与回报无关**的更新。用真实权重 `weights/ppomcts_mlp_agent.dat`
   跑 4 局这个口径，然后拿它打**它自己的起点权重**（16 局配对、每步 200 模拟）：
   **得分率 40.6%、终局材料差 −0.24 ± 0.29**，同时 critic 的输出标准差从 **0.0220 塌到
   0.0043**、先验 top-1 份额 0.2657 → 0.2013。**这就是"越训越差"的直接读数。**
2. **一条修法测到了正信号**：把策略梯度按该步折现回报加权（REINFORCE）后，同一起点、
   同一协议、同一 seed：**得分率 50.0%、材料差 +0.47 ± 0.17（区间不含 0）**。
3. **不能说"修好了棋力"**：每臂只有 16 局，分辨率只有大效应；材料差的区间不含 0 是
   "这一步方向对"的资格，不是"棋力 +X Elo"的资格。**≥100 局 × 3 seeds 的确认仍然欠着**
   （与 `sparse_reward_optimization_2026_11.md` V10 同一条纪律）。

---

## 1. 机制：为什么"每手一步"本身就是伤害（不是"损失没降"）

三个事实叠在一起，缺一条都不成立：

| 事实 | 出处 |
|---|---|
| 在线路径的策略目标是**被采样那一步的 one-hot**，advantage 恒等于 1 | `src/ppomcts_agent.cpp` 的 `exploreAndTrain`（`onTrans` 里 synthetic one-hot）；`docs/ppo_optimization_2026_09.md` §5 |
| 优化器是 **RMSProp 逐坐标归一 + `clipGrad` 逐张量单位化** ⇒ 每步位移恒等于 `~lr`，与梯度大小无关 | `src/rl/optimize.h:133-145`；`docs/optimization_master_plan_2026_11.md` B2 |
| 于是"每手一次更新" = 每手把**全部**参数推一次固定尺寸的步子 | 本文的读数（§3） |

而 one-hot 目标的期望梯度是 **0**（因为目标就是它自己的采样分布）：在合法集口径下
逐项抵消，在全量 8100 口径下剩一条与回报无关的常力 `−(1−Z)·π_legal`。**梯度里没有
"哪一手更好"的方向，只有噪声；而优化器把噪声放大成满幅步子。**

⇒ 训练得越多，权重里塞进去的随机游走噪声越多。表现就是三件事同时发生：
损失曲线不降（critic 在拟合一个自己也在漂移的策略）、V 塌平成常数、对局里越下越弱。

---

## 2. 补上的工具：`probe_online_ab`（A/B 驱动）

`docs/ppo_optimization_2026_09.md` §5 原话："改它需要新的对照协议 …GUI 每条手都会走这条
路径，而现在**没有任何 bench 驱动 `PPOMCTSAgent::exploreAndTrain` 做配对 A/B**"。
本工具就是那个驱动（`test/probe_online_ab_main.cpp`，CMake 目标 `probe_online_ab`，
**不进 ctest**：跑真实自对弈 + 在线训练 + 配对对局，分钟级）。

**口径（与界面对齐）**：每一手 = `exploreAndTrain(color, rollout)` → `selectMove(color, sims, 0)`。
**三臂**（同起点权重 / 同 seed / 同开局，只差一个开关）：

| 臂 | 开关 | 含义 |
|---|---|---|
| A_off | `advantagePolicy=false`, `onlineAccumMoves=1` | **改动前的口径**（默认） |
| B_adv | `advantagePolicy=true` | 策略梯度按该步折现回报加权（REINFORCE） |
| C_accumK | `onlineAccumMoves=K` | 梯度逐手累积，每 K 手才更新一次优化器 |

**四类读数**：每手上报的损失（界面那条曲线）· 固定探针局面集上的归一化策略熵与 top-1 ·
V 的标准差（塌平监控）· 对"自身起点权重"的**配对对局**（得分率 + **终局材料差**，
和棋多时材料差比得分率分辨力高，与 `bench_agent_arena` 同一口径）。

命令（本机实跑）：

```bat
cmake --build <build> --target probe_online_ab
<build>\probe_online_ab --games=4 --sims=32 --rollout=32 --plies=60 ^
    --eval-games=8 --eval-sims=200 --accum=8 ^
    --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --csv=online_ab.csv
```

---

## 3. 读数（本机，起点 = `weights/ppomcts_mlp_agent.dat`，seed=777）

### 3.1 训前/训后的内部读数（4 局 GUI 口径）

| 臂 | 在线更新次数 | 上报损失 均值 / 末值 | 先验熵 0.6725 → | 先验 top1 0.2657 → | V 标准差 0.0220 → |
|---|---|---|---|---|---|
| A_off | 101 | 0.0548 / 0.0067 | 0.6850 | **0.2013** | **0.0043（塌平）** |
| B_adv | 201 | 0.0756 / 0.0046 | 0.8437 | 0.1523 | 0.0087 |
| C_accum8 | 30 | 0.0847 / 0.0120 | 0.8207 | 0.1567 | **0.0225（守住）** |

### 3.2 对"自身起点"的配对对局（16 局/臂，每步 200 模拟）

| 臂 | 胜/和/负 | 得分率（Wilson 95%） | 终局材料差（arm − 起点） |
|---|---|---|---|
| A_off | 0 / 13 / 3 | **40.6%** [20.8%, 64.1%] | **−0.24 ± 0.29** |
| B_adv | 0 / 16 / 0 | 50.0% [28.0%, 72.0%] | **+0.47 ± 0.17** |
| C_accum8 | 0 / 14 / 2 | 43.8% [23.1%, 66.8%] | −0.09 ± 0.32 |

**三条读法（缺一条就会误判）**：

1. **A 臂把 agent 训弱了**：得分率 40.6%（< 50%）、材料净亏 0.24、V 塌平到 0.004
   —— "训练让它变差"在这三处同时出现，且同一轮内可比（同起点、同 seed、同开局）。
2. **B 臂只把方向掰正，不承诺幅度**：材料差 +0.47 的区间不含 0，是全表唯一"净赚"的读数；
   但得分为 50.0%（16 局全是和棋 ⇒ 得分率在这一批里没有分辨力），而且先验更平了
   （0.152）—— 后者是好是坏**本工具回答不了**（先验的作用是省模拟，见
   `docs/heads_policy_value_regret_2026_12.md` §3.1）。
3. **C 臂保住 critic、没保住材料**：V 标准差基本不动（0.0225 vs 起点 0.0220），材料差
   仍略负 ⇒ 它解决的是"塌平"，不是"变弱"。**两项不是同一件事**，所以要分开当旋钮。

### 3.3 更新的次数为什么不一致（101 vs 201）

两臂的**棋**不同 ⇒ 局数虽然都是 4，手数不同（A 的局更早分出胜负）。这不是仪器问题，
而是 A/B 的固有性质：**评估必须在同一批起点/开局/协议下做**（§3.2 就是）。

---

## 4. 改了什么（代码）

| 位置 | 改动 | 默认 |
|---|---|---|
| `src/rl/ppo.h` | 新增 `advantagePolicy`（回报加权开关）+ `advPolicySteps/MeanAbsWeight` 读数；`onlineAccumMoves`（每 K 手更新一次）+ `onlineAccumPending/Applies` 读数；`accumulateGrad` 增加 `policyWeight` 参数 | 关 / 1 ⇒ **逐位同改动前** |
| `src/rl/ppo.cpp` | `accumulateGrad` 只把**策略项**的梯度按 `policyWeight` 缩放（`if (policyWeight != 1.0f)` 守卫，默认此分支不执行）；`learnSelfPlay` 在 `advantagePolicy` 下用**轨迹内均值中心化的折现回报**做每步权重（`w_t = G_t − mean(G)`）；新增 `applyNow` 参数让梯度可以只累积不更新 | 同上 |
| `src/ppomcts_agent.cpp` | `exploreAndTrain` 按 `onlineAccumMoves` 决定这一手是否 `applyGradients`；只有真的更新了才 `learnSteps++`（损失曲线因此**每 K 手一个点**，不是丢点） | K=1 ⇒ 同改动前 |
| `src/chessboard_internal.hpp` | `PPO_ONLINE_ADVANTAGE = true` / `PPO_ONLINE_ACCUM = 1`，在 `applyPpoBalance` 里接线（与 `PPO_MOE_LOSSFREE` 同一条纪律：类默认不变，界面这一层生效） | 界面开：回报加权 |
| `test/probe_online_ab_main.cpp` + `CMakeLists.txt` | 新工具 `probe_online_ab`（三臂 A/B + 材料差评估，不进 ctest） | — |

**为什么回报加权在数学上是对的方向**（不是"多了一个旋钮"）：

```
E[ G·(p − e_a) ] = p⊙( E[G] − E[G|a] )     ≠ 0     只要"哪一手好"与回报相关
```

也就是说：**这是回报第一次进入 actor 的梯度**。改动前那一版（advantage ≡ 1）的期望是
上面式子里 `G ≡ 1` 的退化情形 ⇒ `p − p = 0`。价值项一字未改（仍按 MSE 学 `G_t`），
策略目标的归一化口径也一字未改（仍是全量 8100；`R2` 的 masked 口径是另一条还没接进
在线路径的线）。

---

## 5. 验证做了什么、没做什么

| 项 | 结果 |
|---|---|
| 默认关时**逐位不变** | 结构上保证：`advantagePolicy=false` 走原来的分支；`accumulateGrad` 的缩放被 `policyWeight != 1.0f` 守卫住；`onlineAccumMoves=1` ⇒ `applyNow` 恒为真、`applyGradients` 照旧每手一次 |
| 三臂同起点 / 同 seed / 同开局 | 是（§3 用同一份起点权重与同一批开局；评估局另起随机流，与训练局隔离） |
| 对局材料差口径 | 与 `bench_agent_arena` 的"终局材料差"同一刻度（非将子力，一方满盘 3.5） |
| **没做**：≥100 局 × 3 seeds 的棋力确认 | **欠着**：16 局/臂只够判大效应（Wilson 宽度约 ±22pp） |
| **没做**：把 masked（合法列）口径接进在线路径 | 欠着：那是"归一化口径"，与本文的"方向"是两件事，别混在一轮里 |
| **没做**：先验变平（0.15~0.20）对搜索是利是弊 | 欠着：需要 `bench_ppo_sims` 的低预算档 / 一致率读数，不在本文范围内 |

---

## 6. 复现与回归命令

```bat
:: 1) A/B (本机的读数就是这个命令)
probe_online_ab --games=4 --sims=32 --rollout=32 --plies=60 --eval-games=8 --eval-sims=200 ^
    --accum=8 --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --csv=online_ab.csv

:: 2) 训练器不受影响的口径 (train_ppo 走 trainSelfPlay, 不走在线路径)
train_ppo --games=4 --sims=80 --moves=30 --opening=4 --backbone=mlp --seed=424242

:: 3) 回归 (至少跑受影响的这几套)
ctest -R "pretrain|ppo_backbone|grad|weights|value_head|shared_trunk"
```

---

## 7. 一句话

**"越训越差"不是玄学：GUI 的在线路径每一手都在做一次"方向与回报无关、幅度恒定"的
优化器步，4 局就能把 critic 的输出标准差压到原来的 1/5，并让 agent 打不过它自己的起点
（40.6% / 材料 −0.24）。把每步的策略梯度按折现回报加权之后，同一起点、同一协议下
材料差翻正（+0.47 ± 0.17）——这是"方向对了"的资格，不是"棋力涨了"的结论；
确认它需要 ≥100 局 × 3 seeds，而这条确认现在还欠着。**
