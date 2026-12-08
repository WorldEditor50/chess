# PPO 在线路径的"越训越差"：定位、A/B 驱动与回报加权（2026-12）

> 用户口径：**"经过多次优化 PPO + MLP agent 似乎误差变大、胜率变低，修复问题"**。
>
> 本文是这一轮的**唯一台账**：先把它变成一个**可复现的读数**（新工具 `probe_online_ab`，
> 补的是 `chinesechess/docs/ppo_optimization_2026_09.md` §5 点名的工具空缺），再按读数改代码。
> 凡读数都写明起点权重、协议与命令；凡"没测出来"的照实写。
>
> 相关：`chinesechess/docs/ppo_optimization_2026_09.md` §5（缺陷的原始定位）·
> `chinesechess/docs/optimization_master_plan_2026_11.md` B2（优化器逐坐标归一 ⇒ 步长恒等于 lr）·
> `chinesechess/docs/optimization_master_plan_2026_11.md` §5 评估铁律（≥100 局 / 3 seeds 才写结论）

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
| 在线路径的策略目标是**被采样那一步的 one-hot**，advantage 恒等于 1 | `src/ppomcts_agent.cpp` 的 `exploreAndTrain`（`onTrans` 里 synthetic one-hot）；`chinesechess/docs/ppo_optimization_2026_09.md` §5 |
| 优化器是 **RMSProp 逐坐标归一 + `clipGrad` 逐张量单位化** ⇒ 每步位移恒等于 `~lr`，与梯度大小无关 | `src/rl/optimize.h:133-145`；`chinesechess/docs/optimization_master_plan_2026_11.md` B2 |
| 于是"每手一次更新" = 每手把**全部**参数推一次固定尺寸的步子 | 本文的读数（§3） |

而 one-hot 目标的期望梯度是 **0**（因为目标就是它自己的采样分布）：在合法集口径下
逐项抵消，在全量 8100 口径下剩一条与回报无关的常力 `−(1−Z)·π_legal`。**梯度里没有
"哪一手更好"的方向，只有噪声；而优化器把噪声放大成满幅步子。**

⇒ 训练得越多，权重里塞进去的随机游走噪声越多。表现就是三件事同时发生：
损失曲线不降（critic 在拟合一个自己也在漂移的策略）、V 塌平成常数、对局里越下越弱。

---

## 2. 补上的工具：`probe_online_ab`（A/B 驱动）

`chinesechess/docs/ppo_optimization_2026_09.md` §5 原话："改它需要新的对照协议 …GUI 每条手都会走这条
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
   `chinesechess/docs/heads_policy_value_regret_2026_12.md` §3.1）。
3. **C 臂保住 critic、没保住材料**：V 标准差基本不动（0.0225 vs 起点 0.0220），材料差
   仍略负 ⇒ 它解决的是"塌平"，不是"变弱"。**两项不是同一件事**，所以要分开当旋钮。

### 3.3 更新的次数为什么不一致（101 vs 201）

两臂的**棋**不同 ⇒ 局数虽然都是 4，手数不同（A 的局更早分出胜负）。这不是仪器问题，
而是 A/B 的固有性质：**评估必须在同一批起点/开局/协议下做**（§3.2 就是）。

### 3.4 换成界面同口径（偏置均衡开）再测一遍 —— 结论不变，材料差的符号更清楚

§3.2 那批读数是**偏置均衡关**（类默认）跑出来的。把界面 `applyPpoBalance` 那一套
（`--lossfree-bias=1`，现在是工具默认）打开、其余不变再跑一次：

| 臂 | 胜/和/负 | 得分率 | 终局材料差 | 先验 top-1（起点 0.2657） | V 标准差（起点 0.0220） |
|---|---|---|---|---|---|
| A_off | 1 / 14 / 1 | 50.0% | −0.01 ± 0.26 | 0.3070 | **0.0076** |
| B_adv | 0 / 15 / 1 | 46.9% | **+0.47 ± 0.23** | 0.1271 | 0.0247 |
| C_accum8 | 0 / 11 / 5 | **34.4%** | +0.06 ± 0.24 | 0.1843 | 0.0286 |

⇒ 两套口径下 **B 臂的材料差都是 +0.47 且区间不含 0**（这是本文最稳的一条读数）；
A 臂在两种口径下都掉 V（0.0043 / 0.0076），C 臂在两种口径下都守住 V（≈0.027）但
**在 mlp 上把得分率压到 34.4%（5 负）** ⇒ C 不作为界面默认。

---

## 4. 改了什么（代码）

| 位置 | 改动 | 默认 |
|---|---|---|
| `src/rl/ppo.h` | 新增 `advantagePolicy`（回报加权开关）+ `advPolicySteps/MeanAbsWeight` 读数；`onlineAccumMoves`（每 K 手更新一次）+ `onlineAccumPending/Applies` 读数；`accumulateGrad` 增加 `policyWeight` 参数 | 关 / 1 ⇒ **逐位同改动前** |
| `src/rl/ppo.cpp` | `accumulateGrad` 只把**策略项**的梯度按 `policyWeight` 缩放（`if (policyWeight != 1.0f)` 守卫，默认此分支不执行）；`learnSelfPlay` 在 `advantagePolicy` 下用**轨迹内均值中心化的折现回报**做每步权重（`w_t = G_t − mean(G)`）；新增 `applyNow` 参数让梯度可以只累积不更新 | 同上 |
| `src/ppomcts_agent.cpp` | `exploreAndTrain` 按 `onlineAccumMoves` 决定这一手是否 `applyGradients`；只有真的更新了才 `learnSteps++`（损失曲线因此**每 K 手一个点**，不是丢点） | K=1 ⇒ 同改动前 |
| `src/chessboard_internal.hpp` | `PPO_ONLINE_ADVANTAGE = true` / `PPO_ONLINE_ACCUM = 1`，在 `applyPpoBalance` 里接线（与 `PPO_MOE_LOSSFREE` 同一条纪律：类默认不变，界面这一层生效）；**回报加权只对 `Backbone::MlpExperts` 生效**（证据见 §9） | 界面：只有 MLP 支开 |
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

---

## 8. 扩展排查：**seq Transformer 骨干**（`AGENT_PPOMCTS`，`weights/ppomcts_seq_agent.dat`）

用户口径："再排查 PPO + seqtransformer agent 是否存在误差变大的问题"。同一个类、
同一条在线路径，只换骨干（`--backbone=seq --pos=2d`；seq 权重的 `POS2D` 标记必须匹配，
否则被参数量指纹拒绝）。

### 8.1 口径（两套配置都测了，别把两套的数混着读）

工具这一轮起有两处与界面**对齐**的修正（否则读数不是同一条路径）：

* `--backbone=seq --pos=2d`（seq 权重的 `POS2D` 标记必须匹配，否则被参数量指纹拒绝）；
* **MoE 无辅助损失偏置均衡默认开**（`--lossfree-bias=1`，rate=0.01）—— 界面
  `applyPpoBalance` 就是带着它训练的；旧读数（偏置关）用 `--lossfree-bias=0` 复现。

训练口径：3 局 GUI 口径在线训练/臂（rollout=16、每步 32 模拟、≤40 ply、开局 4 步）；
评估：对**自身起点**做 16 局配对（每步 64 模拟）、seed=777。起点 = `weights/ppomcts_seq_agent.dat`。

### 8.2 读数 A：GUI 同口径（偏置均衡开）

| 臂 | 胜/和/负 | 得分率 | 终局材料差 | 先验 top-1（起点 0.2453） | V 标准差（起点 0.0196） |
|---|---|---|---|---|---|
| A_off | 0 / 16 / 0 | 50.0% | **−0.08 ± 0.05** | 0.1941 | **0.0024** |
| B_adv | 1 / 13 / 2 | 46.9% | **+0.19 ± 0.12** | 0.0951 | 0.0050 |
| C_accum8 | 0 / 16 / 0 | 50.0% | −0.01 ± 0.15 | 0.0684 | **0.0272** |

### 8.3 读数 B：**独立工具**确认"价值头塌平"（`bench_value_rank`）

上面的 V 标准差是 `probe_online_ab` 自己量的（12 个局面）。换一个工具、换 40 个局面
（随机开局 6 步、每步 64 模拟）复核：

| 权重 | V(s) 均值 | **V(s) 标准差** | ρ(A0,Q) | top-1 |
|---|---|---|---|---|
| 起点 `ppomcts_seq_agent.dat` | −0.0534 | **0.0315** | +0.459 | 52.5% |
| A_off（在线训练 ≈32 手之后） | −0.0116 | **0.0036**（塌到 1/8.7） | +0.399 | 37.5% |

⇒ **两个工具、两批局面给出同一个结论**：seq 的价值头在几十手在线训练内被压成接近常数，
同时它与搜索排序的秩相关从 0.459 掉到 0.399、top-1 从 52.5% 掉到 37.5%。
命令：

```bat
bench_value_rank --positions=40 --sims=64 --backbone=seq --pos=2d --load=weights/ppomcts_seq_agent.dat
bench_value_rank --positions=40 --sims=64 --backbone=seq --pos=2d --load=weights/_temp_online_ab_A_off
```

### 8.4 读数 C：偏置均衡**关**（类默认；旧读数）—— 结论会翻一半

| 臂 | 胜/和/负 | 得分率 | 终局材料差 | 先验 top-1 | V 标准差 |
|---|---|---|---|---|---|
| A_off | 0 / 15 / 1 | 46.9% | +0.07 ± 0.13 | 0.0931 | 0.0223 |
| B_adv | 1 / 13 / 2 | 46.9% | −0.13 ± 0.13 | 0.1189 | 0.0270 |
| C_accum8 | 0 / 14 / 2 | 43.8% | −0.13 ± 0.09 | 0.0948 | 0.0175 |

**必须写下来的差别**：偏置关时 A 臂的 V 标准差看起来"没塌"（0.0223），材料差还转正；
偏置开时 A 臂塌到 0.0024、材料差转负。⇒ **两份权重的"同一份起点"其实不是同一套训练
口径**，所以 §8.4 的数只能当"另一套配置"，不能与 §8.2 混着比较；也正因如此，seq 上的
"哪个臂更好"在两种配置下**符号会翻**（B 从 −0.13 变成 +0.19），只能记 **inconclusive**。

### 8.5 后台训练路径（`train_ppo --backbone=seq --pos=2d`，同一权重、同一 seed）

同一份起点、同一 seed 下只改局数（`games` = 1/2/4/8/16 是同一序列的前缀，
所以它们**同起点可比**；配置 = 偏置开 + 池容量对齐 + 复用封顶，与界面后台训练同口径）：

| 局数 | value MSE | \|target\| 均值 | \|V\| 均值 | \|V\|/\|target\| | clip 坐标 |
|---|---|---|---|---|---|
| 1 | 0.0210 | 0.1315 | 0.0546 | 0.42 | 0.0% |
| 2 | 0.3081 | 0.2355 | 0.1733 | 0.74 | 18.2% |
| 4 | 0.0901 | 0.2295 | 0.1453 | 0.63 | 26.2% |
| 8 | 0.0606 | 0.2095 | 0.1070 | 0.51 | 28.8% |
| 16 | 0.0672 | 0.2000 | 0.0902 | 0.45 | 27.7% |

**这条路径没有"误差单调变大"**：MSE 在 0.02~0.31 之间振荡（上报的是**最后一批**的批平均，
所以会随"最后一局吃了什么"跳），`|V|/|target|` 从 0.74 回落到 0.45 —— 与 mlp 的 0.43
同一档，都是"critic 还没到目标的量级"，不是"发散"。

**但两条新读数值得记下**：

1. **首步过冲**：`games=1` 那一步把固定探针局面的 V 从 **−0.1486 推到 +0.8972**
   （|dV| = **1.05**，一步就超过 V 的量程）—— RMSProp 的冷启动（`v` 从 0 起 ⇒ 首步
   ≈ 3.16·lr/坐标）叠上"每局只有一次更新"。第 2 局起回落到 +0.24 → +0.17 → +0.20，
   即在目标量级附近振荡，但**第一轮就把那份权重带到了另一个值域**。
2. **信任域在 seq 上裁得更狠**：clip 坐标 **28.8%**（mlp 同协议 8.6%）⇒ 后台训练
   每局只有一次更新、而 `oldProb` 是采集时存的，seq 的一次更新让 ρ 更容易跑出 1±0.2。
   这条与本文的"方向"问题正交，属于 §5 明确**没做**的那一项（D3 年龄加权 / D5 刷新）。

### 8.6 结论（对"seq 有没有误差变大的问题"）

- **价值层面：有。** 在线路径把 seq 的价值头压成接近常数（独立工具：V 标准差
  0.0315 → 0.0036；ρ 0.459 → 0.399；top-1 52.5% → 37.5%）。这与 mlp 是**同一条**
  失败模式（那边 4 局就塌到原来的 1/5）。
- **策略层面：也有（但方向不稳）。** 先验 top-1 在两种配置下都掉（0.245 → 0.09~0.19）；
  三臂对自己的起点都是 43.8%~50%（16 局/臂 ⇒ **inconclusive**，区间跨 50%）。
- **后台训练路径：没有。** 没有 MSE 单调增长；只有一次性首步过冲（|dV|=1.05）与
  28% 的信任域裁剪 —— 后者属于台账里明写"没做"的 D3/D5，不在本文的"方向"范围内。
- **修法在 seq 上未定论**：GUI 同口径下 `B_adv` 的材料差是正的（+0.19 ± 0.12），但偏置
  关掉就翻成 −0.13 ⇒ 不能写"回报加权修好了 seq"；`C_accum8` 两套配置都守住了 V
  （0.027~0.029），却在 mlp 上把得分率压到 34.4%（5 负）⇒ **不启用**。
  §4 的界面口径 `PPO_ONLINE_ADVANTAGE=true` 因此只在 mlp 上算"验证过"，在 seq 上是
  "未测出差异"，要写结论仍需 ≥100 局 × 3 seeds。

复现：

```bat
:: 在线路径（seq 权重必须 --pos=2d；默认已带 --lossfree-bias=1，与界面同口径）
probe_online_ab --games=3 --sims=32 --rollout=16 --plies=40 --eval-games=8 --eval-sims=64 ^
    --accum=8 --backbone=seq --pos=2d --load=weights/ppomcts_seq_agent.dat --csv=online_ab_seq.csv

:: 偏置关的旧读数（§8.4）
probe_online_ab ... --lossfree-bias=0 ...

:: 独立复核价值头塌平（§8.3）
bench_value_rank --positions=40 --sims=64 --backbone=seq --pos=2d --load=weights/ppomcts_seq_agent.dat
bench_value_rank --positions=40 --sims=64 --backbone=seq --pos=2d --load=weights/_temp_online_ab_A_off

:: 后台路径的"局数前缀"读数（同起点/同 seed，只改 --games）
train_ppo --games=1  --sims=100 --moves=40 --opening=4 --backbone=seq --pos=2d ^
    --load=weights/ppomcts_seq_agent.dat --seed=777 --lossfree-bias=1 --pool-auto=1 --reuse-cap=8
:: 依次把 --games 换成 2 / 4 / 8 / 16
```

---

## 9. 其他 PPO 骨干的排查表（"再排查其他 agent"）

同一个类、同一条在线路径，只换 backbone（工具已支持
`--backbone=mlp|tb|seq|seq-plain|seq-mlp|tok-moe|tok-moe-shared|seq-loop`，位置编码/循环深度/
共享 trunk 的 hier+think 头按 `kPpoVariants` 那张表给全）。**偏置均衡开（与界面同口径）。**

小预算四栏（`games=2`、rollout=16、搜索 16、≤40 ply、评估 8 局/臂、每步 32 模拟）——
**只够判大效应**，所以只读"塌没塌 / 材料差符号"：

| 骨干（权重前缀） | A_off: V 标准差的起点 → 训后 | A_off 材料差 | B_adv 材料差 | C_accum8 材料差 | 备注 |
|---|---|---|---|---|---|
| MLP（`ppomcts_mlp_agent.dat`） | 0.0220 → **0.0076** | −0.01 ± 0.26 | **+0.47 ± 0.23** | +0.06 ± 0.24 | 16 局/臂、200 模拟（§3.4）；两套口径下 B 都是 +0.47 |
| seq（`ppomcts_seq_agent.dat`） | 0.0196 → **0.0024** | −0.08 ± 0.05 | +0.19 ± 0.12 | −0.01 ± 0.15 | 16 局/臂、64 模拟（§8.2） |
| seq-plain（`ppomcts_seqplain_agent.dat`） | 0.0149 → **0.0000** | −0.02 ± 0.10 | −0.16 ± 0.24 | −0.04 ± 0.16 | 先验熵 0.958→0.669（top1 0.066→0.255：被打**尖**了） |
| seq-mlp（`ppomcts_seqmlp_agent.dat`） | 0.0392 → **0.0000** | +0.01 ± 0.15 | −0.06 ± 0.05 | −0.05 ± 0.05 | C 臂上报损失冲到 **2.07**（末值 0.75） |
| tok-moe（`ppomcts_tokmoe_agent.dat`） | 0.0446 → **0.0000** | **−0.62 ± 0.22** | −0.46 ± 0.22 | **+0.19 ± 0.11** | A 臂材料净亏最重；只有 C 转正 |
| seq-loop（`ppomcts_seqloop_agent.dat`，loopK=2） | 0.0940 → 0.0177 | −0.11 ± 0.10 | −0.19 ± 0.14 | +0.00 ± 0.18 | **C 把 V 标准差推到 0.348（发散）** |
| tok-moe-shared | —（**盘上没有权重文件**） | — | — | — | `weights/ppomcts_tokmoe_shared_agent.dat_*` 不存在 ⇒ 界面里这支也是空网，测不了 |
| conv（`AGENT_PPOMCTS_CONV`） | 未测 | — | — | — | 它是**独立类** `PPOMCTSConvAgent`，本工具构造的是 `PPOMCTSAgent` ⇒ 工具缺口 |
| TB（`ppomcts_agent.dat`） | 未测 | — | — | — | 已不是界面 agent（`PPOMCTS_BACKBONE=SeqExperts`），单次前向 3.6 ms，探针成本高 |

**四条结论**：

1. **"价值头塌平"这条在每一个测过的 PPO 骨干上都成立**（起点 0.015~0.094 → 0.000~0.018），
   与骨干结构无关 —— 它是**在线路径**的性质（每手一次固定幅度更新 × 自采样 one-hot 目标），
   不是某个网络的容量/结构问题。其中 seq 家族三支的塌最彻底（→ 0.0000，即 V 在探针
   局面集上**变成同一个数**）。
2. **下游强度损伤是骨干相关的**：材料差在 mlp（−0.01）、seq（−0.08）、seq-plain（−0.02）
   上是噪声量级；**tok-moe 明显为负（−0.62 ± 0.22）**；seq-loop 略负。⇒ 不能把"mlp 的
   结论"平移到其它骨干。
3. **没有任何单一开关救所有骨干**：B（回报加权）只在 mlp 上有两套口径一致的 +0.47；
   tok-moe 唯一转正的是 C（+0.19），而 C 在 mlp 上把得分率压到 34.4%、在 seq-loop 上把
   V 推到 0.348。⇒ **界面口径按骨干分别取**：`PPO_ONLINE_ADVANTAGE` 只对
   `Backbone::MlpExperts` 打开（其余保持类默认），`PPO_ONLINE_ACCUM` 全部保持 1。
4. **下一轮该做的是"把 target 换掉"而不是"再调开关"**：这三条修法（回报加权 / 步数 /
   它们的组合）都在动"同一份退化目标"的边界；真正的止损点是把在线路径的策略目标换成
   搜索分布（`learnFromSearchStep` 那条 π_MCTS + 信任域的路径，SAC 已用），也就是
   `chinesechess/docs/ppo_optimization_2026_09.md` §5 说的"P4 的 PPO 版"。本轮的读数为它提供了
   准入条件：**V 塌平在所有骨干上复现**，改完必须让 V 标准差在同样 2~3 局内不再塌。

复现（每个骨干一行；`seq-loop` 用默认 `--loop-k=2`）：

```bat
probe_online_ab --games=2 --sims=16 --rollout=16 --plies=40 --eval-games=4 --eval-sims=32 ^
    --accum=8 --backbone=<mlp|seq|seq-plain|seq-mlp|tok-moe|seq-loop> --pos=2d ^
    --load=weights/<前缀>.dat
```


