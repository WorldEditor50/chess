# 把"真 PPO"与"监督蒸馏"分开实现（2026-12）

> 用户口径：**"将真正的 ppo 实现与当前监督蒸馏实现分开实现，可以增加一个监督蒸馏 agent"**。
>
> 依据是 `chinesechess/docs/selfplay_stall_2026_12.md` §1 的机制审计：现在被叫作 PPO 的东西，
> 在自对弈路径上**策略项是对搜索访问分布的监督交叉熵**（`dL/dz = p − t`，无 GAE / 无优势 /
> 回报从不进 actor 梯度），裁剪用的"优势"是 `A_a = t_a − p_old,a` 这个监督残差。
> 本文按 AGENTS.md **规则 10** 写：测绘 → 落点与契约 → 分阶段计划与验收 → 风险与待决策点。

---

## 1. 现状测绘（实测，不写印象）

| 项 | 读数 |
|---|---|
| `src/rl/ppo.cpp` / `ppo.h` | **3965** / **2545** 行 |
| 算 `dL/dlogit` 的地方 | **2 处**：`policyDlogit`（扁平口径，`ppo.cpp:2038`）、`sharedTrunk_->hierGradients`（分层口径，`shared_trunk.hpp`） |
| 策略梯度入口 | `accumulateGradSparse`（`ppo.cpp:2123`，R2 合法列口径）+ `accumulateGrad`（稠密对照臂） |
| `RL::Step`（自对弈轨迹元素，`rl_basic.h:45`） | 4 个字段：`state` / `action`(8100 维**目标分布**) / `reward` / `potential` —— **没有"实际走了哪一手"** |
| `ReplaySample`（回放池元素，`ppo.h:1055`） | 有 `actionIdx/actionProb`（访问分布）、`legalIdx`、`oldProb`、`valueTarget`… —— **没有 `sampledAction`、没有 `advantage`** |
| 轨迹写入点 | **4 处**自对弈（`ppomcts_agent.cpp:5494 / 5545 / 5857 / 5883`）+ 1 处在线 `learnSelfPlay`（`6038`，one-hot 目标） |
| 已存在的正确公式（可复用） | `rlcore/src/alg/selfplay.cpp:76-102` `ppoPolicyGrad`（**稠密**口径，被 `test_rlcore_alg` 用数值差分钉住）+ `:107-124` `computeAdvantagesGae` |
| 界面 agent 数 | `AgentType` 里 PPO 系 **14** 支（全部经 `PPOMCTSAgent` → `RL::PPO`）⇒ 它们**全都是监督蒸馏** |
| 新增一个**界面** agent 的成本 | `agent_strength_eval_2026_12.md` §14.2 的接线清单 **18 处**（枚举 / 工厂 / 元信息 / profile / 权重表 / 自检 / GUI 菜单 / 回归断言…） |

**结论（测绘的直接后果）**：

1. **"真 PPO"现在根本算不出来** —— 不是"没接上"，是**数据不在**：PPO 的比率 ρ 只对
   "**实际走过的那一手** a" 有定义（`rho = p(a)/p_old(a)`），而轨迹与回放池里都**没有记 a**。
   所以第一件事是**补数据**（`sampledAction`），而不是改损失。
2. **监督蒸馏那部分不该被删** —— 它是当前唯一"训练 = 变强"的配置（`--leaf-protocol=prod`，
   +8.7pp），而且**棋力读数全都挂在它上面**。它要有自己的名字与开关。
3. **不要为了命名去动界面**：界面那 14 支的读数是要用来对照的，改它们的名字/类型会让历史
   读数失去引用。**先把"策略目标"这一层分开**（算法层的两个实现 + 训练器一个开关），
   界面 agent 的改名/新增留成待决策点（§4 D2）。

---

## 2. 落点与契约

### 2.1 两个实现 = 两个类/函数，一个语义一份代码（规则 9）

| 实现 | 位置 | 语义 |
|---|---|---|
| **`DistillObjective`**（监督蒸馏，现役） | 就是今天的 `RL::PPO::policyDlogit`（**一行不改**，只是被显式命名） | `dL/dz = p − t`（`t` = 搜索访问分布）；可选的老式"信任域闸门"（`A = t − p_old` 的 ρ 裁剪）保持原样 |
| **`ClippedPPOObjective`**（真 PPO） | **新增**：`rlcore/src/loss/policy_objective.h` 的 `RL::ppoPolicyGradSparse`（**稀疏**合法列口径），语义 = `rlcore` 既有的稠密版 `ppoPolicyGrad` | `rho = p(a)/p_old(a)`；`A_t = GAE`；`dL/dz_i = −ρ·A·(δ_{i,a} − p_i)`，裁剪生效时**该样本梯度为 0** |

* **只有一份语义**：稀疏版与稠密版**同语义、不同布局**（我们的合法列 ~40 项 vs rlcore/国际象棋
  的 4096 稠密）。防漂移的方式是**测试**：在合成样本上把稀疏版展开成稠密，与
  `RL::ppoPolicyGrad` 的输出**逐位比**（`test_policy_objective`）。
* **GAE 也在 `RL::PPO` 里新增一个公共纯函数** `gaeAdvantages(...)`，口径与既有的
  `discountedReturns` / `lambdaReturns` **同一套符号约定**（视角逐手翻转 ⇒ 下一步取负）：
  ```
  δ_t = r_t − γ·V(s_{t+1}) − V(s_t)          (t < N−1；末步用 r_{N−1} + γ·finalOutcome)
  A_t = δ_t − γ·λ·A_{t+1}                    (A_N = 0)
  ```
  （λ=0 ⇒ 一步 TD 误差；V≡0 且 λ=1 ⇒ 退化成 `discountedReturns`，这两条都进测试。）

### 2.2 数据契约（新增字段，默认值 = 老口径）

| 结构 | 新字段 | 默认 | 作用 |
|---|---|---|---|
| `RL::Step`（`rl_basic.h`） | `int sampledAction = -1` | −1 | 这一手**实际走了哪个动作**（PPO 的 ρ 要用） |
| `ReplaySample`（`ppo.h`） | `int sampledAction = -1`、`float advantage = 0.0f` | −1 / 0 | 同上 + 该步的优势 A_t |
| `RL::PPO` | `enum class PolicyObjective { Distill, ClippedPpo }`、`policyObjective`（默认 `Distill`） | Distill | **默认逐位不变** |
| `RL::PPO` | `ppoGaeLambda = 0.95f`、`ppoAdvNormalize = true` | 只用在新口径 | GAE 的 λ；局内标准化（scale-free） |
| 读数 | `ppoObjectiveSteps() / ppoClippedActions() / ppoAdvAbsMean()` | 0 | "PPO 路径真的走了多少步、多少步被裁、|A| 多大" |

### 2.3 冻结的边界（以防静默退化）

* `policyObjective == ClippedPpo` 且**样本没有 `sampledAction`** ⇒ **不计梯度并计数**
  （`ppoMissingAction_`）—— 不能拿访问分布的 argmax 顶替（那是另一件事，会静默改变语义）。
* `policyObjective == ClippedPpo` 且**分层口径**（`sharedTrunk_->hierEnabled()`）⇒ **拒绝并打印**
  （分层是"from头 × to头"的两级 softmax，ρ 定义在哪一级还没定义 —— 拒绝比猜好）。
* `policyObjective == ClippedPpo` 且**稀疏头不可用**（回退到稠密口径）⇒ 同样拒绝并计数。

---

## 3. 分阶段计划与验收

| 阶段 | 内容 | 验收（可复跑的读数） |
|---|---|---|
| **S1（本轮）** | rlcore 加 `ppoPolicyGradSparse`；`RL::PPO` 加 `PolicyObjective` + `gaeAdvantages` + 新字段；`accumulateGradSparse` 两个分支；轨迹/回放池补 `sampledAction` / `advantage`；`train_ppo --objective=distill\|ppo` + 横幅；新测试 `test_policy_objective` | ① 新测试全绿（含**有限差分**：解析 dlogit vs 数值差分 J，按规则 4 打印最坏点的自变量与两侧值）；② 稀疏版与 `RL::ppoPolicyGrad`（稠密）**逐位相同**；③ 裁剪生效时梯度恰为 0；④ **默认 `Distill` 下既有回归套件逐位不变**（`test_grad` / `test_bc` / `test_ppo_backbone` / `test_decision_channel`） |
| **S2** | 真实自对弈跑一小批 `--objective=ppo`，只读"路径真的走了"这一类读数（`ppoObjectiveSteps` / 裁剪份额 / \|A\| 均值 / 与 distill 同批的损失量纲） | 这些读数非零且量纲合理；**不宣称棋力** |
| **S3（待决策）** | 界面 agent：给"监督蒸馏"一个显式 agent 类型（或把现役 14 支的显示名改成"监督蒸馏"），并按 §14.2 的 18 处接线清单落地 | 待用户拍板后另开一轮 |
| **S4（待决策）** | 棋力级 A/B：`--objective=ppo` vs `--objective=distill`（同起点、同 seed、同 sims），靶是 **47.5%**（`67ada65`） | 需要 ≥100 局 × 3 seeds —— 成本最高的一档，放到 S1/S2 读数之后再谈 |

---

## 4. 风险与待决策点

| # | 待决策 | 说明 / 建议 |
|---|---|---|
| D1 | **`advantage` 的来源** | 现在只做 **GAE(V_critic)**。但本仓库 critic 与搜索 Q 的秩相关只有 **0.176–0.224**（`tjong_style_training_2026_12.md` §11.8）⇒ 优势里的 V 很可能是噪声。替代来源：① 用 `returns[t]`(MC) − V_t（λ=0 的极限）；② 用搜索根 Q 当 V（`--value-mix-search` 那条通路已经有数据）。**建议**：先按 §3 的 S2 把三种来源的 \|A\| 与符号一致性量出来，再决定要不要把默认改成"搜索 Q 当基线"。 |
| D2 | **界面要不要新增/改名 agent** | 18 处接线 + 112 条回归断言（`test_gui_seq_wiring`）。**建议**：S1 不动界面；等 S2 的读数说话，再决定"新增一个 `AGENT_PPOMCTS_DISTILL`"还是"把现役那支的显示名改成 监督蒸馏"。 |
| D3 | **裁剪 ε 与熵项** | `clipEps` 沿用 0.2（与现役同名旋钮）；熵项在新路径里沿用 `entropyCoef`（默认 0）。 |
| D4 | **要不要把蒸馏路径的老式信任域闸门也保留** | 保留（它是现役默认的一部分，删了历史读数就断了）。它在新文档里被明确写成"**监督蒸馏**的陈旧度闸门"，不是 PPO 的信任域。 |
| D5 | **PPO 路径的 k=1（单样本）还是批量标准化** | 建议**局内标准化**（`ppoAdvNormalize=true`，mean/std 在一条轨迹内算），因为这里的样本来自一个跨局回放池，全池标准化会让尺度随池龄漂。 |

---

## 5. 一句话

**现在的"PPO"里，`dL/dz = p − t` 那一支要正名为"监督蒸馏"，真 PPO 要另起一支（ρ 只对走过的
那一手定义 ⇒ 先补 `sampledAction`，再用 GAE 给 A，再套裁剪代理）。两者都在 `RL::PPO` 里以
`PolicyObjective` 分开，默认仍是蒸馏（逐位不变），新口径由 `--objective=ppo` 打开；
界面 agent 的改名/新增留成待决策点，因为那要动 18 处接线。**

---

## 6. S1 / S2 落地与读数（2026-12-23）

### 6.1 用户口径（本轮）

> **"将真正的 ppo 实现与当前监督蒸馏实现分开实现……减少改动就将当前 ppo 所有 agent 重命名为
> 监督蒸馏 agent，ppo 算法另外实现……实现真正的 ppo agent……在监督蒸馏训练之后就使用 RL
> 算法进行自我对弈。"**

⇒ 落成三件事：**改名**（界面 14 支）、**真 PPO 算法**、**真 PPO agent**，
并给出"监督蒸馏 → 真 PPO 自对弈 → 评估"的管道（§6.3）。

### 6.2 改了什么（按用户"减少改动"的指令）

| 文件 | 改动 | 默认 |
|---|---|---|
| `rlcore/src/loss/policy_objective.h` | **新增** `RL::ppoPolicyGradSparse`（稀疏合法列口径的裁剪代理梯度）；与 rlcore 既有稠密版 `RL::ppoPolicyGrad` 同语义 | — |
| `chinesechess/src/rl/ppo.h` / `.cpp` | `PolicyObjective{Distill, ClippedPpo}` + `policyObjectiveName()`；`gaeAdvantages()`；`ppoGaeLambda` / `ppoAdvNormalize`；`ReplaySample.sampledAction/advantage`；`accumulateGradSparse(..., sampledAction, advantage)` 两条分支；新读数 `ppoObjectiveSteps/ppoClippedActions/ppoMissingAction/ppoRefusedHier/ppoAdvAbsMean` | **Distill（一行没改 ⇒ 逐位不变）** |
| `chinesechess/src/rl/rl_basic.h` | `RL::Step.sampledAction`（**实际走过的那一手**） | −1 |
| `chinesechess/src/ppomcts_agent.h` / `.cpp` | 轨迹 4 处埋 `sampledAction`；`commitEpisode` 在 ClippedPpo 下算 GAE 并写进样本；镜像样本的 sampledAction 也镜像；自检多印一行「策略目标」 | 默认不读新字段 |
| `chinesechess/src/ppomcts_ppo_agent.h` | **新增 `PPOMCTSPPOAgent : public PPOMCTSAgent`**（构造时切 `ClippedPpo`，其余全同；`getName()` =「真PPO(裁剪代理+GAE)+MCTS」） | — |
| `chinesechess/test/train_ppo_main.cpp` | `--objective=distill|ppo`、`--gae-lambda=`、横幅 + **真 PPO 路径读数三行** | distill |
| `chinesechess/test/bench_agent_arena_main.cpp` | `--objective-ppo-a/b`（逐侧独立）、`--gae-lambda-a/b`、label 追加 `/真PPO(裁剪代理+GAE)` | distill |
| `chinesechess/test/test_policy_objective_main.cpp` | **新增数值闸门**（进 ctest） | — |
| **改名（界面可见名）**：`chessboard_agentmeta.cpp`、`chessboard_lifecycle.cpp`、`mainwindow.cpp`、`ppomcts_agent.cpp`、`test_match_main.cpp`、`probe_hvai_flow_main.cpp` | `PPO+MCTS…` → **`监督蒸馏+MCTS…`**（14 支界面 agent 的显示名 + 载入提示 + 自检名） | 代码标识符 `AGENT_PPOMCTS*` / `PPOMCTSAgent` / `weights/ppomcts_*` / `RL::PPO` **一律未动**（那会动上百处） |

### 6.3 管道：监督蒸馏 → 真 PPO 自对弈 → 评估

```bat
:: ① 监督蒸馏（SFT / BC / DAgger —— 现役权重就是这么来的）
train_bc     --agent=ppo-mlp --load=weights/_sft_mlp --save=build/_my_sft
bench_policy_agreement --positions=200 --sims=80 --depth=4 --backbone=mlp ^
    --load=build/_my_sft --reference=weights/ppomcts_mlp_agent.dat   :: 漂移/一致率

:: ② **真 PPO 自对弈**（从 SFT 检查点起步；--leaf-protocol=prod 必须带，否则标签来自旧口径）
train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp ^
          --load=build/_my_sft --games=300 --sims=1600 --moves=200 ^
          --seed=20261223 --save=build/_my_rlppo
:: 主要读数（没有这几行就等于"不知道 PPO 那一项有没有生效"）：
::   真PPO : 走了梯度 N 步 | 被裁/无信号 M 步 (x%) | 缺 sampledAction 0 | 分层拒绝 0
::           优势 |A| 均值 …      + 「自对弈数据质量闸门」的和棋率/分胜负率

:: ③ 评估（闸门必须过关：分胜负 >= 10，否则得分率无分辨力）
bench_agent_arena --mode=match --a=ppo --b=ab --depth=3 ^
    --backbone-ppo-a=mlp --objective-ppo-a=ppo --load-a=build/_my_rlppo ^
    --sims-a=1600 --hand-blend-ppo-a=1.0 --cot-ppo-a=2 ^
    --games=120 --plies=200 --opening=4 --seed=20261220 --paired-openings
```

⚠ **A/B 必须同起点**：`--objective=ppo` vs `--objective=distill`，其余（SFT 起点 / seed /
sims / moves / 开局集）全同 —— 否则又成了"两个变量一起动"。靶子是 **47.5%**（对 ab-3，
1600 模拟标签 + `--leaf-protocol=prod`，提交 `67ada65`）。

### 6.4 验收读数（本机实跑）

| 验收 | 读数 | 结论 |
|---|---|---|
| **新数值闸门** `test_policy_objective` | **61 项断言 / 0 失败**。① 稀疏版与稠密版 `RL::ppoPolicyGrad` **逐位相同**（7 个动作位上容差 1e-7）；② **有限差分**：最坏点 `logit_i = −0.2300`、解析 **+0.0873631** vs 差分 **+0.0873935**、相对误差 **3.48e-4**；③ 裁剪生效 ⇒ 梯度恰为 0 且返回 false（A<0 时不裁）；④ A↔−A 梯度取反；⑤ GAE 手算逐项对上（λ=0: [1.07, −0.15, −1.14]；λ=1: [0.2816, 0.876, −1.14]；V≡0&λ=1: [0.4816, 0.576, −0.64]）；⑥ 默认口径 = Distill | ✅ |
| **真 PPO 自对弈真的走了** `train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp --load=weights/ppomcts_mlp_agent.dat --games=4 --sims=64 --moves=200 --seed=20261223` | **走了梯度 411 步｜被裁/无信号 101 步（19.7%）｜缺 sampledAction 0｜分层拒绝 0**；**优势 \|A\| 均值 0.7879**（GAE λ=0.95、局内标准化）；4 局 = 2 胜 2 和（和棋率 50% ⇒ A3 闸门 **通过**）；权重已保存 | ✅ 新口径**真的在算**，不是"接了个空开关" |
| **真 PPO agent 能对弈** `bench_agent_arena --a=ppo --b=ab --depth=2 --objective-ppo-a=ppo --load-a=build/_rlppo_smoke2 --games=8` | 权重载入成功；结果表标题 = `PPO+MCTS/稀疏MoE(MLP专家)/**真PPO(裁剪代理+GAE)**`；1 胜 6 负 1 和（18.8%）；**A5 闸门：分胜负 7 < 10 → INCONCLUSIVE**（8 局本来就没有分辨力，闸门如实拦下） | ✅ 接线通；**不宣称棋力**（4 局 RL 冒烟后的权重） |
| **默认路径未被动过** | `test_grad` / `test_bc` / `test_ppo_backbone` / `test_decision_channel` / `test_gui_seq_wiring`（改名后名字断言同步更新） | 见提交信息 |

### 6.5 仍然开着的

* **棋力级 A/B 没做**（§3 的 S4）：`--objective=ppo` vs `--objective=distill`，≥100 局 × 3 seeds。
  本轮的 411 步只是"机制通了"的证据。
* **优势的来源**（§4 的 D1）：现在只有 `GAE(V_critic)`，而 critic 与搜索 Q 的秩相关只有
  0.176–0.224 ⇒ 优势里的 V 很可能是噪声。可选替代：`returns[t] − V_t`（λ=0 极限）、
  或**搜索根 Q 当基线**（`--value-mix-search` 那条通路已经有数据）。
* **界面还没新增"真 PPO"的 agent 类型**：本轮只把现役 14 支**改名**为监督蒸馏（用户口径
  "减少改动"），真 PPO 走 `PPOMCTSPPOAgent` 类 + `--objective-ppo-a` 台架开关 +
  `train_ppo --objective=ppo`。要进 GUI 下拉框仍要动 §14.2 的 18 处接线（D2）。
* **在线路径（`learnSelfPlay`，每手一次更新）没接新口径**：它是 one-hot 目标 + 回报加权
  （`advantagePolicy`），与自对弈那条路是两回事。

### 6.6 统一训练流程（SFT → RL 自对弈 → 评估）的开关 —— 本轮接上

用户口径："**在监督蒸馏训练之后就使用 RL 算法进行自我对弈**"。
仓库里那条统一流程脚本本来就有（`chinesechess/tools/train_pipeline_tjong_2026_12_18.ps1`：
`stage 0 seed → stage 1 SFT(train_bc 软目标) → stage 1b AWR(可选) → stage 2 RL 自对弈
(bench_agent_arena --mode=train --a=ppo --b=ppo) → stage 3 评估`），本轮只加**一个开关**：

```powershell
# 默认 distill = 老口径（逐位不变）；要真 PPO 就把 stage 2 的策略目标换成 ppo
powershell -NoProfile -File chinesechess\tools\train_pipeline_tjong_2026_12_18.ps1 `
    -Base weights/ppomcts_mlp_agent.dat -Out weights/_my_rlppo `
    -SftRounds 20 -RlRounds 4 -RlGames 10 -RlSims 800 -RlPlies 200 `
    -Objective ppo -GaeLambda 0.95
```

* 新增参数 `-Objective distill|ppo` 与 `-GaeLambda`（默认 `distill` / 0.95）⇒ 传给
  stage 2 的 `--objective-ppo-a/b` 与 `--gae-lambda-a/b`（两侧同值，自对弈对称）。
* stage 1（SFT）**不受影响**：BC 没有奖励与优势，`policyObjective` 只在 `commitEpisode`
  → `learnFromReplay` 那条路上被读。
* **`bench_agent_arena --mode=train` 也补上了真 PPO 读数**（否则"这一轮跑的是哪个目标"
  在日志里查不出来）。本机实跑（`--objective-ppo-a/b=ppo --games=4 --sims=200 --plies=60
  --load-a/b=weights/ppomcts_mlp_agent.dat --seed=20261223`）：

  | 侧 | 走了梯度 | 被裁/无信号 | 缺 sampledAction | 分层拒绝 | 优势 \|A\| 均值 |
  |---|---|---|---|---|---|
  | A | **400 步** | 112 步（**21.9%**） | 0 | 0 | 0.7513 |
  | B | **439 步** | 73 步（**14.3%**） | 0 | 0 | 0.8056 |

  `VERDICT: PASS (train)`，两侧权重都存盘（`_a_/_b_` 前缀）。
  ⚠ 裁剪份额 14~22% —— 与 PPO 论文里 `clip_frac ≈ 0.1–0.3` 的常见区间同档，
  说明信任域**在真的起作用**（而不是"ρ 恒为 1 的假裁剪"，那是本仓库 2026-09 之前的形状）。

⚠ 本条读数只是"机制通了"：4 局 × 200 模拟、权重来自蒸馏检查点，**不宣称棋力**。
棋力级 A/B 仍是 §3 的 S4（`-Objective ppo` vs 默认，≥100 局 × 3 seeds，靶 47.5%）。

---

## 7. 胜率验证：监督蒸馏 → 真 PPO 自对弈 → 对 ab-3（2026-12-23，本轮）

用户口径："**验证 ppo 算法胜率，先监督蒸馏再执行 RL 自我对弈**"。
本文件就是那次的第一发：**3 条臂、同协议、同开局集**，靶是对 ab-3。

### 7.1 三个阶段的实际命令与读数

**① 监督蒸馏（SFT）**：`train_bc`（软目标，老师 = AB 深度 3）

```
train_bc --agent=ppo-mlp --positions=96 --depth=3 --epochs=3 --batch=16 --lr=0.001 ^
         --opening=8 --seed=20261223 --holdout=24 --soft=1 --soft-depths=3 ^
         --load=weights/ppomcts_mlp_agent.dat --save=build/_ppo_sft
```
读数：标注 92 训练 / 4 留出（1.6 s）；**CE 训练 4.4331 → 2.6926（1.65×）**、
留出 4.1284 → 3.4429（1.20×）；prior top-1 训练 1.09% → **27.17%**；18 次更新；
`train/留出 CE 差 = 0.750`（< 1 ⇒ 还没过拟合）。

**② 真 PPO 自对弈**：`train_ppo --objective=ppo --leaf-protocol=prod`

```
train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp --load=build/_ppo_sft ^
          --games=100 --sims=400 --moves=200 --opening=4 --seed=20261223 --save=build/_ppo_rl
```
读数（这一行是"新口径真的在算"的证据）：

| 项 | 读数 |
|---|---|
| 走了梯度 / 被裁 | **9249 步** / **3551 步（27.7%）** |
| 缺 `sampledAction` / 分层拒绝 | **0** / **0** |
| 优势 \|A\| 均值 | **0.7457**（GAE λ=0.95、局内标准化） |
| 优化器步数 | 100 步（每局 1 次批学习，100 局） |
| 自对弈数据质量闸门（A3） | 和棋率 **12.0%** / 分胜负率 **88.0%** ⇒ **通过** |
| critic | value MSE 0.3941；\|target\| 0.8086 vs \|V\| 0.5215（critic 还没长到目标的量级） |

**③ 评估（3 条臂，逐字相同的协议）**：ab-3、1600 模拟、60 个配对开局（换先）、seed=20261220

```
bench_agent_arena --mode=match --a=ppo --b=ab --depth=3 --backbone-ppo-a=mlp ^
    --load-a=<臂> --sims-a=1600 --sims-b=1 --hand-blend-ppo-a=1.0 --cot-ppo-a=2 ^
    --games=120 --plies=200 --opening=4 --seed=20261220 --paired-openings
```

### 7.2 三条臂的胜率（同一轮、同协议）

| 臂 | 得分率 | Wilson 95% | 局分（胜/负/和） | 配对 t（对 50%） | 终局材料差 | 闸门 |
|---|---|---|---|---|---|---|
| 记录基线 `weights/ppomcts_mlp_agent.dat`（2026-12-20） | 34.2% | [26.3, 43.0] | 17 / 55 / 48 | −5.13 | −0.7 | ok（分胜负 72） |
| **① SFT 起点** `build/_ppo_sft` | **38.3%** | [30.1, 47.3] | 21 / 49 / 50 | −3.68 | −0.6 | ok（70） |
| **② 真 PPO RL** `build/_ppo_rl` | **35.0%** | [27.1, 43.9] | 18 / 54 / 48 | −4.84 | −0.8 | ok（72） |

**② 对 ① 的配对检验**（按开局配对，n=60 个开局 × 每开局 2 局，从两臂的逐局 CSV 重算）：

> **RL − SFT = −3.3 个百分点｜标准误 3.9pp｜配对 t = −0.85｜95% CI [−11.0, +4.3]pp**

**RL 把策略推了多远**（`bench_policy_agreement --load=RL --reference=SFT`，64 局面）：

> **KL(π_SFT‖π_RL) = 0.170240｜先验 top-1 变化率 57.8%（37/64，SE 6.2）**

### 7.3 读法（三条，别只报一个数）

1. **RL 阶段没有可测的提升**：点估计 **−3.3pp**、**t = −0.85**（远不到显著）。
   三条臂与 ab-3 都是**决定性负**（t = −3.68 … −5.13），没有一条接近 50%。
2. **但 RL 确实在动**：走了 9249 步梯度、27.7% 被裁（信任域在工作）、优势 |A| 均值 0.75，
   并且把**先验 top-1 换掉了 57.8%**（KL 0.17）—— 这正是
   "**KL 大而一致率不涨 = 白走**"的形状（AlphaXiang 的伴生读数，本文件 §3 的
   `v13_bottleneck_last_try` 同源；本仓库"价值侧到不了策略"的诊断也指向同一处）。
3. **SFT 那一格反而涨了 4.1pp**（34.2% → 38.3%）—— 但它与 RL 的 −3.3pp 都落在噪声里：
   同一条轴上**换种子的点估计差 6.7pp**（既有读数 47.5% vs 40.8%），本轮只有 **1 个种子**。

### 7.4 这次没做到的部分（决定下一发）

* **只有 1 个种子**。要写结论得 ≥3 seeds（本轮 3 臂的 CI 都跨过 0 附近，单臂分辨率 ±7pp）。
* **剂量明显低于既有最好配置**：本文件 §6.3 的靶 47.5% 用的是 **300 局 × 1600 模拟标签**；
  本轮 RL 只有 **100 局 × 400 模拟**（约 1/12 的模拟量）。"没提升"里有多少是
  "剂量不够"、有多少是"优势方向不对"，这一发**分不开**。
* **优势来源是最大嫌疑**：`A = GAE(V_critic)`，而 critic 与**搜索 Q** 的秩相关只有
  **0.176–0.224**（本文件 §4 的 D1）；本轮 critic 的目标 0.81 / 输出 0.52，还没到量级。
  ⇒ 下一发最该做的是把基线换成**搜索根 Q**（`--value-mix-search` 那条通路已经有数据），
  或先做 `returns[t] − V_t`（λ=0 极限）与 GAE 的对照。
* **SFT 只有 96 个局面**（92 训练）—— 这一格的 4.1pp 涨落不该被读成"SFT 更强"。
* 对照臂是"另一套权重 + 同一批开局"，不是**同一批对局**；本文件的配对检验是
  **按开局配对**（与仓库既有口径一致），比各自打锚点的点估计可靠，但仍不是同场配对。

### 7.5 复跑（本轮的命令逐条可复制）

```bat
train_bc --agent=ppo-mlp --positions=96 --depth=3 --epochs=3 --batch=16 --lr=0.001 ^
         --opening=8 --seed=20261223 --holdout=24 --soft=1 --soft-depths=3 ^
         --load=weights/ppomcts_mlp_agent.dat --save=build/_ppo_sft
train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp --load=build/_ppo_sft ^
          --games=100 --sims=400 --moves=200 --opening=4 --seed=20261223 --save=build/_ppo_rl
bench_agent_arena --mode=match --a=ppo --b=ab --depth=3 --backbone-ppo-a=mlp ^
    --load-a=build/_ppo_rl --sims-a=1600 --sims-b=1 --hand-blend-ppo-a=1.0 --cot-ppo-a=2 ^
    --games=120 --plies=200 --opening=4 --seed=20261220 --paired-openings ^
    --games-csv=build/_ab3_rl_120.csv --csv=build/_ab3_rl_sum.csv
:: 对照臂把 --load-a 换成 build/_ppo_sft（或记录基线 weights/ppomcts_mlp_agent.dat）
bench_policy_agreement --positions=64 --sims=8 --depth=2 --backbone=mlp --cpuct=0.7 ^
    --load=build/_ppo_rl --reference=build/_ppo_sft        :: 漂移 (KL / top-1 变化率)
```

### 7.6 一句话

**"先监督蒸馏、再真 PPO 自对弈"这条流程这轮**跑通了、每一步都有读数**：
SFT（CE 4.43→2.69，prior top-1 1.1%→27.2%）→ 真 PPO 自对弈（9249 步梯度、27.7% 被裁、
\|A\| 0.75、A3 闸门通过）→ 对 ab-3 **35.0%（SFT 起点 38.3%、记录基线 34.2%）**，
RL 相对 SFT **−3.3pp、t=−0.85（噪声内）**；而 RL 把先验 top-1 换掉了 **57.8%**
（KL 0.17）—— **动了，但没变强**。下一发要动的是**优势的来源**（critic 排不动搜索 Q），

---

## 8. 两个真 PPO 优化的验证：加长 critic 周期 + AWR 式"挑更好的数值"（2026-12-23 第二轮）

用户口径："**优化 ppo 算法，验证加长 critic 更新周期，类似 AWR 挑选更好的数值进行训练，看看有没有效果**"。

### 8.1 新增两个旋钮（默认值 = 不改行为，逐位不变）

| 旋钮（`RL::PPO`） | 语义 | 默认 | 读数 |
|---|---|---|---|
| `ppoCriticEvery` | **加长 critic 更新周期**：critic 每 K 个优化器步才更一次（整段 critic 前向/反向跳过）；actor 照旧每步都更 | 1（每步 = 现状） | `ppoCriticTaken/Skipped` |
| `ppoAdvDropBelow` | **AWR 式"丢弃"**：A < 门槛的样本直接不学 | −1e30（关） | `ppoAdvDropped` |
| `ppoAdvBeta` | **AWR 式"权重"**：策略梯度乘 `w = exp(clamp(A/β, ±20))`（A 已局内标准化 ⇒ β 的单位是"几个标准差"） | 0（关） | `ppoAdvWeightMean` |

CLI：`train_ppo --critic-every=K --adv-drop-below=X --adv-beta=B`。
**为什么默认值一定要逐位不变**：这几个开关一旦默认开，前面所有读数就失去可比性
（本文件 §5 的 S1 结论就是靠"默认 = 蒸馏"钉住的）。

### 8.2 机制先验过了（每局都有读数，不是空开关）

| 配置 | 关键读数 |
|---|---|
| `--critic-every=4`（6 局冒烟） | `critic 更了 2 次 / 跳过 3 次`；真 PPO 走了 483 步、被裁 24.5%、\|A\| 0.8355 |
| `--adv-beta=1.0 --adv-drop-below=0`（6 局冒烟） | `丢弃(A<0) 350 条；权重均值 2.7493（参与 199 条）`；真 PPO 走了 199 步 |

### 8.3 正式 A/B：同一 SFT 起点、同 seed、同协议，只改一个变量

训练：`train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp --load=build/_ppo_sft
--games=100 --sims=400 --moves=200 --seed=<20261223 或 20261225> --save=…`
评估：对 ab-3、120 局、1600 模拟、60 配对开局、`seed=20261220`（与 §7 的臂**同一批开局**）。

| 臂 | 训练读数 | 得分率 | Wilson 95% | 局分 胜/负/和 | 配对 t（对 50%） | 材料差 |
|---|---|---|---|---|---|---|
| 真 PPO 控制（§7 的 `build/_ppo_rl`，critic 每步） | 9249 步 / 裁 27.7% / \|A\| 0.746 | 35.0% | [27.1, 43.9] | 18/54/48 | −4.84 | −0.8 |
| **`critic-every=4`** | critic 更 25 / 跳 75；9406 步 / 裁 26.5%；\|V\| 0.44 vs \|target\| 0.81 | **38.8%** | [30.5, 47.7] | 26/53/41 | −3.14 | −0.6 |
| **AWR 挑选（种子 1，seed=20261223）** | 丢弃 6706 条；走了 **3982** 步（控制臂的一半）；\|A\| 0.759；\|V\| 0.66 | **44.6%** | [36.0, 53.5] | 32/45/43 | **−1.63（p=0.10 不显著）** | −0.5 |
| **AWR 挑选（种子 2，seed=20261225）** | 丢弃 6783 条；走了 3811 步；\|A\| 0.788；\|V\| 0.67 | **36.2%** | [28.2, 45.2] | 16/49/55 | −4.50 | −0.7 |

**按开局配对比较（n=60 开局 × 每开局 2 局，从逐局 CSV 重算）**：

| 比较 | 差值 | SE | t | 95% CI | 判读 |
|---|---|---|---|---|---|
| AWR(种子1) − 控制 | **+9.6pp** | 4.3 | **+2.21** | [+1.1, +18.1] | 名义显著（CI 不含 0） |
| AWR(种子2) − 控制 | +1.2pp | 4.1 | +0.31 | [−6.8, +9.3] | **没复现** |
| **AWR(种子2) − AWR(种子1)** | **−8.3pp** | 4.0 | **−2.08** | [−16.2, −0.5] | **同一配置两粒种子差出 8.3pp（显著）** |
| critic-every4 − 控制 | +3.8pp | 4.2 | +0.89 | [−4.6, +12.1] | 方向为正，不显著 |
| AWR(种子1) − critic-every4 | +5.8pp | 4.7 | +1.25 | [−3.3, +15.0] | 不显著 |
| AWR(种子1) − SFT 起点 | +6.2pp | 4.1 | +1.51 | [−1.9, +14.4] | 不显著 |

### 8.4 结论（必须照实说）

1. **`critic-every=4`：方向为正（+3.8pp，t=0.89），但不显著。** 机制上它确实按预期改变了
   critic 的行为（更 25 次 / 跳 75 次；\|V\| 从 0.52 掉到 0.44，说明 critic 更长地滞后），
   但**没有测出棋力增益**。
2. **AWR 式挑选：种子 1 给出 +9.6pp（t=2.21，名义显著），种子 2 **没有复现**（+1.2pp，t=0.31）。**
   两粒并账 = **+5.4pp**，而**同一配置的两粒种子之间差 −8.3pp（t=−2.08）** ——
   也就是说这条轴上的**种子噪声 ≥ 8pp**，比我们要测的效应还大。
   ⇒ **本轮不能判"这两个优化有效"**。AWR 那 +9.6pp 目前只能当"一次运气好的种子"。
3. **一个有意思的副读数**：AWR 臂**只走了控制臂一半的策略梯度**（3982 vs 9249 步，因为
   A<0 的样本被丢掉），critic 的 \|V\| 却更高（0.66 vs 0.52）——"少而精"这个方向本身是
   自洽的；但它的产出（44.6% / 36.2%）落在种子噪声里，还说明不了什么。
4. **统计教训（与 §7 同一条，这次量到了具体数）**：单种子 + 120 局/臂 的配对检验，
   最小可分辨效应约 **±8pp**（= 种子噪声），而我们想测的效应就在这个量级。
   ⇒ 下一发要**要么加种子（≥3–5 粒并账）要么降噪声（提高剂量到 §6.3 靶子那配：300 局 ×
   1600 模拟标签）**，否则继续这样试只会不断得到"名义显著但复现不了"的读数。

### 8.5 下一步候选（按预期收益 / 成本）

| # | 方向 | 理由 |
|---|---|---|
| N1 | **优势的来源**（§4 的 D1） | critic 与**搜索 Q** 的秩相关只有 0.176–0.224 ⇒ GAE 的 V 很可能是噪声。换 `搜索根 Q` 或 `returns−V` 做基线，比继续加开关更接近根因 |
| N2 | **多臂并账** | 本轮已经量到种子噪声 ≈ 8pp ⇒ 每配置 ≥3 粒种子（每粒 = 训练 6 min + 评估 12 min ≈ 18 min） |
| N3 | **剂量** | 记录里 47.5% 那配是 300 局 × 1600 模拟；本轮只有 100 局 × 400 模拟（约 1/12 模拟量） |
| N4 | **AWR 的两半做消融** | 只丢 A<0（β=0） vs 只加权（不丢）——本轮两项同时开，分不出是哪一半在起作用 |

### 8.6 一句话

**两个旋钮都接上了、都有读数、都有对照：`critic-every=4` 得 +3.8pp（t=0.89，不显著）；
AWR 式挑选种子 1 得 +9.6pp（t=2.21，名义显著）但种子 2 只有 +1.2pp（t=0.31）——
同一配置两粒种子自己就差了 8.3pp（t=−2.08）。⇒ 本轮"优化"没有被验证有效；
真正的瓶颈是**这条轴上的种子噪声（≈8pp）已经大于效应本身**，下一发应当先解决
"优势的来源"与"多臂并账"，而不是继续加开关。**

---

## 9. 四项后续验证（N1 优势基线 / N2 多臂并账 / N3 剂量 / N4 AWR 消融）—— 2026-12-23 第三轮

用户口径："**继续下一步的 4 个验证**"。全部按 §8.5 的四个候选做完，共 **6 条新臂** +
沿用 §7/§8 的 4 条旧臂 = 11 条臂、**1320 局**（每条臂 120 局对 ab-3，1600 模拟、60 配对开局、
`seed=20261220`，同一批开局 ⇒ 可逐开局配对）。

一句话：**N1（用搜索根 Q 当优势基线）是唯一跨过名义显著线的（+10.4pp, t=2.36），但它只有 1 粒种子；
AWR 挑选在 4 粒种子上被证伪了（s1 的 +9.6pp 是运气好的那块种子）；"丢弃"那一半完全没有贡献，
贡献来自"权重"那一半；剂量 ×4（200 局 × 800 模拟）看不到效应。**

### 9.1 全部 11 条臂（同一协议，得分率与配对 t 都是从逐局 CSV 重算的）

| 臂 | 配置 | 训练读数（真 PPO 路径） | 得分率 | Wilson 95% | paired t（对 50%） |
|---|---|---|---|---|---|
| 记录基线 | `ppomcts_mlp_agent.dat`（蒸馏） | — | 34.2% | [26.3, 43.0] | −5.13 |
| SFT 起点 | §7 的 `build/_ppo_sft` | — | 38.3% | [30.1, 47.3] | −3.68 |
| **控制**（真 PPO，critic 每步，无挑选） | `--objective=ppo` | 9249 步 / 裁 27.7% / \|A\| 0.746 | 35.0% | [27.1, 43.9] | −4.84 |
| c4（critic 每 4 步） | `--critic-every=4` | critic 更 25 / 跳 75 | 38.8% | [30.5, 47.7] | −3.14 |
| **N4 只丢弃** | `--adv-drop-below=0` | 3838 步 / 丢弃 6825 条 / 权重 0 | **35.8%** | [27.8, 44.7] | −3.90 |
| **N4 只加权** | `--adv-beta=1.0` | 9033 步 / 权重均值 1.685 | **40.8%** | [32.5, 49.8] | −2.73 |
| **AWR 种子 1** | `--adv-beta=1 --adv-drop-below=0` | 3982 步 / 丢弃 6706 | **44.6%** | [36.0, 53.5] | −1.63 |
| **N2 AWR 种子 2** | 同上，seed=20261225 | 3811 步 / 丢弃 6783 | 36.3% | [28.2, 45.2] | −4.50 |
| **N2 AWR 种子 3** | 同上，seed=20261226 | 3621 步 / 丢弃 7083 / 和棋 10% | 36.3% | [28.2, 45.2] | −4.68 |
| **N2 AWR 种子 4** | 同上，seed=20261227 | 3585 步 / 丢弃 6591 / 和棋 4% | 37.1% | [29.0, 46.0] | −3.87 |
| **N1 搜索 Q 基线 + AWR** | `--adv-source=searchq` | 4514 步 / 缺搜索 Q 读数 **0** 步 | **45.4%** | [36.8, 54.3] | **−1.45** |
| **N3 剂量 ×4** | 200 局 × 800 模拟（AWR 配置） | 200 步 / 7822 梯度步 / 丢弃 13356 | **38.3%** | [30.1, 47.3] | −3.25 |

### 9.2 配对比较（按开局配对，n=60 开局 × 2 局；参考 = 控制臂）

| 比较 | 差值 | SE | t | 95% CI | 判读 |
|---|---|---|---|---|---|
| **N1 搜索 Q 基线 − 控制** | **+10.4pp** | 4.4 | **+2.36** | [+1.8, +19.1] | **名义显著**（1 粒种子） |
| AWR 种子 1 − 控制 | +9.6pp | 4.3 | +2.21 | [+1.1, +18.1] | 名义显著（**已被 N2 证伪**） |
| N4 只加权 − 控制 | +5.8pp | 4.3 | +1.37 | [−2.5, +14.2] | 方向为正，不显著 |
| c4 − 控制 | +3.8pp | 4.2 | +0.89 | [−4.6, +12.1] | 不显著 |
| SFT 起点 − 控制 | +3.3pp | 3.9 | +0.85 | [−4.3, +11.0] | 不显著 |
| N3 剂量 − 控制 | +3.3pp | 4.0 | +0.83 | [−4.5, +11.2] | **看不到剂量效应** |
| N2 AWR 种子 4 − 控制 | +2.1pp | 4.3 | +0.48 | [−6.3, +10.5] | — |
| N2 AWR 种子 2/3 − 控制 | +1.3pp | 4.1 / 3.7 | +0.31 / +0.34 | — | — |
| N4 只丢弃 − 控制 | +0.8pp | 4.9 | +0.17 | [−8.8, +10.5] | **完全没有贡献** |
| AWR 种子 2 − 种子 1 | **−8.3pp** | 4.0 | **−2.08** | [−16.2, −0.5] | 同配置两粒种子差 8.3pp |

### 9.3 四项的结论

**N2 · 多臂并账（AWR 4 粒种子）= 证伪了 §8 的那个 +9.6pp。**
四粒：**44.6 / 36.3 / 36.3 / 37.1**，均值 **38.6%**（sd 4.0、se 2.0）⇒ 对控制 +3.6pp，
**t ≈ 1.8（df=3，临界 3.18）⇒ 不显著**。种子 1 的 44.6% 是 4 粒里的上极值（对均值 +6.0pp）。
⇒ **AWR 式挑选在本配置下不成立**（至少没有可测效应）；§8 的结论由此更新。

**N4 · 消融（哪一半在起作用）= 是"权重"那一半，"丢弃"没有贡献。**
`只丢弃` +0.8pp（t=0.17，贴着控制）；`只加权` +5.8pp（t=1.37，方向正）。
与 N2 的均值 +3.6pp 同一方向同一量级 ⇒ **exp(A/β) 的加权**是唯一值得继续跟的一半；
`--adv-drop-below`（扔样本）可以关掉。

**N1 · 优势基线换成搜索根 Q = 本轮唯一的跨线信号（+10.4pp, t=2.36, CI 不含 0）。**
机制上它正是 §4 D1 指出的根因：critic 与**搜索 Q** 的秩相关只有 0.176~0.224 ⇒
用 critic 的输出当基线，优势方向多半是噪声；换成**每一步的搜索根 Q** 之后
（`--adv-source=searchq`；缺读数退回 critic 的步数 = **0**，说明每步都拿到了），
同一份 SFT 起点、同 seed、同剂量下 +10.4pp。
⚠ **只有 1 粒种子**；对照臂也只有 1 粒；按 N2 刚量到的种子噪声（sd 4.0pp / 两粒差 8.3pp），
这 +10.4pp **仍可能是运气**。⇒ 下一发第一件事就是：**`--adv-source=searchq` 跑 3–4 粒种子**。

**N3 · 剂量 ×4（200 局 × 800 模拟）= 看不到效应。**
AWR 配置下 38.3%（+3.3pp, t=0.83），与 100 局 × 400 模拟的 4 粒均值 38.6% 几乎一样。
⇒ 在 4 万→16 万模拟这一档上，**"剂量"不是当前的瓶颈**（记录里 47.5% 那配是 300 局 × 1600
  模拟 **且** 是蒸馏口径，不是同一个旋钮）。

### 9.4 现在的判断与下一步

* **AWR 式"挑更好的数值"这件事，本轮给的是否定答案**（4 粒种子并账 t≈1.8）。
  它确实改变了行为（每局都丢 6700~13356 条样本、权重均值 2.7~3.1），但**没有可测的棋力收益**。
* **critic 周期（§8 的 +3.8pp，不显著）也仍然没站住**。
* **唯一活着的方向是"优势基线"**：搜索根 Q 比 critic 的输出好用（+10.4pp，1 粒）。
  下一步：① 该臂 3–4 粒种子复现；② 对照臂也补 2–3 粒（现在 4 条"均值"是拿 1 粒控制臂
  当基准算的，这个基准本身就是不稳定的）；③ 若复现，再把 `adv-beta` 与 `searchq` 的
  组合做一次 2×2 消融（本轮 N1 是"AWR 权重 + 搜索 Q 基线"一起开的）。
* 统计口径提醒：本轮所有"不显著"都是 **n=60 开局配对、每臂 120 局**；这个装置的
  最小可分辨效应约 **±8pp**（= 种子噪声），**小于这个数的差别都不该写成结论**。

### 9.5 复跑（一条命令跑完整个矩阵）

```powershell
# 6 条臂 × (训练 + 120 局评估)，约 1.5 小时；逐臂写 build/arm_*_train.txt / _eval.txt
powershell -NoProfile -File chinesechess\tools\ppo_next4_matrix_2026_12_23.ps1
# 从逐局 CSV 重算：得分率 / Wilson / paired t(对50%) / 全部两两配对比较
powershell -NoProfile -File chinesechess\tools\ppo_matrix_analyze_2026_12_23.ps1
```

逐臂训练命令（矩阵脚本里就是这么拼的，可直接单跑）：

```bat
train_ppo --objective=ppo --leaf-protocol=prod --backbone=mlp --load=build/_ppo_sft ^
  --games=100 --sims=400 --moves=200 --opening=4 --seed=20261223 ^
  --adv-source=searchq --adv-beta=1.0 --adv-drop-below=0 --save=build/_arm_n1_searchq

---

## 10. 种子复现：搜索-Q 基线 4 粒 vs 控制 4 粒（2026-12-24）—— **这条效应站住了**

用户口径："继续验证下一步"（= §9.4 的三件事：给 searchQ 补种子、给控制臂补种子、补 2×2 缺格）。
本轮又跑了 **7 条臂**（4 粒 searchQ + 3 粒控制 + 1 个 2×2 缺格），累计 **16 条臂 / 1920 局**。

### 10.1 新的 7 条臂（同协议：ab-3、120 局、1600 模拟、60 配对开局、`seed=20261220`）

| 臂 | 配置 / 训练种子 | 得分率 | Wilson 95% | 局分 胜/负/和 |
|---|---|---|---|---|
| **sq_s1**（§9 的 N1） | searchQ + 权重，seed 20261223 | **45.4%** | [36.8, 54.3] | 29/40/51 |
| **sq_s2** | 同上，seed 20261225 | **40.8%** | [32.5, 49.8] | 23/45/52 |
| **sq_s3** | 同上，seed 20261226 | **42.1%** | [33.6, 51.0] | 23/42/55 |
| **sq_s4** | 同上，seed 20261227 | **38.8%** | [30.5, 47.7] | 21/48/51 |
| **ctl_s1**（§7 的控制） | critic 基线、无挑选，seed 20261223 | 35.0% | [27.1, 43.9] | 18/54/48 |
| **ctl_s2** | 同上，seed 20261225 | 36.2% | [28.2, 45.2] | 20/53/47 |
| **ctl_s3** | 同上，seed 20261226 | 36.7% | [28.6, 45.6] | 24/56/40 |
| **ctl_s4** | 同上，seed 20261227 | 36.2% | [28.2, 45.2] | 18/51/51 |
| **sq_no_beta**（2×2 缺格） | searchQ、**不加权**，seed 20261223 | **31.2%** | [23.6, 40.0] | 17/62/41 |

### 10.2 按配置并账（4 粒种子）

| 配置 | 四粒种子的得分率 | 均值 | sd | se |
|---|---|---|---|---|
| **searchQ + 权重** | 45.4 / 40.8 / 42.1 / 38.8 | **41.8%** | 2.8pp | 1.4pp |
| **控制（critic 基线、无挑选）** | 35.0 / 36.2 / 36.7 / 36.2 | **36.1%** | **0.7pp** | 0.35pp |
| AWR（critic 基线 + 权重 + 丢弃） | 44.6 / 36.3 / 36.3 / 37.1 | 38.5% | 4.0pp | 2.0pp |

**两样本 t（按种子，df = 6）**：

| 比较 | 差值 | pooled sd | SE | t | 判读 |
|---|---|---|---|---|---|
| **searchQ + 权重 − 控制** | **+5.7pp** | 2.0pp | 1.44pp | **+3.97** | **p < 0.01（df=6 临界 3.71）⇒ 站住了** |
| AWR − 控制 | +2.5pp | 2.9pp | 2.06pp | +1.22 | 不显著（§9 的"证伪"维持） |

**按开局配对（对 ctl_s1）**：sq 四粒 **全部为正**（+10.4 / +5.8 / +7.1 / +3.8pp，t=2.36/1.26/1.78/0.82）；
ctl 自己三粒是 +1.3 / +1.7 / +1.3（t=0.27/0.37/0.37，贴 0 —— 这正是同配置种子应有的样子）。

**一个附带的、很有用的读数**：**控制臂四粒的 sd 只有 0.7pp**（35.0~36.7）——
说明"种子噪声 ≥8pp"不是这条轴的通性；§9 量到的 8.3pp 差来自 **AWR 配置自己**（sd 4.0pp），
不是装置本身。⇒ 装置的分辨力比我们上一轮估计的更好（对稳定配置约 ±2pp），
而**会让读数抖的是那个加权**（`exp(A/β)` 放大了种子差异：sd 2.8~4.0pp）。

### 10.3 2×2（优势基线 × AWR 权重），单种子 seed=20261223，按开局配对

|  | 无权重 | 权重 β=1 |
|---|---|---|
| **critic 基线** | 35.0%（控制） | 40.8%（`N4 只加权`） |
| **搜索 Q 基线** | **31.2%**（`sq_no_beta`） | **45.4%**（`sq_s1`） |

配对比较：`sq_s1 − sq_no_beta = +14.2pp（t=3.20, CI [+5.5, +22.8]）`；
`sq_no_beta − ctl_s1 = −3.8pp（t=−0.93）`；`sq_s1 − wt_only = +4.6pp（t=1.16）`。

⇒ **两个件是"交互"而不是各自独立的效应**：
单开搜索-Q 基线（不加权）比控制还差（−3.8pp，噪声内），
**"搜索 Q 基线 + AWR 权重"一起开**才拿到 40~45%。
⚠ 但这张表每格只有 1 粒种子（只有"搜索Q+权重"那一格是 4 粒）⇒ 交互本身还需要补种子。

### 10.4 结论与下一发

1. **"优势基线换成搜索根 Q"这条效应站住了**：4 粒种子均值 41.8% vs 控制 36.1%，
   **+5.7pp、t=3.97（df=6）⇒ p<0.01**；且四粒**逐一**对控制臂都是正的。
   这是本线工作里第一次出现**在多种子上活下来**的正结果。
2. **AWR 挑选仍判无效**（4 粒并账 t=1.22）—— 但它**是"搜索 Q 那条路"的必要条件**
   （无权重时 31.2%）：所以它该被当成"与优势基线配套的那一半"，而不是独立优化。
3. **绝对水平仍然输给 ab-3**：最好的一粒 45.4%、四粒均值 41.8%（对 50% 仍显著负）。
   ⇒ 距离 §6.3 的靶 47.5%（300 局 × 1600 模拟的蒸馏口径）还差一档。
4. **下一发三件**：
   * **2×2 的另三格各补 2–3 粒种子**（确认交互，别拿单种子下结论）；
   * **剂量**：在 `searchq + weight` 配置上把训练量抬到 300 局 × 1600 模拟（约 1 小时/粒）；
   * **把 searchQ 采样口径固化**

---

## 12. 2×2 补种子 + 剂量臂 —— 21 条臂 / 2520 局的总账（2026-12-24 第三轮）

用户口径："继续验证下一步"。跑完 §10.4 的 (a) 2×2 两格各 2 粒种子、(b) 胜出配置的剂量臂。
至此本线共 **21 条臂 / 2520 局**（每条臂 120 局对 ab-3，1600 模拟、60 配对开局、`seed=20261220`）。

### 12.1 新增 5 条臂

| 臂 | 配置 / 种子 | 得分率 | Wilson 95% | 局分 胜/负/和 |
|---|---|---|---|---|
| `wt_only_s2` | critic 基线 + 权重 β=1，seed 20261225 | 39.2% | [30.9, 48.1] | 23/49/48 |
| `wt_only_s3` | 同上，seed 20261226 | 34.6% | [26.7, 43.5] | 15/52/53 |
| `sq_nob_s2` | searchQ 基线、**不加权**，seed 20261225 | 35.4% | [27.4, 44.3] | 18/53/49 |
| `sq_nob_s3` | 同上，seed 20261226 | 42.9% | [34.4, 51.9] | 29/46/45 |
| **`dose`** | searchQ + 权重，**300 局 × 1600 模拟**，seed 20261223 | **47.9%** | **[39.2, 56.8]** | **34/39/47** |

### 12.2 按配置并账（全部 21 臂）

| 配置 | 种子数 | 各粒得分率 | 均值 | sd | 对控制的两样本 t（按种子） |
|---|---|---|---|---|---|
| **控制**（critic 基线、无挑选） | 4 | 35.0 / 36.3 / 36.7 / 36.3 | **36.1%** | 0.7pp | — |
| **searchQ + 权重** | 4 | 45.4 / 40.8 / 42.1 / 38.8 | **41.8%** | 2.8pp | **+5.7pp, t=3.97, df=6 ⇒ p<0.01** |
| critic 基线 + 权重（只加权） | 3 | 40.8 / 39.2 / 34.6 | 38.2% | 3.2pp | +2.2pp, t=1.33 |
| critic 基线 + 权重 + 丢弃（AWR） | 4 | 44.6 / 36.3 / 36.3 / 37.1 | 38.5% | 4.0pp | +2.5pp, t=1.22 |
| searchQ 基线、不加权 | 3 | 31.3 / 35.4 / 42.9 | 36.5% | 5.9pp | +0.5pp, t=0.17 |
| 只丢弃 A<0 | 1 | 35.8 | 35.8% | — | +0.8pp（配对 t=0.17） |
| critic 每 4 步 | 1 | 38.8 | 38.8% | — | +3.8pp（配对 t=0.89） |
| SFT 起点 | 1 | 38.3 | 38.3% | — | +3.3pp（配对 t=0.85） |
| **剂量 300×1600** | **1** | **47.9** | **47.9%** | — | 配对 +12.9pp vs ctl_s1（t=2.45） |

**2×2 格子均值（优势基线 × AWR 权重）**：

|  | 无权重 | 权重 β=1 |
|---|---|---|
| **critic 基线** | 36.0%（n=4） | 38.2%（n=3） |
| **搜索 Q 基线** | 36.5%（n=3） | **41.8%（n=4）** |

⇒ 两个单开都贴近控制（+0.5 / +2.2pp，都不显著），**只有一起开才拿到 +5.7pp（p<0.01）**；
按加性模型预测的组合值是 36.0+0.5+2.2 = 38.7%，实测 41.8% ⇒ 交互项 +3.2pp。
⚠ 交互项本身没到显著（受 `searchQ_nowt` 那 3 粒的大方差 5.9pp 拖累）⇒ 只能说
"**与交互一致**"，不能说"证明了交互"。

### 12.3 剂量臂：本次最高读数，但只能当方向

* **47.9%**（34 胜 39 负 47 和），Wilson **[39.2, 56.8] 跨过 50%** ⇒ 本线**第一条对 ab-3
  "非决定性负"的臂**（此前最好的一粒 45.4% 还是 decisive 负）。
* 与 §6.3 的靶 **47.5%**（300 局 × 1600 模拟的蒸馏口径）**同档**。
* ⚠ **剂量本身没被单独证明**：它与同种子的 100 局 × 400 模拟臂（sqw_s1 = 45.4%）按开局配对
  只差 **+2.5pp（SE 4.4 / t=0.56）**；对 ctl_s1 是 +12.9pp（t=2.45, CI [+2.6, +23.2]）。
  也就是说"**300×1600 拿到的 47.9%**"里，有多少是"剂量"、有多少是"这一粒种子运气好"，
  这一发**分不开**（searchQ+权重 在 100×400 下的 4 粒是 45.4/40.8/42.1/38.8）。

### 12.4 现在的账（本线一句话）

1. **唯一被多种子站住的增益**：`--adv-source=searchq --adv-beta=1.0`
   （优势基线用**搜索根 Q** + AWR 式权重），对控制 **+5.7pp，t=3.97（4+4 粒）**。
2. **两个件单独都无效**（36.5% / 38.2%），组合才有效；"丢弃 A<0"（`--adv-drop-below`）无用。
3. **剂量臂 47.9%** 是当前最好读数，且首次不决定性负于 ab-3；但它是 **1 粒种子**，
   与同种子 100×400 只差 2.5pp ⇒ **下一发第一件事是给它补 2–3 粒种子**（每粒约 48 min 训练
   + 12 min 评估）。
4. **下一步还该做的**：
   * 剂量臂补种子（3 粒 → 才能说"剂量有效"）；
   * `searchQ_nowt` 补第 4 粒（把那 5.9pp 的大方差压下来，看交互是否成立）；
   * **直接头对头**：`bench_agent_arena --a=ppo --b=ppo`（一边 `--objective-ppo-a=ppo` 的
     胜出权重、一边 SFT 起点）—— 同场配对比"各自打 ab-3"分辨力高一档；
   * SFT 阶段的 critic（§11）：换目标（搜索 Q 而不是 AB 根分值）+ 加数据后重测 `ρ(V,Q)`。

### 12.5 复跑

```powershell
powershell -NoProfile -File chinesechess\tools\ppo_next5_matrix_2026_12_24.ps1   # 本轮 5 条臂 (~2h)
powershell -NoProfile -File chinesechess\tools\ppo_final_analyze_2026_12_24.ps1   # 21 臂总账 (从逐局 CSV 重算)
```
：现在它依赖 `getQ()` 在 `valueMixSearch>0 || ppoAdvSource==1`
     时才取 —— 若要进默认，得先看它会不会改变**推理/搜索**的随机流消耗（现在不会：只读）。
5. 统计口径：本轮装置的分辨力（对**稳定配置**）约 ±2pp（控制臂 sd 0.7pp / 4 粒），
   但**加权配置**自身 sd 2.8~4.0pp ⇒ 以后测加权类改动，**至少 4 粒种子**才谈得上判读。

### 10.5 复跑

```powershell
# 7 条臂（4 粒 searchQ + 3 粒控制 + 2x2 缺格），约 2 小时
powershell -NoProfile -File chinesechess\tools\ppo_searchq_seeds_2026_12_23.ps1
# 分层分析（per-arm / 按种子并账 + 两样本 t / 2x2 配对）

---

## 11. 能否在 SFT 阶段训练 critic？—— **能，但这一版的配置把 critic 训塌了**（2026-12-24）

用户口径："**另外能否在 SFT 阶段训练 critic**"。

### 11.1 之前为什么不能

`train_bc`（= SFT 阶段）**整段不碰 critic**——`BC::update` 只调 `bcGradSparse`
（只写策略头）。它的报告里甚至有一行自证：`critic 是否被 BC 动过: 否`。
于是走完 SFT 的策略必然带着一个**从没被训过的** critic，而真 PPO 的优势正是
`GAE(V_critic)`。

### 11.2 现在能了（实现，默认关 ⇒ 逐位不变）

| 位置 | 改动 |
|---|---|
| `src/rl/bc.h` | `BCSample` 加 `valueTarget` / `hasValue`（默认不填） |
| `src/bcrun.hpp` | `Config` 加 `valueSupervision`（**默认 false**）/ `valueScale` / `valueLr` / `valueEpochs` / `valueBatch`；打标签时顺手取 AB 根分值（**零额外搜索**：`softTargetFromAB(..., &rootScore)` 与 `ab.getLastScore()` 本来就给）；跑完策略 epoch 之后多一段 critic 监督：`valueGrad` + `valueApplyGradients`（**只动 critic**，与 BC 只动策略头对称） |
| `src/bcrun.hpp` | 新增 `HasPpoMember<AgentT>`（SFINAE）⇒ 这段只在 `PPOMCTSAgent` 上编译，其它 agent 走 BC 时逐位不变 |
| `test/train_bc_main.cpp` | `--value=0\|1 --value-scale= --value-lr= --value-epochs= --value-batch=` |

价值目标的口径与 `train_dagger --value=1` / `bench_ppo_distill` **同一套**：
`t = clamp(±rootScore / valueScale, −1, +1)`，其中 `±` 是**黑方视角 → 走子方视角**的换算
（不换算会让一半样本反号，而且不报错）。

### 11.3 读数：机制通了，但 critic 塌了

命令（96 个局面、AB 深度 3、3 epoch、软目标；从 `build/_ppo_sft` 起步）：

```bat
train_bc --agent=ppo-mlp --positions=96 --depth=3 --epochs=3 --batch=16 --lr=0.001 ^
         --opening=8 --seed=20261223 --holdout=24 --soft=1 --soft-depths=3 ^
         --value=1 --value-scale=2.0 --value-lr=0.002 --value-batch=16 ^
         --load=build/_ppo_sft --save=build/_ppo_sft_v
```

| 配置 | critic 监督读数 | 训后 `ρ(V, 搜索 Q)` | V(s) 标准差 |
|---|---|---|---|
| **起点 `build/_ppo_sft`**（critic 未被训过） | — | **+0.518** | 0.2110 |
| 已发布权重 `weights/ppomcts_mlp_agent.dat` | — | +0.510 | 0.2110 |
| **`--value-scale=2.0`** `build/_ppo_sft_v` | `\|t\|` 均值 0.0995；MSE 训练 **0.0631 → 0.0130**（5×↓）/ 留出 0.0633 → 0.0119；18 次更新 | **+0.009** | **0.0337（塌平）** |
| **`--value-scale=0.5`** `build/_ppo_sft_v05` | `\|t\|` 均值 0.3838；MSE 训练 0.1703 → 0.1410（几乎没降）/ 留出 0.0338 → **0.0561（变差）**；18 次更新 | **+0.135** | **0.0476（塌平）** |

`bench_value_rank --positions=60 --backbone=mlp --seed=20261220`（三份权重同一批局面）。

### 11.4 判读

1. **机制是对的**：`--value=1` 真的在训 critic（MSE 降到 1/5），**actor 一个字节没动**
   （`train_bc` 报告里那两行「critic 是否被 BC 动过: 否」在 `--value=1` 下仍然成立，
   因为 critic 那一支走的是另一组函数）。
2. **但这一版把 critic 训塌了**：`ρ(V, 搜索 Q)` 从 **0.518 → 0.009**（scale=2.0）
   / **0.135**（scale=0.5），V 标准差从 0.211 → 0.034 / 0.048。
   ⇒ **绝不能默认打开**（默认仍是关）。
3. **为什么塌**（三个候选，本轮分不开，但可判读）：
   * **数据太少**：只有 **92 条训练样本 / 18 次更新**（一个 SFT 阶段的最小配置）；
   * **目标量纲窄**：AB 根分值在 `evaluate()` 单位里 `|score| ≈ 0.2` ⇒ 归一化后
     `|t| ≈ 0.1~0.4`，网络最省力的解就是"输出 ≈ 0"（塌平）；
     scale=0.5 把 `|t|` 抬到 0.38 仍没救，且留出 MSE 反而变差 ⇒ **不全是尺度问题**；
   * **目标本身错配**：AB 的根分值是"1 步搜索的值"，而 `ρ(V, 搜索 Q)` 量的是
     "**给搜索 Q 排序**"的能力 —— 这跟仓库既有的"critic 与搜索 Q 的秩相关只有
     0.176~0.224"是同一条：**换监督目标才是瓶颈**，不是"有没有训 critic"。
4. **对 PPO 的影响**：我们赢的那一臂（`--adv-source=searchq`，§10）**恰恰绕开了 critic**
   （优势基线直接用搜索根 Q）。所以"critic 塌了"这件事对 searchQ 那条路**没有伤害**；
   它伤害的是 `GAE(V_critic)` 的默认那条路。

### 11.5 下一发（如果要继续这条路）

* **换目标**：用**搜索 Q**（或 `--value-mix-search` 那条通路）当监督目标，而不是 AB 根分值
  —— 与 §4 D1 的结论一致；
* **加数据**：92 条太少（`bench_ppo_distill` 一次用 1500 局面）；
* **加闸门**：SFT 阶段训完 critic **必须**量一次 `ρ(V, 搜索 Q)`（本文件 §11.3 的表就是），
  **不达标就不许存盘/不许默认打开** —— 这是"有没有把 critic 训坏"唯一便宜的判据。

powershell -NoProfile -File chinesechess\tools\ppo_searchq_analyze_2026_12_24.ps1
```

```


不是继续加开关。



