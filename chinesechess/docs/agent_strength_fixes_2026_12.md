# 2026-12 棋力线：**问题清单与优化方法**（一页速查 + 逐条详述）

> 这份文档回答两件事：
> 1. **「PPO+MCTS(+alpha-zero+MoE+seqtransformer) agent 打不过 mcts-800」到底是什么问题、
>    用什么方法解决的** —— 逐条列出病灶、根因、判据、实测读数、复跑命令、回退开关、回归闸门。
> 2. **方法本身**（怎么从"胜率低"推到"一个量纲 bug"）—— 记下来是为了下一轮别重走弯路。
>
> 数据出处：`chinesechess/docs/agent_strength_eval_2026_12.md` **§9–§13**（读数与逐条命令）、
> `rlcore/docs/unfinished_2026_12.md` **P16–P22**（台账行）。
> 本文只做**汇总与提炼**；任何数字的完整口径（局数 / 种子 / CI / 配对检验）都以上面两处为准。

---

## 0. 一页速查

| # | 问题（症状） | 根因 | 优化方法（改了什么） | 实测效果 | 提交 | 回退开关 |
|---|---|---|---|---|---|---|
| 1 | 对 mcts-800 等时只 **41.7%**、材料 **−1.03**、胜:负 = 1:5 | **`leafHandK` 量纲差约 200 倍**：`Chess::evaluate()` 是子力值（±4.5），代码按 ~10³ 取了 K=400 ⇒ `tanh(v/K) ≤ 9.9e-3` ⇒ **手工评估没进搜索** | `leafHandK` 400 → **2.0**（= `stone.h` 的 `REWARD_POTENTIAL_SCALE`）；`leafHandKAuto` 默认 **关** | 对 mcts-800 **87.5%**（12 胜 0 负 4 和、材料 +2.4、Elo +338）；头对头 K=2 vs K=auto **65.0%**，t=+4.49 | `0e7b12b` | `CHESS_PPO_HAND_K=400` |
| 2 | 值函数量纲修好之后，探索仍按旧量纲定 | PUCT 探索项 `c·P·√N/(1+n)` 的强度**相对 Q 的量级**定；Q 从 1e-3 回到 ±1 之后旧的 `c_puct=1.414` 明显偏大（旧扫描是在 Q≈0 的树上做的） | `c_puct` 1.414 → **0.7**（类默认 + 界面 + 台架三处） | 头对头 **81.2%**（t=+3.42、材料 +1.0）；c=2.5 对 1.414 = 25.0%（t=−3.74）；对 mcts-800 **93.8%**（Elo +470） | `7895fc3` | `CHESS_PPO_CPUCT=1.414` |
| 3 | 叶子评估只看得见"子力 + PST" | 仓库里有两份手工评估，搜索用的是便宜的 `evaluate()`；`evaluatePositional()`（多 将安全/空间/机动性/士象）**从没进过搜索的叶子**（成本 0.10 → 0.65 µs，相对每次模拟 ≥100 µs 可忽略） | 叶子评估默认改用 **`evaluatePositional()`** | 头对头并账 **40 局 82.5%**（t=+5.61 / +7.00）；对 mcts-800 **96.9%**（15 胜 0 负 1 和、材料 +2.1、Elo +597、t=+15.00） | `8dca158` | `CHESS_PPO_HAND_POS=0` |
| 4 | **conv 那一支静默停在旧口径**（吃不到上面三条） | `makePpomctsVariant()` 里 conv 走 `if (sp->convClass) return new PPOMCTSConvAgent(..., 1.414f, ...)` —— **提前 return** 跳过三段默认值 | c_puct 解析与构造都挪到提前 return 之前，两支共用同一段叶子估值口径；`PPOMCTSConvAgent` 构造默认 `cpuct` 0.7 | 无棋力读数（该支**没有检查点**）；新增回归闸门钉住 | `6dc1048` | —（无权重） |
| 5 | 量 `tok-moe` / `seq-plain` 时"权重载入失败" | 它们的检查点是 **2d 位置编码**（文件自描述）；不给 `--pos-ppo-a=2d` 时打印的是「参数量不匹配…状态编码改了」——**错话** | 台架在"载入失败且没给 `--pos-ppo-a`"时印一条 `[提示] … 先试 --pos-ppo-a=2d` | 工具诊断，不改读数 | `67dc4eb` | — |
| 6 | 界面（`chess.exe`）**从 build 目录启动时一个权重都不载** | 权重路径是相对 cwd 的 `weights/xxx`；2026-12 目录重组把 `weights/` 挪到 `chinesechess/weights/`，`build/…/weights/` 只剩 `_temp_*` ⇒ 界面**静默跑在随机权重上** | `defaultWeightPath()` 加**根目录探测**（只在 cwd 下找不到时才找；找到打印一行 `[weights] 根目录 = …`；找不到则与改动前逐字相同） | 实测：两种 cwd 都 7 组 PPO 权重全载入，且都印 `b=1.00 K=2.00` / `evaluatePositional()` | `42ae8f5` | —（老路径优先） |
| 7 | 其它 PPO 变体"对 mcts-800 胜率低" | **同一个** 1/2/3（同一份 `PPOMCTSAgent` 搜索代码） | 无需各自改动 —— 三处默认值对它们一起生效 | 六支并账 **48 局 46 胜 0 负 2 和 = 97.9%**（逐支 87.5–100%） | `ed3a808`…`f03b73c` | 同 1/2/3 |
| 8 | 想试 MoE-conv+CoT 这一支，但**界面里没有** | 界面 10 个 PPO 变体里 conv 那一支只有"贪婪杀敌"，没有 CoT 档 | 新增 **`AGENT_PPOMCTS_CONV_MOE_COT`**（ConvExperts 1,291,884 参数 / `PpoRewardProfile::Cot` / 复用 `weights/ppomcts_conv_agent.dat` / 预算 `cotMainSims()`=1280 / 显示名「PPO+MCTS (MoE卷积残差+思维链)」） | 对 mcts-800 等时 8 局 **100%（8 胜 0 负 0 和）**、材料 +2.1、Elo +800；界面启动 `[weights] … 212 ms` | `ef817b3` | 界面换回其它档 |
| 9 | 训练信号的天花板：**终局值只有 +1/0/−1**，而和棋占训练局 **87%**；PPO 的 ratio/clip 在跨轮陈旧样本上脆；辅助任务只有 2 个标量信号的 think 头 | 和棋/胜局的终局目标都是常数 ⇒ critic 学不到东西、优势分不出"优势守和"与"劣势侥幸和"；`p_old` 是入库那一刻算的；没有任何"对手视角"的监督 | 参考麻将 agent **Tjong**：① **和棋稠密化** `drawDenseScale` ② **fan backward** `fanBackwardScale`（都乘 `finalScoreLastMover = −Φ(s_end+1)`）③ **AWR** `awrLearnFromReplay`（`w=exp(clamp((G−V)/β))`，复用 `bcGradSparse` 的加权 dlogit）④ 唯一分派口 `learnFromReplayDispatch()` ⑤ **辅助任务"站在对方位置思考决策"**（`auxOppCoef`：用同一个 h 预测对手下一步的决策分布）⑥ **辅助任务 局面评估预测 / 危险棋子预测** ⑦ **SFT→RL 的 β 退火**（β 从 1e6 线性降到目标） | **暂无棋力读数**（本轮只落口径 + 闸门）：`test_reward_diag` §[9] **6 条解析**（和棋 d=0.5 ⇒ +0.297000、胜局 f=0.4 ⇒ +1.227600，与解析值逐位一致）；`test_bc` §[10] **22 条**（β=1e6 ⇒ 权重 0.999999/1.000001；β=0.001 ⇒ 两端真的到 exp(±3)=0.049787/20.085537；P(老师) 0.02155→1.00000）+ §[11] **12 条**（辅助头 137,700 参数、`paramCount` 1,127,333 **不变** ⇒ 权重格式不变、辅助 CE 1.8250→0.0002）+ **统一流程脚本**（SFT→RL 自对弈→评估，四段全通；顺带修 `--mode=train` 不载权重、`--a=ppo --b=ppo` 存盘互相覆盖两处工具缺陷） | `a0fa61d` + `2f9420a` + 本轮 | 五个环境变量全默认 0 = 老口径 |
| 10 | **`bench_vs_mcts` 的"训练前/训练后"读数跨进程不可复现**：同一个检查点、同一条 `--seed=20261218`，三次跑出 **66.7% / 91.7% / 91.7%**（子力差/局 +0.500 / +0.633 / +0.817）⇒ 训练 Δ 无法归因 | `--seed` 只调了 `RL::Random::setSeed`；锚点 `MCTS` 的 EXPANSION/随机模拟与随机开局走 **`std::rand()`**，它的 `srand` 只认环境变量 `CHESS_SEED`，没设就取**墙钟**（= `mcts_sims_scaling` §4 / `dev_sacmoetb_strength` §5.0 那个老病，工具入口没人管） | 新增 `RL::Random::setLegacySeed(unsigned)`（header-only inline，**不调用则逐位不变**）+ `seedLegacySrand()` 让它优先；`bench_vs_mcts` / `bench_agent_arena` / `train_ppo` 的 `setSeed` 旁各补一行 | 实测：不给 `CHESS_SEED` 同一条命令两次 **3胜/0负(+0.600) vs 3胜/1和(+0.350)**；修后三次**逐位相同**（1胜/0和/3负，+0.275/局）且与 `CHESS_SEED=20261218` 一致。`bench_agent_arena`（ppo vs **ab**）**不受影响**（两个 agent 里 0 处 `std::rand()`，复跑 16.7% / 12.5% 逐位相同）⇒ §10.6 的 T11/T12 结论站得住，§7.1/§7.2/§7.3-bis 的 `bench_vs_mcts` Δ 作废 | `d808656` | 不调用 `setLegacySeed` 即回旧行为 |
| 11 | **训练在毁 SFT 先验**：与 ab-4 的**选点一致率**从 22.0% 一路掉到 2.5%（≈随机），而 24 局胜负看起来"没变化"（仍 ~14.6%） | AWR 的标签是**自己 400 模拟搜索**的访问分布（叶子 = 手工评估 + 同一份先验 ⇒ 比 SFT 先验更弱）⇒ 加权 CE 等于"把自己蒸馏成更弱的自己"；在线 PPO 那一支有 ratio/裁剪（信任域）+ GAE，不会一路漂走 | ① 探针接上 MLP：`bench_policy_agreement --backbone=mlp`（**1 分钟 / 200 固定局面**，se 2.9%，随机水平 3.5%）② AWR 判据读数 `awrLastWMin/Max/Mean` + `|G−V|` 均值（`train_ppo`/`bench_vs_mcts` 报告）③ `CHESS_PPO_AWR_ADV_BASELINE=<rate>`（EMA 基线，把"经 V 耦合"与"critic 批尾回归"分开测） | 探针（未训练 **22.0% / 起点 35.0%**）：AWR 20 局 18.5%、β=2.0 17.5%、critic 冻结 16.0%、lr=1e-4 21.5%、**AWR 关掉 25.5% / 起点 45.5%**；60 局 20.0% / 15.0%，300 局 10.5%，590 步 **2.5%**，1770 步 5.0%。价值侧（叶子 `--hand-blend-ppo-a`，24 局 vs ab-4）：**b=1.0 16.7% / b=0.5 6.2% / b=0（纯 critic）2.1%** ⇒ 价值头这条路本身是坏的 | `8da0bc2` | 不设 env 即老口径；AWR 关掉 = 不设 `CHESS_PPO_AWR_BETA` |
| 12 | **AWR 的位置错了**：它和 RL **共用同一个更新槽位**（`learnFromReplayDispatch` 互斥分派）⇒ 每局都在用 AWR 更新 | 用户口径：**AWR 应在 SFT 之后执行，不该和 RL 并发**。实测支持这一条：环内 AWR 把先验一致率 22.0%→18.5%、40 局对 MCTS-800 从 84.2% 掉到 **45.9%**；顺带训 critic 再掉 24.8pp | 新增 **`train_awr`** 独立阶段（采集 → 离线加权回归、**critic 冻结** → 存盘），流水线改成 SFT→**AWR 阶段**→RL(在线 PPO)；`train_ppo` 仍保留环境变量那条旧口径（复现旧读数用）并打 WARN | 40 局配对（同一批开局、同随机流、MCTS-800）：**base 84.2% / AWR 阶段 79.5%（β=0.5）/ 78.4%（β=2.0）/ 在线 PPO 68.4% / 环内 AWR 45.9%** ⇒ 阶段化把破坏缩到 −4.7pp，但**没有任何训练配置让棋力变强**；最强配置仍是"不训练"。探针（一致率）与棋力分家：阶段化 AWR 一致率 22.0→24.5% 却仍 0 胜于 24 局对 ab-4 | `83f396e` `de99fdd` `ad4fe81` | `-AwrStageUpdates=0`（默认跳过 AWR 阶段） |
| 13 | 想靠 **critic** 救价值侧（叶子上用 `--hand-blend-ppo-a < 1`），但放进去更差 | critic 即使蒸馏到对 ab-4 静态分 **R²≈0.78**，对**搜索 Q** 的秩相关 ρ 只有 **0.18~0.22** ⇒ 排不动搜索的孩子；而叶子用它 = 全负 | `bench_ppo_distill --backbone=mlp --load=`（**actor 哈希逐位不变**，已验）+ b 扫描 + **`bench_value_rank` 的 ρ/top-1 当闸门**（过不了就别进棋力对局） | 叶子 b：**1.0 → 16.7%**（自检复现）/ 0.5 → **6.2%** / 0.25 → **0.0%** / 0.0 → **2.1%（shallow）/0.0%（deep，24 局无和棋）**；蒸馏留出 MSE 0.0418→0.0093（shallow）、0.1244→0.0395（deep）；ρ(V,Q) 0.176 → 0.181 → **0.224** | 默认 `b=1.0`（纯手工评估）不动 |
| 14 | **两套口径混着用了**：`bench_vs_mcts` 的 40 局读数（84.2% 那批）一直在 **b=0 / critic 叶子** 下测，而界面是 **b=1.0 / 手工评估** | `leafHandBlend` 的**类默认是 0**，而 `bench_vs_mcts` 从没设过它（只有界面工厂与 `bench_agent_arena --hand-blend-ppo-a` 设） | 给 `bench_vs_mcts` 补 `--hand-blend=<b>`（**默认 0 = 既有读数逐位不变**）并在启动打印 `叶子估值: leafHandBlend=…`；补 b=1.0 口径的 120 局读数；顺手把手工评估拆成 14 维特征 + 最小二乘拟合（`bench_eval_fit` + `CHESS_EVAL_WEIGHTS` + 等价性断言） | **b=0（critic 叶子）**：训练把 MCTS-800 从 84.2% 打到 45.9%/36.8%、先验一致率 22%→2.5%；**b=1.0（界面口径）**：训练**中性**（对 ab-4 14.2% vs 15.4%、头对头 52.1%，各 120 局），且 MCTS-800 在此口径**饱和**（40/40）。拟合手工评估权重：R² 0.351→0.460 但棋力**变差**（ab-4 14.2→10.8%、ab-3 42.9→34.6%） | `a058b3d` `1726e4c` `819c78d` | `--hand-blend=1.0` 即界面口径；`CHESS_EVAL_WEIGHTS` 不设即手写权重 |
| 15 | **想把叶子评估"学出来"（静态分 / critic 蒸馏 / 对局结果三种监督都试过）** | 手写评估不是要被拟合准的估值，而是**与 `leafHandK=2.0`、`c_puct=0.7`、1600 模拟配好的量**；R²/对数损失只量排序与校准，量不到"tanh 饱和形状 × PUCT 探索项" | 新增 `bench_eval_fit`（静态分最小二乘 + **对局结果逻辑回归**，岭拉向手写权重、按局留出）+ `CHESS_EVAL_WEIGHTS` 覆盖 + `test_reward_diag` 等价性闸门 | 静态分拟合 R² 0.351→0.460 → 棋力 ab-3 42.9→**34.6%**；对局结果拟合 对数损失 0.606→0.504、方向正确率 75.0→**80.3%** → 棋力 ab-3 **25.0%**、ab-4 14.2→**10.0%**；尺度控制（K=4）拟合最好 30.8% < 手写 42.9%，且手写 K=4 只有 30.0% ⇒ **K=2.0 是配好的** | `0b8e4d9` `a99161f` `4f7fdc8` | `CHESS_EVAL_WEIGHTS` 不设即手写权重；`--hand-k-ppo-a` 默认 2.0 |

**一句话**：把叶子估值里"手工评估"的**量纲**、**探索常数**、**评估内容**三处口径修对（都是**默认值**
层面的改动，**没有训练、没有加参数、没有动网络**），对 mcts-800 从 **41.7% → 96.9%**；
七支 PPO 变体全部决定性胜出。

---

## 1. 问题 1：`leafHandK` 量纲差约 200 倍（本轮唯一真正的 bug）

### 1.1 症状

- 等时 1056 ms/步（= mcts-800 的等价时间）、48 局：**41.7% [28.8, 55.7]**，
  2 胜 10 负 36 和，**材料 −1.03**（五批 CI 全段为负）。
- 直读：**"守得住平、赢不下"**（75% 和棋、胜:负 = 1:5、每局都在掉子）。

### 1.2 根因（三行算术，不需要先跑实验）

```
Chess::evaluate() 的单位 = Stone::value_*  →  車 0.5 / 马 0.3 / 炮 0.3 / 兵 0.1 / 士象 0.2
单方全部非将子力 = 3.5，再加 PST（每子 ≤0.22）  ⇒  量程约 ±4.5      （不是注释里写的 ~10³）
K 取了 400（auto 挡还会涨到 3200）  ⇒  tanh(v_hand / K) 最大 9.9e-3、中局典型 5e-4
同一棵树里的另两项：终局真值 ±1、PUCT 探索项 c·P·√N/(1+n) 是 O(0.1–1)
```

⇒ **手工评估实际上没有进搜索**。`leafHandBlend=1.0` 那一档的真实语义是
"**先验 + 探索 + 一步杀检测**"，与 `b=0`（把 critic 关掉）是同一件事的两种说法。

这同时解释了三条历史读数（它们当时被误读成别的东西）：

| 旧读数 | 当时的解释 | 真实原因 |
|---|---|---|
| `leafHandK` 200/400/800 **逐局相同** | "K 不敏感" | 三档 `tanh` 都在 1e-3 量级 ⇒ 都没起作用，差别只是**平局打破次序** |
| 800 模拟下 K=400 → 5.0%、K=2000 → 25.0% | "tanh 饱和"（并据此做了 auto-K） | 同上：不是剂量反应，是平局打破 |
| 加模拟（64→256）无改善 | "价值头排序不可信" | 那一档的"价值"本来就是 0；真正不可信的是这条解释 |

### 1.3 优化方法

- `PPOMCTSAgent::leafHandK` 默认 **400 → 2.0**，与仓库既有的势能归一**同源**：
  `stone.h` 的 `REWARD_POTENTIAL_SCALE = 2.0`（"单个車 0.5 → 0.24、明显优势 3.0 → 0.90"）；
  别处（DQNAB / EVAB）用的是 3.0，也是同一量级 —— **全仓只有 PPOMCTS 这一处是 400**。
- `leafHandKAuto` 默认 **true → false**（它的依据就是上面那条被作废的读数）；开关保留，
  规则下限从常数 `8` 改成 `base/8`（8 是 KBase=400 时代的数）。
- `CHESS_PPO_HAND_K` 的取值下限 `>1.0` → `>0.01`（否则 0.5 / 1.0 这两个修正后的合法档会被
  静默换回 400 —— "旋钮打下去没反应"）。
- 台架的 K 打印改成**从 agent 对象读**（原来写死 `400.0f`，真默认改了就会打错）。

### 1.4 读数（同轮、同二进制、等时时间闸、同一检查点 seq/2d）

**头对头（K=2.0 vs K=auto≈3200）**：`--a=ppo --b=ppo` 两侧 b=1.0、等时 150 ms、40 局配对开局
= **65.0%**（12 胜 0 负 28 和）、材料 **+2.0 [+1.86,+2.21]**、配对 **t=+4.49**、等时比 1.00×。

**对 mcts-800（等时 1056 ms，16 局）**：**87.5% [64.0, 96.5] decisive**
（12 胜 0 负 4 和、12 局全将杀、材料 **+2.4 [+1.91,+2.96]**、Elo **+338**）。

**K 剂量扫描**（20 局配对/臂、锚 = K=2.0）：0.5 → 47.5%（t=−0.43）、1.0 → 50.0%（t=0.00）、
**4.0 → 27.5%（t=−3.86）、8.0 → 40.0%（t=−2.45）** ⇒ **好区间 [0.5, 2]，K≥4 显著变差**。
方向与旧 auto-K 的假设（"K 要随预算放大"）**正好相反**。

---

## 2. 问题 2：`c_puct` 必须在值函数量纲修好之后**重扫**

**为什么**：PUCT 探索项 `c·P·√N/(1+n)` 的强度是**相对 Q 的量级**定的（`ppomcts_agent.cpp`
自己的注释就这么写）。问题 1 之前 Q ≈ 0 ⇒ 探索项恒占优 ⇒ §6 候选 5 那次扫描**等于在"Q≈0 的树"
上量的**，它给出的"1.414 不用改"作废。

**读数**（等时 150 ms、16 局配对/臂、两侧 b=1.0 K=2.0）：

| 臂 | 得分率 | 配对 t | 材料差 | 判读 |
|---|---|---|---|---|
| **c=0.7** 对 c=1.414 | **81.2%** | **+3.42** | **+1.0 [+0.42,+1.55]** | **显著更好** |
| c=2.5 对 c=1.414 | **25.0%** | **−3.74** | −1.1 | **显著更差** |
| c=0.35 对 c=0.7 | 62.5% | +1.08 | 分不出 | 不显著 |
| c=0.5 对 c=0.7 | 56.2% | +0.55 | +0.5 | 不显著 |

⇒ **好区间 [0.35, 0.7]**，取 **0.7**（区间里探索最强的一端 = "证据已钉住 1.414 太大"之后
的保守端点）。落在三处：`PPOMCTSAgent` 构造默认、界面 `makePpomctsVariant()`、
台架构造点（`--cpuct-ppo-a/b` 仍可逐侧覆盖）。**`MCTS` 基线（`MCTS(chess, 1.414)`）没动**
—— 它是随机回放的无模型基线，不是本 agent。

对 mcts-800：**93.8% [71.7, 98.9]**（14 胜 0 负 2 和、材料 +2.6、Elo +470、配对 t=+10.69）。

---

## 3. 问题 3：搜索的叶子评估**没有局面项**

仓库里有两份手工评估：

| 函数 | 内容 | 成本 | 谁在用它 |
|---|---|---|---|
| `Chess::evaluate()` | 材质 + PST | 0.10 µs | ABAgent / EVAB 的叶子、**（改动前）PPOMCTS 的搜索叶子** |
| `evaluatePositional()` | 上面那份 **+ 将安全 / 空间 / 机动性 / 士象完整**（被将军 ±0.5、九宫受攻格、攻击对方将格、缺士象） | 0.65 µs | 2026-11 为势能 Φ 写的，**从没进过搜索的叶子** |

局面项是**刻意**排除在 AB 叶子之外的（会让 AB 单步 0.5 s → 1.27 s），但搜索叶子里多 0.55 µs
相对一次模拟 ≥100 µs 可以忽略（而且 `b=1.0` 已经省掉了 critic 前向）。

**读数（头对头：A=含局面项 vs B=`evaluate()`）**：

| seed | 局数 | 得分率 | 配对 t | 材料差 |
|---|---|---|---|---|
| 20261221 | 16 | **87.5%** | **+5.61** | +1.0 [+0.66,+1.33] |
| 20270101 | 24 | **79.2%** | **+7.00** | +0.8 [+0.42,+1.21] |
| **并账** | **40** | **82.5%**（27 胜 1 负 12 和） | — | 两批 CI 都整段为正 |

对 mcts-800：**96.9% [75.9, 99.7]**（**15 胜 0 负 1 和**、材料 +2.1 [+1.47,+2.71]、
Elo **+597**、配对 t=+15.00）。

落地：`PPOMCTSAgent::leafHandPositional` 默认 **true**（只影响 `leafHandBlend>0` 那条路）；
界面默认同值、`CHESS_PPO_HAND_POS=0` 回退；台架 `--hand-pos-ppo-a/b=0|1`。

---

## 4. 问题 4：conv 那一支**静默停在旧口径**

```cpp
if (sp->convClass) { return new PPOMCTSConvAgent(..., 1.414f, ...); }   /* 提前 return */
```

一次提前 return 把 1/2/3 三段默认值**全跳过** ⇒ 只有 `PPOMCTSConvAgent` 停在
b=0（叶子值全靠 critic）、c_puct=1.414、叶子只走 `evaluate()`。

修法：c_puct 解析 + 构造都挪到提前 return 之前，两支**共用同一段**叶子估值口径；
`PPOMCTSConvAgent` 构造默认 `cpuct` → 0.7f。
**新增回归闸门**（`test_gui_seq_wiring` 新 **[12]** 节）：对 10 个 PPO 变体逐个建实例并断言
`b=1.0 & K=2.0 & 局面项 & c_puct=0.7` —— **103 条断言 / 0 失败 / exit 0**。
（写这条断言时踩了一个小坑：`c_puct` 是 `float`，`(double)0.7f` 是 0.699999988…，
第一版写 `c == 0.7` 让 10 个变体**全部假失败**；是"把两侧的值印出来"当场看出来的。）

⚠ 这一支**没有可用检查点**（前缀 `weights/ppomcts_conv_dense_agent.dat` 盘上无文件，
新结构从空网起步）⇒ 只做"口径对齐"，**没有棋力读数**。

---

## 5. 问题 5：`tok-moe` / `seq-plain` 的 **2d 位置编码**载入陷阱

- 位置编码模式是**文件自描述**的一部分：`ppomcts_seq` / `ppomcts_tokmoe` / `ppomcts_seqplain`
  都是 **2d**。
- 不给 `--pos-ppo-a=2d` 时报的是

```
[weights] ..._actor: 参数量不匹配 (文件 797947 个元素, 当前网络 802491 个)
          —— 层类型一样但**维度不同**, 典型的来源是状态编码改了 (例如加了规则上下文平面)
```

—— **那句话在这种情形下是错的**（我先按它去查状态编码，绕了一圈才试出 2d）。
- 修法（工具）：台架在"载入失败且 `--pos-ppo-a` 为空"时多印一条
  `[提示] … 先试 --pos-ppo-a=2d`。

---

## 6. 问题 6：界面**从 build 目录启动就载不到权重**（静默跑随机权重）

- `chess.exe` 的权重路径是 `weights/xxx`，**相对 cwd**；2026-12 把 `weights/` 挪到
  `chinesechess/weights/` 之后，`build/…/weights/` 只剩测试写的 `_temp_*`。
- 实测（`QT_QPA_PLATFORM=offscreen`）：

| cwd | 结果 |
|---|---|
| `chinesechess` | 7 组 PPO 权重全载入（`[weights] PPO+MCTS: 329 ms` / tok-moe 115 / mlp-cot 430 / mlp-kill 429 / seq-mlp 471 / seq+tok-moe 117 / seq-plain 98），且每支都印 `[PPOMCTS] 叶子估值手工混入: b=1.00 K=2.00` + `= evaluatePositional()` |
| `build/…/Release`（仓库自己的 `tools/verify_*.ps1` 就是这么启） | **`[selfcheck] 没有已加载的模型 (weights/ 下没有权重文件…)`**，一行 `[weights] … ms` 都没有 |

- 修法：`defaultWeightPath()` 加**根目录探测**（**只在 cwd 下找不到时才找**；候选 =
  可执行文件旁 / `../..` / `../../..` / `../../../chinesechess/weights` / cwd 下
  `chinesechess/weights`；找到就印一行 `[weights] 根目录 = …`，一个都没找到 ⇒ 与改动前
  **逐字相同**）。探测用 `agentWeightFilesOf()` 同一份名字 + 递归保护。

---

## 7. 问题 7（不是各自的病）：其它 PPO 变体

它们是**同一份** `PPOMCTSAgent` 搜索代码（conv 除外）⇒ 1/2/3 的默认值**一起**生效。
等时 1056 ms（= mcts-800）、8 局配对开局、每支一次提交：

| agent | 检查点 / 骨干 | 得分率 | 局分 | 材料差 | Elo |
|---|---|---|---|---|---|
| seq-plain | `ppomcts_seqplain_agent.dat` / `seq-plain` 2d | **100.0%** | 8-0-0 | +2.75 | +800 |
| seq-mlp | `ppomcts_seqmlp_agent.dat` / `seq-mlp` 2d | **100.0%** | 8-0-0 | +2.4 | +800 |
| mlp-cot | `ppomcts_mlp_cot_agent.dat` / `mlp`（+C2 复核） | **100.0%** | 8-0-0 | +1.5 | +800 |
| mlp-kill | `ppomcts_mlp_kill_agent.dat` / `mlp` | **100.0%** | 8-0-0 | +2.5 | +800 |
| tok-moe | `ppomcts_tokmoe_agent.dat` / `tok-moe` 2d | **87.5%** | 6-0-2 | +2.65 | +338 |
| tok-moe-kill | `ppomcts_tokmoe_kill_agent.dat` / `tok-moe` 2d | **87.5%** | 6-0-2 | +2.5 | +338 |
| **合计** | — | **97.9%** | **46 胜 0 负 2 和（48 局）** | 六格 CI 全段为正 | — |

另有等时 150 ms 的 8-agent 筛选（每 agent 8 局、共 56 局）**0 负**、材料每格 ≥ +1.9。

---

## 8. 优化方法：这次是怎么找出来的（可复用的四步）

1. **先把"没坏"的部分钉死**：本轮之前先证明过流程/梯度没回归（同种子逐局相同、
   `test_grad` 两边都 15/0）、装置本身也修过（时间闸等时比 1.00×、MCTS 基线播种）。
   ⇒ 于是"胜率低"只能是搜索/估值口径的问题，不是训练坏了。
2. **从"值"的三个环节逐个查量纲**：叶子的值从哪来（`b`）、怎么折到 [−1,1]（`K`）、
   搜索怎么用它（`c_puct`）。三者都是"**相对量**"，所以**任何一个量纲错，另外两个的
   历史读数就全废** —— 这就是为什么"重扫"是必须的，不是选项。
3. **判据用"同轮、同二进制、等时、配对开局"的头对头实验**：
   跨批比较在这里不可靠（CI 大面积重叠会让剂量读数变噪声，历史上就把平局打破读成了
   剂量反应）。有配对时优先看**配对 t**（|t|>2.04 才够 0.05）与**材料差 CI**。
4. **和棋会吃掉分辨力**：75% 和棋的批次里，**材料差**往往比得分率更能分辨
   （前几批 150/1056 ms 的材料差 CI 都是整段为负，而得分率 CI 跨 50%）。

### 8.1 明确**无效**的方向（别重复走）

| 方向 | 读数 | 结论 |
|---|---|---|
| 加搜索预算（64→256、MCTS 64→400） | 7.5% / 0.0% | 无效（当时值信号 = 0） |
| 叶子价值缩放 `leafValueScale` 0.5/1.0/2.0 | 25.0%/32.5%/27.5% | inconclusive |
| `b=0.5`（critic 与手工评估各一半） | 18.8% | 与 b=0 分不开（等比混合不改变次序） |
| 换骨干（seq vs mlp） | 37.5% | inconclusive |
| **T2 根选点按 Q 出招**（零参数） | 59.4% → **0–3%**（修好量纲后重测 **34.4%**，t=−2.38） | **No-Go**：访问数本身就是更强的信号（含 先验×价值×搜索深度） |
| `K ≥ 4` | 4.0 → 27.5%、8.0 → 40.0%（对锚 2.0） | 显著更差 |
| `c_puct ≥ 1.0` | 2.5 → 25.0%（对 1.414） | 显著更差 |

### 8.2 仍然没解决的（别当成已解决）

- **对 `ABAgent`（depth 2）仍 0–2.5%**（修好量纲后重测：sims=64 → 0.0%、sims=400 → 2.5%，
  材料 −1.5/−2.1）。AB 用的是**同一份 `evaluate()`** ⇒ 差距在**搜索结构**
  （浅层 alpha-beta + 剪枝 vs AZ 式模拟），不在叶子估值。
- ~~**三支没有检查点**~~ ⇒ **2026-12-20 全部补齐**：
  - `AGENT_PPOMCTS_MLP` → `weights/ppomcts_mlp_agent.dat`（载入成功）
  - `AGENT_PPOMCTS_SEQLOOP` → `weights/ppomcts_seqloop_agent.dat`（**2d**，必须 `--pos-ppo-a=2d`）
  - `AGENT_PPOMCTS_TOKMOE_SHARED` → **本轮新训** `weights/ppomcts_tokmoe_shared_agent.dat`
    （`train_bc --agent=ppo-tokmoe-shared --pos=2d --positions=2000 --depth=3 --epochs=8`，
    BC 留出 CE 3.7938 → 2.6123、top-1 39.75%；载入要带 `--hier --think` 才与盘上形态一致）
  （`AGENT_PPOMCTS_CONV` **2026-12-19 已补**：`_t41_conv_noattn/attn/warm`，见 conv 文档 §11。）
  ⚠ 这三支的**棋力**读数仍只有一个（conv 支，见 R16）；`mlp`/`seqloop`/`tokmoe-shared` 只有
  "能载入"这一层证据。`tokmoe-shared` 的 BC 保真度读数齐了 ⇒ 可以进棋力对照了。
- **~~`b=0.5`（critic 与手工评估混合）在修好量纲后没重测~~** ⇒ **已测**（tjong 文档 §11.3）：
  对 ab-4 的 24 局里 **b=1.0 → 16.7% / b=0.5 → 6.2% / b=0.0 → 2.1%** ⇒ "掺一半 critic"
  直接掉一半，**临界只能取 b=1.0**。
- **~~critic 还有没有意义~~** ⇒ **已回答（否）**：把 critic 蒸馏到 ab-4 静态分 R²=0.78 之后，
  叶子 b<1 仍然全 ≤6.2%；`bench_value_rank` 的 ρ(V, 搜索 Q) 只有 **0.176 → 0.224**
  ⇒ 瓶颈是**监督目标**（静态分 ≠ 搜索 Q），不是"critic 没训"。见 tjong 文档 §11.8。
- **2026-12-19 新增的未解决项**（详见 tjong 文档 §12 的 R14–R17）：
  - ~~**R14** 空间注意力只有**进程级**环境变量 ⇒ 同一进程里两臂不能一开一关，
    **conv+注意力 vs conv 的配对头对头做不了**~~ ⇒ **已做（2026-12-20）**：
    per-agent 开关（`convSpatialAttn` 构造参数 + `ConvSpatialAttnScope`），
    `test_conv_resnet [5c]` 11 条断言（同一进程两网 820,024 vs 819,948 = 19×4、
    交叉载入被拒）+ 台架 `--spatial-attn-ppo-a/b` 一开一关实测共存。
    **配对头对头现在能跑了**（读数待在 R16 的 ≥300 局里一起出）；
  - ~~**R15** `ppomcts_conv_dense_agent.dat` **载不进**（`--backbone=conv-dense` 时
    actor/critic 都被拒）~~ ⇒ **已修（2026-12-20）**：台架把 conv 系的通道数一律取 64，
    而盘上那份是 **32 通道/6 块**（actor 698,775 vs 建出来 872,119）⇒ 形状指纹拒载。
    `ConvDense` 现在默认 32（= 界面 `PPOMCTSConvAgent` 那一档）+ 载入失败时印通道数提示；
    `train_bc --agent=ppo-convd` 同步（文档写 32、实现是 64 的那个错位）；`test_gui_seq_wiring`
    新增 3 条断言（110/0）；
  - ~~**R16** conv 支只有一档 120 局读数（37.9/40.0/41.2/37.9%），CI ±9pp 全部重叠 ⇒ 要 ≥300 局**~~
    ⇒ **已出（2026-12-20）**：300 局/臂（同 seed、同 150 配对开局、两臂并行）
    **attn 37.2% [31.9,42.8]（配对 t=−6.85）** / **noattn 39.3% [34.0,45.0]（t=−5.30）**
    ⇒ 两支都**决定性负于 ab-3**；注意力按开局配对 **−2.2pp（t=−0.83，不显著）**，
    **没有"注意力有用"的证据**；T43 那批 120 局与本次同档 ⇒ 没有回退。
    工具：`chinesechess/tools/arena_r16_conv300_2026_12_20.ps1`；
  - ~~**R17** 8 个 bench 工具各自手写 `--backbone` 字符串判断（仓库已有 `parseBackbone()`）~~
    ⇒ **已做（2026-12-20）**：7 个工具统一改走 `parseBackbone()`，并抓到一处
    **真错映射**（`train_awr` 把 `--backbone=conv` 映成 ConvDense ⇒ 载 ConvExperts
    检查点必失败却看着像"权重不兼容"）；`bench_ppo_moe_balance` 的不认识名字从
    "警告后按 mlp 处理"改成**响亮退出**。

---

## 9. 复跑清单（想核对这些读数就跑这几条）

```bat
set B=E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release
cd /d %B%
set W=../../weights/ppomcts_seq_agent.dat

:: ① 对 mcts-800（等时 1056 ms/步）—— 现在默认就是最优配置，不需要 --hand-k / --cpuct
bench_agent_arena.exe --mode=match --a=ppo --b=mcts --games=16 ^
  --timebox-a=1056 --timebox-b=1056 --plies=120 --opening=4 --seed=20261221 ^
  --paired-openings --backbone-ppo-a=seq --pos-ppo-a=2d ^
  --load-a=%W% --hand-blend-ppo-a=1.0

:: ② 头对头：K=2.0 vs K=auto（回到"量纲错"那一档）
... --a=ppo --b=ppo --timebox-a=150 --timebox-b=150 --games=40 --plies=160 ^
    --hand-blend-ppo-a=1.0 --hand-k-ppo-a=2.0 --hand-blend-ppo-b=1.0

:: ③ 头对头：c_puct 0.7 vs 1.414
... --cpuct-ppo-a=0.7 --cpuct-ppo-b=1.414

:: ④ 头对头：局面项开 vs 关
... --hand-pos-ppo-a=1 --hand-pos-ppo-b=0

:: ⑤ 其它 agent  vs mcts-800（tok-moe / seq-plain / seq-mlp / mlp-cot / mlp-kill / tok-moe-kill）
... --backbone-ppo-a=tok-moe --pos-ppo-a=2d --load-a=../../weights/ppomcts_tokmoe_agent.dat
```

脚本（仓库内，可复跑）：`chinesechess/tools/arena_k_scan_2026_12.ps1`、
`arena_cpuct_scan_2026_12.ps1`、`arena_followup_2026_12.ps1`、
`arena_agent_screen_2026_12.ps1`、`arena_agents_vs_mcts800_2026_12.ps1`。

界面验证（不用显示器）：

```powershell
$env:QT_QPA_PLATFORM='offscreen'
Start-Process chess.exe -WorkingDirectory <build 目录或 chinesechess 目录> -RedirectStandardError gui.err
# 期望 stderr 里有: [weights] PPO+MCTS: … ms  与  [PPOMCTS] 叶子估值手工混入: b=1.00 K=2.00
```

---

## 10. 回归闸门（这批默认值现在由什么钉住）

| 闸门 | 钉住什么 | 读数 |
|---|---|---|
| `test_gui_seq_wiring` **[12]** 节 | **10 个 PPO 变体的界面构造点**都给出 `b=1.0 & K=2.0 & 局面项 & c_puct=0.7`；类默认 `leafHandK=2.0 / leafHandPositional / leafHandKAuto=false / leafHandBlend=0` | 107 断言 / 0 失败 |
| `test_reward_diag` **[9]** 节（本轮新增） | §T3 的终局稠密化：默认全 0 时和棋回报**恰好** 0 / 胜局恰好 γ；`drawDenseScale`、`fanBackwardScale` 的值与解析式逐位一致；fan 不碰和棋、不吃自举局 | **27 项检查 / 0 失败**（`--games=1 --sims=8 --moves=20`） |
| `test_bc` **[10]** 节（第二轮新增） | §T2 的 AWR：`dlogit(w)=w·dlogit(1)`、权重端点、无合法集跳过 + 空批不动优化器、β→∞ 退化成 BC（P(老师) 0.02155→1.00000） | **218 断言 / 0 失败**（原 167 + 22 AWR + 12 辅助 + 17 新辅助/退火） |
| `test_bc` **[11]** 节（第二轮新增） | §T5 的辅助任务：默认不建头、开了头但 `paramCount()` **不变**（权重格式不变）、目标落空跳过、辅助 CE 1.8250→0.0002（头真的在学）、系数 0 时不算一分钱 | 同上 |
| `test_bc` **[12]** 节（第三轮新增） | §T5 的另两个辅助任务 + §T6 退火：头 17/1547 参数、`paramCount` 1,127,333 不变、局面评估 MSE 0.19567→0.07933、危险棋子 CE 0.99809→0.37500、NaN/越界目标跳过并计数、β 退火 ep0=1e6 / ep50=500000.25 / ep100=0.5 / ep250=0.5 | 同上 |
| `test_bc` **[13]** 节（第四轮新增） | **端到端**（真 `trainSelfPlay` → `commitEpisode` → 池子 → AWR+三个辅助头）：池 80 条、目标 对手 38 / 评估 40 / 危险 38（真丢子 12）、AWR 样本 16、只开 DANGER 也有 38 条、退火 10000.0→5000.2 | **231 断言 / 0 失败** |
| `tools/verify_tjong_2026_12_18.ps1`（第四轮新增） | **逐项验证 16 项**：6 条套件回归（含 `test_ppomcts` 694 s）+ 7 条旋钮冒烟（每个环境变量必须被真读到）+ 零值==不设（同种子同开局对，得分行完全相同） | **16/16 PASS**（见 `docs/tjong_style_training_2026_12.md` §6） |
| `test_conv_resnet` **[5b]** 节 | P26 空间注意力：关/开 44,275 / 44,294 参数、MAC 3,968,640 / 3,978,900、初始掩码 0.880797、attn.w FD 2.59e-3、开着往返 0.000e+00 | **47 断言 / 0 失败** |
| `test_ppomcts` 全量（24 节） | `leafHandBlend=0` 的**默认路径**与 PUCT 相关断言没被碰坏 | 24/24 PASS / exit 0 / 683–728 s |
| 快速 `ctest -j 4`（排除 6 个 slow） | 全仓 | **39/40**（唯一失败是既存的 `test_value_head [1]`，已归因 = P18） |
| 2026-12-20 `ctest -LE slow`（R14/R15/R17/R4 那一轮之后） | 全仓 | **38/39 通过**（2052 s；唯一失败仍是既存的 `test_value_head`）；同轮 `test_conv_resnet` **58 断言 / 0 失败**（新增 `[5c]` 11 条 = R14）、`test_gui_seq_wiring` **110 断言 / 0 失败**（新增 3 条 = R15）、`test_mixed_opponents` **78 断言 / 0 失败**；全量构建 743 步 exit 0 |
| `test_seed_determinism` 第三段（2026-12-19 新增） | `RL::Random::setLegacySeed`：**环境里没有 `CHESS_SEED`** 时两次跨进程运行的 MCTS 走法序列逐字节相同（工具 `--seed` 那条入口）；阴性对照 `SEED_DET_NEGATIVE=1`（换种子）必须失败 | **9 断言 / 0 失败**（阴性对照 3 失败） |
| `bench_vs_mcts` 的 `[自检]` 行（2026-12-19 新增） | ③（**重新载回原权重**）与 ①（训练前）必须**逐位相同** —— 钉住"①②③ 三段从同一颗种子重播随机流"；不同就印"这条读数不能用" | 修后三臂都印 `是`（9/1/2 材料 +4.20 两边同）；修前 ③ 与 ① 差 **15.0~31.7pp** |
| `bench_policy_agreement --backbone=mlp`（2026-12-19 新增） | **先验的量具**：MLP 检查点的选点一致率（200 固定局面、80 模拟、参照 AB 深度 4、1 分钟）—— 这是唯一能分辨"训练动了策略"的量具（24 局胜负分辨不出 22%→2.5%） | 未训练 **22.0% ± 2.9** / 起点 35.0% / 随机水平 3.5%；60 局后 20.0%/15.0%，300 局 10.5%，590 步 **2.5%** |
| `test_bc` §T24（2026-12-19 新增） | AWR 批读数 + EMA 基线：`awrLastVMean` == **更新前**的 V、`|G−V|` 均值与 `|G−V₀|` 一致、rate=1 时 w == `exp(1.5)=4.481689`、ref 事后被更新成 G、ref 追上 G 后 w 恰好 1.0 | **278 断言 / 0 失败**（+12） |
| 编码闸门 `check_text_encoding.ps1` | 全仓文本 | 852 文件全绿 |
| 全量构建 | 778 步 | exit 0 / 0 error |

---

## 11. 回退与开关（全部不需要改代码）

| 开关 | 作用 | 默认 |
|---|---|---|
| `CHESS_PPO_HAND_BLEND=0` | 关掉叶子手工评估（回到 critic 说话的老路径） | 开（b=1.0，界面） |
| `CHESS_PPO_HAND_K=400` | 回到**错量纲**那一档（只用于复现历史读数） | 2.0（K 固定） |
| `CHESS_PPO_CPUCT=1.414` | 回到旧探索常数 | 0.7 |
| `CHESS_PPO_HAND_POS=0` | 叶子评估退回 `evaluate()`（去掉局面项） | 开（`evaluatePositional()`） |
| `CHESS_PPO_AWR_BETA=f` | 训练更新换成 **AWR**（加权回归，β 是温度；不设 = 老 PPO 路径） | 0（关） |
| `CHESS_PPO_AWR_CLIP=f` | AWR 权重的 exp 指数端点裁剪 | 5.0 |
| `CHESS_PPO_DRAW_DENSE=f` | **和棋稠密化**系数（和棋终局值 += f×`scoreLastMover`） | 0（关） |
| `CHESS_PPO_FAN_BACK=f` | **fan backward** 系数（分胜负终局 += f×`scoreLastMover`） | 0（关） |
| `CHESS_PPO_AUX_OPP=f` | **辅助任务**（对手决策预测）系数；头在建网时决定 ⇒ **必须进程启动前设** | 0（关） |
| `CHESS_PPO_AUX_EVAL=f` | **辅助任务**（局面评估预测）系数；同上要在启动前设 | 0（关） |
| `CHESS_PPO_AUX_DANGER=f` | **辅助任务**（危险棋子预测）系数；同上要在启动前设 | 0（关） |
| `CHESS_PPO_AWR_BETA_START=f` + `CHESS_PPO_AWR_ANNEAL_EPISODES=N` | **SFT→RL 退火**：β 从 f 在 N 局内线性退到 `CHESS_PPO_AWR_BETA`（β→∞ 就是纯监督） | 0（不退火） |
| `--hand-blend-ppo-a/b` / `--hand-k-ppo-a/b` / `--hand-pos-ppo-a/b` / `--cpuct-ppo-a/b` | 台架逐侧覆盖 | 不传 = 用 agent 默认 |
| `--timebox-a/b=MS` | 等时时间闸（等时结论一律用它；`--sims` 只管可复现对拍） | 关 |
