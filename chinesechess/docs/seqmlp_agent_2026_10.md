# 新 agent：序列Transformer提特征 + 全局摘要适配 -> 稀疏MoE(MLP专家)（2026-10 第五轮）

> 用户口径：**"整理以上方法实现新的 agent，实现全新的 Transformer 适配方案，
> MLP 专家也同样适配优化。"**（承接同轮的两份评估：seq 提特征再进 MoE 的成本/证据评估，
> 以及"router 输入 token 隐表示 + 少量全局摘要是否更好"）
>
> 一句话：把序列 Transformer 降级为**特征提取器**，在它和稀疏 MoE 之间加一层
> **741 参数/网的全局摘要适配层**（逐平面均值/最大值 → 逐平面偏置，FiLM 式广播回每个
> 格子），于是 router 与 MLP 专家同时吃到"token 特征 + 少量全局摘要"；MLP 专家的宽度
> 与 trunk 的 token 宽度**从同一个旋钮里拆开**。新 agent 是 `AGENT_PPOMCTS_SEQMLP`，
> 权重前缀独立，默认行为与另外四支 PPO 逐位不变。

---

## 0. 结论与边界（先给答案）

| 项 | 内容 |
|---|---|
| 新增代码 | `src/rl/seq_adapter.hpp`（新层，~330 行）+ `ppo.h/ppo.cpp` 的链式装配；其余全部复用 |
| 新骨干 | `RL::PPO::Backbone::SeqThenMlpExperts`（key `seq-mlp`）：`PPOSeqExpert` → `SeqSummaryAdapter` → `SparseMoE<MlpExpert, 8, 2>` |
| 新界面 agent | `ChessBoard::AGENT_PPOMCTS_SEQMLP`（显示名 `ppo + mcts + alphazero + seq + moe + mlp`，2026-12-25 命名统一后；旧名 "PPO+MCTS (seq提特征+摘要适配+MLP专家)"） |
| 参数量 | actor **2,540,676**（2d 位置编码时 **2,536,132**）；对照：MLP 骨干 2,448,204 / seq 骨干 1,009,772 |
| 每模拟代价 | **≈3.7–4.0 ms**（估算，与 seq 骨干同档；trunk 占 ~90% 前向 MAC） |
| 棋力读数 | **尚未测**（本轮只到"跑通 + 断言全绿"）—— §7 给了等模拟/等墙钟两套命令 |
| 诚实边界 | 摘要只带来**逐平面统计的非线性信息**（均值是线性、最大值是分段线性）；对 per-board MoE 的 router 而言，其余信息本来就都在 1710 维输入里。它**不是** token 级 MoE（见 §5） |

---

## 1. 结构

```
state (1710 = 19 平面 x 90 格)
  │
  ▼ ① PPOSeqExpert（既有实现，本轮只把它当"提特征"）
    90 个 token x 19 维 -> 2 块 Pre-LN + 4 头逐行 softmax -> 逐格投影回 19 维 -> 1710
  │    （token 宽度 = seqTokDim，默认 = expertHidden = 64；位置编码 = 2d，界面口径）
  ▼ ② SeqSummaryAdapter（**本轮的"新适配方案"**，rl/seq_adapter.hpp）
    s = [mean_0..mean_18 ; max_0..max_18]              (38 维，逐平面统计)
    shift = Wp·s + bp                                  (19 维，741 参数)
    x'[p, c] = x[p, c] + shift_p                       (FiLM 式：同一平面的 90 格共享同一偏置)
  │
  ▼ ③ SparseMoE<MlpExpert, E=8, top-2>（既有实现）
    gate = softmax(Wg·x' + bg)  ->  top-2 专家
    o = Σ gate_i · MlpExpert_i(x')                     (每个专家 224,814 参数)
  │
  ▼ ④ Tanh(1710 -> 64) -> Softmax(64 -> 8100) / Linear(64 -> 1)   （与其它骨干逐字相同）
```

- **为什么摘要能进链而不破坏契约**：`iLayer` 是单进单出，`Net` 的链式假设是
  "第 i 层的输入 == 第 i-1 层的输出"。要让 router 看到 trunk **内部的 64 维 token 隐状态**，
  必须给 MoE 加侧输入（新虚函数/复合层）；仓库的纪律是避免复合层（`ConvThenSeq` 的注释：
  复合层最容易在 backward 链式那一步出错）。本层把摘要**混进 token 特征本身**（x' = x + 摘要
  偏置），于是链里仍然是一层进、一层出 —— 这是"per-board MoE 的 router 摘要"唯一可兑现的形状。
- **为什么是 FiLM 式逐平面偏置**：摘要（38 维）经一个小投影变成**逐平面**偏置再广播。
  参数量 = 19×38 + 19 = **741**、算力 O(1710) —— 与 9.67 M MAC 的 trunk 相比可忽略。
- **为什么不是"每格一个全局摘要副本"**：那会改变 dIn（需要额外 90×38 个维度），把 MoE 与
  头部的形状全部改掉；逐平面偏置是"零维度增加"的等价做法。

---

## 2. 参数量与代价（可对账的推导）

```
seq trunk (1d)        91,731         <- ../../rlcore/docs/seq_transformer_design.md §4.1
SeqSummaryAdapter        741         <- 19*38 (Wp) + 19 (bp)
MoE: 8 x MlpExpert 1,798,512         <- 8 x 224,814
     门控               13,688         <- 8*1710 + 8
Tanh 头              109,504
Softmax 头           526,500
-----------------------------------------
actor 合计         2,540,676
```
- **2d 位置编码**：trunk 的位置参数 5,760 → 1,216（少 4,544）⇒ actor **2,536,132**。
- **对照臂**（`seqAdaptive=false`，不带适配层）：**2,539,935**（2d 时 2,535,391）——
  这 741 的差就是"适配层到底值不值"在结构上的唯一变量。
- **每模拟**：约 3.7–4.0 ms（估算）。依据：seq 骨干（同样只算 **1 个** 9.67 M MAC 的 seq
  transformer）在同机 `bench_agent_arena` 实测 **3.71 ms/模拟**；本支多出来的是 gate + 2 个
  MLP 专家（约 0.45 M MAC）与适配层（O(1710)）—— 合计不到 5%。
- **训练**：每样本 fwd+bwd 从 MLP 骨干的 ~1.94 ms 涨到 ~53 ms 一档（seq 文档 §9.2.1 的实测，
  本支与它同量级）；BC 训练段约 15×（与 seq 骨干同一档）。这是"拿算力换结构"的那笔账，
  与 `../../rlcore/docs/seq_transformer_design.md` §5.3 的结论一致。

---

## 3. "全新的 Transformer 适配方案"落到了哪几处

1. **提特征与路由分离**：seq transformer 不再是"专家"（`SeqExperts` 里它是每个专家各跑一遍），
   而是**共享特征提取器**（跑一遍，被 8 个便宜专家复用）。样本效率上这是相对 `SeqExperts`
   的一个明确改进方向：top-1 的 seq 专家每个只见 ~1/4 数据，共享 trunk 见全量数据。
2. **摘要适配层**：token 特征里混入少量全局摘要（逐平面均值/最大值），router 与专家都能读。
3. **两个宽度旋钮解耦**：`seqTokDim`（trunk token 宽度）与 `expertHidden`（MLP 专家隐层）
   分开 —— 以前两者共用一个数，A/B 时"换 token 宽度"会连带把专家隐层一起换掉。
4. **位置编码可达**：`PPO::setExpertPosMode` / `setExpertDropout` 的遍历范围从"只遍历 MoE 层"
   扩成**遍历整条链的每一层**，于是 MoE **外面**的 trunk 也能设 1d/2d/rope（界面固定 2d，
   与现役 seq 那一支同口径）。既有骨干（只建 MoE 的）行为逐位不变。
5. **MLP 专家"同样适配"**：专家吃到的是带摘要的 token 特征（输入分布变了），隐层宽度独立可调
   （`--expert`），权重前缀独立；`MlpExpert` 的实现**没有改**（不复制一份，避免 copyTo/反向漂移）。
6. **顺带修掉一个"只在直接链式层里才会出现"的静默缺陷**：`SeqTransformerExpert::backward`
   结束时**清自己的 `o`/`e`**（与 `iFcLayer` 同一约定）。以前它只当 MoE 专家用，而
   `SparseMoE` 每次都用**赋值**刷新专家的 `e`，所以"反向不清 e"一直没暴露；本轮把它直接
   放进 `Net` 的链里之后，下一个层的反向是 `kikj` **累加**到它的 `e` 上的 —— 不清就会把
   上一轮的输出梯度一起加进本轮。`test_seqmlp [7]` 钉住这条约定。

---

## 4. 接线（新 agent）

| 项 | 位置 / 值 |
|---|---|
| 枚举 | `ChessBoard::AGENT_PPOMCTS_SEQMLP`（**追加在枚举末尾**：值经下拉框 userData 传出） |
| 下拉框 | `mainwindow.cpp` → `ppo + mcts + alphazero + seq + moe + mlp`（2026-12-25 起的「组件清单」格式；旧名 "PPO+MCTS (seq提特征+摘要适配+MLP专家)"，对照表见 `opt_ledger_2026_12.md` §10.4） |
| 唯一构造入口 | `chessboard.cpp` 的 `makePpomctsSeqMlpAgent()`（含 2d 位置编码；预加载/工厂/决策兜底/按需建网/后台建网/后台训练 clone 全走它） |
| 权重前缀 | **`weights/ppomcts_seqmlp_agent.dat`**（写 `_actor` / `_critic` 两个文件） |
| 临时前缀 | `weights/_temp_train_ppomcts_seqmlp`（必须命中 `weights/_temp` 的那条自检） |
| 模拟预算 | 决策 `PPO_SIMS`（=1600，与另外三支 PPO 对齐）；后台训练 clone 用 `BG_TRAIN_SIMS`（400，与 seq/conv 同档） |
| 自检面板 | `PPOMCTSAgent::selfCheckReport()` 新增 `case SeqThenMlpExperts`：trunk token 宽/块数/头数、适配层开没开、专家 E/topK/隐层、位置编码、权重不通用提示 |
| 其它 | `agentCanExplore` / `agentHasLearningRewardTable` / `humanEndChannel` / `notifyHumanGameEnd` 名单 / `getMoeLoad` / `hasAgentInstance` / `defaultWeightPath` / `weightFilesOf` / `kWeightAgents` / 退出保存 `all[]` / BC（`bcSupported` + `bcCollect`）/ 价值校准（`valueProbeOf`）/ 后台训练 4 个 switch + `test_match` 的 4 张表（下拉框+显示名+损失上报 / 自检 / 后台训练信号 / 终局通道） |

**工具侧**（不需要界面就能复现所有读数）：
```bat
:: BC (同 teacher / 数据 / seed; --pos 现在能到达 trunk)
train_bc --agent=ppo-seqmlp --positions=2000 --depth=4 --soft=1 --soft-depths=4 ^
         --epochs=8 --batch=64 --lr=0.002 --seed=20240901 --holdout=5 --pos=2d ^
         --save=weights/seqmlp_bc
:: 纯自对弈一轮 (与 seq/conv 同预算: 40 局 x 120 模拟)
train_ppo --backbone=seq-mlp --pos=2d --load=weights/seqmlp_bc --save=weights/seqmlp_rl ^
          --games=40 --sims=120 --moves=60 --opening=8 --seed=20240901
:: 对 MCTS (与 conv/seq 同协议: 100 局 / 50 配对开局 / 等模拟 64)
bench_agent_arena --mode=match --a=ppo --b=mcts --backbone-ppo-a=seq-mlp --pos-ppo-a=2d ^
                  --load-a=weights/seqmlp_rl --games=100 --sims=64 --plies=120 ^
                  --opening=8 --paired-openings --seed-mcts-rng --seed=20240901
:: 单变量对照: 带/不带摘要适配层 (每侧一份开关)
bench_agent_arena --mode=match --a=ppo --b=ppo ^
                  --backbone-ppo-a=seq-mlp --seq-adapt-ppo-a=1 ^
                  --backbone-ppo-b=seq-mlp --seq-adapt-ppo-b=0 ...
```

---

## 5. 为什么**不是** token 级 MoE（与上一轮评估一致）

- 评估结论：per-board MoE 的 router 输入"token 特征 + 摘要"在**信息上**与整块 1710 几乎等价
  （线性 gate 能求和；MLP 门控能做非线性组合；摘要的均值是线性的、最大值是分段线性的）；
  真正的"新信息"只有 trunk 内部的 64 维 token 隐状态 —— 那需要给 MoE 加侧输入或把 MoE 塞进
  seq 块，属于另一个架构（Token 级 MoE），风险高、收益在本仓库尚未被任何读数支持。
- 所以本轮选的是"**把摘要混进 token 特征**"这条不破坏契约的路：router 与专家拿到的都是
  "token 特征 + 摘要"，没有任何侧输入。
- 如果将来要做 token 级 MoE，正确的起点是 `seq_transformer.hpp` 的 FFN（换成 per-token MoE +
  无辅助损失偏置），并且要另写一套 per-token 的负载/探针口径 —— **不要**在本骨干上硬塞。

---

## 6. 验证（本轮实测，全部通过）

`test_seqmlp`（新目标，**54 项断言 / 0 失败**，秒级进 ctest）：
| 段 | 内容 | 读数 |
|---|---|---|
| [1] | 适配层结构 + 摘要统计 | planes=19 / sumDim=38 / **741 参数**；均值/最大值/argmax 逐平面对账 |
| [2] | **解析梯度 == 中心差分**（proj.w / proj.b / 输入梯度） | 最差相对误差 **1.4e-5 / 6.9e-7 / 3.3e-5**（eps=1e-2） |
| [3] | copyTo / softUpdateTo / write→read | 输出逐位相同；写 2 个张量 (w,b) |
| [4] | 四种参数量指纹 + 链结构 | 2,540,676 / 2,536,132 / 2,539,935 / 2,535,391；适配层在第 1 层、MoE 在第 2 层；策略和=1；两次前向逐位相同 |
| [5] | Net 级往返 + 跨骨干拒绝 | 往返最大差 **0.000e+00**；载入 mlp / seq / 无适配层 / 1d 四种情况全部被拒（层数或参数量或位置标记守卫） |
| [6] | 梯度到达 trunk 与适配层 | 一次合法列 BC 后 \|g\|(trunk)=0.165、\|g\|(adapter)=0.0296；一步更新后两层权重**都变了** |
| [7] | 直接链式层的 e/o 归零约定 | 反向之后 \|e\|max=0、\|o\|max=0（见 §3 第 6 条：不清会把上一轮输出梯度带进本轮） |

回归：`test_ppo_backbone` **71/0**、`test_transformer` **89/0**、`test_sparse_moe` **100/0**、
`test_bc` 全绿（均为本轮重建后重跑）；**22 个非重型 ctest 全绿**（`ctest -E
"test_match|test_sacaz|probe_hvai_flow"`，343 s）；`chess.exe` / `test_match.exe` 构建通过。
**界面路径验证**：`repro_concurrency 1 4 20`（20 = `AGENT_PPOMCTS_SEQMLP`，界面路径：
`ChessBoard` + 后台训练 + 自动保存）⇒ "=== 全部跑完, 没有崩溃 ==="、
`保存=1`，写出的 `weights/ppomcts_seqmlp_agent.dat_actor/_critic` = **13,528,117 / 10,720,463 B**
（2,540,676 参数的结构指纹，与 seq 的 5,292,001 B / 991,596 参数同一比例）。
**`test_match [2.11]` 新 agent**：`信号 5 次, 全部有限=1, 局数=1, 手数=10` ——
下拉框选得到它、显示名对得上、对弈时**真的上报训练损失**（这条以前漏掉就是"选了它
在界面上没有任何读数"的静默缺陷）。
**`test_match` 全量（修正后重跑：379 项断言 / 3 项失败）**：3 条都是本机既有的时序脆弱断言
（`[2.7c]` 学习信号与对手无关 / `[2.7k]` 两条后台训练计时；`[2.22]` 本轮通过），与本改动
无关（`chinesechess/docs/tensor_optimization_plan.md` 第 12 条、`chinesechess/docs/behavior_cloning_2026_10.md` §4.1
有 HEAD 上的同样记录）。上一版跑出 5 条时多出的两条里，一条是**本轮的测试接线错误**：
把本支（每模拟 ≈ seq 那档、clone 用 BG_TRAIN_SIMS=400）加进了 `[2.13]` 那个"240 s 内必须
上报一条损失"的接线表，40 手 ≈ 16000 次模拟在机器有负载时顶到窗口 —— 已按 conv 那一支的
先例把它从该表移出（`[2.11]` 与 `repro_concurrency 1 4 20` 覆盖同样的事实）。

---

## 7. 读数口径与 A/B 计划（下一轮执行）

两条独立的尺子，**必须分开记**：
1. **保真度**（BC）：同 teacher / 同数据 / 同 seed / 同 `--pos=2d`，判据 `KL = CE − H(t)`
   （与 `chinesechess/docs/conv_resnet_agent_2026_10.md` §4 同口径），2000 与 4000 局面各一档，3 seeds。
2. **棋力**（arena）：
   * **等模拟**（`--sims=64` 或 1600 对齐）：回答"同样搜索预算下哪个骨干更强"；
   * **等墙钟**：按实测 ms/模拟 换算 sims（本支 ≈ seq 的 3.7 ms/模拟），使每步时间相同 ——
     这一条才是"值不值"的答案（上一轮评估里"sims 是唯一测到过的杠杆"）。

**三个臂**（同一 seed / 同一开局集 / `--paired-openings --seed-mcts-rng`）：
```
A: --backbone-ppo-a=mlp                              (基线: 便宜 17x)
B: --backbone-ppo-a=seq-mlp --seq-adapt-ppo-a=0      (纯 seq -> MoE 对照臂)
C: --backbone-ppo-a=seq-mlp --seq-adapt-ppo-a=1      (本方案: 带摘要适配)
D: --backbone-ppo-a=conv                             (同预算最强对照; 已被测出 61% vs MCTS)
```
预先写下的预测（**先写再测**）：
- BC：三臂同档（±0.05 nats）；适配层不改变"同档"这个结论；
- 等模拟：本支在 seq 一档（53–57.5%），低于 conv（61%）；
- 等墙钟：本支与 seq 相同量级的模拟次数，低于 mlp 骨干（后者便宜 17×）。

如果读数反例（例如 C 明显好于 B），那才是"全局摘要真的值"的证据；否则这 741 参数
只是"结构上的可解释性"，不是收益。

---

## 9. 第一轮"与 MCTS-800 对弈"的优化实验（2026-10-27）

用户口径：**"与 mcts-800 agent 对弈优化模型"**。本轮把"优化"落成一条**可复现的训练→评估链**，
读数全部在同一台机器、同一套 arena 协议下取得（100 局 / 50 个配对开局 / `--sims=64` /
`--seed-mcts-rng --seed=20240901`；"vs MCTS-800" 那一列是**等预算 800 模拟**的 20 局读数）。

| 臂 | 训练内容 | vs MCTS-64（100 局） | vs MCTS-800（20 局，等 800） |
|---|---|---|---|
| **BC-only（基线）** | BC 2000 局面 / AB 深度 4 / 软目标 | **56.5%**（34/21/45，Wilson [46.7,65.8]，Elo +45，inconclusive） | 未跑 |
| **BC 6000（数据 ×3）** | BC 6000 局面（同 teacher / 同 seed / 同 8 epoch） | **58.0%**（27/11/62，Wilson [48.2,67.2]，Elo +56，inconclusive） | **62.5%**（7/2/11，Wilson [40.9,80.0]，Elo +89，inconclusive） |
| RL vs MCTS-800 | BC 2000 → 40 局混合池，`mcts-share=1`、对手 MCTS-800、`sims=120`、`moves=60` | **47.0%**（13/19/68，Elo -21，inconclusive） | **45.0%**（1/3/16，Wilson [25.8,65.8]，Elo -35，inconclusive） |
| RL self-play（2k） | BC 2000 → 40 局纯自对弈（同预算） | **52.0%**（23/19/58，Elo +14，inconclusive） | 未跑 |
| RL mixed-50（2k） | BC 2000 → 40 局（MCTS-800 50% + AB-L1..4） | **40.0%**（7/27/66，Wilson [30.9,49.8]，Elo -70，**decisive 变差**） | 未跑 |
| RL self-play（6k） | BC 6000 → 60 局自对弈（`--learn-per-episode=2`，180 步） | **41.0%**（3/21/76，Wilson [31.9,50.8]，Elo -63，inconclusive） | 未跑 |

**结论（本轮"优化"的净结果是负的，除了 BC 数据 ×3）**：在本仓库的稀疏更新节拍（一局一次
批学习、39~180 步 RMSProp）与 60 手截断协议下，**从 BC 权重出发再和 MCTS-800 对弈
（40 局）会把棋力拉低**（BC 56.5% → MCTS-800 臂 47%，mixed-50 臂 40% decisive）；
纯自对弈在 2k BC 上最接近 BC（52%），在 6k BC 上**更差**（41%）。唯一方向一致的正收益是
**BC 数据 ×3**：56.5% → **58.0%**（vs MCTS-64），并给出 vs MCTS-800（等 800、20 局）
**62.5%**（Wilson [40.9,80.0]，n 小）的读数。与 `chinesechess/docs/rl_plan_optimized.md`/
`chinesechess/docs/agents_design.md` 的既有经验一致：**训练节拍相对于会话长度太小**时，RL 很容易把 BC
的保真度换成更"保守/和棋化"的策略（mixed-50 臂 66 和 / 27 负、self-play-6k 臂 76 和 /
21 负；训练局里 60 手截断占比很高）。

**当前最佳模型 = `weights/seqmlp_bc6k`**（BC 6000 局面；holdout CE 2.4634 / top-1 32.08%）。
已把它装成界面 agent 的正式权重前缀 **`weights/ppomcts_seqmlp_agent.dat_actor/_critic`**
（即下拉框选中本 agent 时载入的就是这份 58.0% 的模型）。

**chess 程序接入验证（2026-10-27，真启动路径）**：`QT_QPA_PLATFORM=offscreen` + 控制台日志
启动 `chess.exe`，启动加载日志里出现 **`[weights] PPO+MCTS (seq提特征+摘要适配+MLP专家): 342 ms`**
与 `[selfcheck] ... 专家 8 个, topK=2` —— 说明 ①下拉框里有这一项；②启动时**真的**把
`weights/ppomcts_seqmlp_agent.dat_actor/_critic` 预加载进了常驻实例（不是懒建后才读）；
③自检面板报的骨干/专家数与权重一致。⚠ `repro_concurrency` **不适合**在装好正式权重后裸跑：
它会走"后台训练 → 按 `defaultWeightPath` 静默保存"那条路，而它的主实例**不读**权重
（懒建 + 随机初始化），会把生产权重覆盖成"随机初始化+一轮训练"的版本 —— 要压并发就先备份
`weights/ppomcts_seqmlp_agent.dat_*`，跑完再复原。

**下一步（按收益排序，不再盲目加 MCTS-800 局数）**：
1. **继续加 BC 数据**（12k/24k 局面）或提高 teacher（AB 深度 5/6）—— 这条是唯一测到
   正方向的路（2k→6k：56.5%→58.0%）；
2. **修训练节拍再谈 RL**：`--learn-per-episode` 提高到 3~4、`--moves=120`（减少 60 手
   截断）、lr 调低 / 加 BC 正则（防遗忘），并**先自对弈**、把 MCTS-800 只作为评估对手；
3. 对手课程：MCTS 模拟数从 200/400 逐步升到 800（直接打 800 对当前 120 模拟的学习者太强，
   数据里 75% 是截断/和棋，信号很弱）；
4. 评估协议保持**等模拟 64 的 100 局**（可复现、可比较）+ 等 800 的 20 局（对 mcts-800 的
   直接读数），并把 `--paired-openings --seed-mcts-rng` 固定。

**怎么读这张表**：各臂的差别是**训练对手 / 是否再训 / BC 数据量**，评估协议与种子全同；
"哪一臂更高"就是"这一轮优化有没有发生"的直接判据。⚠ 除 mixed-50 的变差外，Wilson 区间
都还没跨过"决定性"——**不要把 56.5% 与 58.0% 当成"真的更强"**，只能说"BC 数据×3 方向一致、
RL 这一轮方向相反"。`weights/seqmlp_rl*` / `seqmlp_selfplay*` / `seqmlp_mixed50*` /
`seqmlp_bc6k_sp*` 都留着作为负结果的可复现证据。

---

## 10. 诚实边界

1. **有棋力读数，但都还没跨过"决定性"**：BC 6000 对 MCTS-64 是 58.0%（Wilson
   [48.2,67.2]）/ 对 MCTS-800 是 62.5%（20 局，[40.9,80.0]）；§7 的**适配层 A/B**
   （C vs B）仍没跑 —— 那张表回答的是"摘要层值不值"，与本节的"优化"是两个问题。
2. **摘要的信息论边界**：均值对 router 是线性重参数化（等价于换一组 gate 权重），真正新增的
   非线性只有**逐平面最大值**；MLP 门控（`enableMlpGate`）本就能做非线性组合，所以本层相对
   "MLP 门控"的增量要小。它更像"结构上的条件化"（把阶段信号固定进 token 特征），而不是
   "信息增量"。
3. **代价是实打实的**：每模拟 ≈ seq（≈3.7-4.0 ms）而不是 MLP（≈0.22 ms）；后台训练一轮
   ≈90 s（400 模拟 × 60 手，seq 一档）而不是 MLP 的 ≈21 s；BC 训练段 ≈15×。这与
   `chinesechess/docs/conv_resnet_moe_analysis.md` §0.b/§0.c 的"容量型改动在当前数据量下不划算"方向一致。
4. **共享 trunk 的样本效率是唯一强动机**：相对 `SeqExperts`（每专家各跑一遍 seq），本支的
   trunk 见全量数据。这一点在 §7 的 B 臂里被隔离出来（B 与 C 都共享 trunk，只差摘要层）。
5. **权重不通用**：层类型序列指纹（`Net::writePayload` 头行）+ 参数量双重守卫；交叉载入
   一律被拒（`test_seqmlp [5]` 钉住）。前缀必须分开，否则后台训练会覆盖现役 MLP 权重。
6. **位置编码必须与权重自描述一致**：2d 多一行 `POS2D` 标记且参数量不同（少 4,544）；
   本支的界面口径固定 2d，训练/工具必须显式 `--pos=2d`。
7. **`test_match` 的那条 `[2.7c] 学习信号与对手无关` 是 HEAD 上就红的既有断言**（"换对手后
   首次训练损失必须逐位相同"，本机不稳定；P1 之前的树上同样红 —— 见
   `chinesechess/docs/tensor_optimization_plan.md` 第 12 条与 `chinesechess/docs/behavior_cloning_2026_10.md` §4.1）。
   本轮它不是本改动引入的；其余的 22 个非重型 ctest 全绿，`test_match [2.11]` 里新 agent
   的"选得到 + 显示名 + 上报损失"那一行通过。
8. **`test_ppomcts`（独立目标，不在 ctest 里）在本树上是 `value ok=0`**：
   `V(s) -0.104748 -> -0.702769`（价值目标 0.75）在回放池那一节，两次运行**逐位相同**
   （确定性）。这一节走的是 **TB 骨干 + 纯 `learnFromReplay`**，与本轮改动没有共享路径
   （§3 的 6 条全部只碰 seq/adapter/新骨干；TB 的构造、反向、学习代码一行未动）。
   **已用 HEAD 基线钉住**：`git worktree add .r1build/headcheck HEAD` + 同一台机器 + 同一
   `test_ppomcts` ⇒ HEAD 上输出 **完全相同的 `V(s) -0.104748 -> -0.702769`、`value ok=0`**
   ⇒ 这是**HEAD 上已有的读数**，不是本轮引入的（`test_ppomcts` 不在 ctest 里，
   历史上它的方向性断言就出现过时红时绿；这一条现在被记录在案）。
