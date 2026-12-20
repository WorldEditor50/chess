# Agent 设计：`AGENT_SACAZ_MOE_MLP` —— **SAC+AZ，稀疏 MoE（MLP 专家）独立类**

> 覆盖的枚举：**`AGENT_SACAZ_MOE_MLP`**（`chessboard.h`，追加在末尾）。
> 实现：**`SACAZMoEMlpAgent`**（`src/sacazmoemlpagent.h/.cpp`，独立类，与另外两支 SAC
> **互不继承、互不包含**）。索引见 `agents_index.md` §1 第 24 行。

---

## 1. 为什么有一个独立类（三支 SAC 的谱系）

2026-09 的拆分把 "SAC + MCTS + AlphaZero" 这条线按**骨干**拆成四个互不继承的类
（`sacmoetb_independent_classes_2026_09.md` §1）：

| 枚举 | 类 | 骨干 | 说明 |
|---|---|---|---|
| `AGENT_SACAZ` | `SACAZAgent` | 纯 MLP | 现役主力（最大熵 critic 给 PUCT 当叶子值） |
| `AGENT_SACAZ_MOE` | `SACAZMoETbAgent` | 稀疏 MoE（E=4 top-1）+ TB/序列专家 | 共享骨干 + 三头 |
| **`AGENT_SACAZ_MOE_MLP`** | **`SACAZMoEMlpAgent`**（本文） | **稀疏 MoE（E=8 top-2）+ `MlpExpert`** | 便宜、能进产品路径 |
| `AGENT_SACAZ_OLD` / `_OLD_MOE` | `SACAZLegacyAgent` | MLP / MoE+TB | 59e5233 **行为还原版**（默认值刻意分开） |

**这一支的来历**：它本来是 `SACAZAgent` 里的一个骨干取值（`Backbone::SparseMoeMlp`），
**只在 bench 里跑得到**；2026-09 拆分后"一个骨干 = 一个类"，它继承 `SACAZMoEMlpAgent`
这份独立实现 ⇒ 才谈得上"两支独立类都在产品路径上"。2026-09 之后接进下拉框。

---

## 2. 结构（`src/sacazmoemlpagent.h`）

| 项 | 值 | 说明 |
|---|---|---|
| 三个成分 | AlphaZero(MCTS) 给策略改进目标（访问分布）｜SAC（最大熵）给**叶子估值** ｜ α 自动调节 | 与另两支 SAC 同一套语义 |
| 叶子估值 | 软价值 `V(s) = Σ_a π(a|s)·( min_i Q_i(s,a) − α·log π(a|s) )` | 不是单独的价值头 ⇒ 搜索是按"熵正则化的价值"展开的 |
| 骨干 | **共享骨干 + 三头**（π / Q1 / Q2）；稀疏 MoE **E=8 top-2**，专家 = `MlpExpert` | 与 `SACAZMoETbAgent` 的差别只有专家类型与 E/K |
| 表示 | `SACAZ_ALIGNED_REPR=1`（seq 构建隐含开）⇒ 19 平面 × 90 = **1710**；不带宏时 17 平面 + 3 标量 = **1265** | 与 `SACAZMoETbAgent` 同一条约定 |
| 动作 | 对齐时 **8100**（`from·90+to` 双射）；旧口径 **128** 槽哈希（`LEGACY_ACTION_DIM`） | `SACAZ_ALIGNED_REPR` 一起切 |
| 代价（实测） | **2.90 M 参数 / ~2.9 ms/模拟**（TB 那一支 57.6 M / ~5.4 ms） | 所以预算给得比 TB 大一档 |
| 门控 | 线性 softmax 门控为默认；MLP 门控是**显式开关** `SACAZ_MOE_MLP_GATE_HIDDEN = 64`（默认关） | 见 `moe_gate_experiment_2026_10.md`：MLP 门控在真实棋局上不带来均衡收益，且**改参数形状 ⇒ 旧权重载不进** |
| 每步预算 | **256 次模拟**（`kSacazMoeMlpSims = 256`） | ⚠ `mainwindow.cpp` 的旧注释写 "40"，那是 TB 那一档；`agentbudget.h` 才是准 |
| 权重前缀 | **`weights/sacaz_moe_mlp_shared_agent`**（`sharedWeightPrefix()`） | 与另两支不同：**不能**用 `SACAZAgent::defaultWeightPrefix()`，否则会静默覆盖"当前口径"那一支的文件 |
| 盘上检查点 | **没有**（2026-12-21 实测 `weights/` 下无该前缀文件） | ⇒ 界面上这一支从随机初始化起步 |

---

## 3. 接线

| 项 | 值 / 位置 |
|---|---|
| 枚举 | `AGENT_SACAZ_MOE_MLP`（追加在末尾） |
| 下拉框名 | `"SAC+MCTS+AlphaZero (稀疏MoE+MLP专家)"` |
| 工厂 | `createSACAZMoEMlpAgent(env, /*withGrad=*/false, m_dynamicReward)`（`chessboard_agentinstance.cpp`） |
| 权重读写 | `saveWeightsFrom` / `loadWeightsInto` 里 `static_cast<SACAZMoEMlpAgent*>` 分支；前缀取类的 `sharedWeightPrefix()` |
| 预加载 | `kWeightAgents` 里登记（因盘上无文件，启动时会打印"载入失败/跳过"，属于预期） |
| 工具覆盖 | `test_sacaz`（机制断言）、`test_match`（枚举/自检表）、`test_bc`（SAC-MoE-MLP 冒烟）、`train_bc --agent=sac-moe-mlp`、`bench_sacaz_vs_ab`（对局台架，Kind=SAC） |

---

## 4. 读数与状态

| 项 | 读数 |
|---|---|
| 结构/口径 | 2.90 M 参数、~2.9 ms/模拟（`chessboard.h` 枚举注释里的实测值，2026-09 那轮） |
| 机制测试 | `test_sacaz` 覆盖三支 SAC；`test_bc` 的 SAC-MoE-MLP 冒烟（软目标/梯度）通过 |
| **棋力** | **没有读数**（盘上无检查点） |

---

## 5. 未做 / 边界

1. **没有检查点 ⇒ 没有棋力读数**（rlcore 台账 P5 / `agents_index.md` §3 的 8 支之一）。
   要补：`train_bc --agent=sac-moe-mlp --positions=2000 --depth=3 --epochs=8
   --save=../../weights/sacaz_moe_mlp_shared_agent`（BC 是这条线上唯一现成的离线训练入口），
   再用 `bench_agent_arena --a=sac --b=ab`（Kind=SAC 已支持）跑 120 局。
2. **MLP 门控（`SACAZ_MOE_MLP_GATE_HIDDEN`）默认关**：打开会改参数形状（存量权重载不进），
   而且 `moe_gate_experiment_2026_10.md` 的实测不支持它。
3. 它的"独立类"身份意味着：**改 `SACAZAgent` 或 `SACAZMoETbAgent` 不会顺手改到它**，反之亦然
   （这是拆分的目的，不是冗余）。

---

## 6. 相关文档

* 独立类拆分与四类清单：`sacmoetb_independent_classes_2026_09.md` §1（含"为什么可以确保只是搬家"）
* TB 那一支（对照臂）：`dev_sacmoetb_2026_09.md`、`dev_sacmoetb_architecture.md`
* 门控实验（MLP 门控为什么不划算）：`moe_gate_experiment_2026_10.md`
* 行为还原版两支：`sac_regression_2026_09.md`
* SAC 那一支的算法设计（最大熵 critic + PUCT）：`agents_design.md` §11
* 索引：`agents_index.md` §1 第 24 行、§3（盘上权重）
