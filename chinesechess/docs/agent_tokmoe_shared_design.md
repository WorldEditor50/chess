# Agent 设计：`AGENT_PPOMCTS_TOKMOE_SHARED` —— **PPO+MCTS，actor/critic 共享 trunk + 完整思维链**

> 覆盖的枚举：**`AGENT_PPOMCTS_TOKMOE_SHARED`**（`chessboard.h`，追加在末尾）。
> 实现：`PPOMCTSAgent` + **`Backbone::SeqTokenMoeShared`**，共享逻辑在新类
> **`RL::SharedTrunkNet`**（`chinesechess/src/rl/shared_trunk.hpp`）。
> 索引见 `agents_index.md` §1 第 18 行。

---

## 1. 用户口径与它在问什么

2026-11 O17 用户口径：

> "使用**新的 c++ 类**实现 PPO actor/critic **共享 trunk**，然后接入**完整的思维链**"

它不是"PPO 加一个开关"，而是**同时改了四件事的口径**（缺一条都不成立）：

| # | 原来（Separate） | 这一支（Shared） |
|---|---|---|
| 1 | 每次"既要策略又要价值"的地方跑**两遍**骨干（搜索展开 + 叶子估值、训练每条样本） | **只跑一次**骨干，两个头各吃同一个 `h` |
| 2 | 两份完整骨干（actor 一份、critic 一份） | 骨干**一份**（参数量约 1/2） |
| 3 | 两条损失各反一次 ⇒ 骨干被**更新两次**（= 学习率 ×2） | 两份 dL/dh **相加后**骨干只反一次、只更新一次 |
| 4 | `_actor` / `_critic` 都是"骨干+头" | `_actor` = 骨干+策略头（+ from 头 + 思考头）；**`_critic` 里只有价值头** |

**要回答的问题很具体**（与 `AGENT_PPOMCTS_TOKMOE` 构成**单变量对照**：同骨干、同搜索、同预算，
只换"共享与否"）：那份共享的 trunk 到底是"省一半算力"还是"把两种目标搅在一起"。

权重前缀独立：**`weights/ppomcts_tokmoe_shared_agent.dat_{actor,critic}`**
（参数量比 tok-moe 少一份骨干、`_critic` 只有价值头 ⇒ 两边交叉载入都会被 `Net::load` 拒绝）。

---

## 2. 结构与硬约束（`rl/shared_trunk.hpp` 头注释为准）

**前向/反向的顺序是硬约束**（`src/rl/shared_trunk.hpp` 顶部写明）：

```
① 骨干前向一次 -> h
② 两个头各自前向（都读 h）与反向 -> 各自得到 dL/dh
③ dL/dh 相加
④ 骨干按「相加后的 dL/dh」反向一次
```

为什么**不能**让两个头各反一次骨干：那等于把骨干的权重更新两次（等价于学习率乘 2），
而且 `Layer<Tanh>::backward` 会把输出缓冲 `o` 清掉 ⇒ 第二次反向读到的是空缓存。
（这两条 `SACAZAgent` 的 `TrunkMode::Shared` 早就踩过，本类只是把它落成**一个可复用的类**。）

| 项 | 值 | 说明 |
|---|---|---|
| 骨干 | `SeqTokenMoe`（序列 Transformer + 每 token top-k 路由的专家 FFN，**E=4 / K=1 / 只换最后一层**） | 与 `AGENT_PPOMCTS_TOKMOE` 同一个骨干类 |
| 共享口径的两个小头 | **`hierPolicy = true`**（`from` 头：`h → 90`）+ **`thinkingHead = true`**（思考头：`h → 2`） | **两者都改权重布局** ⇒ 必须是**构造参数**，事后设是静默 no-op |
| 位置编码 | **2d**（与 seq / tok-moe / seqplain / seqloop 同族） | 文件自描述带 `POS2D` |
| `paramCount()` | **803,992**（实测 2026-12-21） | = actor **797,947** + 共享口径的价值头/额外 6,045 |
| 权重文件 | `_actor` **4,288,973 B**；`_critic` **438 B**（**只有价值头**） | 2026-12-21 实测 |
| 叶子估值 | `fuseLeafEval = true`（`kPpoVariants` 那一行最后一列）：**一次前向同时出策略与价值** | 与"每模拟只跑一次骨干"同一件事 |
| 思维链 | `PpoRewardProfile::Cot` + `applyCotProfile` **默认开完整档**（C1 PV / C2 定招后复核 / C3 候选带宽 / C6 决策说明） | 因为它一次前向同时给两样东西，档位与"单次前向"不冲突。⚠ **2026-12-26：等总模拟口径下 CoT 根层机制拿不到棋力收益、加深两轴全 No-Go**（`opt_ledger_2026_12.md` §11）⇒ 别把档位当成"这一支更强"的理由 |
| 每步预算 | **2000 次模拟**（`kPpoTokMoeSharedSims = 2000`） | ⚠ `agentbudget.h` 的注释写明这是**推算**（`1400 × 2 / 1.4`，1.4 是留的余量）而不是卡表量出来的；要拿它跟 tok-moe 做**等预算**对照，必须显式传 1400 |

---

## 3. 接线与载入（两个形状陷阱）

| 项 | 值 / 位置 |
|---|---|
| 枚举 | `AGENT_PPOMCTS_TOKMOE_SHARED`（追加在末尾） |
| 界面 | **不在 GUI 下拉框里**（`mainwindow.cpp` 的 `kAgents` 里**没有**这一项，`kAll`「全部模型自检」里也没有）；`"PPO+MCTS (token级MoE/共享trunk)"` 这个名字**只**挂在启动预加载表（`chessboard_lifecycle.cpp` 的 `s_weightPaths`）上 ⇒ 启动会读它的权重，但**界面上选不到**（2026-12-21 实测：29 个枚举 / 23 项下拉框）。要走界面就按 `agents_index.md` §4 第 2 条把一行加进 `kAgents` |
| 构造 | `makePpomctsVariant()` → `PPOMCTSAgent(..., SeqTokenMoeShared, ..., hierPolicy=true, thinkingHead=true, ...)`；随后 `applyPpomctsPosMode`（2d）+ `applyCotProfile` + `thinkControl` + `fuseLeafEval` |
| 权重前缀 | `weights/ppomcts_tokmoe_shared_agent.dat`（`weightFilesOf` 单一来源） |
| 盘上检查点 | **有**（2026-12-20 才第一次存在，见 §4） |
| 回归闸门 | `test_shared_trunk`（共享 vs 分离的机制断言）+ `test_gui_seq_wiring [12]`（2026-12-21 新增 **2 条**：骨干是 `SeqTokenMoeShared`、`paramCount == 803,992`） |

**⚠ 形状陷阱 1 —— 台架载入必须带 `--hier/--think`**：

```
bench_agent_arena --mode=match --a=ppo --b=ab --depth=3 ^
  --backbone-ppo-a=tok-moe-shared --pos-ppo-a=2d ^
  --hier-ppo-a=1 --think-ppo-a=1 ^
  --load-a=../../weights/ppomcts_tokmoe_shared_agent.dat
```

不带 `--hier/--think` 时台架建出来是 **797,947**（没有那两个头），而盘上是 `paramCount` = **803,992**
⇒ 形状指纹拒载（报错正文只说"参数形状不同"，看不出要调哪两个开关）。

**⚠ 形状陷阱 2 —— `train_bc` 的 `ppo-tokmoe-shared` 分支是 2026-12-20 才有的**：
在此之前**没有任何工具**能训这一支（`train_bc` 的 agent 清单里没有它），所以它从 2026-11 建网
到 2026-12-20 之间一直处于 **"代码全通、启动会被预加载、盘上却没有检查点、界面也选不到"**
的状态（`agents_index.md` §3 记过：缺检查点的 9 组里数它最像"漏训"）。

---

## 4. 读数与状态（截至 2026-12-21）

| 项 | 读数 |
|---|---|
| 机制闸门（`test_shared_trunk`，2026-11） | 参数量（头小到可忽略时）**0.5054×**；`evalLeaf` 一次调用 = **1** 次骨干前向（计数器读出，不是读代码推断）；**共享 Tanh 的梯度 == 两条链各自反向的梯度相加**（1.9e-06）；两个头的梯度**逐位相同**；权重往返逐位一致；跨口径**双向**拒绝 |
| 形态（2026-12-21） | `paramCount 803,992` / `actor 797,947`；`_actor` 4,288,973 B、`_critic` 438 B |
| 检查点（2026-12-20 新训） | `train_bc --agent=ppo-tokmoe-shared --pos=2d --positions=2000 --depth=3 --epochs=8 --seed=20261220 --save=weights/ppomcts_tokmoe_shared_agent.dat`（**2.2 min**）：BC 留出 CE **3.7938 → 2.6123**、留出 top-1 **39.75%**、训练 CE 1.9747 |
| 载入 | 带 §3 那串开关 → `载入成功`（2 局冒烟 PASS） |
| **棋力** | **没有读数**（未跑过 120 局 vs ab / mcts） |

---

## 5. 未做 / 边界

1. **没有棋力读数**：共享 trunk 与 tok-moe 的"单变量对照"**还没做过对局**。
   要做一个 120 局/臂的配对对照（同 `--games=120 --paired-openings --seed=20261220`、
   两侧 `sims` 必须**显式相同**：要么都 1400，要么都 2000 —— 界面默认那 2000 是推算值，
   **不要**把它当"等预算"的默认前提）。
2. **预算 2000 是推算**（`agentbudget.h` 注释自己写明）：第一次正式评测前该用
   `test_ppomcts` 的计时一节实测每模拟墙钟。
3. **BC 训练只做了一档**（2000 局面 / 8 epoch / ab-4 depth-3 单 teacher），没有做更深的老师或软目标。
4. `_critic` 只有价值头 ⇒ 单独拿 `_critic` 去载别的变体会被拒（正确行为）；反之亦然。

---

## 6. 相关文档

* 机制与类契约：`chinesechess/src/rl/shared_trunk.hpp` 文件头（四段顺序、为什么不能各反一次）
* tok-moe 骨干（非共享版）：`token_moe_agent_2026_10.md`、`rlcore/docs/token_moe_design.md`
* "合轨"这条建议的出处：`agent_review_2026_11.md` §1.1（当时只是审查建议）
* 思维链档位：`agent_optimization_plan_2026_11.md` §4（C1–C7）、本仓库 `agents_index.md` 的
  `agent_cot_kill_profiles.md`
* 索引：`agents_index.md` §1 第 18 行、§3（盘上权重）、§6（形状陷阱汇总）
