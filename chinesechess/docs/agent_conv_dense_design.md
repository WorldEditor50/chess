# Agent 设计：`AGENT_PPOMCTS_CONV` —— **PPO+MCTS+ConvResNet（无 MoE，深卷积主干）**

> 覆盖的枚举：**`AGENT_PPOMCTS_CONV`**（`chessboard.h`，值 18，追加在末尾）。
> 实现：独立类 **`PPOMCTSConvAgent`**（`src/ppomctsconvagent.h`，派生自 `PPOMCTSAgent`）
> + 骨干 **`Backbone::ConvDense`**（`src/rl/conv_resnet.hpp` 的 `ConvResNetExpert`）。
> 索引见 `agents_index.md` §1 第 9 行。
>
> ⚠ **先破一个歧义**：`conv_resnet_agent_2026_10.md` §6 里写的"`AGENT_PPOMCTS_CONV`（卷积残差）"
> 是 **2026-10-15** 的分布 —— 那时这个枚举跑的是 **MoE 版** `ConvExperts`。**2026-10-17 起它改成
> ConvDense**（本文这一支），MoE 版改由 `AGENT_PPOMCTS_CONV_MOE_COT` 承载
> （`conv_resnet_agent_2026_10.md` §6 已加更正框）。

---

## 1. 用户口径与定位（为什么要单独一个类）

2026-10-17 用户口径：

> "使用单独类实现 PPO + MCTS + ConvResNet agent，**不使用 MOE**，ConvResNet **加深网络**，
> 代替 chess 程序现有 ConvResNetExpert 对应的 agent"

三条设计后果：

1. **独立类**（`PPOMCTSConvAgent`）：把骨干**固定**为 `ConvDense`，构造参数表里**没有 `backbone`**
   ⇒ 调用方不可能误传别的骨干。搜索 / 训练 / 自检 / 存盘仍复用 `PPOMCTSAgent` 一份代码
   （派生类只覆写结构读数与自检文本），所以它与其它 PPO 变体能在界面上直接对弈比较。
2. **没有 MoE**：没有门控、没有专家集合、没有负载均衡、没有辅助损失 —— 一份主干就是全部容量。
   依据：`conv_resnet_moe_analysis.md` §5 的原始建议 + 2026-10-16 的 E=1 vs E=4 消融
   （等算力下 4 专家没有降低误差，XOR 任务上反而更差）。
3. **加深**：残差块 **4 → 6**（MoE 版 `ConvExperts` 是 4 块），见 §2 的结构。

---

## 2. 结构（唯一来源：`src/ppomctsconvagent.h` 的常量 + `src/rl/conv_resnet.hpp`）

| 量 | 值 | 来源 |
|---|---|---|
| 输入 | **19 通道 × 10 行 × 9 列** + **4 个零参数坐标/区域通道** = **23 通道** | `CONV_COORD_PLANES = true` |
| 主干通道数 | **32** | `CONV_CHANNELS = RL::PPO_CONV_CHANNELS` |
| 残差块数 | **6** | `CONV_BLOCKS = RL::PPO_CONV_DENSE_BLOCKS`（MoE 版是 4） |
| 前向 | `conv2d(23→32, 3×3, pad=1) + Tanh` → `6 × [conv(32→32)+Tanh+残差]` → `conv 1×1(32→19)` → 展平回 **1710** → `Tanh(64)` → 头 | `PPOMCTSConvAgent::selfCheckReport()` |
| actor 参数量 | **698,775**（实测 2026-12-21 `test_gui_seq_wiring [12]`） | 主干 62,771 + `Tanh(1710→64)` 109,504 + `Softmax(64→8100)` 526,500 |
| critic 参数量 | 主干 + `Tanh(1710→64)` + `Linear(64→1)`（盘上 `_critic` = **919,615 B**） | 未单独打印，按文件体积推算 |
| 位置编码 | **没有旋钮**（`setExpertPosMode` 对 conv 骨干返回 false） | ⚠ 构造点**刻意不调** `applyPpomctsPosMode`（调了会当场 qFatal） |
| 空间注意力 | 代码路径已接（`makeMoeLayer` 的 `ConvDense` 分支传 `resolveConvSpatialAttn()`）；开了加 **19 参数**（一层 conv3×3 2→1） | 2026-12-20 R14；**ConvDense 上的参数差未实测** |
| 每步预算 | **1600 次模拟** | `kPpoConvSims = 1600` / `kAgentSimsTable` 里走 `PPO_SIMS` |

---

## 3. 接线（枚举 / 工厂 / 权重 / 面板）

| 项 | 值 / 位置 |
|---|---|
| 枚举 | `AGENT_PPOMCTS_CONV`（`chessboard.h`，**追加在末尾**：值经下拉框 `userData` 传出去） |
| 下拉框名 | `"ppo + mcts + alphazero + convres"`（2026-12-25 起的「组件清单」格式；旧名写作 `"PPO+MCTS (深卷积残差,无MoE)"`，见 `opt_ledger_2026_12.md` §10.4。出处：`mainwindow.cpp` 的 `kAgents` + `chessboard_agentmeta.cpp` 的 `agentDisplayName`） |
| 构造入口 | `makePpomctsVariant(env, AGENT_PPOMCTS_CONV)` → `sp->convClass == true` 分支 →
  `new PPOMCTSConvAgent(env, 64, 0.99f, 0.001f, cpuct, CONV_CHANNELS, CONV_BLOCKS, true, CONV_COORD_PLANES)` |
| `kPpoVariants` 那一行 | `{ AGENT_PPOMCTS_CONV, Backbone::ConvDense, 0, true, 0, true, 4, 1, true, 0.0f, false, false, /*convClass*/true, false, PpoRewardProfile::None, false, false }` —— **档位/奖励/位置编码全是"关"**（它是对照臂） |
| 权重前缀 | **`weights/ppomcts_conv_dense_agent.dat_{actor,critic}`**（与 MoE 版的 `ppomcts_conv_agent.dat` **不共用**：结构少 3 份专家与门控，写序也不同） |
| 盘上检查点 | **有**：`_actor` 3,727,269 B / `_critic` 919,615 B（2026-12-18 那一批；本轮实测载入成功） |
| 自检 | `PPOMCTSConvAgent::selfCheckReport()` **覆写**父类：只报这一支真实存在的量（主干 / 通道 / 块数 / 参数量），不印 MoE 的专家数/负载均衡（照抄父类会印出"专家数 0"那种看起来像坏了的行） |
| 位置编码提示 | 无（不是 seq 骨干；不给 `--pos-ppo-*` 也不会报 2d 提示） |

---

## 4. 读数（截至 2026-12-21）

| 项 | 读数 |
|---|---|
| 形态（`test_gui_seq_wiring [12]`，2026-12-21） | `骨干=conv-dense 通道=32 块=6 actor 参数=698,775` ⇒ 与盘上检查点同一档（**新增 3 条断言钉住**） |
| 载入 | `bench_agent_arena --backbone-ppo-a=conv-dense --load-a=../../weights/ppomcts_conv_dense_agent.dat` → **载入成功**（2026-12-20 修 R15 之后）；2 局冒烟 PASS |
| 注意力（per-agent 开关） | 台架 `--spatial-attn-ppo-a=1|0` 对 conv 系生效（同一进程一开一关可共存，`test_conv_resnet [5c]`） |
| **棋力** | **没有读数**（未跑过 120 局 vs ab / mcts） |

---

## 5. 未做 / 明确边界

1. **`AGENT_PPOMCTS_CONV` 至今没有任何一局棋力读数。** 本文件里没有"它比 seq/mlp 强/弱"的结论；
   R16 那批 300 局量的是 **MoE 版**（`--backbone=conv` = `ConvExperts`），**不能**当成 ConvDense 的读数。
   要补：`bench_agent_arena --a=ppo --b=ab --depth=3 --backbone-ppo-a=conv-dense
   --load-a=../../weights/ppomcts_conv_dense_agent.dat --sims-a=1600 --hand-blend-ppo-a=1.0
   --cot-ppo-a=2 --games=120 --plies=200 --opening=4 --paired-openings --seed=20261220`
   （同 `agent_strength_fixes_2026_12.md` §9 的口径）。
2. **没有 CoT 档位**（`PpoRewardProfile::None`）—— 它是对照臂；要 CoT 用 `AGENT_PPOMCTS_CONV_MOE_COT`。
3. **空间注意力在 ConvDense 上的参数差没实测**（代码路径接了）；注意力"有没有用"在 MoE 版上已判
   **无证据**（300 局，−2.2pp、t=−0.83，见 `tjong_style_training_2026_12.md` §12.1 R16）。
4. **权重来源只有一个**：盘上那两份是从 MoE 版工程期一并拷贝过来的（2026-12-18），
   没有单独的训练记录 ⇒ "它是怎么训出来的"目前**不可追溯**（要补就自己训一遍并记读数）。

---

## 6. 踩过的坑（都在本文件或索引里标了）

1. **通道数错位（R15，2026-12-20 已修）**：台架原来对所有骨干一律取 `expertHidden`（默认 64 通道），
   而盘上这份是 **32 通道/6 块**（actor 698,775 vs 建出来 872,119）⇒ 形状指纹拒载，报错只说
   "参数形状不同"。修法：`ConvDense` 且没给 `--expert-ppo-*` 时取 **32**（= 界面这一档），
   载入失败时多印一行通道数提示；`test_gui_seq_wiring [12]` 加 3 条断言钉住 32/6/698,775。
2. **枚举口径被改指向**：见本文开头的更正（旧文档 §6 说的是 MoE 版）。
3. **不要给 conv 骨干调 `setExpertPosMode`**：它没有位置编码旋钮，转发接口返回 false；
   界面构造点为此刻意跳过 `applyPpomctsPosMode`。
