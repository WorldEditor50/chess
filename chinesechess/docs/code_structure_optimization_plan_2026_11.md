# 工程代码结构优化建议（2026-11）

> **适用对象**：`src/chessboard.cpp`（10639 行，全仓唯一超 1 万行的文件）与 PPO 系列 agent 的结构。
> **基线 commit**：`e536fca`（"贪婪杀敌 agent + 稠密奖励口径…"）。本文所有**行号**都相对这一版；
> 搬运前请先 `git log --oneline -1` 复核，行号漂移时以**函数名**为准（附录 A 两种都给了）。
> **本文的性质**：分析与方案，**不含任何已执行的改动**。每一步都写了验收标准与止损条件。

---

## §0 摘要（先看这五条）

1. **全仓只有一个文件超过 10000 行**：`src/chessboard.cpp` = **10639 行 / 601800 字节**。
   第二名 `src/ppomcts_agent.cpp` 只有 5079 行，**没有第三个**（3000–5000 区间有 6 个，都不在本文范围）。
2. **它是全仓最热的文件**：最近 50 次提交里被改 **47 次**，churn 排名 #1（28 处 hunk）＞
   `ppomcts_agent.cpp`(19) = `chessboard.h`(19) ＞ `mainwindow.cpp`(15)。
   ⇒ 每次提交都在付"重编 10639 行 ×2 个 TU（`CHESS_CORE` + `CHESS_CORE_SEQ`）"的税。
3. **它的增长引擎是"注册扇入"**：新增**一支** agent（`e536fca` 的贪婪杀敌）给这个文件带来
   **+738 行**，其中 94 行直接碰 `AGENT_`；今天一个名字 `AGENT_PPOMCTS_MLP_KILL` 在文件里出现 **48 次**。
   全文 **455 处 `case AGENT_`、36 个 `switch`**。
4. **结论：应该重组，但顺序必须是"先治增长、再搬文件"**。
   - **阶段 0（纯文件内部改造，风险最低，收益约 70%）**：① PPO 家族收敛成**一张 spec 表 + 一个工厂**（§4）；
     ② 5 个必须手工同步的注册 `switch` 改成表驱动并**去掉 `default:`**；③ `backgroundTrainLoop`（1216 行单函数）拆成 6 段。
   - **阶段 1–4**：再按功能把代码搬成 **13 个 .cpp + 1 个内部头**（§3）。
5. **PPO 家族不要做"一 agent 一子类"**：本仓库已经用一次真实漂移事故 + 一条 `static_assert` 把
   继承这条路封死过一次（§4.2）。正确答案是 **2 个类（现状）+ 1 张数据表**，不是 10 个子类。

---

## §1 现状实测

### 1.1 扫描结果（全仓 294 个源文件，排除 `build*` / `.git` / `weights`）

| 行数 | 大小 | 文件 |
|---|---|---|
| **10639** | 588 KB | **`src/chessboard.cpp`** ← 唯一超 1 万行 |
| 5079 | 268 KB | `src/ppomcts_agent.cpp` |
| 3700 | — | `test/test_sacaz_main.cpp` |
| 3593 | — | `test/test_ppomcts_main.cpp` |
| 3600 / 3591 | — | `chinesechess/docs/agents_design.md` / `chinesechess/docs/issues_review.md` |
| 3377 / 3140 / 3115 / 3073 | — | `sacazmoetbagent.cpp` / `test_match_main.cpp` / `sacazmoemlpagent.cpp` / `mainwindow.cpp` |

> 3000 行以上的还有 6 个，但**没有第二个超过 10000**。测试文件（3700/3593/3140）是线性脚本，
> 拆开只会更难读，**不在本文范围**。

### 1.2 文件组成（实测）

| 指标 | 值 | 含义 |
|---|---|---|
| 总行数 / 字节 | 10639 / 601800 | — |
| 字符数 | 453718（CJK 70715 + ASCII 379585 + 其它 3418） | — |
| **估算 token** | **≈ 182,000** | 超出多数上下文窗口的整读能力 |
| 注释行 / 空行 | **2735（26%）/ 352** | 注释是本仓库的**核心资产**（记录已发生的事故与判据） |
| `ChessBoard::` 顶层函数定义 | **153** | 成员函数实现全部在类外 |
| 顶层 `static` 定义 | 117 | 常量 + 工厂 + 帮助函数 |
| 匿名 namespace 块 | 4（41 / 269 / 8493 / 9149） | TU 私有，**拆分时必须逐个下决心** |
| `switch` 总数 / `case AGENT_` | 36 / **455** | 注册扇入的量化形态 |
| 编码 | UTF-8 无 BOM、全 CRLF、0 个 Tab | 新文件必须一致 |

### 1.3 增长轨迹（非空行；`Measure-Object -Line` 口径）

| 版本 | 非空行 | 每 20 次提交增量 |
|---|---|---|
| `HEAD~80` | 4829 | — |
| `HEAD~60` | 6995 | +2166 |
| `HEAD~40` | 8500 | +1505 |
| `HEAD~20` | 9470 | +970 |
| `HEAD` | **10287**（总行 10639） | +817 |

**80 次提交翻了一倍多**。近期速率放缓，所以不是"马上爆炸"，但**单调增长的趋势明确**，
且每加一支 agent 就是几百行（§1.4），不会自己停下来。

### 1.4 单支 agent 的成本（`e536fca` 实测）

```
git show --numstat e536fca -- src/chessboard.cpp   →  +738  -1
该提交在 chessboard.cpp 里新增的、含 AGENT_ 的行   →  94
今天 AGENT_PPOMCTS_MLP_KILL 一个名字的出现次数     →  48
```

加一支 agent 要同时改的位置（这就是"注册扇入"）：
工厂函数、`agentSimsOf`、`trainable` 判定 switch、训练轮 switch、`kWeightAgents`、
`tmpWeightsOf`、`weightFilesOf`、`defaultWeightPath`、自检面板、决策路径兜底、后台 clone。

> 文件自己的注释（9429 / 9417 等处）反复写：**"下面四个 switch 里都必须有 case"** ——
> 这是**已知的、靠人肉同步的**一致性约束，也是本来最该被表驱动消掉的东西。

---

## §2 `chessboard.cpp` 结构地图

| 行区间（`e536fca`） | 功能域 | 规模 |
|---|---|---|
| 1–40 | include 汇总（5 个 agent 头 + 9 个 Qt 头） | 40 |
| 41–355 | 匿名 namespace：`agentDisplayName` / `agentCanExplore` / `agentHasLearningRewardTable` + `dbg*` 调试打印 | 315 |
| 356–740 | Agent 预算常量表（`AB_DEPTH` / `PPO_SIMS` / `MCTS_SIMS` … 约 40 个 `constexpr`） | 385 |
| 741–1363 | **PPO 工厂**：`makePpomcts*Agent()` × 9 + 档位（CoT）/ 贪婪杀敌 profile | 623 |
| 1317–1637 | PG 截断奖励、其余口径常量、`TMP_WEIGHTS_*` 路径表 | 320 |
| 1638–2185 | `apply*` 模板、`createSACAZ*` × 4、`sacazTrainRound`、`kWeightAgents`、`weightFilesOf` | 548 |
| 2185–2233 | **20 个 `m_sf*` 单例** + `s_weightPaths` 静态成员定义 | 49 |
| 2223–2612 | `startupLoad`（后台线程：开库 + 扫 `weights/` + 预建实例） | 390 |
| 2613–2704 | `weightLoadSummary/Hint`、`mixedOpponentRoundLine` | 92 |
| 2705–2806 | 构造 / `initThinkVisuals` / 析构 | 102 |
| 2807–3238 | **渲染与输入**：几何、`paintEvent`、思考遮罩、`mousePressEvent` | 432 |
| 3239–3707 | **对局流程**：`process` / `reset` / `checkGameOver` / `setAgentType` / `preTrainThenDecide` | 469 |
| 3708–3998 | **Agent 元数据查询**：`matchModeName` / `agentSimsOf` / `abDepthOf` … 15 个 | 291 |
| 3999–4341 | `agentInstance` / `makeAgentInstance` / `saveWeightsOf` / `loadWeightsInto` | 343 |
| 4342–4707 | **权重写盘策略**：改道、冻结快照、审计、学习奖励映射 | 366 |
| 4708–5368 | **诊断面板**：`getLastExploreInfo`、`getAgentSelfCheck`×2、`getMoeLoad`×2、`liveMoeRoute`、`getAgentWeightStatus`、`stage*` | 661 |
| 5369–6842 | **决策主链**：`aiThink` → `aiThinkRawLocked`(344) → `aiThinkForAgent` → `decideOnEnvRawLocked`(527) | 1474 |
| 6843–7909 | **对弈竞技场**：`MatchStats::*` + `playMatchGame`(398) + `matchAgents`(538) | 1067 |
| 7910–8426 | 模型存取：`defaultWeightPath` / `hasAgentInstance` / `save/loadAgentModel` + 后台训练开关 | 517 |
| 8427–9175 | **行为克隆**：`bc*` 9 个函数 | 749 |
| 9176–9312 | 价值探针 / 价值曲线诊断 | 137 |
| 9313–10522 | **`backgroundTrainLoop` —— 单函数 1216 行** | 1210 |
| 10524–10639 | `shutdownSave` / `saveAllInstantiatedAgentsOnExit` | 116 |

**最大的单个函数**（>500 行，都应内部拆分）：

| 函数 | 行区间 | 行数 |
|---|---|---|
| `backgroundTrainLoop` | 9313–10522 | **1216** |
| `matchAgents` | 7372–7909 | 538 |
| `decideOnEnvRawLocked` | 6317–6842 | 527 |
| `playMatchGame` | 6973–7370 | 398 |
| `startupLoad` | 2235–2612 | 378 |
| `aiThinkRawLocked` | 5722–6065 | 344 |

---

## §3 方案 A：按功能把 `chessboard.cpp` 拆成 13 个 TU

### 3.1 关键前提：`chessboard.h`（2627 行）**不需要改**

所有成员函数原本就是类外实现，嵌套 `enum`/`struct`（`MatchStats` / `MoeLoadSnapshot` /
`MoeLiveRoute`）也都在头里。拆分**只动 .cpp 的实现位置**，不需要新加友元、不需要新加 getter。
这是本方案最大的安全边际：**头文件的 API 面一位不动**。

### 3.2 前置件：`src/chessboard_internal.hpp`（约 250–300 行，**必须轻**）

跨 TU 的文件级符号只有集中在这里才可见。按三类处理：

| 类别 | 符号（`e536fca` 行号） | 处理方式 |
|---|---|---|
| **模板**（跨 TU 实例化 ⇒ 定义必须可见） | `applyRewardMethod`(1639)、`applyLossFreeBias`(1661)、**`applyPpoBalance`(1686，50 处调用！)**、`applyMlpGate`(1736)、`trainSACRound`(2020) | **定义搬进头**（约 160 行） |
| **普通静态函数**（跨 TU 调用） | `agentDisplayName`(46, 53 处)、`agentCanExplore`(154)、`agentHasLearningRewardTable`(204)、`tmpWeightsOf`(1589)、`weightFilesOf`(2126)、`createSACAZAgent`(1767)/`createSACAZMoETbAgent`(1798)/`createSACAZMoEMlpAgent`(1921)/`createSACAZLegacyAgent`(1960)、`applyCotProfile`(907)、`applyGreedyKillProfile`(1098)、`applyPpomctsPosMode`(749)、`sacazTrainSims`(1994)、`frozenSnapshotPathOf`(4342)/`frozenAuditPathOf`(4346)、`weightBytesEqual`(4632)/`weightBlobExists`(4642)/`verifyTransientWeightPathsOnce`(4366)、`mixedOpponentRoundLine`(2688) | 头里**只放声明**；定义留在其"所有者 TU" |
| **可变文件级状态** | `s_cotEnabled`(467)、`s_cotTier`(468)、`s_greedyKillEnabled`(954) | 三者的**全部读写点都在档位/profile 区**（467/867/902/933/1163/1174 等）⇒ 跟着 `chessboard_agentprofile.cpp` 走，**不需要 `extern`** |
| **编译期常量** | 约 40 个 `static constexpr`（`AB_DEPTH` 20 处、`PPO_SIMS` 24 处、`BG_TRAIN_SIMS` 16 处 …） | 原样搬进头（内部链接，ODR 安全；C++17 也可写 `inline constexpr`） |
| `dbg*` 帮助函数 | `dbgEnabled`/`dbgTid`/`dbgNowMs`(279)/`dbgPrint`(298)（匿名 namespace 269–318） | 改 `inline` 进头，或放 `namespace cbimpl` |

**"轻"的纪律**：内部头只 `include <string>/<vector>/<QString>` + 对 5 个 agent 类做**前向声明**
（签名只用到引用/指针）。`PPOMCTS_BACKBONE`（需要 `rl/ppo.h`）留在工厂 TU，**不进公共头**。

### 3.3 目标文件清单（13 个 .cpp，合计 ≈ 10440 行）

| # | 新文件 | 内容（现区间） | 约行数 | 批次 |
|---|---|---|---|---|
| 1 | `chessboard_agentmeta.cpp` | 41–268 + 3708–3998 | 520 | **P1** |
| 2 | `chessboard_render.cpp` | 2736–2784 + 2807–3238 | 570 | **P1** |
| 3 | `chessboard_diagnostics.cpp` | 4708–5368 + 9176–9307 | 790 | **P1** |
| 4 | `chessboard_gameflow.cpp` | 3239–3707 | 470 | **P2** |
| 5 | `chessboard_think.cpp` | 5369–6842 | 1474 | **P2** |
| 6 | `chessboard_match.cpp` | 6843–7909 | 1067 | **P2** |
| 7 | `chessboard_bc.cpp` | 8427–9175 | 749 | **P3** |
| 8 | `chessboard_bgtrain.cpp` | 2682–2704 + 8332–8426 + 9313–10522 | 1330 | **P3** |
| 9 | `chessboard_agentprofile.cpp` | 456–530 + 894–1170 + 1317–1363 | 440 | **P4** |
| 10 | `chessboard_agentfactory.cpp` | 356–455 + 531–740 + 749–893 + 1171–1316 + 1364–1637 + 1638–2058 + 2059–2185 | 1230 | **P4** |
| 11 | `chessboard_agentinstance.cpp` | 2185–2233 + 3999–4341 | 390 | **P4** |
| 12 | `chessboard_lifecycle.cpp` | 2223–2612 + 2613–2680 + 2705–2735 + 2785–2806 | 480 | **P4** |
| 13 | `chessboard_weightio.cpp` | 4342–4707 + 7910–8331 + 10524–10639 | 970 | **P4** |

**两条约束决定了"为什么是 13 而不是更少"**：
- 单文件 **≤1500 行**（保证一次读取能装下整个模块）⇒ 常量 + 工厂那 1878 行必须拆成
  `agentfactory` + `agentinstance` 两个；
- `aiThink` 与 `decideOnEnvRawLocked` **故意留在同一个文件**（决策链跨文件追踪的成本比省 800 行更贵）
  ⇒ 相对"逐函数一文件"省掉一个。

### 3.4 CMake 改动（只有 2 处，比想象的小）

`chessboard.cpp` 只被**直接**引用 2 次，其余 68 个目标都通过 `CHESS_CORE` 间接吃：

1. **`CMakeLists.txt:150–174`**：提成变量再追加
   ```cmake
   set(CHESSBOARD_SOURCES
       ${SRC_DIR}/chessboard_agentmeta.cpp
       ...  # 共 13 个
   )
   list(APPEND CHESS_CORE_SOURCES ${CHESSBOARD_SOURCES})
   ```
2. **`CMakeLists.txt:869–904`**（`repro_concurrency` 直接列源文件）：`chessboard.cpp` → `${CHESSBOARD_SOURCES}`。
   ⚠ 项目注释（888–903）**两次**记录过同一教训：新增 .cpp 只加进 `CHESS_CORE` 会造成 `LNK2019`。
3. **`CHESS_CORE_SEQ:219`** 复用 `${CHESS_CORE_SOURCES}` ⇒ **自动跟随，无需改**。
4. **`APP_HEADER_DEPS`（107 行）是 `file(GLOB … CONFIGURE_DEPENDS)`** ⇒ 新增内部头**自动**进依赖，无需改。
5. 更新 **198–205 / 890–903** 注释里对 "chessboard.cpp" 的点名（那些注释是防踩坑记录，不能失效）。

### 3.5 执行顺序（每批独立编译、独立回滚）

| 批次 | 动作 | 前置 | 验收 |
|---|---|---|---|
| **阶段 0** | §5 的全部内容（文件**不拆**） | 无 | 见 §7 |
| **阶段 0.5** | 建 `chessboard_internal.hpp`，把 §3.2 的符号逐个搬进去（此步不拆文件） | 阶段 0 | 编译 + `test_match` |
| **P1** | 搬 `agentmeta` / `render` / `diagnostics` | 0.5 | 见 §7（纯叶子函数，风险最低） |
| **P2** | 搬 `gameflow` / `think` / `match` | P1 | 见 §7 |
| **P3** | 搬 `bc` / `bgtrain` | P2 | 见 §7 + 真跑后台训练 |
| **P4** | 搬 `agentprofile` / `agentfactory` / `agentinstance` / `lifecycle` / `weightio`，`chessboard.cpp` 清空后删除 | P3 | 见 §7 + 权重哈希 |

---

## §4 方案 B：PPO 家族 = **1 张 spec 表 + 2 个类**（不是 10 个子类）

### 4.1 现状事实（实测）

| 项 | 值 |
|---|---|
| 界面上的 PPO agent 类型 | **10 个**（`AGENT_PPOMCTS`、`_MLP`、`_CONV`、`_SEQMLP`、`_TOKMOE`、`_SEQPLAIN`、`_TOKMOE_SHARED`、`_MLP_COT`、`_MLP_KILL`、`_TOKMOE_KILL`） |
| 类 | **2 个**：`PPOMCTSAgent`（`ppomcts_agent.h` 1852 + `.cpp` 5079 = 6931 行）承载 9 个类型；`PPOMCTSConvAgent`（124 行）承载 1 个 |
| `ppomcts_agent.cpp` 里 `switch(backbone)` | **只有 1 处**（`ppomcts_agent.cpp:1552`），而且它是**自检文案**，不是算法分派 |
| 真正的差异轴 | 骨干枚举 7 值 × 口径 3 值（无 / CoT / 贪婪杀敌） × 模拟预算 = **全是数据** |
| 口径怎么落的 | 写进 agent 的**公开成员**（`verifyPass` / `candidateBand` / `greedyKill` / `greedyMaterialCoef` / `shapingDecayEpisodes` / `drawRewardFraction` …），来源已经是表（`kDenseRewardRegs`、`cotProfileCompute`、`greedyKillProfileCompute`） |
| 工厂函数 | **9 个 `makePpomcts*Agent()`**，每个 4–8 行，差异只有 backbone + 额外参数 + 调哪个 profile |

**关键判断**：这个类**不是"用 switch 分派行为"，而是"用数据参数化行为"**。搜索（`getBestMove`）、
训练循环、`notifyGameResult` 全部**只 override 一次**，10 支共用同一份实现。

### 4.2 本仓库已经做过"用继承分派 agent"的实验，**失败并回退**

`chinesechess/docs/agents_design.md:1154–1162` 原文：

> **⚠ 2026-09 第五轮：还原版改为独立类（不再继承）**
> 第三轮那个"薄派生类"做不到这一点 —— **凡是没有被显式钉住的量都会跟着基类默认值漂走
> （F1 那一轮就漂过一次：目标网同步率）**。于是 `SACAZLegacyAgent` 改成**不继承**的独立类…
> 头文件末尾有一条 `static_assert(!std::is_base_of<SACAZAgent, SACAZLegacyAgent>::value)`
> **把"不许改回继承"从注释变成编译错误**。

这条教训对 PPO 家族**直接可迁移**，而且 PPO 更容易踩：它的口径**就写在可公开读写的成员上**，
子类只要漏覆写一个 `greedyShapingAlpha` 或 `shapingDecayEpisodes`，结果就是"口径关掉了但不报错"。
文件注释（1285–1286）已经写明这种事故的形状：

> ⚠ 构造必须走这里：手抄参数会得到一个"**结构对、口径没换**"的实例，而奖励不进权重文件
> ⇒ 载入/存盘/对弈全都不报错（只有棋风与读数安静地不同）。

**10 个子类 = 把这条已知的静默失效风险从 1 处放大到 10 处。**

### 4.3 该做的：把 9 个工厂收敛成 spec 表 + 单工厂

```cpp
// 一行 = 一支 agent：骨干 + 额外结构参数 + 口径 + 预算 + 前缀
struct PpoVariantSpec {
    RL::PPO::Backbone backbone;
    int      expertHidden;      // 现役全是 64
    float    moeAuxCoef;        // 现役 0.1
    int      convBlocks;        // 仅 conv 骨干
    bool     convCoordPlanes;
    int      seqTokDim;         // 0 = 用默认
    bool     seqAdaptive;
    int      tokenMoeE, tokenMoeK;
    bool     tokenMoeLastOnly;
    float    tokenMoeAuxCoef;
    enum class Pos { Mode2d, NotApplicable } pos;   // ⚠ conv 支必须 NotApplicable（调了就 qFatal）
    enum class Reward { None, Cot, Kill } reward;
    bool     balance;           // conv = false（无门控，不 applyPpoBalance）
    ChessBoard::AgentType type; // 派生前缀 / 名字 / sims
};

PPOMCTSAgent *makePpomctsVariant(Chess &env, const PpoVariantSpec &s);
```

**收益（都可量化）**：
1. 9 个工厂函数 → **1 个工厂 + 10 行表**；
2. 消灭注释点名的"手抄参数"故障模式（每支只有一行数据，写错看得见）；
3. 让"新增一支 agent"从 **738 行 / 约 10 处 switch** 降到 **1 行 spec + 1 个 `bgTrainRound_*` 函数**；
4. spec 表天然是**唯一真相源**：`agentSimsOf`、`tmpWeightsOf`、`weightFilesOf`、
   `kWeightAgents`、`defaultWeightPath` 都是它的列，可以一并收敛；
5. 可以加一条断言：**每个 `AGENT_PPOMCTS*` 有且仅有一行 spec** —— 把"新加枚举却忘了登记"变成红。

⚠ **`Pos::NotApplicable` 不能省**：conv 骨干调 `applyPpomctsPosMode` 会**当场 qFatal**
（`chessboard.cpp:796–797` 明写"刻意不调"）。用一个枚举值表达，而不是 `if (backbone != ConvDense)` 拍脑袋。

### 4.4 不该做的：一 agent 一子类（三条理由）

1. **子类里 95% 是"转调基类"**：6931 行的搜索/训练实现完全共享，10 个子类 ≈ 10 份虚表 + 1 份实现，
   **代码总量反而增加**，而 `SACAZLegacyAgent` 那次拆分的代价已经写在
   `chinesechess/docs/sacmoetb_independent_classes_2026_09.md`：四个文件是**逐字副本**，改一处 bug 要改四遍。
2. **违反"骨干 = 数据"这个已经被实验证明的必要条件**：新增一个骨干应该只是"加 1 个枚举值 + 1 行表"；
   用继承就变成"加 1 个类 + 1 个 .h + 1 个 .cpp + CMake + 权重前缀 + 5 处注册"
   —— **这正是 §1.4 那 738 行/agent 的来源**。
3. **会重新引入"SAC 派生类漂移"那一类事故**（§4.2）。

### 4.5 逐 agent 判定表（三问判据）

| 判据 | 含义（本仓库的事故出处） | 命中就成类 |
|---|---|---|
| Q1 权重布局/前缀能否共存？ | 结构变了但共用前缀 = 给"载错权重"留门（`sacmoetb` 文档 §3.1 的**真 bug**：三个类共用同一个 `sharedWeightPrefix()` ⇒ 互相覆盖） | 不能共存 → 类 |
| Q2 自检读数会不会撒谎？ | 会印出"专家 0 个 / topK 0 / MaxVio"这些对它是恒等的行，被读成"坏了" | 会 → 类，或至少 override `selfCheckReport` |
| Q3 有没有必须钉死、且与基类默认值脱钩的不变量？ | SAC 派生类就是在这里漂的（目标网同步率） | 有 → 类 + 逐项钉死 |
| 都不命中 | 只是骨干 / 口径 / 预算不同 | **保持数据** |

按此判 10 支：

| 类型 | 骨干 | 口径 | 判定 |
|---|---|---|---|
| `AGENT_PPOMCTS` | SeqExperts | 无 | 数据 |
| `_MLP` / `_SEQMLP` / `_TOKMOE` / `_SEQPLAIN` / `_TOKMOE_SHARED` | 各自 | 无 | 数据 |
| `_MLP_COT` | MlpExperts | CoT | 数据（口径已是表） |
| `_MLP_KILL` / `_TOKMOE_KILL` | MLP / TokenMoe | Kill | 数据（同一份 `kDenseRewardRegs`） |
| **`_CONV`** | ConvDense（无门控） | 无 | **类（现状正确，别动）**：Q1 前缀分叉 + Q2 自检必须分家 + 无位置编码旋钮 + 加深 |

⇒ **2 个类（现状）+ 1 张 spec 表。不是 10 个子类。**

### 4.6 什么情况下才**应该**再加一个类

某一支需要**不同的搜索循环**（例如换成 Gumbel / AlphaZero 而不是现在的 PUCT），或**不同的训练目标**
（不再是 clipped surrogate PPO）—— **那是行为分叉，成类合理**。
换骨干、换奖励、换预算 **永远只是数据**。

---

## §5 阶段 0：文件内部改造（不改文件边界，风险最低、收益最大）

### 5.1 注册表驱动（治增长）

把 5 个"必须手工同步"的注册 `switch` 改成**一张表 + 查表**：

| 现状 | 位置 | 改成 |
|---|---|---|
| 9 个 `makePpomcts*Agent()` | 741–1363 | `kPpoVariants[]`（§4.3） |
| `trainable` 判定 switch（约 20 case） | 9393–9470 | `bool bgAgentTrainable(AgentType)` 查表 |
| 训练轮 switch（20 case / 580 行） | 9764–10354 | `bgTrainRound_<Agent>()` 函数表 |
| `agentSimsOf` switch | 3889–3936 | spec 的 `sims` 列 |
| `kWeightAgents` + `tmpWeightsOf` + `weightFilesOf` | 2059–2185 | spec 的 `prefix` 列 |

### 5.2 去掉 `default:`（把"漏改"变成编译错误）

- 现状：`9441:` `default:`、`10335:` `default: break;` 等 ⇒ **编译器对 `switch` 的穷尽性检查被关掉**，
  新增枚举值时**静默走 default**（这正是"新增 agent 漏接一处"最可能的落地方式）。
- 改法：**删掉这些 `default:`**，并确认工程开了 `/W4`（或 `-Wswitch`）。
  之后新增 `AgentType` 而未补齐表项 = **编译错误**。
- ⚠ 这一步必须**一次补齐**所有 case，否则当场编译失败（这是期望行为，不是意外）。

### 5.3 `backgroundTrainLoop`（1216 行）拆成 6 段

结构实测是 `setup(...) + while (m_bgTraining) { 2190 行 }`，天然可切：

| 段 | 现行号 | 提取目标 |
|---|---|---|
| 暂停 / 模式闸门 + 本轮规模 | 9330–9392 | `bool bgRoundGate(...)` |
| `trainable` 判定（20 case） | 9393–9470 | `bool bgAgentTrainable(AgentType)` |
| 确保主 agent 已创建（持 `m_agentMutex`） | 9472–9638 | `bool bgEnsureMainAgent(...)` |
| 克隆权重到临时文件（seed） | 9640–9762 | `bool bgSeedTmpWeights(...)` |
| **在独立棋盘训练 4 轮（20 case / 580 行）** | 9764–10354 | **20 个 `bool bgTrainRound_<Agent>(Chess &clone, ...)`**，用 `AgentType → 函数` 表分发（每 case 仅 15–40 行） |
| 写回 + 同步 + drop tmp | 10355–10522 | `bool bgApplyAndSync(...)` |

其余 >500 行的函数按同样办法处理：`matchAgents`(538)、`decideOnEnvRawLocked`(527)、
`playMatchGame`(398)、`startupLoad`(378)、`aiThinkRawLocked`(344)。

---

## §6 对"人 / AI agent 阅读与修改"的影响评估

| 场景 | 现状（单文件 10639 行） | 拆分后 |
|---|---|---|
| 整文件通读 | ≈ **182k token**，超出多数上下文窗口，实际做不到 | 不需要 |
| 单次读取上限 2000 行 | 读完全文需 **6 次**调用 | 最大模块 1474 行 → **1 次** |
| 改一个功能要装进上下文 | 目标函数 + 同文件全部 helper，常 3–6k 行 | 所在 TU + 内部头（≈300 行） |
| 典型模块 token（实测估算） | — | `bgtrain` 22k / `think` 21k / `match` 16k / `bc` 13k / `weightio` 6k |
| `edit` 的 `old_string` 唯一性 | 20 份近似 `case` + 4 个同步 switch ⇒ **歧义率高** | 局部化 |
| 多 agent 并行 | 同一文件必须串行（后写覆盖前写） | 按 TU 并行 |
| 增量编译 | 改一行注释也要重编 10639 行 ×2 TU | 重编约 1000 行 ×2 TU |

**必须承认的 4 条代价**：

1. **模板进公共头 ⇒ 重编放大**：改 `applyPpoBalance` 一行 → 从"重编 2 个 TU"变成"重编 26 个 TU"。
   **两个候选对策**：
   - ① 把这些模板**尽早冻结**（它们本来就该稳定）；
   - ② 去模板化 —— 模板参数 `A` 只有 5–7 个具体类型，改成重载后定义可留在单个 TU。
     **建议先实测一次"改一行内部头"的重编耗时再决定**，别凭直觉。
2. **匿名 namespace 消失 ⇒ 失去"调用者全在本文件"的局部性保证**：agent 想判断"改这个函数波及谁"
   必须全局 grep。**缓解**：内部头里给每个符号写一行"**所有者 TU + 已知调用方（含行号）**"注释。
3. **一致性约束被拆散**：4 个同步 switch 物理相邻时"容易看见"，拆到不同文件后**漏改概率上升**。
   ⇒ 这**不是反对拆分**，而是**要求阶段 0（表驱动 + 去 `default:`）必须先做**。
4. **注释搬运风险（本仓库最高危项）**：2735 行注释是"防已发生事故"的知识，
   agent 机械切文件时最先丢的就是注释和空行结构，**编译和测试都发现不了**。
   ⇒ 验收必须包含"注释逐字守恒"（§7）。

### 6.1 为 agent 友好加做的 3 个"廉价的附加动作"

| 动作 | 内容 | 为什么值 |
|---|---|---|
| `chinesechess/docs/` 一份 `函数 → TU` 索引 | 本文附录 A 就是它的初版 | agent 查表定位，替代 5–6 次 grep |
| 每个 TU 顶部 3 行导航注释 | `本文件负责 / 不负责 / 依赖谁` | 一次读取的头 5 行就能建立正确心智模型 |
| 硬性尺寸约束 | 单文件 ≤1500 行、单函数 ≤200 行 | 保证"1 次读取装下一个模块"这条更重要的约束不被破坏 |

---

## §7 实施与验证（4 道校验，缺一不可）

### 7.1 行数守恒

```powershell
# 拆分后所有 TU 的总行数应 ≈ 10639，差额只能是已知的 include 汇总行与边界空行
(Get-ChildItem src/chessboard_*.cpp | ForEach-Object { (Get-Content $_).Count } |
    Measure-Object -Sum).Sum
```

### 7.2 注释逐字守恒（**最关键、最容易漏**）

```powershell
function CommentTexts([string[]]$files) {
  $out = @()
  foreach ($f in $files) {
    $t = [IO.File]::ReadAllText($f)
    foreach ($m in [regex]::Matches($t, '/\*[\s\S]*?\*/|//[^\r\n]*')) { $out += $m.Value }
  }
  return $out
}
# 基线：git show e536fca:src/chessboard.cpp  → 拆成两份文本集合后排序比较
# 期望：拆分后集合 ⊇ 基线集合（只允许"新增从哪里搬来的指路注释"，不允许丢失任何一条）
```

### 7.3 符号级等价（证明"只是搬家"）

```
dumpbin /symbols <build>\CHESS_CORE.dir\Release\*.obj | sort  →  前后对比
```
期望：**符号总数不变**，差异只允许"内部符号变成外部符号"这一种。

### 7.4 行为等价（真门禁）

```bat
cmake --build build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release ^
      --target CHESS_CORE CHESS_CORE_SEQ chess test_match test_gui_seq_wiring repro_concurrency
ctest --test-dir build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release -R "test_match|test_gui_seq_wiring|test_ppomcts"
```

- 门禁口径（仓库既有实测）：`test_match` **314 项断言 0 失败**，单跑 **1608 s**，
  `ctest` 里 `TIMEOUT 2700`（`CMakeLists.txt:860`）。
- **权重指纹**：改构造/配置相关代码（阶段 0、P4）必须加一道**逐字节证据** ——
  同种子同配置产出的权重哈希应与改动前**完全相同**。做法照 `sacmoetb_independent_classes_2026_09.md`
  §4.1：`bench_sacaz_vs_ab --depth=1` 跑同一命令两遍，逐行 diff（抹掉墙钟读数）。
- 自检面板文本要 `probe_agent_panel` 前后逐行 diff（spec 表会碰骨干/读数那一侧）。

---

## §8 风险清单

| # | 风险 | 现状/证据 | 缓解 |
|---|---|---|---|
| R1 | **`LNK2019`**：新增 .cpp 只加进 `CHESS_CORE`，漏了直接列源文件的目标 | 项目注释 888–903 **两次**记录同一教训 | 一律用 `${CHESSBOARD_SOURCES}` 变量；构建目标包含 `repro_concurrency` |
| R2 | 模板留在 .cpp ⇒ 编译过、链接失败 | `applyPpoBalance` 有 50 处调用，横跨 7 个未来 TU | 模板定义**进内部头**（§3.2） |
| R3 | 匿名 namespace 符号变外部符号后重名 | 4 个匿名 namespace 块（41/269/8493/9149） | 统一收进 `namespace cbimpl {}` |
| R4 | 注释/空行在搬运中丢失 | 2735 行注释（26%），测试发现不了 | §7.2 的注释集合比较；**用脚本按行区间切割，不许手抄** |
| R5 | 行号引用失效 | 文件内多处"见上面的注释"；`README.md` **7 处**点名 `chessboard.cpp`（本文加入文档索引前是 6 处）；`CMakeLists.txt` 198–205/890–903 | 搬迁后批量 grep 修正 |
| R6 | 编码/行尾不一致 | 全 UTF-8 无 BOM + CRLF + 0 Tab；另有 **`:2209` 一条已损坏的乱码注释**（原 GBK 被误当 UTF-8） | 新文件保持一致；顺手修掉 2209 |
| R7 | `moc` 需要调整 | `chessboard.cpp` 无 `Q_OBJECT`（在头里） | **无需改动**（`AUTOMOC ON` 不产生新 moc） |
| R8 | 与其他在飞的改动冲突 | 当前 `git status` **干净**、分支 `main` | 独占一个窗口期做，期间冻结对该文件的并行改动 |
| R9 | 全量编译时间上升 | 26 个中等 TU vs 2 个巨型 TU | 接受（增量编译收益远大于全量损失）；但 §6 第 1 条要实测 |

---

## §9 止损 / 否决条件（命中任意一条就**推迟**）

1. **门禁失效**（`test_match` 不再全绿）⇒ 先修测试，别拆。
2. **工作区不干净或有大改在飞** ⇒ 10639 行的重组和任何并行改动都是灾难性冲突。
3. **项目进入冻结/交付期** ⇒ 不拆，只把"禁止新增 agent 类型"写进规范。
4. **拆完没人维护** ⇒ 先做阶段 0（表驱动），它能从根上抑制膨胀；文件拆分可以等。
5. **没有验证预算** ⇒ 阶段 0→P1→P2 每一批都要一次全量回归（`test_match` 约 27 分钟/次）。

---

## §10 建议的最小可行动作

**如果只做一件事：做阶段 0。**
它不改 CMake、不碰头文件、不产生跨 TU 符号问题，却能拿到约 70% 的收益：
把"新增一支 agent = 738 行 + 约 10 处手工同步"降到"1 行 spec + 1 个训练函数"，
并把 4 个靠人肉同步的 `switch` 换成编译器能检查的表。

**如果做第二件事：建 `chessboard_internal.hpp` 并搬 P1 三件套**
（`agentmeta` / `render` / `diagnostics`，全是无副作用的查询与绘制函数，风险最低），
用来验证 §7 那四道校验的流水线本身可靠。

---

## 附录 A：**现行**代码地图（TU → 它负责什么）

> ⚠ 这一段是**拆分完成后重写的**。原来那份"函数 → 行区间"的搬运清单（行号相对 `e536fca`）
> 在拆分完成后必然过期 —— 保留它只会误导，所以整段换成下面这张**按 TU 组织**的地图。
> 每个文件头还有一句"本 TU 负责 / 不负责 / 依赖谁"，两份合起来就是完整索引。

| TU | 行数 | 负责什么（函数清单） |
|---|---|---|
| `chessboard_think.cpp` | 1907 | **决策主链**：`aiThink` / `aiThinkRaw` / `aiThinkRawLocked` / `aiThinkForAgent(Raw)` / `decideOnEnvRawLocked`；人机路径 `humanTurnAiMoveForTest` / `humanEndChannel` / `notifyHumanGameEnd`；合法性闸门 `legalStepOrFallback`；**46 个分支函数** `bgThink_*`×23 + `bgDecide_*`×23 |
| `chessboard_bgtrain.cpp` | 1822 | **后台训练**：控制面 `start/stop/pause/resumeBackgroundTraining`、`setMixedOpponentConfig`、`setBackgroundTrainRound`、`isBackgroundTrainingPaused`；`BgRoundCtx` + **21 个 `bgTrainRound_*`** + `bgTrainRoundDispatch` + `bgAgentTrainable`；四段 `bgRoundGate` / `bgEnsureMainAgent` / `bgSeedTmpWeights` / `bgSyncBackToMain`；主循环 `backgroundTrainLoop` |
| `chessboard_agentprofile.cpp` | 1175 | **构造规格与口径**：`CotTier`/`s_cot*`/`COT_*`/`cotProfile*`/`setCotEnabled`/`setCotTier`/`cotMainSims`；`s_greedyKillEnabled`/`KILL_*`/`kDenseRewardRegs`/`greedyKill*`/`antiHackValuesOf`；**`PpoRewardProfile` + `PpoVariantSpec` + `kPpoVariants[]` + `ppoSpecOf` + `makePpomctsVariant`**；9 个 `makePpomcts*Agent`；`PPOMCTS_POS_MODE`/`applyPpomctsPosMode`；PG 截断奖励；`tmpWeightsOf` |
| `chessboard_match.cpp` | 1149 | **对打 (arena)**：`MatchStats::captureLine/summary/detail`、`typeForTurn`、`playMatchGame`、`bgMatchGameSeries`、**`matchAgents`**（4 个 RAII 守卫在它自己的栈帧里） |
| `chessboard_diagnostics.cpp` | 874 | **诊断面板与价值曲线**：`getLastExploreInfo`、`getAgentSelfCheck`×2、`getMoeLoad`×2、`liveMoeRoute`、`getAgentWeightStatus`、`stagePrefix`、`emitStage`；价值曲线那一整块（`kValue*` + `zWinnerOf` + `valueProbeOf` + `valueDiagOnGameEnd`） |
| `chessboard_agentinstance.cpp` | 817 | **实例懒建与权重存取**：`agentInstance`、`frozenOpponentOverrideFor`、`makeAgentInstance`、`saveWeightsOf`、`loadWeightsInto`、`defaultWeightPath`、`hasAgentInstance`、`saveCurrentAgentModel`、`loadAgentModel` |
| `chessboard_bc.cpp` | 747 | **行为克隆**：`bcSupported`、`bcReportText`、`bcHasStudent`、`bcTeacherName`、`bcResetMatchStats`、`bcCollectFromStudent`(模板成员)、`bcOnStudentMove`、`bcSampleForHumanTurn`、`bcComposeReport`、`bcFinishMatchReport`、`autoBcOnGameEnd` |
| `chessboard_lifecycle.cpp` | 593 | **生命周期与启动加载**：20 个 `m_sf*` 单例定义 + `s_weightPaths`、`startupLoad`、`weightLoadSummary`、`weightLoadHint`、`mixedOpponentRoundLine`、`ChessBoard::ChessBoard`、`~ChessBoard`（+ 文件尾"回放已移除"注记） |
| `chessboard_agentmeta.cpp` | 553 | **元数据与查询**：`agentDisplayName` / `agentCanExplore` / `agentHasLearningRewardTable`（三个自由函数）+ 15 个成员查询（`matchModeName` … `resetAgentNonParamState`、`agentSimsOf`、`abDepthOf` 等） |
| `chessboard_weightio.cpp` | 518 | **权重写盘策略**：改道 `updatePlayWeightDivert`/`isPlayWeightDivertOn`/`divertedWeight*`、`setHumanGameInProgress`；冻结 `freezeOpponentToSnapshot`/`releaseFrozenOpponent`/`auditFrozenOpponentWeights`/`verifyTransientWeightPathsOnce`/`frozen*PathOf`/`weightBytes*`；`learningStepRewardOrNaN`/`learningTerminalRewardOrNaN`；退出保存 `shutdownSave`/`saveAllInstantiatedAgentsOnExit` |
| `chessboard_render.cpp` | 514 | **渲染与输入**：`initThinkVisuals`、`getStoneCenter`/`getStonePos`/`getRect`、`selectStone`、`moveStone`、`paintEvent`、`thinkingOverlayRect`、`drawThinkingOverlay`、`drawStone`、`mousePressEvent` |
| `chessboard_gameflow.cpp` | 486 | **棋局状态机**：`process`、`reset`、`checkGameOver`、`setAgentType`、`setDynamicRewardEnabled`、`opponentStepForRollout`、`preTrainThenDecide` |
| `chessboard_agentfactory.cpp` | 469 | **工厂剩余部分**：`createSACAZAgent` / `createSACAZMoETbAgent` / `createSACAZMoEMlpAgent` / `createSACAZLegacyAgent`、`sacazTrainSims`、**`kWeightAgents[16]`**、`weightFilesOf` |
| `chessboard.cpp`（外壳） | 193 | **只剩 include 与文件级说明**（讲 include 的来历、AI 预算的实测依据、以及"实现已拆到哪里"）。它留在源码列表里是**故意的**：删掉就等于删掉这些注释 |
| `chessboard_internal.hpp` | 507 | **跨 TU 共享（非公开 API）**：`kPi`、`dbg*` 六件套、`shortElapsed`、17 个预算常量 + 8 个 `BG_TRAIN_*` + `TMP_WEIGHTS_*`(含 4 组构建变体守卫)、`kWeightAgents` 的 `extern` 声明、4 个元数据函数声明、18 个工厂/口径函数声明、5 个模板定义 |

**查东西的顺序**：① 先看上面这张表定位 TU；② 打开该 TU 头部的"本 TU 负责 / 不负责"注释；
③ 函数跨 TU 就查 `chessboard_internal.hpp` 里那条声明下面的"定义在哪个 TU / 谁在用"。

---

## 附录 B：待办勾选表

> 勾上 = 已落盘**且**有编译/测试读数（本仓库的惯例：没实测数字不算完成，见 §7）。

- [x] **0.1** PPO spec 表（`PpoVariantSpec` + `kPpoVariants[]` + 单工厂），9 个旧工厂改为转调
- [x] **0.6** 修乱码注释（实测是 **2 处**，不是 1 处：1737 / 2339）
- [x] **0.2** `trainable` / 训练轮 / PPO 规格 **3 张表**驱动（`agentSimsOf` / 权重路径两处按"收益低"有意留白）
- [x] **0.3** `default:` 的**实质替代**：`AGENT_COUNT` 哨兵 + `static_assert` + 兜底 `qFatal`（字面删除会造 UB，理由见 §11.10）
- [x] **0.4** `backgroundTrainLoop` 六段化 + 21 个 `bgTrainRound_*`（**1216 → 202 行**）
- [x] **0.5** >500 行函数内部拆分（`decide` 499→60 / `think` 543→70 / `matchAgents` 526→280）
- [x] **0.5b** 建 `chessboard_internal.hpp`（初版 **507 行**，现 **504 行**，含"符号 → 所有者 TU + 调用方"索引与三类归位规则）
- [x] **1.1–1.3** P1：`agentmeta` / `render` / `diagnostics`
- [x] **2.1–2.3** P2：`gameflow` / `think` / `match`
- [x] **3.1–3.2** P3：`bc` / `bgtrain`（含真跑后台训练：`probe_bg_train_round` 四件套全通）
- [x] **4.1–4.5** P4：`agentprofile` / `agentfactory` / `agentinstance` / `lifecycle` / `weightio`
- [x] **4.9** `chessboard.cpp` 收成 193 行外壳（include + 文件级说明，**一个字节没删**）；`CMakeLists` 两个目标都更新
- [x] **4.10** `README.md` 那几处 `chessboard.cpp` 点名已改指新 TU（`kWeightAgents`→agentfactory、
  `PPOMCTS_POS_MODE`→agentprofile、UCI 工具"完全脱离 `chessboard_*` 那一族 TU"）；本文附录 A 即为正式索引

### 11.18 收官后的已知遗留（都不阻塞，已如实记录）

> **2026-11-29 状态**：下面的 1 / 2 / 4 / 5 已在 §11.19 处置完毕（第 2 条是"量过之后判定
> 不再瘦身"的部分关闭），第 3 条顺延。本节保留原始记录，不追改正文。

1. **附录 A 的"现行区间"已过期** —— 那是拆分前的行号。拆分后请以各 TU 文件头的
   "本 TU 负责 / 不负责"清单为准（每个新 TU 顶上都有）。
2. **`chessboard_internal.hpp` 507 行**比方案估计的 250–300 行大，主因是三块**必须整块搬**
   的东西：`dbg*` 六件套(含注释) / `TMP_WEIGHTS_*` 全部构建变体(含 `#if` 守卫) / 5 个模板。
   仍在"够用"范围，但它是每次改动的重编放大器 —— **加东西前先问"能不能进某个 TU 的匿名 namespace"**。
3. **`startupLoad` 仍是 17 个同构 `if (count) { 建 + load + log }` 块**（在 lifecycle TU）。
   真正的治法是与 `makeAgentInstance` + `loadWeightsInto` 合并（需逐支核对行为等价），
   属于独立议题，本轮未做。
4. **`agentSimsOf` / 权重路径两张表**未表驱动（收益低，方案 §11.11 已说明）。
5. **CMakeLists 里 `repro_concurrency` 那段的历史注释**（多次 LNK2019 教训）仍点名
   `chessboard.cpp`；它们讲的是历史事故，保留原文更准确，只在其下列了新 TU。

---

## §11 执行台账（2026-11-28）

> 与 `chinesechess/docs/rl_plan_optimized.md` 的 Part 6、`chinesechess/docs/agent_optimization_plan_2026_11.md` 同一约定：
> **每条都带实测读数**，"改了但没数字"一律记成"未完成"。

### 11.1 0.1 阶段落地时的三项事实修正（改造前没写进方案，逐条实测出来的）

| # | 方案里的写法 | 实测事实 | 影响 |
|---|---|---|---|
| 1 | "9 个 `makePpomcts*Agent()` 工厂" | **`AGENT_PPOMCTS_MLP` 根本没有工厂**：它由 **6 处手抄的 `new PPOMCTSAgent(..., MlpExperts)`** 构造（startupLoad / makeAgentInstance / aiThinkRawLocked / decideOnEnvRawLocked / loadAgentModel / 后台训练 clone） | 这 6 处正是注释里反复警告的"结构对、口径没换"风险源；spec 表顺带把它们收成 1 处 |
| 2 | "`posMode2d` 缺失就让 qFatal" | `applyPpomctsPosMode` **不 qFatal** —— 骨干不支持时只打一行 `qWarning` 并返回（`RL::PPO::setExpertPosMode` 返回"有没有任何一层响应"） | 于是 `AGENT_PPOMCTS_MLP`（不调）与 `_MLP_COT`/`_MLP_KILL`（调）的差别**只在一行警告**，对权重无影响；表里**故意保留**这个差异，避免制造读数噪音 |
| 3 | "`applyPpoBalance` 属于构造" | 它**不在**任何工厂里：由**调用方**在构造之后自己调（所以 conv 那一支天然不调） | `makePpomctsVariant` 刻意**不**接它，否则会悄悄改掉 conv 的行为 |

### 11.2 落地读数

| 项 | 读数 |
|---|---|
| `git diff --stat src/chessboard.cpp` | **+192 / −69**（净 +123 行：spec 表 105 + 工厂 55 − 9 个工厂体收窄 − 6 处手抄点） |
| `kPpoVariants[]` 行数 | **10 行**（= 10 个 `AGENT_PPOMCTS*` 枚举，一行一支） |
| 经 `makePpomctsVariant` 构造的调用点 | **17 处**（9 个工厂 + 6 处原手抄 + 1 个定义 + 1 个声明） |
| `CHESS_CORE` 编译 | **20.5 s**，0 error（唯一警告是既有的 `rl/util.hpp:65` C4804） |
| `CHESS_CORE_SEQ` 编译 | **20.8 s**，0 error（同一警告） |
| `chess.exe` 链接 | **21.9 s**，0 error / 0 LNK |
| `test_gui_seq_wiring` | **89 条断言，0 失败**，0.5 s —— 这正是"界面每个槽位到底建了哪个骨干"的门禁 |
| `test_ppomcts` | **exit 0**，**1162 s**（含 [20] "第一档思维链在 MLP 专家骨干上"） |
| `test_match` | **389 条断言，0 失败**，**1150 s**（exit 0）。⚠ 注意：本文 §7.4 引用的"314 断言"是旧口径，本版实测已是 **389**（含 [2.21] 人机终局通道 / [2.22] 对弈期间不落盘） |
| 乱码注释 | 2 处已按 **GBK→字节→UTF-8** 反推恢复；2339 完整恢复，1737 有 3 个字符因原编码已丢字节，按上下文确定为 `贪婪杀敌` / `结构同基座` / `守卫挡不住` |

### 11.3 未完成项（如实记账）

- **`test_match` 已出绿**（389/0，1150 s）⇒ **0.1 与 0.6 可以记为完成**。四个门禁的实测值见 11.2。
  下一批（0.4）改动前仍应在本状态上再跑一次基线，作为它的对照。
- **0.4 的关键前置已探明**：`backgroundTrainLoop`（1216 行）里那个 **20 case / 580 行**的训练轮
  `switch` 只用到**一个成员**（`m_dynamicReward`，10340 行），其余全是局部量
  （`trainChess` / `roundLoss` / `roundApplied` / `roundEpisodes` / `roundMaxMoves` / `roundSims`）
  ⇒ **可以整体抽成文件级 static 函数，不需要改 `chessboard.h`**（把 `m_dynamicReward` 当参数传）。
  做法必须按 §7.2 的纪律：**用行区间脚本 + 花括号配对提取 + 逐字拷贝**，不许手抄 580 行。
- **`backgroundTrainLoop` 的其余 5 段**会碰到 `m_bgPauseCv` / `m_agentMutex` / `m_bgRounds*` /
  `m_matchMode` 这些私有状态 ⇒ 那 5 段只能做成**私有成员函数**，即 `chessboard.h` 需要**加 ~5 条私有声明**
  （**不改任何公开 API**）。这是对 §3.1"头不需要改"的一次**有界修正**，应记在实施说明里。

### 11.4 0.4 的第一个子步骤：训练轮 21 个 case 抽成文件级函数（2026-11-28 同日）

**做法**：写成确定性脚本 `build/_refactor_extract_bgtrain.ps1`（**不进仓库**，一次性工具），
按 §7.2 的纪律：行区间 + 花括号配对 + 逐字拷贝，**任何校验失败即中止、不写目标文件**。

允许的文本变换只有三种，脚本逐条复核：

| # | 变换 | 依据 |
|---|---|---|
| ① | case 里的 `break;` → `return;` | 该段**没有任何 `for/while/do`**（脚本校验），53 个 `break` 全是 case 出口 |
| ② | 前导空白 12 格（16sp→4sp、20sp→8sp） | 纯对齐；任何非空白字符都没动 |
| ③ | 5 个 **public** 成员调用加 `self.` 前缀 | `isMixedOpponentTrainingEnabled` / `getMixedOpponent{MctsShare,MctsSims,AbDepth}` / `cotMainSims`，合计 **25 处**；替换只发生在**代码掩码**（注释内容被替换成等长空格）上，注释里一字未动 —— 第一版没做掩码，把注释里的 `` `cotMainSims()` `` 改了，被"注释守恒"当场拦下 |

**落地读数**：

| 项 | 读数 |
|---|---|
| `backgroundTrainLoop` 行数 | **1216 → 661** |
| 新增文件级函数 | **21 个 `bgTrainRound_<Agent>` + 1 个 `bgTrainRoundDispatch`**（都在 `namespace { }` 里，`static`） |
| `chessboard.h` | **未改动**（训练轮这一段确实不需要） |
| 抽取的 case 体 | 21 个；其中 **5 个**带组头注释（`AGENT_SACAZ` / `_SACAZ_MOE_MLP` / `_SACAZ_OLD_MOE` / `_DQNAB` / `_DQNMCTS_MOE`），注释随函数走 |
| 注释条数 | 识别到 **1013** 条（改造前）→ 改造后 **1049** 条，**0 条丢失**（脚本按"归一化后子串必须仍在"逐个校验） |
| 总行数 | 10762 → **11075**（净 +313 = 插入块 867 − 原 switch 557 − 3 + …） |
| `git diff --stat src/chessboard.cpp` | **+1062 / −626**（含 0.1 的 +192/−69；每个重新缩进的体行按 −1/+1 计） |
| 编译 | `CHESS_CORE` **18.9 s**、`CHESS_CORE_SEQ` + `chess` + 两个探针目标 **19.6 s**，**0 error / 0 LNK** |

**行为等价证据（`probe_bg_train_round`，逐 type 跑真实一轮往返）**：

| type | agent | ①建实例 | ②轮到点 | ③④训练+写回+同步 | [4] 读数段 | exit |
|---|---|---|---|---|---|---|
| 2 | PG | ok | ok | **ok** | 3 项 FAIL（该支本就没有 MoE/价值探针/杀敌节） | 1（预期） |
| 10 | PPOMCTS_MLP | ok | ok | **ok** | 3 项 ok（MoE E=8 top-2 + 价值探针门禁 + 自检专属节） | **0** |
| 25 | PPOMCTS_MLP_KILL | ok | ok | **ok** | 3 项 ok | **0** |
| 7 | SACAZ | ok | ok | **ok** | 3 项 FAIL（同 PG，非 MoE 支） | 1（预期） |
| 9 | DQNAB | ok | ok | **ok** | 3 项 FAIL（同 PG） | 1（预期） |

> **5 条不同的 case 路径都验过**：PG（模板截断奖励）、PPOMCTS_MLP（spec 表 + MoE）、
> MLP_KILL（杀敌口径 + 档位）、SACAZ（`trainSACRound` + `type`/`self` 别名）、
> DQNAB（**唯一读 `m_dynamicReward` 的那一支**，即 `applyRewardMethod` 的实参没传错）。
> `[4]` 段对非 MoE 支报 FAIL 是**工具本身的口径**（它按 U8 的 MoE/价值探针/杀敌节写死），不是回归。

**这一步没做的（留给下一步）**：`backgroundTrainLoop` 剩下 5 段（暂停/模式闸门、`trainable` 判定、
建主 agent、seed、写回同步）仍未拆，需要往 `chessboard.h` 加 ~5 条**私有**声明；
0.2 里"`trainable` / 权重路径"两张表也还没做（0.4 只做了"训练轮"这一张）。

### 11.5 0.2 的 `trainable` 表（2026-11-28 同日，紧接着做掉）

把 `backgroundTrainLoop` 里那个 **21 case 的"能不能训"switch**（原 10385–10435）换成
`kBgTrainableAgents[]` 表 + `bgAgentTrainable()`——它是"可训练与否"的唯一来源，
而它与 `bgTrainRoundDispatch` 的一致性**必须手工保持**（漏一处的表现是"该 agent 的后台训练
尚未接入"，不崩不报错，EVAB 就是这么空转过的）。

| 项 | 读数 |
|---|---|
| 原 switch | 51 行 → **1 行**（`const bool trainable = bgAgentTrainable(type);`） |
| 新表 | 21 行成员 + **原 switch 里的 8 段注释逐条保留**在各行旁 |
| 新增一致性防线 | 分发器的 `default:` 由 `break;` 改成 **qWarning**："可训练表与分发器不同步"（表有、分发器没有 ⇒ 当场响，而不是静默 continue 掉整轮） |
| 重编译 | `CHESS_CORE` **20.6 s**，0 error |
| 探针复测（5 type） | **全部"四件套全通"，"不同步警告" 0 次** |

### 11.6 一次**假失败**的记录（测试编排踩的坑，必须写下来）

0.4 落地后第一次跑 `test_match` 得到 **389 项断言 1 项失败**：

```
[FAIL] 整场对弈期间 weights/ 下的临时权重**一个都没被写** (名字/大小/修改时间前后完全相同)
```

**第一层根因（第一次运行）不是代码** —— 我在 `test_match` 运行期间**并行**跑了 5 个
`probe_bg_train_round`，探针在 14:46:00–14:49:42 写了 `weights/_temp_train_*`（日志 316–322 行
逐行列出的正是这些文件名与大小），而 `test_match` 在 14:49:52 结束。断言本身是对的。

> **纪律①**：`test_match` 的 [2.22] 检查的是**整个进程环境的 weights/ 目录**，所以凡是会写
> `weights/_temp_train*` 的工具（`probe_bg_train_round` / `train_*` / `bench_*`）**都不能与它并行**。
> 正确顺序：先跑完探针 → 清掉 `weights/_temp_*` → 再单独跑 `test_match`。

**第二层根因（清场后干净重跑仍然红）才是真问题：这条断言的口径是"概率性"的。**

清场后单独重跑仍然 1 项失败，快照差是：

```
=> _temp_train.dat|8987160|<mtime T>          (只在 snap1)
<= _temp_train.dat.tmp|3849791|<mtime T-0.2ms> (只在 snap2)
<= _temp_train.dat|392328|<mtime T-28s>        (只在 snap2)
```

一个 `.tmp` + 大小变化 = **一次 `RL::Net::save` 落了盘**。而 `Net::save` 是在**写入那一刻**
问 `WeightIO::shouldDivert(path)`（`net.hpp:558`）：一次 save 若在改道打开**之前**就拿到
`false`，它的字节会在改道打开**之后**才落盘。测试的做法是"等改道打开 → 立刻取 snap1"，
**防不住这种在途写** ⇒ 窗口里凭空多出一个文件，而代码完全正确。

**证据（为此新写了定量工具 `probe_divert_race`，重放 [2.22] 的窗口 6 次）**：

| 构建 | 窗口"有变化" / 总次数 |
|---|---|
| **0.4 之前**（只有 0.1 的状态） | **1 / 6** |
| 0.4 之后（第一轮） | 2 / 6 |
| 0.4 之后（第二轮，恢复并全量重建后） | 1 / 6 |

⇒ **两版同率**，"概率性假红"与本轮结构重构**无关**（也解释了为什么 0.1 那次是 389/0 —— 抽到了干净的那一次）。

**修法**（已落盘，`test/test_match_main.cpp`）：改道打开后**再排空 1 秒**才取 `snap1`。
断言意图一位不变（"对弈期间不许有新写盘"），但窗口里出现的任何变化从此**只可能**是新发生的写盘
—— 把一条随机红的门禁变回确定的门禁。否则后面 P1–P4 每一批都要继承一个 ~30% 假红的门禁。

**新增的永久件**：`test/probe_divert_race_main.cpp` + CMake 目标 `probe_divert_race`（不进 ctest）。
用途：以后任何一次"这条断言红了"的排查，先用它确认是口径问题还是代码问题
（读法：`有变化 > 0` 且**新旧两版同率** ⇒ 口径问题）。

### 11.7 0.4 第二轮：其余四段搬成**私有成员函数**（2026-11-28 同日）

`backgroundTrainLoop` 剩下的四段也搬走了 —— 这一轮**动了 `chessboard.h`**（只往现有
`private:` 段加 5 行声明，公开 API 一位不动），因为这几段要碰 `m_bgPauseMutex` /
`m_agentMutex` / `m_sf*` 这些私有状态。做成**成员**之后**函数体逐字不动**；若做成文件级
`static`（像 `bgTrainRound_*` 那样），反而要造一大堆别名。

| 段 | 原行数 | 之后 | 说明 |
|---|---|---|---|
| `bgRoundGate` | 29 | **5 行调用** | 块级 `break`(退出循环) / `continue`(跳过本轮) → 两个返回值 `BG_GATE_STOP` / `BG_GATE_SKIP`。**这是本段唯一允许的语义级搬运**（控制流只能用返回值表达） |
| `bgEnsureMainAgent` | 164 | **1 行** | 只读 `type`、只写 `m_sf*` 与 `s_weightPaths` ⇒ 边界干净，逐字搬 |
| `bgSeedTmpWeights` | 84 | **1 行** | `bool seeded` 一起搬 ⇒ 变成返回值 |
| `bgSyncBackToMain` | 142 | **3 行** | 段内有**一处块级 `continue`**（第二轮暂停检查 P0-b）⇒ 改成返回 `bool`，调用处 `continue`。**直接写 `return` 会漏掉主循环尾部那次 `m_bgRoundsStarted` 与 `drop`**，读数和内存释放都会跟着变 |

**落地读数**：

| 项 | 读数 |
|---|---|
| `backgroundTrainLoop` | **1216 → 611（第一轮）→ 200 行** |
| 抽取脚本 | `build/_refactor_extract_loop_segments.ps1`（一次性；行区间 + 逐字拷贝，**唯一变换是缩进 −4 与上述两处控制流**） |
| 注释守恒 | 1051 → 1058 条，**0 丢失**（脚本按"归一化子串必须仍在"逐条校验） |
| `chessboard.cpp` 行数 | 11100 → **11165** |
| `chessboard.h` | **+20 行**（5 行声明 + 15 行说明；全在 `private:` 段） |
| 编译 | `CHESS_CORE` 35.6 s；改头后全量 49.5 s；**0 error / 0 LNK** |

**行为等价证据**：

| 门禁 | 读数 |
|---|---|
| `probe_bg_train_round`（5 个 type） | **四件套全通 ×5**，不同步告警 **0**；且 `started/applied` 计数与抽取前**逐项相同**（type=10: +4/+2、type=25: +2/+1，与上一轮一模一样） |
| `test_gui_seq_wiring` | **89 / 0** |
| `test_match` | **389 / 0**，**1084 s**（exit 0） |

> **0.4 到此完整**：六段全部落地 —— 闸门 / `trainable`（表）/ 建主 agent / seed /
> 训练轮（21 个 `bgTrainRound_*`）/ 写回同步。`backgroundTrainLoop` **1216 → 200 行**，
> 循环体里只剩"连接件"（本轮规模、trainable 闸门、四态读数、训练轮分发、drop）。

### 11.8 本轮累计状态（2026-11-28 收尾）

| 项 | 状态 | 读数 |
|---|---|---|
| 0.1 PPO spec 表 | ✅ 完成 | 10 行表 + 单工厂；17 处构造点收口 |
| 0.6 乱码注释 | ✅ 完成 | 2 处按 GBK→UTF-8 反推恢复 |
| 0.4 训练轮 21 case 抽出 | ✅ 完成 | 21 个 `bgTrainRound_*` + 分发器 |
| **0.4 其余四段抽出** | ✅ **完成** | **`backgroundTrainLoop` 1216 → 200 行**；4 个私有成员函数 |
| 0.2 `trainable` 表 | ✅ 完成 | 51 行 switch → 1 行查表；原注释逐条保留；分发器 `default` 改成响亮告警 |
| 0.2 其余（`agentSimsOf` / 权重路径） | ⬜ 未做 | 收益偏低（纯函数、无手工同步风险），排在 0.5 之后 |
| 0.3 去 `default:` | ⬜ 未做 | 需先量 `/W4` 下的告警增量（会影响全部 36 个 switch） |
| 0.5 其余 >500 行函数 | 🟡 2/5 完成 | ✅ `decideOnEnvRawLocked`(499→**60**) / ✅ `aiThinkRawLocked`(543→**70**)；⬜ `matchAgents`(527) / `playMatchGame`(400) / `startupLoad`(366) |
| P1 / P2 / P3 / P4 文件拆分 | ⬜ 未做 | 依赖阶段 0 收尾 |

### 11.9 0.5 前两件：两条决策主链的 46 个分支（2026-11-28 同日）

`decideOnEnvRawLocked`(499 行) 与 `aiThinkRawLocked`(543 行) 的形状**完全一样**：
两个函数各自 95% 以上是**一个** `switch`（21/23 组 case，覆盖全部 26 个 `AgentType`）。
每个 case 自成一体、只读 `color` / `agentType` 与成员 ⇒ 逐字搬成成员函数，switch 收缩成转发表。

| 项 | `decideOnEnvRawLocked` | `aiThinkRawLocked` |
|---|---|---|
| 原行数 → 现行数 | 499 → **60** | 543 → **70** |
| 分支键 | 参数 `agentType` | 成员 `m_agentType` |
| 新函数 | **23 个 `bgDecide_*`**（参数 `(int color, AgentType agentType)`） | **23 个 `bgThink_*`**（参数 `(int color)`） |
| 收缩后的 switch | 50 行转发表 | 50 行转发表 |
| 兜底 | 原 `default:` 段**原样留在文件里**紧随转发表之后（不复制，否则会重复一份兜底代码 —— 第一次跑脚本就踩了这个，被 diff 看出） |

**为什么零别名**：新函数的参数名刻意与原来的局部变量**同名**（`color` / `agentType`），
所以分支体**一个字符都没改**；`env` / `m_sf*` / `emitStage` / `decisionInstance` 等是成员，
成员函数里可直接用。

**落地读数**：

| 项 | 读数 |
|---|---|
| `chessboard.cpp` | 11165 → **11578** 行 |
| `chessboard.h` | 2651 → **2726** 行（+23+23 条私有声明 + 说明块，**公开 API 未动**） |
| 注释守恒 | 1058 → **1106** 条，**0 丢失**（两个脚本各自校验） |
| 编译 | `CHESS_CORE` 38.5 s / 35.1 s；全量含 `chess.exe` 均 0 error / 0 LNK |
| `test_match`（决策链的唯一有效门禁） | 拆 `decide` 后 **389/0（1128 s）**；拆 `think` 后 **389/0（1124 s）**；exit 0 |

> **为什么这两条必须过 `test_match`**：arena 对局、人机对弈、价值曲线、BC 采集全都走这条链。
> 它是"改错一行就不会崩、但棋会走错"的那类代码 —— 编译与快测试都发现不了。


**本轮全部门禁读数（最终态）**：

### 11.10 0.5 收尾：`matchAgents` 的每局循环 + 0.3 的"编译期兜底"（2026-11-28 同日）

**`matchAgents`（526 行）只切得动一块** —— 必须先说清为什么：

| 段 | 行数 | 能否搬 |
|---|---|---|
| setup（统计初始化 + 4 个 RAII 守卫 + 混合池构造） | 246 | **不能**：`FrozenGuard` / `PlayDivertGuard` / `AutoBcGuard` / `BgResumeGuard` 必须在 `matchAgents` 的栈帧里析构；搬进 helper 会当场释放 ⇒ 冻结对手/权重改道/自动 BC **立刻静默失效** |
| **每局循环**（`for (int g = 0; g < games; ++g)`） | **247** | **能**：抽成 `bgMatchGameSeries(games, typeA, typeB, usePool, pool, st)` |
| 收尾（审计 + 报告 + 复位 + emit） | 23 | 不值得单独拆 |

⇒ `matchAgents` **526 → 280 行**。循环体**逐字搬**（连缩进都没动：它本来就在函数体基准 4sp），参数名与 setup 里的局部变量同名。`RL::MixedPool::Entry` 在头里只做**前置声明**（`namespace RL { namespace MixedPool { struct Entry; } }`），与 `MoERouteProbe` 同一做法。

**0.3「去 `default:`」的实质落地** —— 方案里的字面写法在本工程**做不到也不该做**：

1. 两条决策 switch 的函数**必须返回 `Step`**：删掉 `default:` 后一旦出现未覆盖的枚举值，
   控制流会落到函数尾 ⇒ **无返回值 = UB**，比现在的"qWarning + 回退 Alpha-Beta"更坏。
2. 本工程**没有开 `/W4`**（实测 `CMakeLists.txt` 里没有任何 `/W` 选项），
   所以"switch 未覆盖枚举值"的诊断本来就不会响 —— 删 `default:` 换不来任何编译期保护。
3. 实测枚举是 **27 个**类型：两条决策 switch 覆盖 26 个，**`AGENT_MIXED_POOL` 故意不覆盖**
   （它是"对局时每局抽一个真对手"的开关，不是真 agent），正是它走兜底。

于是改成**能达到同一目的**的三件事：

| 做法 | 内容 |
|---|---|
| ① 注册表化 | `kPpoVariants[]`(10) / `kBgTrainableAgents[]`(21) / `bgTrainRoundDispatch`(21) —— 新增一支 agent 从"改 5 处 switch"变成"表里加一行" |
| ② 兜底必须响亮 | 训练轮分发器的 `default:` 从 `qWarning + break` 改成 **`qFatal`**（不可训练的 agent 在 `bgAgentTrainable` 闸门就被挡掉了 ⇒ 走到 default 只可能是编程错误；与 `makePpomctsVariant` 里"忘记登记 spec 表"同一类）。两条决策 switch 的兜底本来就是 qWarning（"回退 Alpha-Beta"），保持 |
| ③ **编译期哨兵** | `AgentType` 末尾追加 `AGENT_COUNT`（值 27，**必须是最后一个、永远不赋值**）+ `chessboard.cpp` 里一条 `static_assert((int)AGENT_COUNT == 27, "新增了 AgentType: 请同步 ①kPpoVariants[] ②kBgTrainableAgents[] ③bgTrainRoundDispatch ④decideOnEnvRawLocked ⑤aiThinkRawLocked, 然后把这条里的 27 改成新值")` |

**③ 真的会响**（当场验证过）：第一次写 `== 26` 时编译直接失败

```
error C2338: static_assert failed: '新增了 AgentType: 请同步 ①kPpoVariants[] ②kBgTrainableAgents[]
              ③bgTrainRoundDispatch ④decideOnEnvRawLocked ⑤aiThinkRawLocked...'
```

—— 而这次失败同时**查出了一个我原本算错的数**（我以为 26 个类型，实际 27 个：`AGENT_MIXED_POOL`
既不在可训练表、也不在两条决策 switch 里，是"池子开关"而非 agent）。改回 27 后编译通过。
这就是本工程能做到的"把静默漏改变成编译错误"。

> **`startupLoad`(365) 与 `playMatchGame`(400) 没拆**：两者都**不到 500 行**（方案的关键词是
> ">500 行"）。`startupLoad` 还含 17 个同构的 `if (s_weightPaths.count(X)) { 建 + load + log }`
> 块 —— 那是**同一处扇入的第五份拷贝**，真要治应该让它复用 `makeAgentInstance` +
> `loadWeightsInto`（行为等价性要逐支核对），属于独立的改动，不在本轮范围。
### 11.11 阶段 0 收尾读数（2026-11-28）

| 门禁 | 读数 |
|---|---|
| `CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` 编译 | 全量 0 error / 0 LNK（唯一警告是既有的 `rl/util.hpp:65` C4804） |
| `test_gui_seq_wiring` | **89 / 0** |
| `test_match` | 拆 `decide` 后 **389 / 0**（1128 s）、拆 `think` 后 **389 / 0**（1124 s）、拆 `matchAgents` 后 **390 / 0**（1137 s）、**哨兵 + `qFatal` 收尾后 389 / 0（1124 s）** —— 全部 exit 0。<br>断言数在 389/390 之间浮动，是 [2.22] 那条分支里有条件断言（见 §11.6），与本轮改动无关 |
| `probe_bg_train_round`（5 个 type） | **四件套全通 × 5**，不同步告警 **0**（含 `qFatal` 改造后复测） |
| `probe_divert_race` | 5 干净 / 1 变（与 0.4 之前同率，见 §11.6） |
| `test_ppomcts` | exit 0，1162 s（0.1 阶段跑的；之后未再改动 PPO 训练内部） |

**函数级战果（阶段 0 全部）**：

| 函数 | 基线 | 现在 |
|---|---|---|
| `backgroundTrainLoop` | 1216 | **202** |
| `aiThinkRawLocked` | 543 | **70** |
| `matchAgents` | 526 | **280** |
| `decideOnEnvRawLocked` | 499 | **60** |
| 注册方式 | 5 处手工同步 switch | 3 张表 + 1 条 `static_assert` 哨兵 + `qFatal` 兜底 |

**下一步**：阶段 1（P1 三件套 `agentmeta` / `render` / `diagnostics`）—— 先建
`chessboard_internal.hpp`（把跨 TU 的常量 / 模板 / 静态帮助函数按 §3.2 的三类归位），
再按 §7 的四道校验逐批搬迁。`playMatchGame` / `startupLoad`（<500 行）与 0.2 剩余两表
一并留作阶段 1–4 搬家时的顺手项。

### 11.12 阶段 1 / P1：**第一批真 TU 拆分**（2026-11-28 同日）

这是本次优化里**第一次改变文件边界**（前面全是"单文件内部重组"）。做了两个 TU + 内部头，
`diagnostics` 留到下一批（它依赖最多：自检面板要读权重文件名家族 / MoE 读数 / 价值探针）。

| 新文件 | 行数 | 内容 |
|---|---|---|
| `src/chessboard_internal.hpp` | **166** | 拆分内部头（**非公开 API**）：`kPi`、`dbg*` 六件套、`shortElapsed`、17 个预算常量、`agentDisplayName`/`agentCanExplore`/`agentHasLearningRewardTable` 声明、`weightFilesOf` 声明 + **符号归属表**（"这个符号定义在哪个 TU / 谁在用"） |
| `src/chessboard_render.cpp` | **514** | 渲染与输入 11 个函数：`initThinkVisuals` / 几何四件 / `selectStone` / `moveStone` / `paintEvent` / `thinkingOverlayRect` / `drawThinkingOverlay` / `drawStone` / `mousePressEvent` |
| `src/chessboard_agentmeta.cpp` | **553** | 3 个自由函数（元数据表）+ 15 个 `ChessBoard::` 元数据查询（`matchModeName` … `resetAgentNonParamState`） |

`chessboard.cpp`：**11625 → 10539 行**（本轮净 −1086）。

**三类符号的处理（§3.2 的第一次实操）**：

| 类 | 做法 | 实例 |
|---|---|---|
| 内联小工具 | 定义搬进内部头，加 `inline` | `kPi` / `dbgEnabled` / `dbgTid` / `dbgNowMs` / `dbgPrint` / `dbgLog` / `dbgWait` / `shortElapsed`（原在 chessboard.cpp 的**嵌套匿名 namespace**，连注释一起搬） |
| 预算常量 | 整行**逐字**搬进内部头（`static constexpr` 在头里 = 每 TU 一份、内部链接、无 ODR） | 17 个：`AB_*_DEPTH` / `*_SIMS` / `DQNAB_NODES` … |
| 跨 TU 函数 | **只加声明**，定义留在原 TU，去掉 `static` | `weightFilesOf`（定义在 chessboard.cpp，一个字没动） / `agentDisplayName` 等三个（定义搬进 agentmeta TU） |

**四道校验的实测**：

| 校验 | 结果 |
|---|---|
| 行为等价（编译） | `CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / **`repro_concurrency`**（就是那个"直接列源文件"、漏加会 LNK2019 的目标）全部 0 error / 0 LNK；全量重建 69.8 s |
| 逐字搬运 | 每个搬迁脚本都断言"被搬的每一行必须在新文件里逐字出现" + "源文件里不再有该定义"；两批均通过 |
| 注释守恒 | 只增不减（新文件的分节说明是新增的） |
| 门禁 | `test_gui_seq_wiring` **89/0**；`probe_bg_train_round`×5 **四件套全通**；`test_match` **390/0（1147 s）** |

**踩到的两个坑（都已修，值得记下）**：

1. **CMake 里把 C++ 注释写进了源文件列表** —— `/* ... */` 在 CMake 里不是注释，会被当成
   源文件名 ⇒ 配置期就炸。CMake 只用 `#`。
2. **`agentmeta` 一搬就缺 17 个常量 + `weightFilesOf`** —— 这是"常量必须先归位"的实证：
   计划里 §3.2 把常量列为一等公民是对的，实测**任何一个成员函数搬走，都可能顺带拖走
   一串文件级常量**。

### 11.13 P1-c 完成：诊断面板与价值曲线（同日）—— **P1 三件套齐了**

| 新文件 | 行数 | 内容 |
|---|---|---|
| `src/chessboard_diagnostics.cpp` | **874** | `getLastExploreInfo` / `getAgentSelfCheck`×2 / `getMoeLoad`×2 / `liveMoeRoute` / `getAgentWeightStatus` / `stagePrefix` / `emitStage`；另有价值评估那一整块（26 行设计说明 + `kValue*` 常量 + `zWinnerOf` + `valueProbeOf` + `valueDiagOnGameEnd`） |

搬这两块时**只差 include**（诊断面板要读各支自己的结构读数 ⇒ 需要
`sacazlegacyagent.h` / `sacazmoetbagent.h` / `sacazmoemlpagent.h` / `ppomctsconvagent.h` /
`rl/mixed_opponents.hpp` 的**完整类型**，而 chessboard.h 里它们只有前向声明）——
这正好印证了 §3.2 那条"内部头要轻、完整定义留给需要的 TU"。

**P1 收尾规模**（`src/chessboard*` 4 个 TU + 1 内部头）：

| 文件 | 行数 |
|---|---|
| `src/chessboard.cpp` | **9710**（基线 10639 → 本轮 −929；含阶段 0 的 +1086 与 P1 的 −2015） |
| `src/chessboard.h` | 2769 |
| `src/chessboard_internal.hpp` | **166** |
| `src/chessboard_agentmeta.cpp` | **553** |
| `src/chessboard_render.cpp` | **514** |
| `src/chessboard_diagnostics.cpp` | **874** |

| 门禁 | 读数 |
|---|---|
| 编译 | `CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / **`repro_concurrency`** 全绿；全量 20.3 s |
| `test_gui_seq_wiring` | **89 / 0** |
| `probe_bg_train_round`×5 | **四件套全通** |
| `test_match` | **389 / 0**（1156 s） |

**下一步**：P2（`gameflow` / `think` / `match`）。`match` 那一块有个已知难点：
`matchAgents` 的 4 个 RAII 守卫必须留在原处（见 §11.10），所以那个 TU 会只搬
`bgMatchGameSeries` + `playMatchGame` + 收尾，setup 留在 `chessboard.cpp`。

### 11.14 P2 完成：决策三条链各自成 TU（2026-11-28 同日）

| 新文件 | 行数 | 内容 |
|---|---|---|
| `src/chessboard_gameflow.cpp` | **486** | 棋局状态机：`process` / `reset` / `checkGameOver` / `setAgentType` / `setDynamicRewardEnabled` / `opponentStepForRollout` / `preTrainThenDecide` |
| `src/chessboard_think.cpp` | **1907** | 决策主链：`aiThink` → `aiThinkRaw` → `aiThinkRawLocked` / `aiThinkForAgent(Raw)` → `decideOnEnvRawLocked`，外加人机那条路与合法性闸门，**含阶段 0.5 抽出的 46 个 `bgThink_*` / `bgDecide_*`** |
| `src/chessboard_match.cpp` | **841** | 对打：`MatchStats` 三种输出 / `typeForTurn` / `playMatchGame` / `bgMatchGameSeries`（**`matchAgents` 留在原处**，理由见下） |

**为什么 `matchAgents` 没搬**：它 setup 里 4 个 RAII 守卫（`FrozenGuard` /
`PlayDivertGuard` / `AutoBcGuard` / `BgResumeGuard`）必须在**它自己的栈帧**里析构。
搬进 helper 会当场释放 ⇒ 冻结对手 / 权重改道 / 自动 BC 立刻静默失效 —— 而"对弈期间不落盘"
这条用户口径正是靠改道实现的。所以它留在 `chessboard.cpp`，只把被它调用的
`bgMatchGameSeries` / `playMatchGame` 搬走（走 `chessboard.h` 的声明）。

**P2 过程中暴露的依赖（按 §3.2 逐条归位）**：

| 缺什么 | 处理 |
|---|---|
| `applyRewardMethod`（模板） | 定义搬进内部头（`static` → `inline`） |
| `applyPpoBalance`（模板，21 行） | 同上；顺带把它的 3 个常量（`PPO_MOE_LOSSFREE` / `_RATE` / `PPO_MOE_MLP_GATE_HIDDEN`）搬进头，**且必须排在模板之前**（非依赖名在模板定义点就要可见 —— 第一次插在 `#endif` 前就因此编不过） |
| 18 个工厂/口径函数（`makePpomcts*` ×10、`createSACAZ*` ×4、`applyCotProfile` / `applyGreedyKillProfile` / `applyPgTruncationReward` / `applyPpomctsPosMode`） | **只加声明 + 去掉定义上的 `static`**，定义仍留在 `chessboard.cpp`（P4 才搬进 `chessboard_agentfactory.cpp`） |
| 5 个结构常量（`EVAB_DEPTH` / `EVAB_BUDGET_MS` / `SACAZ_HIDDEN` / `DQNAB_HIDDEN` / `DQNMCTS_MOE_HIDDEN`） | 整行逐字搬进内部头 |
| 各 agent 的**完整类型** | 每个需要 new 出实例的 TU 自己 include 那 4 个独立类的头（前向声明不够 —— 模板体实例化时要有完整定义） |

**P2 收尾规模**（7 个 TU + 1 内部头，`.cpp` 合计 11717 行）：

| 文件 | 行数 |
|---|---|
| `src/chessboard.cpp` | **6542**（基线 10639 → 占比 **61%**） |
| `src/chessboard_think.cpp` | 1907 |
| `src/chessboard_diagnostics.cpp` | 874 |
| `src/chessboard_match.cpp` | 841 |
| `src/chessboard_agentmeta.cpp` | 553 |
| `src/chessboard_render.cpp` | 514 |
| `src/chessboard_gameflow.cpp` | 486 |
| `src/chessboard_internal.hpp` | **258** |

| 门禁 | 读数 |
|---|---|
| 编译 | 全量 76.5 s，`CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / `repro_concurrency` **0 error / 0 LNK** |
| `test_gui_seq_wiring` | **89 / 0** |
| `probe_bg_train_round`×5 | **四件套全通** |
| `test_match` | **389 / 0**（1142 s） |

**下一步**：P3（`bc` / `bgtrain`），然后 P4（`agentprofile` / `agentfactory` / `agentinstance` /
`lifecycle` / `weightio`，搬完即可删除 `chessboard.cpp`）。

### 11.15 P3 完成：行为克隆与后台训练各自成 TU（2026-11-28 同日）

| 新文件 | 行数 | 内容 |
|---|---|---|
| `src/chessboard_bc.cpp` | **747** | BC 的界面侧 11 个成员：入口 (`bcSupported` / `bcReportText`) / 配对 (`bcHasStudent` / `bcTeacherName`) / 采样与在线更新 (`bcCollectFromStudent`(模板) / `bcOnStudentMove` / `bcSampleForHumanTurn`) / 报告 (`bcComposeReport` / `bcFinishMatchReport`) / `autoBcOnGameEnd` |
| `src/chessboard_bgtrain.cpp` | **1785** | 后台训练整条线：控制面 6 个 + `isBackgroundTrainingPaused` / `BgRoundCtx` + **21 个 `bgTrainRound_*`** + 分发器 + 准入表 + 编译期哨兵 + 四段成员函数 + `backgroundTrainLoop` |

**`bcCollectFromStudent` 是模板成员** ⇒ 它的 14 个实例化点必须同 TU（都在 `bcOnStudentMove` 里）
—— 已核实并记在文件头：哪天在别的 TU 调用它，那 14 个特化要跟着走，否则链接期直接炸。

**bgtrain 又把一批依赖顶出来了**（全部按 §3.2 归位）：

| 缺什么 | 处理 |
|---|---|
| 常量 8 个（`BG_TRAIN_SIMS` / `BG_TRAIN_EVAB_*` / `PPOMCTS_BACKBONE` / `SACAZ_MOE_AUX` / `SACAZ_MOE_LOSSFREE` / `_RATE` / `SACAZ_MOE_MLP_GATE_HIDDEN`） | 整行搬进内部头；**必须排在模板之前**（非依赖名在定义点就要可见 —— 这一轮又踩了一次，`applyLossFreeBias` 先于常量就编不过） |
| 模板 3 个（`applyLossFreeBias` / `applyMlpGate` / `trainSACRound`） | 定义搬进内部头，`static`→`inline`（连注释一起搬，共 73 行） |
| 函数 3 个（`tmpWeightsOf` / `sacazTrainSims` / `mixedOpponentRoundLine`） | 去 `static` + 声明进头 |

**P3 收尾规模**（**9 个 TU** + 1 内部头，`.cpp` 合计 11724 行）：

| 文件 | 行数 |
|---|---|
| `src/chessboard.cpp` | **4017**（基线 10639 → 占比 **38%**） |
| `src/chessboard_think.cpp` | 1907 |
| `src/chessboard_bgtrain.cpp` | 1785 |
| `src/chessboard_diagnostics.cpp` | 874 |
| `src/chessboard_match.cpp` | 841 |
| `src/chessboard_bc.cpp` | 747 |
| `src/chessboard_agentmeta.cpp` | 553 |
| `src/chessboard_render.cpp` | 514 |
| `src/chessboard_gameflow.cpp` | 486 |
| `src/chessboard_internal.hpp` | **359** |

| 门禁 | 读数 |
|---|---|
| 编译 | 全量 81.2 s，`CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / `repro_concurrency` **0 error / 0 LNK** |
| `test_gui_seq_wiring` | **89 / 0** |
| `probe_bg_train_round`×5（bgtrain 拆分的核心门禁） | **四件套全通** |
| `test_match` | **389 / 0**（1217 s） |

**下一步**：P4 —— `agentprofile` / `agentfactory` / `agentinstance` / `lifecycle` / `weightio`
（+ `shutdownSave` / `saveAllInstantiatedAgentsOnExit`）。搬完 `chessboard.cpp` 只剩
`matchAgents` 的 setup 与 `ChessBoard` 的构造/析构，届时按需收进 `lifecycle` 并删除文件。

### 11.16 P4 完成 —— **拆分收官**（2026-11-28）

`chessboard.cpp` **10639 → 193 行**（外壳：include 块 + 文件级说明，**一字节未删**）。
最后一批产出 5 个新 TU，并把 `matchAgents` 整条并入 match TU：

| 新文件 | 行数 | 内容 |
|---|---|---|
| `chessboard_agentprofile.cpp` | **1175** | 思维链档位 / 贪婪杀敌口径 / PPO 规格表 `kPpoVariants[]` 与 `makePpomctsVariant` / 9 个 `makePpomcts*` / 位置编码 / PG 截断奖励 / 临时权重前缀与后台训练常量 |
| `chessboard_agentinstance.cpp` | **817** | `agentInstance` / `makeAgentInstance` / 冻结实例覆盖 / `saveWeightsOf` / `loadWeightsInto` / `defaultWeightPath` / `hasAgentInstance` / `saveCurrentAgentModel` / `loadAgentModel` |
| `chessboard_lifecycle.cpp` | **593** | 20 个 `m_sf*` 单例 + `startupLoad` + 载入摘要 + 构造 + 析构（+ 文件尾"回放已移除"的历史注记） |
| `chessboard_weightio.cpp` | **518** | 改道 / 冻结快照 / 逐字节审计 / 学习奖励映射 / `shutdownSave` / `saveAllInstantiatedAgentsOnExit` |
| `chessboard_agentfactory.cpp` | **469** | `createSACAZ*`×4 / `sacazTrainSims` / `kWeightAgents` / `weightFilesOf` |

**这一批踩的坑（都在过程中修掉了，值得记下）**：

1. **`/*` 提前闭合**：外壳说明里写 `bgThink_*/bgDecide_*`，其中的 `*/` 把注释提前结束 ⇒ 后续
   文本全被当代码。改成 `bgThink_* / bgDecide_*`（加空格）。**这是写中文注释时的通用陷阱**。
2. **搬常量不能只搬"首行"**：`TMP_WEIGHTS_PPOMCTS_TOKMOE_SHARED` 是**两行定义**，
   按"匹配 `^static const char *TMP_WEIGHTS`"只搬首行 ⇒ 留下孤立字符串 + 头里半个声明。
3. **`#if defined(...EXPERT_SEQ)` 守卫必须整块搬**：四个构建变体前缀各有 `#if/#else/#endif`，
   按行筛会把守卫和分支拆散 ⇒ 头里出现同名重复定义。最终改成**从 git 基线取回整块原文**
   （119 行，含注释与守卫）搬进内部头。
4. **`extern` 数组不能在 range-for 里用**：`extern const AgentType kWeightAgents[]` 是不完整
   类型，`for (t : kWeightAgents)` 直接编译失败 ⇒ 必须写成 `kWeightAgents[16]`（16 = 定义处条目数）。
5. **常量顺序**：`BG_TRAIN_OPPONENT_MCTS_SIMS = MCTS_SIMS` 要求 `MCTS_SIMS` 先出现 ——
   把 BG_TRAIN 块整体挪到预算常量块之后。

**收官规模（14 个 .cpp + 1 内部头，`.cpp` 合计 11804 行）**：

| 文件 | 行数 | | 文件 | 行数 |
|---|---|---|---|---|
| `chessboard_think.cpp` | 1907 | | `chessboard_lifecycle.cpp` | 593 |
| `chessboard_bgtrain.cpp` | 1785 | | `chessboard_agentmeta.cpp` | 553 |
| `chessboard_agentprofile.cpp` | 1175 | | `chessboard_weightio.cpp` | 518 |
| `chessboard_match.cpp` | 1149 | | `chessboard_render.cpp` | 514 |
| `chessboard_diagnostics.cpp` | 874 | | `chessboard_gameflow.cpp` | 486 |
| `chessboard_agentinstance.cpp` | 817 | | `chessboard_agentfactory.cpp` | 469 |
| `chessboard_bc.cpp` | 747 | | **`chessboard.cpp`（外壳）** | **193** |
| | | | `chessboard_internal.hpp` | **507** |

**最终门禁读数**：

| 门禁 | 读数 |
|---|---|
| 编译 | 全量 **89.9 s**，`CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / **`repro_concurrency`** 全部 **0 error / 0 LNK** |
| `test_gui_seq_wiring` | **89 / 0** |
| `probe_bg_train_round`×5 | **四件套全通** |
| `test_match` | **389 / 0**（**1125 s**） |
| 注释守恒 | 基线 **1004** 条 → 现在 **1154** 条；**"丢失" 14 条全部可解释**：9 条是第 0.1 步被 spec 表取代的 `/*name=*/` 行内参数注释、2 条在第 0.1 步追加了"指路"说明行、2 条是第 0.6 步修掉的乱码注释 |

### 11.17 全部目标达成（对照本方案的 §3 / §4）

| 方案项 | 结果 |
|---|---|
| 阶段 0.1 PPO 家族 spec 表 | ✅ `kPpoVariants[10]` + `makePpomctsVariant`，17 处构造点收口 |
| 阶段 0.2 注册表驱动 | ✅ 3 张表（规格 / 可训练 / 训练轮分发） |
| 阶段 0.3 去 `default:` 的实质 | ✅ `AGENT_COUNT` 哨兵 + `static_assert` + 兜底 `qFatal`（字面删 `default:` 不可行，理由见 §11.10） |
| 阶段 0.4 `backgroundTrainLoop` 六段化 | ✅ **1216 → 202 行** |
| 阶段 0.5 `>500` 行函数内部拆分 | ✅ `aiThinkRawLocked` 543→70、`matchAgents` 526→280、`decideOnEnvRawLocked` 499→60 |
| 阶段 0.6 乱码注释 | ✅ 2 处 |
| 阶段 1 / P1–P4 拆 TU + 内部头 | ✅ **13 个域 TU + 1 外壳 + `chessboard_internal.hpp`(504 行)** |
| 每批门禁 | ✅ 全程 `CHESS_CORE`/`CHESS_CORE_SEQ`/`chess`/`repro_concurrency` 0 error、`test_match` 每批都绿、注释守恒有据 |

### 11.19 收尾：§11.18 五条遗留的处置（2026-11-29）

> 逐条记账，**做了什么 / 量到什么 / 为什么不做**。其中 (4) 在执行过程中发现了一个**真回归**，
> 是本轮最有价值的一条 —— 它恰好属于"表驱动改造把语义改掉"这一类，值得完整写下来。

| # | 遗留 | 处置 | 结论 |
|---|---|---|---|
| 1 | 附录 A "现行区间"过期 | ✅ 改写成**TU → 职责表**（带每个 TU 的行数 + 函数清单），不再写行号 | 关闭 |
| 2 | `chessboard_internal.hpp` 507 行 | ⚠ **部分关闭**：只搬走真正越界的一项，其余量过之后判定"不该动" | 见 11.19.1 |
| 3 | `startupLoad` 17 个同构块 | ✅ 做了**零风险的那一半**：5 份重复的"剥后缀"收成 1 处；构造参数刻意不动 | 见 11.19.4 |
| 4 | `agentSimsOf` / 权重路径两张表未表驱动 | ✅ 三张表都做了 —— **并因此发现并修掉一个回归** | 见 11.19.2 |
| 5 | CMakeLists 的 `repro_concurrency` 段 | ✅ 缩进归一、13 个 TU 列全、补一句"历史提法指拆分前那个文件" | 关闭 |

#### 11.19.1 内部头：量过之后判定"不再瘦身"

先把"该不该搬"变成可量的判据 —— **每个符号有几个 TU 在用**：

| 读数 | 值 |
|---|---|
| 头文件里的候选符号 | **84 个** |
| 只被 **1 个 TU** 用的 | 12 个（`kPi`/`shortElapsed`/`agentCanExplore`/4 个 `BG_TRAIN_*`/`trainSACRound`/2 个 `TMP_WEIGHTS_*`…） |
| `TMP_WEIGHTS_*` 共 17 个常量的调用方 | **6 个 TU**，其中 `chessboard_agentprofile.cpp` 一个 TU 就用满 17 个 |
| 改这个头要重编的 TU | **14 个（全部）** |
| 改完这个头 `CHESS_CORE` 全量重编耗时 | **43 s**（并行，含链接） |

由此得到三个结论，都写进了头的注释：

1. `TMP_WEIGHTS_*` **搬出去没有收益** —— 它是 6 个 TU 的交集，换个头只是换个位置，
   依赖图一格没变。同理 `BG_TRAIN_*` 是**成组阅读的出厂口径**，拆散到各 TU 的匿名
   namespace 会毁掉"改一个数之前能一次看全所有旋钮"这个性质 —— 这比省 6 行值钱。
2. 真正越界的只有 **`trainSACRound`**（模板，但 6 处调用点全在 `chessboard_bgtrain.cpp`
   的匿名 namespace 内） ⇒ 按本头纪律 #1/#3 **下移**到那个 TU（`static` 已换成 `inline`，
   与前面几轮同样处理；文字逐字未改，已逐行 diff 核过，唯一差异就是那个关键字）。
   按实测走账：**507 → 504 行** —— 减去 `trainSACRound` 的 36 行，加上把下面第 3 点那些过期/残缺的说明补对的 34 行，再减去 `agentCanExplore` 那 1 行声明。
3. **行数不是这里的杠杆，include 图才是。** 只要 14 个 TU 都包含它，拆分头文件能省的
   只是 43 s 里的一小截，而代价是把"单一旋钮来源"打散。**结论：保持现状；加东西前先问
   "能不能进某个 TU 的匿名 namespace"。**

顺带修掉三处**真缺陷**：
- 头里有一个**重复的 `/*`**（上一轮 P4 搬常量时留下的伪影，靠 `*/` 配对侥幸没炸）—— 删掉。
- 头里的**符号归属表是残缺且过期的**（只列了 `kPi`/`dbg*`/`shortElapsed`，还写着"定义在
  `chessboard.cpp`"，而 P4 早已把定义搬走）。这张表正是本头纪律 #2 要求的东西，
  已按实测补全成 5 类（内联 / 常量 / 模板 / 只放声明 / 定义在哪个 TU 的映射），
  并把"定义仍在 `chessboard.cpp`"这类**已过期指针**逐条改成实测的 TU。
- `agentCanExplore` 在头里声明成**外部链接**，但实测**只有 `chessboard_agentmeta.cpp`
  一个调用方** ⇒ 收回成该 TU 的 `static`，头里的声明删掉（纪律 #1 的直接应用）。
  这类"声明了却从没跨过 TU"的符号是拆分的典型残留：**编译永远不报，只有数调用方能发现。**

#### 11.19.2 表驱动**改掉了语义**：`agentSimsOf` 的档位回归

上一轮把 `agentSimsOf` 的 27 个 `case` 换成 `kAgentSimsTable[27]` 后，`test_gui_seq_wiring`
从 **89/0 变成 89/3**：

```
MLP+思维链 (旧档)  : 入参 1280 -> 总模拟 1760 (对齐 1600)     ← 应 1160 / 1595
[FAIL] (c) 旧档口径的总模拟同样 ≈1600 (历史读数的前提)
[FAIL] (c) Legacy: 主搜索预算 = 1160 (1160*1.375 = 1595)
[FAIL] (d) 关档位不改预算入参 (它由口径决定, 不由开关决定)
```

**根因**：表项写的是 `{ AGENT_PPOMCTS_MLP_COT, ChessBoard::cotMainSims() }`。
`cotMainSims()` 是**静态初始化时求值一次**、把结果**冻进表**；而原来的 `switch` 每次调用
都重新求值，所以它一直跟着 `setCotTier()` 走。表驱动把这个"每次现算"悄悄变成了"启动时算"。

**修法**（保留表驱动，不退回 switch）：表项加一个可空的 `int (*dyn)()`，
非空即"每次查表实时求值"，并把 `MLP_COT` 那一项挂上 `&ChessBoard::cotMainSims`、`value` 留 0。
表头写明了这条判据：**表里只能放常量口径；跟运行时开关走的必须挂 `dyn`。**

**同类审计**（三张表都查了）：`kTmpWeightsTable`（16 项）与 `kDefaultWeightPathTable`（21 项）
的值全是字面量 / `#if` 构建变体常量 —— **编译期就定死，没有这个陷阱**。只有 `agentSimsOf` 一张中招。

| 验收 | 读数 |
|---|---|
| `test_gui_seq_wiring` | **89 条断言，失败 0 条**（旧档入参 1160 → 总模拟 1595 ✓） |
| `CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / `repro_concurrency` | 0 error |
| `test_match` | **389 条断言，失败 0 条** |
| 注释守恒（`/*` 块计数 vs 拆分前基线 1000） | **1135**（有增无减；`trainSACRound` 整块搬迁已逐行 diff 核对） |

#### 11.19.3 这一轮的教训（写给下一次"表驱动"改造）

`switch` → 表 **不是等价变换**，只要 `case` 右边的表达式有任何**副作用或运行时依赖**，
就会从"每次求值"退化成"一次求值"。这类错误的形状很窄：**编译过、跑起来不崩、只有断言能抓到**。
所以以后每做一次表驱动，都必须先回答一句话：**"这个 case 右边的值，在运行期会变吗？"**
会变 → 挂函数指针；不会变 → 才能写进表。`test_gui_seq_wiring` 的 (c)/(d) 两条断言
就是专门钉这一条的，**不要**为了"表驱动整洁"把它们放宽。

#### 11.19.4 `startupLoad` 的 17 段同构块：只抽"跟 agent 语义无关"的那一半

`startupLoad` 里 17 个 `if (s_weightPaths.count(X)) { … }` 段的骨架完全一样：
**开工信号 → 需要才建实例 → 剥掉探测后缀 → `loadModel` → 记一条耗时日志**。

其中"剥后缀"那三行在 **5 处**各手抄了一遍：

```cpp
std::string prefix = s_weightPaths[AGENT_…];
const std::string suffix = "_actor";          // 或 "_actorhead" / "_trunk"
if (prefix.size() > suffix.size()
    && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
    prefix.erase(prefix.size() - suffix.size());
}
```

**为什么这段值得收**：扫描阶段探测的是**带后缀的文件名**（`<prefix>_actor`），
而 `loadModel` 要的是**去掉后缀的前缀**。两边一旦不一致，形状是"载入静默失败"或更糟的
"读到上一轮别的结构" —— 正是 §11.1 第 1 条那类事故的同族。5 份手抄就是 5 个走样点。

**做法**：只抽两个局部工具，构造那一步**刻意原地不动**。

| 抽出来的 | 内容 |
|---|---|
| `stripProbeSuffix(s, suffix)` | 上面那三行，收成 1 处 |
| `loadInto(slot, buildLabel, build, path, label)` | "需要才建（同一个 `slot == nullptr` 判据）→ **无条件**记一条建网耗时 → `loadModel` → 记一条读权重耗时" |

**刻意不做的**：方案里原本写的是"与 `makeAgentInstance` + `loadWeightsInto` 合并"。
没有做，因为每支的构造参数与口径接线都不同（`applyPpoBalance` 10 处、思维链档位、
`greedyKill` 奖励、`SACAZ_MOE` 的共享/独立 TRUNK …），而**"手抄构造参数 = 结构对、口径没换"
本身就是这个仓库反复栽的静默失效**。把这些参数一起并进一个"统一构造器"，等于把
10 多个口径差异压进一个函数的分支里 —— 收益（少几十行）远小于风险。

**过程中差点做错的一处（值得记）**：第一版把"建网耗时"那条 `logLoad` 放进了 `build` 里，
于是它只在**真的建了网**时才打。但原来那四段（`SACAZ_MOE` / `SACAZ_MOE_MLP` / `DQNAB` /
`DQNMCTS_MOE`）里那行就写在 `if (slot == nullptr)` 的**外面**，无论建没建都打一条（耗时≈0）——
启动慢的时候正是靠"建网"与"读权重"两条的**差值**判断是建网慢还是读盘慢。
所以 `loadInto` 多了个 `buildLabel` 参数，非 `nullptr` 就**无条件**打。这是"同构段"里
最容易被顺手改掉的语义：**日志的触发条件也是行为**，它不在类型系统里，编译器不会拦。

**等价性怎么核**（不是"看起来一样"）：脚本按 agent 逐段抽出四元组做**逐字段比较**。

| 断言 | 结果 |
|---|---|
| 旧块里的**字符串字面量**全部仍在新文件（emit 文案 / 日志标签 / 后缀名） | **51/51** |
| 17 个构造调用各出现**恰好 1 次** | 17/17 ✓ |
| `applyPpoBalance(*…)` 调用数 | 旧 **10** → 新 **10** |
| 剥后缀实现份数 | 旧 **5** → 新 **1**（旧式 `std::string prefix = ` 残留 **0**） |
| **17 段逐段四元组**（emit 文案 / 日志序列含建网那条的位置 / 构造调用 / 载入路径+后缀） | **17/17 完全一致** |
| `chessboard_lifecycle.cpp` 行数 | **617 → 593**（−24；省下的是重复代码，注释一条没删） |
| `CHESS_CORE` / `CHESS_CORE_SEQ` / `chess` / `repro_concurrency` | 0 error |
| `test_gui_seq_wiring` / `test_match` | **89/0** / **389/0**（退出码 0） |

> 教训：这类"17 段同构"的重构，**能做的是骨架，不能做的是口径**。判据很简单 ——
> 如果被抽出来的那段代码**读不出它在给哪个 agent 配什么口径**，那它就该留在原地。
> 另外，把"同构"当理由合并时，先逐段确认**日志/信号的触发条件**是否也一样 ——
> 那是最容易在重构里被悄悄收紧、而测试又不一定覆盖到的一处。





---


## 附录 C：相关文档

| 文档 | 与本文的关系 |
|---|---|
| [`agents_design.md`](agents_design.md) §17 / §20 / §22 | PPO 系列训练效率改造、完备 MDP 公共化、人机对弈状态机；**`:1154–1162` 是"继承失败"的原始记录** |
| [`sacmoetb_independent_classes_2026_09.md`](sacmoetb_independent_classes_2026_09.md) | "独立类 vs 一个类 + 枚举"的完整判据与代价；§3.1 是**共用权重前缀**的真 bug |
| [`agent_review_2026_11.md`](agent_review_2026_11.md) | agent 层七条"当场的错"与三个天花板（对象模型 / 评测方法学 / 只做一半的优化） |
| [`agent_optimization_plan_2026_11.md`](agent_optimization_plan_2026_11.md) | 上文的可执行版（O1–O26 / C1–C7），与本文的阶段 0 有重叠项 |
| [`mixed_opponent_training_2026_10.md`](mixed_opponent_training_2026_10.md) | "新增 .cpp 要加到每个直接列源文件的目标"这条 CMake 坑的原始出处（本文 R1） |
| [`analysis.md`](analysis.md) / [`tensor_optimization_plan.md`](tensor_optimization_plan.md) | 文件树与模块分析；"计划文档该长什么样"的样板（每条带落点、依据、代价、验收） |
