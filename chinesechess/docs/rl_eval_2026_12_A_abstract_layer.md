# RL Agent 抽象接口层审计（2026-12 · A）

**审计对象**：`src/aiagent.h` 的 `class AgentBase`、`src/agentrollout.hpp`、`src/agentbudget.h`，
以及 10 个实现类与 `chessboard_*.cpp` 里的调用方。
**方法**：只读审计（read / grep / glob），未构建、未运行任何测试、未修改任何生产代码。
**行号**：全部来自本次实际读到的文件内容（`src/` 与 `test/` 均以工作区当前状态为准）。
**能力边界**：本会话权限为只读沙箱 + 只读工具，未执行 `cmake` / `ctest`，
所有"测试覆盖"结论来自读测试源码，**未验证它们当前是否真的全绿**。

---

## 一页结论

1. **【高】`getName()` 不是唯一键，损失曲线会并线。** 13 个 PPO 敌人只产生 6 个名字：`AGENT_PPOMCTS_CONV` /
   `TOKMOE_SHARED` / `SEQLOOP` 三支同名 `"PPO+MCTS (AlphaZero)"`，MLP 三支同名，tok-moe 两支同名
   （`ppomcts_agent.cpp:256-277` 的 switch 缺 `ConvDense`/`SeqTokenMoeShared`/`SeqLoop` 三个分支，
   且不区分 `greedyKill`）；曲线分线键就是这个名字（`mainwindow.cpp:2817-2838`）。
2. **【高】PPO 家族的 `learningTerminalReward()` 没有覆写，曲线终局口径比学习口径大 6.67 倍。**
   基类默认返回 `outcomeForMover()` = ±1/0（`aiagent.h:116-119`），而贪婪杀敌两支实际学的是
   `±0.15`、和棋 `-0.1×0.15`（`ppomcts_agent.h:793-796`、`ppomcts_agent.cpp:5255-5269`），
   界面却把标签写成"终局x0.15"（`chessboard_agentmeta.cpp:398-402`）。这正是 C26 那类 10 倍口径差的复发。
3. **【高】接口里唯一的纯虚 `getBestMove(int)` 不是生产决策路径。** RL agent 全走各自**非虚**的
   `selectMove(...)`（5 种互不相同的签名），而 `getBestMove` 里预算写死（PPO 400 次 vs 界面 1600 次，
   `ppomcts_agent.cpp:246-249`）。这条抽象缺陷已有两个物证壳：`BudgetMcts`（`ppo_train_opponents.cpp:39-51`）
   与 `SnapshotPpoOpponent`（`train_ppo_main.cpp:510-529`）。
4. **【中】"没实现"与"做完了"在读数上大面积不可区分。** `selfCheckReport()` 返回空串既表示
   "没有可报项"也表示"实例不存在"（`chessboard_diagnostics.cpp:299` + `mainwindow.cpp:2489-2490`）；
   `exploreAndTrain()` 返回 false 被显示成"该 agent 没有在线可训练参数"（`chessboard_gameflow.cpp:460-462`）；
   `resetState()` 是 **0 override / 0 调用**的死接口（`aiagent.h:83`，全仓仅 5 处命中且 4 处在 docs）。
5. **【中】最重要的契约（"返回时棋盘逐字节复原"）只写在注释里，且无 RAII 回滚。** 复原靠
   `agentrollout.hpp:207-211` 的手工 `moveBack` 循环 + `sideToMove` 存还原（`:69-70`），
   任何异常/提前 `return`/`break` 逃出都会把**全 agent 共用的** `ChessBoard::env` 留在推进状态
   （`chessboard.h:1480`）。生产侧没有任何断言，只有 `test_pretrain_main.cpp` 的事后比对。

---

## ① 接口清单与契约表

### 1.1 `AgentBase` 的 12 个虚函数

| 函数 | 契约是否写明 | 默认实现 | 可执行检查 |
|---|---|---|---|
| `getBestMove(int color)` | **不够**。只有一句 "Select the best move for the given color"（`aiagent.h:76`）。真实契约（必须返回**合法**走法、不改棋盘、真的无棋可走时才返回 `valid=false`）**一个字都没写** | 纯虚 | 无接口级测试。运行期闸门 `legalStepOrFallback`（`chessboard_think.cpp:352-379`）兜住非法走法并报警；`test_pretrain_main.cpp:130-134` 只覆盖 5 支 |
| `getName() const` | **不够**。只有 "Human-readable agent name"（`aiagent.h:80`）。调用方真正依赖的是"**稳定 + 互不相同**"（`mainwindow.cpp:2823-2833` 的注释写明这条），接口里没有 | 纯虚 | `test_match_main.cpp:2336` 只断言 tb ≠ mlp（2 支，共 13 支 PPO） |
| `resetState()` | 半句 "Optional: reset internal state (tree, history, etc.)"（`aiagent.h:82-83`）。重置**什么**、**谁在什么时候调**未写 | `{}` | **无**：全仓无任何 override、无任何调用（见 A4） |
| `hasLearningReward() const` | 写明（`aiagent.h:96-108`，含"纯搜索 agent 没有"的语义） | `false` | `test_match_main.cpp:2594`（仅 SAC 一支）。`chessboard_agentmeta.cpp:199-201` 声称"表与对象对过"，实际断言只到 `hasLearningReward` |
| `learningStepReward(const Step&, int)` | 写明（`aiagent.h:100-102`，含"**必须在 moveForward 之前调**"） | `0.0f` | `test_match_main.cpp:2595-2601`（仅 SAC 一支） |
| `learningTerminalReward(int, int) const` | 写明（`aiagent.h:103-105`），但**只对 SAC 的塑形口径给了理由**；PPO 的 `terminalRewardScale` 不在讨论范围内 | `outcomeForMover(chessResult, perspective)`（`aiagent.h:118`） | `test_match_main.cpp:2607-2624`（仅 SAC）。**PPO 13 支全部未覆写，无任何断言**（见 A2） |
| `rewardCaliperName() const` | 写明（`aiagent.h:120-125`） | 由 `hasLearningReward()` 派生 | 弱：`test_sacaz_main.cpp:2222` |
| `notifyGameResult(int, int)` | **写得很足**（`aiagent.h:143-157`，含"幂等""返回 false 必须可区分"） | `false` | 好：`test_decision_channel_main.cpp`、`test_ppomcts_main.cpp:2909-2936`（幂等）、`test_sacaz_main.cpp:3555-3594`、`test_dqnmcts_moe_main.cpp:521-541`、GUI 侧 `test_gui_decision_channel_main.cpp` |
| `exploreAndTrain(int, int, const OpponentPolicy&)` | **写得很足**（`aiagent.h:189-191`："返回时棋盘必须逐字节复原 (含 sideToMove)"） | `false` | 好：`test_pretrain_main.cpp:119`（digest 含 side/clock/history.size/hash，`:37-60`）、`test_dqnab_main.cpp:780`、`test_sacaz_main.cpp:480-508`、`test_dqnmcts_moe_main.cpp:502`、`test_evab_main.cpp:605` |
| `getExploreInfo() const` | 一句话 "供界面显示"（`aiagent.h:210`） | `m_exploreInfo`（`aiagent.h:251`） | 无独立断言，仅被 `printf` |
| `getLastTrainLoss() const` | 写明 NaN 语义（`aiagent.h:213-222`，含"曲线控件丢弃非有限值"） | `quiet_NaN()` | `probe_pg_loss_nan_main.cpp`、`test_reward_diag_main.cpp:361-364` |
| `selfCheckReport() const` | **写得很足**（`aiagent.h:237-247`："只读、可重复调用、不动棋盘"、空串语义） | `std::string()` | 部分：可重复性有断言（`test_dqnmcts_main.cpp:212-213`、`test_evab_main.cpp:509`、`test_dqnmcts_moe_main.cpp:461-462`）；**"不动棋盘"没有断言** |

### 1.2 隐藏接口：`rolloutFromCurrent` 的 duck-typed 协议（**不在 `AgentBase` 里**）

`agentrollout.hpp` 用模板 + 鸭子类型要求 agent 提供 5 个成员，编译器对"少了哪个"只给
一句模板实例化报错，**换环境时没有任何接口约束**：

| 成员 | 谁要求（行号） | 契约与检查 |
|---|---|---|
| `static constexpr int STATE_DIM` / `ACTION_DIM` | `agentrollout.hpp:58-59` | 无文档、无检查 |
| `void encodeState(RL::Tensor &)` | `:72, :148, :171` | 无文档：必须把**当前**局面按规范视角写进给定张量 |
| `void getLegalActions(int, std::vector<Step*>&, std::vector<int>&, RL::Tensor&)` | `:84` | **隐式资源契约**：出参 `legal` 里的 `Step*` 来自线程局部池，调用方必须 `Steps::instance().put(legal)` 归还（`:86, :132, :168` 每处手写），漏一处就是泄漏/重复归还 |
| `float computeReward(const Step&, int)` | `:162` | "必须在 `moveForward` 之前调"只写在注释（`:161`） |
| `terminalReward(result, mover)`（**可选**） | `:225-236` 的 SFINAE 分派 | 无契约文本：有就用、没有就退回共享 `outcomeForMover`。**"要不要覆写"没有任何强制力** |

---

## ② 发现清单

### A1【高】`AgentBase::getName()` 不是唯一键，损失曲线把不同 agent 合并成一条

- **现象**：`PPOMCTSAgent::getName()` 按 `backbone` 分派（`ppomcts_agent.cpp:256-277`），
  但 switch 只列了 `MlpExperts / LayerExperts / SeqExperts / SeqThenMlpExperts / SeqTokenMoe / SeqPlain`，
  `ConvDense`、`SeqTokenMoeShared`、`SeqLoop` 与 `greedyKill`、`cotProfile` **全部落到 `default:`**
  → `"PPO+MCTS (AlphaZero)"`。于是：
  - `AGENT_PPOMCTS_CONV` / `AGENT_PPOMCTS_TOKMOE_SHARED` / `AGENT_PPOMCTS_SEQLOOP` → 同一个名字；
  - `AGENT_PPOMCTS_MLP` / `_MLP_COT` / `_MLP_KILL` → 同名 `"…, MLP专家"`；
  - `AGENT_PPOMCTS_TOKMOE` / `_TOKMOE_KILL` → 同名。

  曲线分线键就是这个名字（`mainwindow.cpp:2817-2822` `m_lossSeries` 以 `agentName` 为键；
  数据源见 `chessboard_gameflow.cpp:471`、`chessboard_agentmeta.cpp:368` 都传 `agent->getName()`）。
- **证据**：`ppomcts_agent.cpp:256-277`；`mainwindow.cpp:2817-2838`；`test_match_main.cpp:2336`
  是**唯一**一条 `getName()` 唯一性断言（且只比 tb 与 mlp 两支）。
- **影响**：在"全部模型自检 / 对弈"里同时训练两支同骨干不同口径的 agent 时，两条损失曲线
  被并成一条（"mlp 与 mlp-kill 的损失差"这个对照读数直接消失），而这正是 `mlp-kill`、
  `mlp-cot`、`tokmoe-kill` 存在的**唯一理由**（`chessboard.h:471-474` 明说它们是单变量对照臂）。
  对比：`ChessBoard::agentDisplayName()` 那条链是唯一且被 `test_gui_seq_wiring_main.cpp:257-258`
  断言过的——**两条命名链只有一条受保护**。
- **建议**：`getName()` 的 switch 补齐全部 backbone + 两个口径开关（`greedyKill` / `cotTier`），
  或干脆让它返回 `agentDisplayNameOf(类型)` 的同源串；把 `test_gui_seq_wiring` 的
  "两两不同"断言从 `agentDisplayNameOf` 扩到**真实对象**的 `getName()`。

### A2【高】PPO 家族未覆写 `learningTerminalReward()` → 奖励曲线终局口径与学习口径差 6.67 倍

- **现象**：`PPOMCTSAgent` 覆写了 `hasLearningReward()`（→true）与 `learningStepReward()`
  （`ppomcts_agent.h:568-573`），**但没有覆写 `learningTerminalReward()`**，于是走基类默认
  `outcomeForMover(chessResult, perspective)` = ±1 / 和棋 0（`aiagent.h:116-119`）。
  而它真正学的终局值是 `outcomeForMover(...) * terminalRewardScale()`
  （`ppomcts_agent.cpp:5255, 5268-5269`；`terminalRewardScale()` = 贪婪口径 0.15，否则 1.0，
  `ppomcts_agent.h:793-796`），和棋还额外走 `drawTerminalValue()`（`ppomcts_agent.h:822-825`）。
- **证据**：
  - 默认实现：`aiagent.h:116-119`；
  - 未覆写：`ppomcts_agent.h:564-573` 那一节自己写着"终局用基类默认的 ±1"（`:566`）——
    **这句在贪婪口径下已经不成立**；
  - 学习侧：`ppomcts_agent.cpp:5255-5269`；
  - 界面侧：`chessboard_match.cpp:539-552` 调用 `learningTerminalRewardOrNaN()` →
    `chessboard_weightio.cpp:396-406` → `agent->learningTerminalReward(...)`；
  - 标签侧：`chessboard_agentmeta.cpp:398-402` 把口径写成"…+终局x%3"，即 0.15。
  - 唯一的测试 `test_match_main.cpp:2607-2624` 只测 `SACAZAgent`。
- **影响**：`AGENT_PPOMCTS_MLP_KILL` / `TOKMOE_KILL`（以及任何把 `greedyTerminalScale` 调离 1.0 的
  实验）的奖励曲线终局点是**学习口径的 6.67 倍**；和棋点更是从 `-0.015` 变成 `0`。
  用户读"曲线的比例"必然读错——这正是 `chinesechess/docs/issues_review.md` C26 记录的同类事故
  （那次是材质 10 倍差，这次是终局 6.67 倍差），且**这次的标签还主动宣称了正确口径**，比 C26 更隐蔽。
- **建议**：在 `PPOMCTSAgent` 覆写
  `learningTerminalReward()`：`result==DRAW ? drawTerminalValue()
  : outcomeForMover(result, perspective) * terminalRewardScale()`；
  落点 `ppomcts_agent.h:564-573`，验收 = 仿 `test_match_main.cpp:2607-2624` 加一条
  "`learningTerminalReward == terminalReward`（或等价的显式公式）"的断言，且**两支 kill 各一条**。

### A3【高】唯一的纯虚接口 `getBestMove(int)` 不是生产决策路径，且不带预算参数

- **现象**：生产决策走 `bgThink_* / bgDecide_*` 两个 23 分支的 switch，它们对 RL agent 调的是
  **各类自己的非虚** `selectMove(...)`：`chessboard_think.cpp:757`（PPO，`(color, sims, temp)`）、
  `:1349`（DQN+MCTS，`(color, sims, bool)`）。`getBestMove` 只在 AB / MCTS / EVAB 三处被真正使用
  （`chessboard_think.cpp:440, 824, 1190, 1266, 1364, 1963`）。
  而 `selectMove` 有 **5 种互不相同的签名**：
  `(int,bool)`（`dqnagent.h:127`、`pgagent.h:128`）、`(int,int,float)`（`ppomcts_agent.h:1700`、
  `sacazagent.h:1240` 等）、`(int,int,bool)`（`dqnmcts_agent.h:149`）、`(int,float,…)`（`dqnabagent.h:483`）。
- **证据**：`ppomcts_agent.cpp:246-249`（`getBestMove` 写死 400 次，界面 `agentSimsOf` 给 1600，
  `chessboard_agentmeta.cpp:478`）；`mcts.cpp:73-77`（`getBestMove` 读 `AgentBudget::kMctsSims`）。
  两个"为了把预算塞进虚函数"而存在的壳：`ppo_train_opponents.cpp:34-51`
  （注释原话："`findBestMove` 是**非虚**的成员…这个薄壳把预算做成虚函数路径上的东西"）、
  `test/train_ppo_main.cpp:510-529`（注释原话："`PPOMCTSAgent::getBestMove` 写死了 400 次模拟"）。
- **影响**：(a) 任何只依赖 `AgentBase` 的调用方（bench、混合对手、蒸馏 teacher）拿到的预算与界面
  不一致；(b) 13 个 PPO 敌人的 `getBestMove` 实现差异在**生产路径上从未被执行**——它是一段
  "看起来实现了、实际没人走"的代码；(c) 预算这个 MDP 中"每步算力"的一等参数被塞进构造函数。
- **建议**：把 `getBestMove` 改成 `selectMove(int color, const DecisionBudget&)`（或加一个
  `virtual Step getBestMove(int color, int budget)` 的默认转发），让它成为**唯一**决策入口；
  短期至少给 `getBestMove` 加一句头注释写明"预算由实现决定，生产路径不走它"，并让
  `AgentBudget` 里的默认值成为它的唯一来源（禁止再写字面量 400）。

### A4【中】`resetState()` 是死接口：0 个 override、0 个调用点

- **现象**：`aiagent.h:83` 声明 `virtual void resetState() {}`，全仓 grep 只有 5 处命中：
  `aiagent.h:83`、两份 docs、以及 `rl/drpg.h:24` / `rl/mpg.h:38` 里**同名的无关函数**
  （那是 LSTM/Mamba 的隐状态清零，与 `AgentBase` 无继承关系）。
- **证据**：`grep -n "resetState"` 全仓结果（见上）；`chinesechess/docs/agents_design.md:23` 仍把它列在接口清单里。
- **影响**：一个"接口承诺了却没人实现、也没人调用"的方法会向新作者传递错误信息——
  它暗示"agent 有可重置的 episode 状态"，而实际上每局之间的状态复位是由**另一条路**
  （`resetAgentNonParamState`，`chessboard_agentmeta.cpp:565-597`，只清 PPO 的 loss-free 偏置）
  与各 agent 自己的 `resetStats/clearTree` 完成的。**episode 生命周期没有统一入口**（见 §④）。
- **建议**：二选一——删掉它（并同步 `chinesechess/docs/agents_design.md:23`），或把它接到 `reset()` /
  `matchAgents` 的局边界并给出"必须做什么"的契约。删除更诚实。

### A5【中】`selfCheckReport()` 的空串把"没实现"和"没实例"压成同一句话

- **现象**：`chessboard_diagnostics.cpp:88-299` 的 `getAgentSelfCheck(type)` 在
  "实例为 nullptr"（`:296-299` 落到最后的 `return std::string()`）与
  "该 agent 没覆写 `selfCheckReport()`"（基类默认空串，`aiagent.h:248`）两种情况下**返回同一个值**；
  界面把它统一显示为 `"(没有实例/没有自检项: 该 agent 尚未被创建)"`（`mainwindow.cpp:2489-2490`）。
- **证据**：`chessboard_diagnostics.cpp:299`；`mainwindow.cpp:2488-2493`；`aiagent.h:248`。
- **影响**：新增一支 agent 忘了写 `selfCheckReport()` 时，面板会告诉用户"它还没被创建"——
  用户下一步动作是"让它走一步"（而走了也不会有读数）。这正是本仓库反复记录的
  "机制生效了、读数说它没生效"的形态；同一文件 `:222-223` 的注释**已经指出**这两种情况应当分开，
  但只是"由 `getAgentWeightStatus` 那一行区分"，而那一行只对**有权重文件**的类型才非空
  （`chessboard_diagnostics.cpp:659-660`）。
- **建议**：把返回值改成三元（`optional`/`enum class ReportStatus {NoInstance, NotImplemented, Ok}`），
  或让 `AgentBase::selfCheckReport()` 返回一句"本 agent 未提供自检项（不是没加载）"而
  `getAgentSelfCheck` 在无实例时返回空串。

### A6【中】`exploreAndTrain()` 的 `false` 被显示成"该 agent 没有在线可训练参数"

- **现象**：`chessboard_gameflow.cpp:459-462`：
  ```
  std::string info = agent->getExploreInfo();
  if (info.empty()) {
      info = trained ? "已预训练" : "无需预训练 (该 agent 没有在线可训练参数)";
  }
  ```
  即：一个**本该训练但内部提前返回**（`rolloutSteps<=0`、`traj` 为空、显存/池不足…）的 RL agent
  与 AB/MCTS 得到**同一句话**。当前所有覆写了 `exploreAndTrain` 的类都会在提前返回前写
  `m_exploreInfo`（`dqnagent.cpp:731`、`ppomcts_agent.cpp:5302`、`sacazagent.cpp:2337, 2409` 等），
  **所以这条洞现在被"每个实现都记得写"补着**——那是一条没有检查的约定。
- **证据**：`chessboard_gameflow.cpp:459-462`；`aiagent.h:201-208`（默认 `false`）；
  `m_exploreInfo` 的 22 处写入点全部在各实现体内（grep `m_exploreInfo`）。
- **影响**：新写的 agent 只要漏写 `m_exploreInfo`，界面会把"探索没跑"讲成"它没有可训练参数"。
  注意 `exploreAndTrain` 的返回值语义本身也已经被拉伸：PPO 在 `applyNow==false`（梯度累积）
  时 `trained=true` 但 `learnSteps` 不动（`ppomcts_agent.cpp:5295-5300`），
  所以"返回 true"与"真的更新了一次优化器"不是同一件事，而这两件事在不同调用方被当成同义词。
- **建议**：给 `AgentBase` 加
  `virtual bool hasTrainableParams() const { return false; }`（或复用 `hasLearningReward`），
  让 `preTrainThenDecide` 的兜底文案由它决定；并规定"实现若覆写 `exploreAndTrain` 就必须
  无条件写 `m_exploreInfo`"，用一条 `test_pretrain` 断言钉住。

### A7【中】"探索后棋盘逐字节复原"没有生产侧检查，也没有 RAII 回滚

- **现象**：`rolloutFromCurrent` 用"先落子、最后按逆序 moveBack"实现零副作用
  （`agentrollout.hpp:165-168` 落子，`:207-211` 回退）。回退路径**不在任何 RAII/scope guard 里**：
  `pick`（`agentrollout.hpp:90`）、`opponent.stepFor`（`:106`）、`onTrans`（`:196`）都是调用方注入的
  任意代码（`opponents.stepFor` 在生产里就是一次完整决策，`chessboard_gameflow.cpp:454-456`），
  抛出异常、`std::bad_alloc`、或者将来有人加一个早退 `return`，都会让棋盘停在推进状态。
- **证据**：`agentrollout.hpp:50-53`（模板签名）、`:69-70`（保存并强改 `sideToMove`）、
  `:206-211`（手工回退）；生产侧无 `assert`；共享棋盘 = `ChessBoard::env`（`chessboard.h:1480`），
  由 `makeAgentInstance(env)` 一路传给所有 agent（`chessboard_agentinstance.cpp:160-303`）。
- **影响**：棋盘是所有 agent 共用的一面试走棋盘，一旦残留半手棋，**后续所有 agent 都在错误局面上
  思考**，且不报错（症状形如"AI 走出对局局的着法"，`chessboard_think.cpp:389-392` 记录过同形状事故）。
- **建议**：把 `:207-211` 抽成一个 `struct BoardRollback`（析构里回退），`path` 与
  `savedSideToMove` 归它所有；并在 `#ifndef NDEBUG` 下加"进来/出去时 `computeHash()` 相等"的断言。

### A8【中】抽象泄漏：`Step` / `Chess` / `RESULT_*` 直接进接口，`OpponentPolicy` 把"一次决策"塞进 `std::function<Step(int)>`

- **现象与证据**：
  - `aiagent.h:9` `#include "chess.h"`——接口头把整个中国象棋引擎（`StoneMap<Stone> m_map`、
    `std::array<Stone*,32>`、7 张 PST 表、Zobrist、`history`）拉进每个包含者；
    `aiagent.h:8` 还 `#include "rl/weightio.hpp"`（接口层依赖权重 IO 层）。
  - `aiagent.h:77` `virtual Step getBestMove(int color) = 0;` —— 返回值是 `class Step`
    （`stone.h:12-48`：`id / nextId / pos / nextPos / reward / valid`），即"棋子 id + 两个
    `Pos(x,y)` 坐标 + 一个 double 奖励 + 一个 valid 位"。`Pos` 是 10×9 的格坐标。
  - `aiagent.h:110` `learningStepReward(const Step &s, int color)`、`:46`
    `std::function<Step(int turn)> stepFor` —— 同一个具体类型进到"对手策略"的签名里。
  - `aiagent.h:118` / `:159` 的 `int chessResult` 实参是 `Chess::RESULT_*`
    （`chess.h:11-16`：`ONGOING/RED_WIN/BLACK_WIN/DRAW`）——**四方枚举**，与"红/黑"两方
    通过 `Stone::COLOR_RED/BLACK`（另一个常量族）混用；`chess.h:264-267` 专门记过
    "`gameResult == Stone::COLOR_BLACK` 实际匹配 RESULT_RED_WIN" 的事故。
  - 具体语义也被写死进实现：PPO 的动作索引是 `canonicalCell(from)*90 + canonicalCell(to)`
    （`chessboard_agentfactory.cpp:175-177` 的注释），状态是 19×90（`ppomcts_agent.cpp:290-345`）。
- **影响**：把这一层搬到国际象棋（8×8、无飞将、王/后不同走法）或 Gym 风格 env，需要改的是
  **接口本身**（返回值类型、坐标类型、`RESULT_*`、`Pos` 的 10×9 假设），不是加一个适配器。
  三个硬编码常数没有任何参数化入口：`ACTION_DIM = 8100`、`CELLS = 90`、`PLANE = 19`。
- **建议**：短期给 `Step` 抽象出 `struct MoveRef { int from, to; }` 让接口只依赖它（`Step` 留给引擎内部）；
  中长期把 §①-1.2 的隐藏协议升格为一个显式的 `IEnvironment`（见 §④ 建议）。

### A9【中】新增一个 agent 要触碰 13 个 `src/` 文件、48 处代码（含两处手写"全部类型"表）

见 §③ 的完整清单。要点：**枚举 `AGENT_COUNT` 哨兵只兜住 5 处**
（`chessboard_bgtrain.cpp:1218-1237` 的注释明确列了那 5 处），其余 40+ 处靠注释与人工纪律；
两张"全部 agent"表是手写的（`mainwindow.cpp:2421-2475` 的 `kAll`、
`test/gui_seq_wiring_main.cpp:210-236` 的 `allTypes`），**没有一处用 `AGENT_COUNT` 遍历**，
所以新增类型时"忘了加进表"不会红——`chessboard.h:498-501` 自己也承认"每加一个 agent 类型
要动约 32 处接线"，而实测是 48 处。

### A10【低】`AGENT_COUNT` 的 `static_assert` 文案还写着旧数字

- **现象**：`chessboard_bgtrain.cpp:1234` 断言 `(int)ChessBoard::AGENT_COUNT == 28`，
  但提示文字是"然后把这条 `static_assert` 里的 **27** 改成新的 `AGENT_COUNT` 值"（`:1237`）。
- **证据**：`chessboard_bgtrain.cpp:1234-1237`；`chinesechess/docs/loop_transformer_agent_2026_12.md:529` 记着
  那次 27→28 的改动。
- **影响**：低。但这是本仓库"假状态文字"这一类事故的最小样本：作者按下一条断言失败时，
  读到的指引会让他把 28 改成**28**（或改成 27 再迷惑一轮）。建议把数字从提示里删掉。

### A11【低】`OpponentPolicy` 的 `used/unmatched` 回填是"非 const 引用"里的隐式输出契约

- **现象**：`agentrollout.hpp:53` 收 `OpponentPolicy &opponent`（非 const），只为回填
  `used/unmatched`（`:122-123, :151, :153`）；而 `AgentBase::exploreAndTrain` 的签名是
  `const OpponentPolicy &opponent`（`aiagent.h:201-202`），所以每个实现必须**自己拷一份**
  （`ppomcts_agent.cpp:5232` `OpponentPolicy opp = opponent;`）才能把它交给 rollout。
  不回填的直接后果：探索说明里"对手应手 0/N 手"看起来与"没开这个功能"完全一样
  （`aiagent.h:296-307` 的 `opponentRolloutInfo` 就是为这条差别写的）。
- **证据**：`aiagent.h:44-57`（含 `used`/`unmatched` 的定义与注释）、`agentrollout.hpp:26-30`
  （注释："**非 const 引用**: 返回时 used/unmatched 两个计数被回填"）、`aiagent.h:201-202`、
  唯一检查 = `test_pretrain_main.cpp:310-313`。
- **影响**：低（目前 12 个实现都拷贝了）。但"`const` 参数 + 返回值里藏输出"这个组合会在
  下一次改动里被踩：谁把 `opponent` 直接传下去（不拷贝）就编译不过，而错误信息指向模板深处。

### A12【低】`AgentBase` 的 dtor 非虚 dispatch 风险面已被封住，但 protected 数据成员 `m_exploreInfo` 是共享契约的漏斗

- **现象**：`m_exploreInfo`（`aiagent.h:250-252`）是 `protected` 的 `std::string`，由各实现直接赋值；
  基类 `getExploreInfo()` 直接返回它（`:211`）。它在**AI 工作线程**写、经由 `emit aiExploreInfo`
  投递到 GUI（`chessboard_gameflow.cpp:475-483` 的注释专门解释了为什么不能直接读），
  而 `getLastExploreInfo()`（`chessboard_diagnostics.cpp:44-48`）用 `m_infoMutex` 保护同一份数据。
- **证据**：`aiagent.h:211, 250-252`；`chessboard_gameflow.cpp:475-483`；`chessboard_diagnostics.cpp:44-48`。
- **影响**：低—中。`getExploreInfo()` 本身**没有**加锁（它返回的是 agent 内部的 string），
  而 `preTrainThenDecide` 恰好在 AI 线程持 `m_agentMutex` 时调用它（同一线程，安全）；
  但如果将来有第二处读取（例如自检面板直接问 agent），就是一次无锁 `std::string` 拷贝。
  建议把 `getExploreInfo()` 标成"调用方必须持有 `m_agentMutex`"写进 `aiagent.h:210`。

---

## ③ 新增一个 agent 需触碰的文件清单

统计方法：对**最近一次新增的类型** `AGENT_PPOMCTS_SEQLOOP`（2026-12）做全仓
`grep -n`，逐条归类。结果：**48 处 / 13 个 `src/` 文件 + 1 个测试文件**
（另有 README / docs 若干，不计）。

| 文件 | 命中 | 具体落点 |
|---|---|---|
| `src/chessboard.h` | 3 | 枚举值 `:534`；枚举注释 `:514-533`；辅助判据 `:2095`。**外加** `AGENT_COUNT` 哨兵 `:549` 必须保持"最后一个" |
| `src/chessboard_think.cpp` | 10 | `humanEndChannel` `:169`；人机终局广播名单 `:280`；`bgThink_*` 分支 `:737-757`；`aiThinkRawLocked` 转发表 `:1157`；`bgDecide_*` 分支 `:1859-1871`；`decideOnEnvRawLocked` 转发表 `:1953` |
| `src/chessboard_agentinstance.cpp` | 7 | `agentInstance` `:79`；`makeAgentInstance` `:252`；`saveWeightsOf` `:338`；`loadWeightsInto` `:379`；`defaultWeightPath` 表 `:482`；`hasAgentInstance` `:592`；`loadAgentModel` 的按需构造 `:772` |
| `src/chessboard_bgtrain.cpp` | 6 | 跨轮池 `isPpo` 名单 `:1102`；训练轮 dispatch `:1152`；`kBgTrainableAgents[]` `:1279`；三个 switch `:1438/:1581/:1713`。**外加** `static_assert(AGENT_COUNT==28)` `:1234` 的数字 +1 |
| `src/chessboard_agentmeta.cpp` | 5 | 显示名 `:114`；`agentCanExplore` `:187`；学习口径奖励表 `:233`；模拟预算表 `:484`；`resetAgentNonParamState` `:578` |
| `src/chessboard_diagnostics.cpp` | 3 | 自检面板 `:264`；MoE 负载面板 `:571`；值校准 `valueProbeOf` `:807` |
| `src/chessboard_agentprofile.cpp` | 3 | `kPpoVariants[]` 一行 `:411`；唯一构造点 `:938`；`kTmpWeightsTable` `:1187` |
| `src/chessboard_lifecycle.cpp` | 3 | 静态成员指针定义 `:51`；`startupLoad` 预加载块 `:352-362`（+ `s_weightPaths` 命中） |
| `src/mainwindow.cpp` | 3 | 下拉框 `kAgents` `:171`；可存权重名单 `:343`；"全部模型自检" `kAll` `:2460` |
| `src/chessboard_agentfactory.cpp` | 2 | `kWeightAgents[]` `:370`（**条目数变了必须同步 `chessboard_internal.hpp:598` 的 `[17]`**）；`weightFilesOf` 的两文件分支 `:432` |
| `src/chessboard_bc.cpp` | 2 | `bcSupported` `:76`；采集 dispatch `:416` |
| `src/chessboard_internal.hpp` | 1 | 临时权重前缀 `:316`；（另 `:598` 的定长 `extern` 声明） |
| `test/gui_seq_wiring_main.cpp` | 3 | 显示名表 `:223`、预算表 `:282`、元数据表 `:386` |

**若新 agent 需要新源文件**（例如独立类）：还要在 `CMakeLists.txt` 的
`CHESS_CORE_SOURCES`（`:209-252`）里加一条，并检查所有**直接列源文件**的目标
（该文件 `:236-237`、`:1062-1085` 有先例记录：漏一处就是 LNK2019）。

**结论**：靠 `AGENT_COUNT` 哨兵转成编译错误的只有 5 处（`chessboard_bgtrain.cpp:1218-1237`），
其余 43 处里有两处最危险——`kAll` / `allTypes` 是**手写清单**，漏加的后果是
"面板/测试根本不检查这一支"（`test/gui_seq_wiring_main.cpp:221-235` 的注释逐条承认这一点）。

---

## ④ 理论评估：`exploreAndTrain + getBestMove` 是不是一个好的 MDP 抽象

**判断：B（作本工程内部的"决策入口"够用；作为 MDP/RL 环境抽象不合格。若目标是换环境/换游戏，实际是 C。）**

理由分三段。

**（1）它抽象的是"训练循环"，不是"环境"。** 这套接口直接照搬 snakeAI 的
`observe → if(trainFlag){rollout; learn()} → action(state0).argmax()`
（`aiagent.h:168-182` 原文引用）。注意这个流程里**环境是隐式的**：没有 `env.reset()`、
没有 `env.step(a) → (s', r, done, info)`、没有 `action_space/observation_space`。
于是：
- 环境 = 一个类型为 `Chess` 的**可变引用**（`abagent.h:22`、`mcts.h:30` 全是
  `Chess &chess;`），"step" = `chess.moveForward(...)`（`agentrollout.hpp:166`），
  "reset" = `chess.reset()`，全部直接操作**同一个**对象；
- 所有 agent 共用同一块试走棋盘（`chessboard.h:1480` 的 `env`），"每个 agent 有自己的环境"
  这件事既没被禁止也没被表达——它靠"生产上只有一个决策线程在跑"来维持；
- 换环境（国际象棋 / Gym env）不是加 adapter，而是改 §①-1.2 那 5 个隐藏成员 + `Step` +
  `Pos` + `RESULT_*` 的**全部签名**。

**（2）缺的是 MDP 的五件一等公民：**

| 缺什么 | 现状 | 后果 |
|---|---|---|
| `reset() → observation` | `resetState()` 是空壳且 0 调用（A4）；局边界散落在 `matchAgents` 的循环里 | episode 的开始只能由 GUI 表达，agent 无法自己"开新局" |
| `step(a) → (s', r, done)` | 只有一个 6 参数回调解构：`onTrans(chosen, actionIdx, stateBefore, nextState, reward, done)`（`agentrollout.hpp:25, 196`） | 训练侧要知道"这一刻是哪一步"必须自己数；`RL::Step` 类型住在 `rl/` 里（`agentrollout.hpp:7` include `rl/tensor.hpp`），rollout 与 RL 内核的边界是"回调查数"而不是类型 |
| episode 概念 | 只有实现私有的 `commitEpisode` / `totalEpisodes`（`ppomcts_agent.h:806-818` 用它做退火） | "一局"的语义、截断 vs 终局（`agentrollout.hpp:135-143` 明确"没有 onTrans 可标 done"）只能靠各处注释 |
| action mask 一等化 | `getLegalActions(turn, legal, actionIndices, mask)` 是**4 个出参**的隐式协议，且不是虚函数（§①-1.2）；非法动作靠 `pick` 返回 `-1` 表示"用第一个合法走法"（`agentrollout.hpp:90-97`） | mask 不能被环境提供、不能被中间件检查；"采样到非法动作"只能退化成 `legal[0]`（`ppomcts_agent.cpp:5151-5153` 注释记过这个坑） |
| 决策预算 / 随机性 | 预算写死在各实现的构造函数/字面量里（A3）；随机性靠 `RL::Random::categorical` + 根噪声成员 | 无法把"这一步花多少算力/多随机"作为接口参数传入 |

**（3）哪些部分是好的（应当保留）：**
- `notifyGameResult()` 的契约（幂等 + "返回 false 必须可区分"）写得比很多正式 RL 库都认真，
  并且**真的接线了**（`chessboard_think.cpp:184-331` 三档分类 + 每次打日志）；
- `getLastTrainLoss()` 用 NaN 表达"不上报"，并让消费者丢弃非有限值（`aiagent.h:213-222`）——
  这是本层最干净的一个"可区分失败"设计；
- `agentbudget.h` 把预算收敛到无依赖头文件、且**禁止** agent include GUI 头（`:17-19`），
  方向正确（只是没进接口签名）。

**一句话**：这是"一个游戏的一个决策入口"的抽象，不是"MDP 环境"的抽象。
把它叫做 RL agent 接口会让人（和新作者）误以为 `AgentBase` 能承载任意环境；
实际它承载的是"中国象棋 90 格 + `Step` 结构 + 引擎奖励口径"这一个具体环境。

---

## ⑤ 可测试性评估

**结论：契约测试比预期好（有几条真钉住的），但"接口层"本身没有任何假实现，且三处该有的断言是空的。**

**有 mock 吗？没有。** 全仓 `test/` 下**唯一**的 `AgentBase` 子类是
`SnapshotPpoOpponent`（`test/train_ppo_main.cpp:517-529`），它是"给 PPO 换预算"的工具壳，
不是 mock；`src/` 里还有一个 `BudgetMcts`（`ppo_train_opponents.cpp:39-51`）。
真正被用来测 `rolloutFromCurrent` 的是一个**鸭子类型 stub** `RolloutStub` +
`RolloutProbe`（`test/test_pretrain_main.cpp:155-226`）——它只实现
`STATE_DIM/ACTION_DIM/encodeState/getLegalActions/computeReward` 五个成员，
不走虚接口。这反过来说明 §①-1.2 的隐藏协议**比正式接口更好测**：
用模板 + 鸭子类型时，一个 20 行的桩就能覆盖整条探索路径；
用 `AgentBase` 时则必须构造一个真网络（`Chess` + 权重）。

**现有测试对接口契约的覆盖矩阵：**

| 契约 | 覆盖 | 位置 |
|---|---|---|
| `exploreAndTrain` 后棋盘逐字节复原 | ✅ 最强的一条 | `test_pretrain_main.cpp:119`（digest 含 side/clock/history/hash，`:37-60`）；+5 次连做 `:361-371`；`test_dqnab_main.cpp:780`、`test_sacaz_main.cpp:480-508`、`test_dqnmcts_moe_main.cpp:502`、`test_evab_main.cpp:605` |
| 探索里对手着法**不记**成学习方样本 | ✅（唯一一条针对 `OpponentPolicy` 的语义断言） | `test_pretrain_main.cpp:145-147, 312-313` |
| `notifyGameResult` 幂等 | ✅ | `test_ppomcts_main.cpp:2909-2936`、`test_sacaz_main.cpp:3566-3594`、`test_dqnmcts_moe_main.cpp:521-541` |
| 决策样本通道（record→pool→挂上） | ✅ 单元 + GUI 两层 | `test_decision_channel_main.cpp:62-121`、`test_gui_decision_channel_main.cpp`（含面板文本断言 `:44-58`） |
| 学习口径 == agent 自己的函数 | ⚠️ 只 SAC 一支 | `test_match_main.cpp:2595-2624` |
| `getName()` 唯一性 | ❌ 只 tb≠mlp | `test_match_main.cpp:2336` |
| `selfCheckReport()` 可重复 | ✅ | `test_dqnmcts_main.cpp:212-213`、`test_evab_main.cpp:509` |
| `selfCheckReport()` 不动棋盘 | ❌ | 无 |
| `getBestMove` 返回合法走法 | ⚠️ 只 5 支、且只在探索之后 | `test_pretrain_main.cpp:130-134`；运行期有闸门 `legalStepOrFallback` |
| 元数据表完整性（名字/预算/前缀/文件清单/canExplore） | ✅ 但**手写清单** | `test/gui_seq_wiring_main.cpp:210-236, 257-258, 297-336` |

**三个结构性测试缺口：**
1. **没有任何测试遍历 `AGENT_COUNT`**（`grep AGENT_COUNT test/` = 0 命中）。
   所有"全部类型"的检查都靠手写数组，于是"新增类型忘登记"在测试侧是**静默**的。
2. **没有"默认实现可区分性"的断言**。本层有 6 个返回空值的默认实现
   （`false`×3、`0.0f`、`NaN`、`std::string()`、`{}`），其中 `NaN` 有消费者侧处理、
   `notifyGameResult` 有分类日志，其余四个都没有"这条默认值与真实现能分开"的测试（A4/A5/A6）。
3. **`getExploreInfo()` 无任何断言**，`m_exploreInfo` 的填充纯靠 12 处手工赋值。

---

## ⑥ 改进建议（按优先级）

| 优先级 | 动作 | 落点文件 | 验收方式 |
|---|---|---|---|
| **P0-1** | 给 `PPOMCTSAgent` 覆写 `learningTerminalReward()`，走 `drawTerminalValue()` / `* terminalRewardScale()` | `src/ppomcts_agent.h:564-573` | 新断言（仿 `test_match_main.cpp:2607-2624`）：`learningTerminalReward(RED_WIN,RED) == terminalReward(RED_WIN,RED)`，且对 `greedyKill=on` 的两支各跑一次，读数应为 `0.15` 而不是 `1.0` |
| **P0-2** | `PPOMCTSAgent::getName()` 补齐全部 backbone + `greedyKill`/`cotTier`；或改为转调 `agentDisplayNameOf(类型)` | `src/ppomcts_agent.cpp:256-277` | 把 `test_gui_seq_wiring_main.cpp:257-258` 的"两两不同"扩展到**实例**的 `getName()`，遍历 `0..AGENT_COUNT-2` |
| **P0-3** | 把"全部类型"表改成 `for (int t = 0; t < AGENT_COUNT; ++t)` 派生 | `test/gui_seq_wiring_main.cpp:210-236`、`src/mainwindow.cpp:2421-2475` | 新类型只加枚举、不改任何表，`test_gui_seq_wiring` 仍然检查到它（用一次"临时删掉表里某一行"的反向验证：断言必须失败） |
| **P1-1** | `getBestMove` 加预算参数（`getBestMove(int color, int budget)` 默认转发）；删掉 `ppomcts_agent.cpp:248` 的字面量 400 | `src/aiagent.h:77`、`src/ppomcts_agent.cpp:246-249`、`src/ppo_train_opponents.cpp:39-51`（可删 `BudgetMcts`） | `test_gui_seq_wiring` 加一条：`agentSimsOf(t) == 该类型实例 getBestMove 实际用的预算`（对两支有预算的类型各一条） |
| **P1-2** | `resetState()` 删除或接到局边界 | `src/aiagent.h:83`（+ `chinesechess/docs/agents_design.md:23`） | 删除时：全仓 0 引用 → 编译通过即可；接入时：`test_match` 断言"连续两局的第一手决策与 `loadModel` 后逐位相同"（这正是 `resetAgentNonParamState` 的动机，`chessboard_agentmeta.cpp:551-563`） |
| **P1-3** | `selfCheckReport` 的空串语义三分；`preTrainThenDecide` 的兜底文案由 `hasTrainableParams()` 决定 | `src/chessboard_diagnostics.cpp:88-299`、`src/mainwindow.cpp:2488-2493`、`src/chessboard_gameflow.cpp:459-462` | `test_gui_seq_wiring`：对**没有实例**的类型与**有实例但未覆写**的类型，面板文本必须不同；`test_pretrain`：对一个"探索步数=0"的 RL agent，`aiExploreInfo` 不得出现"没有在线可训练参数" |
| **P2-1** | `rolloutFromCurrent` 的棋盘回退改 RAII | `src/agentrollout.hpp:206-211` | `#ifndef NDEBUG` 断言 hash 复原；`test_pretrain` 增加一条"在 `onTrans` 里抛异常，棋盘仍复原"（用 `try/catch` 包一次） |
| **P2-2** | 把 §①-1.2 的隐藏协议升格为显式接口（`struct AgentTraits { static constexpr STATE_DIM; ... }` + `IEnvironment`），让 `AgentBase` 不再 include `chess.h` | `src/aiagent.h`、`src/agentrollout.hpp:50-53`、`src/abagent.h:22`、`src/mcts.h:30` | 编译器保证：`rolloutFromCurrent` 的模板实参不满足协议时给一条**指名**的 `static_assert` 信息；`aiagent.h` 不含 `chess.h` 仍能编译 |
| **P3-1** | `AGENT_COUNT` 的 `static_assert` 文案删掉旧数字 | `src/chessboard_bgtrain.cpp:1237` | 改一次数字，提示文字不变 |
| **P3-2** | 在 `aiagent.h` 里补 `getExploreInfo()` 的"必须持 `m_agentMutex`"与 `getBestMove()` 的"必须返回合法走法"两句契约 | `src/aiagent.h:76-77, 210` | 纯文档；可与 P1-1 一起改 |

---

## ⑦ 未覆盖范围

1. **未构建、未运行任何测试**（会话权限为只读工具集）。所有"某测试钉住了某契约"的结论来自
   **读测试源码**，我没有验证 `ctest` 当前是否全绿；`test/` 下 114 个目标里我只读了 8 个相关文件。
2. **未审计具体实现的内部正确性**：`SACAZ*` 三支、`DQNMCTS*` 两支、`EVAB`、`DQNAB` 的
   `exploreAndTrain / notifyGameResult / terminalReward` 我只读了它们的签名与关键注释，
   没有逐行核对其与你声明的口径是否一致（例如 `SACAZAgent::notifyGameResult` 的幂等实现、
   `DQNMCTSMOETbAgent::terminalReward` 的符号）。
3. **未做权重/结构指纹的交叉验证**：`weightFilesOf`（`chessboard_agentfactory.cpp:413-472`）
   与各 `saveModel` 实际写出的文件名是否一一对应，我只比对了注释与表，没有对每支逐一核对
   `saveModel` 的字符串拼接（这类"三处名字漂移"正是本仓库记录过的事故，值得单独一轮）。
4. **未覆盖 `demo`/`bench`/`probe` 工具与 `AgentBase` 的耦合面**：除
   `bench_evab_arena_main.cpp`、`bench_uci_anchor_main.cpp`、`train_ppo_main.cpp` 之外，
   其余 40+ 个 `test/*_main.cpp` 里对 `AgentBase` 的用法没有逐个查看。
5. **§② A2 的 6.67 倍是"按默认常量算出来"的比值，不是实测读数**：依据是
   `ppomcts_agent.h:733`（`float greedyTerminalScale = 0.15f;`）、`:793-796`
   （`terminalRewardScale()` 的单一写法）与 `:822-825`（`drawTerminalValue()`）。
   我没有跑一局对弈去读曲线上的实际终局点，也没有核对该口径上线后用户是否已经在 CSV 里看到过它。
   **这一条的数值部分是静态推导。**
6. **未检查 `RL::Tensor` / `rl/samplebank.hpp` 等 RL 内核层与 `AgentBase` 的契约**
   （例如 `RL::Step` 与引擎 `Step` 的关系），那属于另一份审计的范围。
