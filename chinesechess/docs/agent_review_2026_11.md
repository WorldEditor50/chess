# Chess Agent 代码审查（2026-11）

> **状态更新（2026-11-20）**：本文的 P0 项已按 `chinesechess/docs/agent_optimization_plan_2026_11.md` 逐项实施，
> 其中 **O1–O8 + C1（PV 抽取）已改完并编译通过**，验收读数见那份文档的 §7 台账。
> 本文保留改动前的证据行号 —— 那一版才是"问题长什么样"的记录；要复核当前状态请看台账。

审查范围：`src/` 下全部 agent（AB / MCTS / EVAB / PPO+MCTS / SAC+AZ 系 / DQN 系）、
`src/rl/` 内核、`src/chessboard.*` 的 agent 装配与对局循环、`CMakeLists.txt`、`test/bench_*`。
每一条都标了 `文件:行`，都是**在代码里亲眼看到**的；推断项标〔推理〕。

**文件内的阅读顺序**（编号沿用插入时的标号，3A/3B/3C 是后补的三份深挖，按顺序读即可）：
§0 结论 → §1 最高杠杆改动 → §2 设计不合理 → §3 算法/棋力 → §4 性能热点 →
**§3A 界面/装配层 → §3B RL 内核 → §3C PPO+MCTS** → §5 评测方法学 → §6 落地顺序。

> 先说一句公道话：这个工程的可测性与文档纪律（每条结论带实测数字、每个静默失败都留读数、
> 每处"改前/改后必须逐位相同"的对照臂）超过绝大多数同类项目。下面挑的都是**天花板级**的问题，
> 不是"没做功课"。

---

## 0. 一句话结论

**先修七条"当场的错"，再谈三个天花板。**

会咬人的七条（前五条我亲自复核过，后两条来自独立审查并给了行号，详见 §3A/§3B/§3C）：

| # | 位置 | 症状 |
|---|---|---|
| 1 | `chessboard.cpp:3250/3252` | 冻结对手用 `shared=true` 建实例，常驻用 `shared=false` ⇒ **评估模式下"冻结"必然失败**，A 每学一次 B 就变 |
| 2 | `chessboard.cpp:8976-8994` | 退出保存名单漏 `AGENT_SACAZ_MOE_MLP` ⇒ 选它训练一场**退出不落盘** |
| 3 | `rl/token_moe.hpp:362-373` | top-k 缺 `best<0` 守卫 ⇒ 门控异常时**越界写**（隔壁 `sparse_moe.hpp:519` 有守卫） |
| 4 | `rl/tensor.hpp:762-773` | `posOf` 不校验下标个数 ⇒ 多传下标读**未初始化栈值**当初值 |
| 5 | `chessboard.cpp:5131` + `5239-5259` | 决策锁里**建网 + 读 440 MB**（实测 4499 + 6300 ms） |
| 6 | `ppomcts_agent.cpp:3360-3435` + `3499-3515` | **规则判和的局被 `commitEpisode` 提交两次** ⇒ 样本重复入池 + 势能塑形叠两次 |
| 7 | `ppomcts_agent.cpp:1912` + `1949` | 截断自举路径把 Φ(s_end+1) **减两次** ⇒ 价值目标带 ±0.99 量级的交替误差 |

然后是三个天花板：

1. **对象模型**：agent = "全局单例 + 可变权重 + 隐藏搜索状态"。于是"两份独立的同一策略"
   （自对弈、冻结对手、A/B 对照）在架构上不存在，只能靠**把权重序列化到文件再读回来**去伪造
   ——上面第 1 条正是这个设计的直接后果。
2. **评测方法学**：所有 Elo 都是"自己人打自己人"的相对值，且一律**等预算**——所以
   "特征更好/训练更有效"在读数上**永远不可能**表现为棋力，只能表现为"同预算更快"。
3. **同一项优化只做了一半**：SAC+AZ 已经把"共享骨干 + 多头"做了（实测 3.59× 训练 / 4.99× 搜索、
   数值逐位不变），**PPO+MCTS 没做**——而 PPO+MCTS 是界面现役主力（1600 模拟 / 4~6 s 一步）。

---

## 1. 五个最高杠杆的改动（性价比排序）

### 1.1 PPO+MCTS 的 actor/critic 合轨（共享 trunk + 双头）

* 证据：`src/rl/ppo.h:1168-1169`
  ```
  Net actorP;      /* Policy network:  state -> actionDim Softmax */
  Net critic;      /* Value network:   state -> 1-dim scalar    */
  ```
  两条**各自独立的完整骨干**（各有自己的 MoE trunk）。一次模拟的两次网络调用：
  `evaluateLeaf()` 走 critic（`src/ppomcts_agent.cpp:807-820`），展开时走 actor
  （`pickUntriedByPrior` → `ppo.actionMasked`，`src/ppomcts_agent.cpp:2636-2639`）。
  ⇒ **每模拟 2 次 trunk 前向、2 份权重流量**。
* 而 SAC+AZ 那一支已经改成"一份 trunk + 策略/Q1/Q2 三头"，README 记着实测：
  **每样本训练 1/3.59、每模拟搜索 1/5.0、参数量 1/2.50，且 π/Q/V 逐位不变**。
* 为什么这条最值：本工程自己量过**唯一被证实有效的强度杠杆就是搜索预算**
  （`chinesechess/docs/dev_sacmoetb_strength_2026_09.md`：40/64/120 模拟 → 42.2%/50.0%/62.5%）。
  每模拟成本砍一半 ⇒ 同墙钟时间内模拟数翻倍。
  进一步：现在"π 在父节点算、V 在叶子算"是两次前向；AlphaZero 的口径是**叶子一次前向
  同时给 π 与 V**（叶子被展开时才用得上 π），配上共享 trunk 就是 2 次→1 次、每次还便宜一半。
* 落地：把 `PPO` 的骨干抽成 `Trunk`，接 `policyHead` / `valueHead`；权重文件加
  `#SHAREDTRUNK` 标记并给独立前缀（与既有 PPO 权重互不通用，结构指纹会挡）。
* 代价：ActorZero 的"π 与 V 共用表示"本身也有副作用（表示纠缠、两边梯度争用），
  所以**必须做成可关的对照臂**（`--ppo-heads=shared|separate`），否则拿不到归因。

### 1.2 ABAgent 与 EVABAgent 合并：给"标尺"也装上 TT/ID/PVS/LMR

* `ABAgent`（`src/abagent.cpp`）：固定深度、**无置换表、无迭代加深、无 PVS/LMR、无时间控制**，
  走法排序只有 MVV-LVA（`abagent.cpp:165-186`，还是冒泡排序），两个节点函数互为镜像且
  参数名与语义相反（函数注释自己写着"参数名有误导性"，`abagent.cpp:344-358`）。
* `EVABAgent` 的 `blend=0` 恰好就是"AB + 置换表 + 迭代加深 + PVS/LMR + 将军延伸"
  （`src/evagent.h:18-20` 自己这么说）。⇒ **同一套搜索有两份实现，其中一份严格更差**。
* 而 **AB 是全工程的强度标尺**（README"已知限制"与 `bench_anchor` 的 `--ab-depth`；
  `test/bench_anchor_main.cpp:229`）。标尺偏弱 ⇒ 所有"对 AB 得分率"的读数**系统性偏高**，
  RL 的进步看起来比实际大。
* 落地：`ABAgent` 变成一个薄壳（`EVABAgent` + `blend=0` + `clearTTPerMove`），或者直接把
  `ABAgent` 的 L1/L2/L3/L4 实现成 `EVABAgent` 的深度档。这样"标尺"自动获得 3~5× 的等时深度。

### 1.3 拆对象模型：`Policy`（不可变权重）/ `Searcher`（每次决策一份）/ `Trainer`

* 现状证据：
  * 每个 agent 类型是**一个常驻单例**：`src/chessboard.cpp:3096-3120` 的 `agentInstance()`
    按类型返回 `m_sfPG` / `m_sfPPOMCTS` / …。README 已记录其后果："A 与 B 是同一个 agent 类型时
    它们本来就是同一个常驻实例 ⇒ A 每学一次，B 用的那份权重当场就变"。
  * 于是"冻结对手"只能这么实现：**存权重到临时路径 → 再读进另一个实例**
    （`src/chessboard.cpp:3495-3560`，走 `RL::WeightIO` 的 base64+CRC32 编解码），
    而 `Net::copyTo()` 明明就在手边。
  * 搜索状态藏在 agent 成员里：`EVABAgent` 的 `m_tt / m_killers / m_history / m_horizon /
    m_aborted / m_stateBuf`（`src/evagent.h:313-345`）⇒ 不可重入、不能并发；
    自检必须"造一个临时 agent + 棋盘副本"才能跑（`src/abagent.cpp:544-558`、
    `src/mcts.cpp:507-537`），`const` 成员函数里塞满了临时对象。
* 目标形态：
  ```
  struct Policy      { const 权重; clone(); save/load; }        // 可共享、可拷贝、无搜索态
  struct Searcher    { Policy& / shared_ptr; TT; killer; 树; }   // 决策空间，一次一份
  struct Trainer     { Policy+优化器+回放池+对手池; }
  ```
  A 方/B 方/冻结对手/后台训练 = 同一个 `Policy` 的多个持有者 + 各自的 `Searcher`。
  这一条改动量最大，但它把 §1.3 下面 8 条"设计不合理"一次性消掉。

### 1.4 EVAB：别让 TT 被 `blend` 清表；把"准入"从 `|net−hand|` 换成 arena 门控

* `src/evagent.cpp:847-850`：`blend` 一变（>1e-6）就 `clearTT()`。而 `clearTT()`
  要写 524288 个条目（`evagent.h:83`：`TT_BUCKETS = 1<<18`，每桶 2 项，≈16.8 MB）。
  同时 `evagent.cpp:506-509` 又把"TT 跨手保留"当成一条明确的设计收益（"对手的应手正是
  我们上一手搜过的子树"）。**这两条互相抵消**：只要在线训练在动 blend，
  跨手复用就形同虚设，还每次罚一次 16.8 MB 的清表。
  ⇒ 正确做法：把"评估版本号"混进 TT 键（或每条目存 `blendGen`，版本不符就不认），
  不要清整表。
* `src/evagent.cpp:1465` / `1499`：准入判据是 `gapAfter > gapBefore + 0.05` 就回滚、
  `gapAfter < gapBefore - 1e-3` 才让 `blend` 爬一步，其中
  **`gap = |net − hand|`（网络输出与手工 `evaluate()` 的平均差）**。
  这条判据的天花板就是手工评估：网络越像 `evaluate()` 越"好"，而工程自己在
  `chinesechess/docs/issues_review.md`（P2 第 18 条）已经量到："**蒸馏手工评估的上限就是手工评估本身**"。
* 同一处的解释性注释（`evagent.cpp:1487-1493`）记录了实测：每手"探索+在线训练+blend 阶梯"
  的一侧对"只搜不训"的一侧 **35.0% [22.1, 50.5]**。⇒ 这条路径目前在**减棋力**。
  `blend` 应当由**对局结果**（arena 配对 + 置信区间）来抬，或者干脆只做离线 BC
  然后把权重放进来，不做在线自举。

### 1.5 评测：接一个外部 UCI 引擎当**绝对**锚点

* 现在所有"Elo"都是得分率换算的相对值（`test/bench_anchor_main.cpp:192-193`
  的 `eloFromScore`），对手全是自己的 agent。⇒ 这些数字**不能**与文献、与任何外部引擎比较，
  也回答不了"我们离能下棋还有多远"。
* 建议：接 Pikafish / Fairy-Stockfish（支持象棋，UCI 协议）作为 `bench_anchor --uci` 的一档，
  按 `--nodes` 或 `--movetime` 分档（比如 1k / 10k / 100k nodes），给出"我方 vs 外部引擎"的
  得分率曲线。这一条投入小（一个 UCI 客户端 + 时间/节点限制），但**一次性把整个工程从
  "相对进步"升级成"绝对强度"**，也是唯一能让"要不要继续投资这个方向"有答案的读数。

---

## 2. 设计不合理（按严重度）

### 2.1 同一个 MCTS 搜索循环被复制三份（P0，可维护性）

`src/ppomcts_agent.cpp` 4175 行里，三个函数各自完整实现了 select/expand/evaluate/backup：

| 函数 | 行 | 长度 |
|---|---|---|
| `selectMove` | 2525-2794 | ~270 |
| `trainSelfPlay` | 2852-3561 | ~710 |
| `warmupFromCurrent` | 3621-3926 | ~305 |

证据：三次出现在循环内部分配的同一对临时容器
`std::vector<int> path;` + `std::vector<Step> stepsToExecute;`
（`2568/2583`、`3199/3203`、`3703/3706`），三处 backup 也都是同一个手写翻号循环。

后果：任何搜索层修复都要改三遍——这在本工程的文档里已经反复发生过（"同一处口径在
N 个地方各写一遍，然后慢慢漂移"）。**优先抽成 `runSearch(rootID, simulations, opts)`**，
三个入口只保留"预算/噪声/采样策略"的差异。

### 2.2 编译期宏当运行时特性开关 ⇒ 游戏层编两份（P0，构建）

`CMakeLists.txt:192-240`：`*_MOE_EXPERT_SEQ` 这四个宏只影响"建 agent 的那几个 TU"，
于是整层源码编两遍（`CHESS_CORE` 不带宏、`CHESS_CORE_SEQ` 带宏），并且注释里写明
"两个库不能同时链进同一个目标（ODR/重复符号）"。
根因是 **agent 的 `STATE_DIM` / `ACTION_DIM` / 专家类型是 `static constexpr`**
（例如 `src/ppomcts_agent.h:103/108`），换骨干等于换类布局。

这是**同一个事故的第二次**（第一次是宏只加在 `chess` 自己的源文件上，
下拉框写着"序列专家"、实际跑 TB 专家，见同一段注释）。
⇒ 正解：骨干选择做成**运行时枚举**（PPO 的 `Backbone` 已经这么做了，`rl/ppo.h:410-434`），
维数做成实例成员或 `AgentSpec`；宏只用于"是否把这个骨干编进二进制"。

### 2.3 `AgentBase` 膨胀 + 第二套隐式接口（P0，接口设计）

* `src/aiagent.h:69-252`：`AgentBase` 现在混装了三件事——
  **(a)** 决策（`getBestMove`，非 const）；
  **(b)** "学习口径"（`hasLearningReward / learningStepReward / learningTerminalReward /
  rewardCaliperName / notifyGameResult`，其中三个默认返回 0/false）；
  **(c)** 自检与诊断（`selfCheckReport`）；
  **(d)** 在线训练（`exploreAndTrain`）。
  典型 ISP（接口隔离）违反：纯搜索 agent 有 8 个虚函数是空壳。
* 更麻烦的是**第二套接口根本不在基类里**：`encodeState / getLegalActions / computeReward /
  STATE_DIM / ACTION_DIM / terminalReward` 只在模板里被"鸭子类型"用到
  （`src/agentrollout.hpp:58-59`、`72`、`84`、`162`、`226-236`），
  于是有 10 个 agent 类各自手抄同一组声明（`ppomcts_agent.h:527-554`、
  `sacazagent.h:1127-1160`、`dqnabagent.h:432-454`、`pgagent.h:66-98`…）。
  "加一个 agent 要满足哪些隐式契约"没有任何一处能读到。
* 建议：`AgentBase` 只留 `getBestMove` + `getName`；其余按能力拆成
  `ILearningAgent` / `ISelfChecking` / `ITrainable`（运行时 `dynamic_cast` 或注册时声明），
  并给 RL agent 一个真正的抽象基类 `RLAgentAdapter` 把 `encodeState/getLegalActions/
  computeReward` 变成虚函数（默认实现已经能从 `ChessState` 里拿到九成）。

### 2.4 `Chess` 是胖类，且带可变全局开关（P1）

`src/chess.h` 一个类里同时有：

* 32 个**具名棋子成员**（`redChe1 … blackBing5`，`chess.h:55-88`）与
  `std::array<Stone*,32> &stones`（**引用成员**别名 `m_children`，`chess.h:89`）
  ⇒ 拷贝构造/赋值只能手写（`chess.cpp:446-576`），`freeMove` 还不被 `operator=` 拷贝；
* 规则（走法生成/合法性/将杀/和棋）、历史、Zobrist 哈希（`chess.h:187-215`）；
* **评估函数**（`evaluate / evaluatePositional / positionalScore / activityScore`，`chess.h:154-174`）
  + 7 张 PST 静态表；
* **静态可变的全局开关** `static bool g_positionalEvalEnabled;`（`chess.h:99`）——
  一个线程改它，所有线程的 `evaluate()` 语义都变；A/B 归因靠它，但它本身不是线程安全的。

⇒ 至少把"评估"搬出 `Chess`（`Eval::materialPst(board)/Eval::positional(board)`），
把"棋子集合"从 32 个具名成员改成数组 + 类型字段，`Chess` 只留规则与状态。

### 2.5 `Steps` 手动对象池 + `Step*` 出参（P1）

`src/stone.h:49-103`：`Steps::instance().put(...)` 需要**每个调用点记着还**，
而所有生成接口都是 `void sample(int color, std::vector<Step*> &out)`。

* 任何一条 `return`/`break`/异常早退忘了 `put()` 就是泄漏（本工程在 `quiescence`、
  `negamax`、`rollout` 里各有 3~5 个 `put` 点，全靠人肉纪律对齐）；
* 池是 `thread_local` 的（`stone.h:63-67`），跨线程移交就静默泄漏；
* `Step` 只有 40 字节，`std::vector<Step>` 返回值的拷贝成本远低于"手动池 + 泄漏风险"。

⇒ 换成 RAII 的 `StepList`（析构自动 put）或直接返回值语义的 `std::vector<Step>`，
把 `Step*` 全部消掉。顺带消掉 `if (s != nullptr && s->valid)` 这类满地的空指针检查。

### 2.6 `ChessBoard` 上帝类（P1）

`src/chessboard.h` **2242 行**、`src/chessboard.cpp` **9033 行**、115 个成员函数，
同时负责：棋子绘制、鼠标交互、AI 线程、对局循环（`matchAgents`）、后台训练、权重存取、
BC 采样、价值探针、自检面板、混合对手池、模式开关。

`matchAgents` 一个函数里塞进了：BC 学生判定（`chessboard.cpp:5839-5853`）、
价值探针、终局记账、无效走法兜底（`5799-5836`）、Q 逻辑…… 典型"一个函数讲完一整个功能"。
⇒ 至少抽出 `MatchRunner`（对局循环 + 统计）、`AgentRegistry`（实例/权重/克隆）、
`SelfCheckPanel`（诊断），让 `ChessBoard` 回到"棋盘控件"。

### 2.7 "冻结对手"用权重文件当克隆手段（P1）

`src/chessboard.cpp:3495-3560`：`freezeOpponentToSnapshot()` = `saveWeightsOf(...)` 到
临时路径 → `loadWeightsInto(m_frozenOpponent, ...)`。
用它实现"取一份 B 的权重快照"意味着：**克隆的正确性取决于权重编解码与结构指纹**，
而且每次冻结都要 base64 + CRC32 一遍几百 MB 的权重。
⇒ 有了 §1.3 的 `Policy::clone()`（内部就是 `Net::copyTo`）这一步是零 IO 的。

### 2.8 预算常量三处漂移（P2）

| 常量 | 位置 |
|---|---|
| `AB_DEPTH = 4` | `src/chessboard.cpp:306` |
| `MCTS_SIMS = 800` | `src/chessboard.cpp:323` |
| `PPO_SIMS = 1600` | `src/chessboard.cpp:354` |
| `EVAB_DEPTH = 6 / 800 ms` | `src/chessboard.cpp:404-405` |

而 agent 自己还有一份默认值：`MCTS::getBestMove` 里硬编码 `findBestMove(color, 800)`
（`src/mcts.cpp:75`），`MCTS::selfCheckReport` 又把 `800` 当字符串印在面板上
（`src/mcts.cpp:583`）。⇒ 改界面预算时面板读数不会跟着变（这正是本工程记录过的
"假状态文字"）。应当把这些统一成一处 `AgentBudget` 结构，由 GUI 传给 agent，
agent 的默认值从那里取（或直接删掉 agent 侧的默认值）。

### 2.9 枚举混用靠文档提醒（P2）

`src/chess.h:259-280` 的注释记录了一次真实事故：`Chess::Result` 与 `Stone::Color` 数值错位，
`gameResult == Stone::COLOR_BLACK` 实际匹配 `RESULT_RED_WIN`，胜率面板因此全错且不报错。
现在靠 `winnerOfResult()` 一个函数兜着。⇒ 直接用 `enum class Result : int` 让编译器
挡住这类比较（改动集中，收益是一次性消灭一整类静默错误）。

### 2.10 决策与训练耦合在同一次调用里（P1，风格继承自 snakeAI）

`exploreAndTrain` 在每次**真实决策**之前滚 N 步、每步跑一次搜索当标签
（`src/evagent.cpp:1401` 的 `negamax(next, labelDepth-1, …)`；
`src/agentrollout.hpp` 的通用版同理）。界面上"预训步数"默认 64 ⇒ 一步棋要多花几秒，
而它带来的收益在本工程自己的实测里是**负的**（`evagent.cpp:1487-1493`：35%）。

⇒ 决策路径应当**只读权重**（冻结快照），训练在后台用回放池成批做（PPO 的
`commitEpisode`/`learnFromReplay` 已经有这条路径）。这同时解决：
TT 被 blend 清表（§1.4）、"训练实例 ≠ 决策实例"、以及"SAC 的 '不学习' 选项压不住
`learnFromSearch` 第二条路径"（README 已记录）这三件事。

---

## 3. 算法/棋力层可提升点

### 3.1 MCTS：三处结构性浪费

1. **树每手重建**：`src/mcts.cpp:297` 的 `nodes.clear()`。对比 `PPOMCTSAgent::acquireRoot`
   （`ppomcts_agent.cpp:2166`）已经做了"跨手复用子树 + 无碰撞键"。
   ⇒ MCTS 每手的 800 次模拟里有相当一部分在重搜上一手已经搜过的子树。
2. **叶子信号是随机走子到终局的胜负**（`mcts.cpp:218-275`），200 手上限，
   而随机对局绝大多数走到上限按和棋收尾（自检面板注释 `mcts.cpp:456-460` 自己写了这件事）。
   ⇒ 800 次模拟摊到 40+ 个根走法，每个十几次采样，几乎全是 0。
   改成"叶子用 `evaluate()`"（或直接用 AB 深度 2 当叶子）会**立刻**让 MCTS 从
   "几乎随机"变成"有棋理"，这一条比任何训练都便宜。
3. **全局 `std::rand()`**（`mcts.cpp:152`、`258`）：一次播种
   （`mcts.cpp:65-69`），多线程共享 ⇒ 同一局**不可复现**，配对实验里的"同 seed"承诺
   在这些路径上是空的。⇒ 每个 agent 持有自己的 `std::mt19937` + 显式 seed。

### 3.2 评估函数：只剩"材质 + PST"，而把局面项关在门外

`src/chess.cpp` 的 `evaluate()` 只有材质 + PST，`positionalScore()`
（将安全/空间/机动性/士象）**刻意不并进来**，理由是 AB 叶子每步要调 170 万次、
叠加后慢 6.5 倍（这个取舍本身是对的）。
但结果是：**所有 agent 的叶子评估都看不见将的安全**，包括 EVAB 的价值网
（它的标签一半来自这个 `evaluate()`）。
⇒ 折中方案：把最便宜的两项（将安全 + 士象完整度，约十几次比较）放进 `evaluate()`，
把空间/机动性留在 `evaluatePositional()`；或者给 EVAB 的标签改用 `evaluatePositional()`
（标签每步只算一次，不在乎 6.5 倍）。

### 3.3 EVAB 的热路径细节

* `m_history` 是 `std::unordered_map<int,int>`，而它在**每个候选走法**上查一次
  （`src/evagent.cpp:464`）⇒ 一个节点 40 次哈希查找，depth 5 下百万级。
  `historyIndex = s.id * 90 + toCell` 的值域是 `33*90 ≈ 2970`，**用一个
  `std::array<int, 32*90>` 就够**（顺便消掉"超过 100000 就遍历整张表减半"
  那个满载时的 O(n) 惩罚，`evagent.cpp:759-764`）。
* 静态搜索的层数上限绑在**成员** `m_horizon` 上（`evagent.cpp:550`），
  于是 `negamax`/`quiescence` 的结果依赖"上一次 `search()` 留下的 horizon"
  ——`scoreMove` 里已经踩过这个坑并打了补丁（`evagent.cpp:992-997` 的注释）。
  这是"隐藏状态"的直接代价，正解是把 `ply/horizon` 显式传参。
* `netHandGap()`（`evagent.cpp:1243-1276`）会**临时改 `blend` 并在真棋盘上随机试走**。
  它在 `exploreAndTrain` 里被调用，而自检面板因为"只读契约"不敢调它
  （`evagent.cpp:1530-1532`）。⇒ 把"评估式探针"做成接收 `const Chess&` 的纯函数。

### 3.4 `isRepetition()` 每个节点一次线性扫描

`src/chess.cpp:1064-1086` 扫 `halfMoveClock` 窗口（最多 120 项），而
`EVABAgent::negamax` 与 `quiescence` **各调一次**（`evagent.cpp:623`、`534`）。
⇒ 加一条零成本前置判据：`halfMoveClock < 4` 时不可能重复（要先走兵/吃子才重开窗口），
直接返回 false；或用"当前 hash 的出现次数"增量计数器。

---

## 4. 性能热点（都可在一次决策里量出来）

| 项 | 证据 | 量级 |
|---|---|---|
| 每模拟两次骨干前向 | `rl/ppo.h:1168-1169` + `ppomcts_agent.cpp:807/2636` | 2× trunk 算力与权重流量 |
| 每次展开分配并清零 8100 维 mask，随后**丢弃** | `ppomcts_agent.cpp:2677-2678`（`getLegalActions` 里 `311` 再 zero 一次），而子节点只存 `childActionIndices` | 32 KB × 每展开节点；1600 模拟 ⇒ ~51 MB memset/步 |
| 每模拟 2 个 `std::vector` 构造（3 处） | `2568/2583`、`3199/3203`、`3703/3706` | 3200 次分配/步起 |
| 节点存入**全部**合法着法的副本 | `mcts.cpp:172-177`、`ppomcts_agent.cpp:2682-2685` | 每节点 ~44×40 B |
| TT 全表作废（EVAB） | `evagent.cpp:847-850` + `evagent.h:83` | 524288 条目 ≈ 16.8 MB 写 |
| 每手两次整盘 `Chess` 深拷贝 | `chessboard.cpp:5854`、`5865`（BC 位置 + 价值探针位置） | 32 棋子 + 90 格 map + 全量哈希 |
| 自检面板每手一个临时搜索 | `abagent.cpp:544-558`、`mcts.cpp:534-537` | 深度 1 搜索 / 1 次随机回放 |

---

## 3A. 界面/装配层（`chessboard.*` / `mainwindow.*`）

> 本节全部来自一次独立的、以 `file:line` 为依据的审查；标 ★ 的条目我**另外亲自复核过**。

### 3A.1 ★【P0】"冻结对手"在 SAC+AZ-MoE 两支上必然失败

`freezeOpponentToSnapshot()` 的做法是"存权重到临时路径 → 载进另一个实例"
（`src/chessboard.cpp:3495-3560`）。而

* **常驻**实例一律 `shared=false`（Separate 口径）：`chessboard.cpp:1657 / 4872 / 5239 / 6939 / 8164`
  （MLP 支同形：`1677 / 4910 / 5277 / 6946 / 8170`）；
* **冻结**实例走 `makeAgentInstance()`，那里写的是 `shared=true`：
  `chessboard.cpp:3250-3252`（该函数**只**在 `3540` 被调用一次，就是建冻结实例）。

两种口径的文件集互斥：Shared 存/读 `_trunk/_actorhead/_q1head`（`src/sacazmoetbagent.cpp:2748-2753`、`2768-2776`），
Separate 存 `_actor/_q1/_q2`。于是 `3532` 存出的文件 `3549` 读不回来 → 冻结失败 →
**评估模式（MATCH_EVAL）下 B 其实没被冻结**，A 每学一次 B 就变。报告里有 note 所以不算全静默，
但"评估对局"这个结论已经失效。头注释 `src/chessboard.h:1144-1147` 的表述还与代码方向相反。
修法：`makeAgentInstance` 与常驻构造点共用同一份参数（见 3A.4），并在建完后做一次
"存→读→指纹比对"的往返校验。

### 3A.2 ★【P0】agent 与棋盘是"引用绑定 + 一把锁保序"

`src/chessboard.h:1151-1152` 是成员 `Chess chess; Chess env;`；所有 agent 持有
`Chess &chess`（`src/ppomcts_agent.h:111`、`src/abagent.h:22`、`src/mcts.h:30`、
`src/evagent.h:92`、`src/sacazagent.h:391`、`src/dqnabagent.h:310`）。
"冻结权重"容易，"冻结局面"只能靠锁顺序约定（`src/chessboard.cpp:4617`）。
⇒ 决策入口应当改成 `selectMove(Chess &board, …)` 显式传入局面，而不是构造期绑定一只全局棋盘；
配合 §1.3 的 `Searcher`，这一条自然消失。

### 3A.3 【P0】常驻 agent 是 `static` 指针 + 绑定"第一个 ChessBoard 的 env" + 永不 delete

`src/chessboard.cpp:1511-1533` 全是 `static` 指针，`~ChessBoard()`（`2041-2059`）只 join 线程、
不清这些指针 ⇒ 一旦出现第二个 `ChessBoard` 或棋盘先析构，agent 里那条引用就是**悬垂引用**。
同文件已经修过同类问题（`4638-4641` 记录 AB/MCTS 曾是函数内 static 并因此悬垂）。
当前 `test/*` 每个二进制只建一个 ChessBoard，所以未暴露；属结构性 UAF。

### 3A.4 ★【P0】决策锁包住了"建网 + 读 440 MB"

`src/chessboard.cpp:5131` 的 `lock_guard` 覆盖整段决策，而 `5239` 在锁内建网、
`5250-5259` 在锁内 `emit busyStarted("…读取 3 个 146 MB 权重文件…")` + `loadModel`。
这个成本工程自己量过（`src/mainwindow.cpp:82-83`：建网 4499 ms + 读权重 6300 ms）。
连带阻塞自检 worker、保存、终局反馈、暂停屏障。
⇒ 建网/读盘移出决策锁（集中到预热），并把锁拆成 `envMutex` / `netMutex`。

### 3A.5 【P0】`aiThinkRaw` 与 `aiThinkForAgentRaw` 两套锁策略，中间留窗口

`src/chessboard.cpp:4624-4630` 复制 `env = chess` 后**释放**锁，随后每个 case
（`4651/4659/4667…`）各自再拿一次；而对弈路径是"一次锁包住 `env = chess` + 整段决策"
（`5131-5136`）。两条路可并发（对弈在 `mainwindow.cpp:1805` 的线程，人机在
`chessboard.cpp:1982` 的 `processThread`）⇒ 人机 AI 可能在窗口里被对弈线程覆盖 `env`，
**搜的是对弈局面**。头文件 `1122-1136` 声称的重构只做了一半。

### 3A.6 ★【P1】退出保存名单漏了 `AGENT_SACAZ_MOE_MLP`

`src/chessboard.cpp:8976-8994` 的 `all[]` 里没有它（我逐项核对过），
而 `kWeightAgents`(1447) / `hasAgentInstance`(6753) / `mainwindow.cpp:204,279` 都有。
后果：选它训练一场，退出**不落盘**，日志只显示"N 个 agent 已写盘"少 1。
该函数注释（`9000-9001`）自己写着这种事故的形状（"EVAB 当年就是这么漏的"）。
⇒ 删掉手写表，遍历 `kWeightAgents`，并对"有实例但不在名单"启动时告警。

### 3A.7 【P0】新增一个 agent 要改 ~20 处 switch

实测：`case AGENT_PPOMCTS_SEQMLP` 在 `chessboard.cpp` 出现 **21 次**，全文件 `switch (` **33 个**；
`AGENT_SACAZ_MOE_MLP` 全仓 48 处引用；另有 `mainwindow.cpp:38` 的 `kAgents`、
`268` 的 `agentIsTrainable`、`2371` 的 `kAll` 三张手抄表 + `CMakeLists.txt:241-245/451-455` 两处宏；
`applyPpoBalance()` 手工接 **43 处**、`applyRewardMethod` 8 处；`new PPOMCTSAgent` 11 处。
⇒ 一张 `AgentSpec` 表（名字/权重前缀/预算/构造/后缀/可训练性/自检支持）能让 33 个 switch
退化成查表，也是唯一能同时收敛"4 张名单 + 43 处 apply"的改法。

### 3A.8 ★【P1】证据确凿的"两套锁 / 两套口径"之外，还有一批同类

* `m_agentMutex` 一把 `std::mutex` 兼 4 种语义（试走 4627 / 推理 4691 / 磁盘 IO 6805 /
  暂停屏障 7062 的空作用域 `unique_lock`）。
* 决策上下文是跨线程隐式参数：`m_sideRole`(chessboard.h:1521)、`m_matchAIsRed`(1937)、
  `m_rolloutOpponentType`(1578) 均非 atomic。
* GUI 线程在 `mousePressEvent`(2472) 里进 `m_agentMutex` → `notifyHumanGameEnd`(4476)
  → `notifyGameResult`(4503)，而该函数按注释"**并已更新一次**"——于是"人把 AI 将死"那一下
  点击要在 UI 线程里等训练放锁并跑一次 `learnBatch`。

---

## 3B. RL 内核（`src/rl/`）

> 同样来自独立审查；标 ★ 的我亲自复核过。

### 3B.1 ★【P0】`Tensor::posOf(Index...)` 不校验下标个数

`src/rl/tensor.hpp:762-773`：
```
const int indexs[] = {static_cast<int>(index)...};
int strides[RL_SHAPE_MAX];        // 824 行同形
stridesInto(strides);             // 只写 [0, rank)
for (i < N)  pos += strides[i] * indexs[i];   // N = 实参个数
```
`stridesInto`（`441-458`）只填 `[0, rank)`，**不清尾部**（我核对过）。
⇒ `N > rank` 时读**未初始化的栈值**当初值算 pos ⇒ 静默任意下标读写
（1 维张量上写 `t(i,j)` 即触发）；`N < rank` 时算出一个"部分下标"的错位置。
`posOf(1,0)` 这类调用遍布全库，所以这一条应当**立刻加 `static_assert`/运行时 abort**。

### 3B.2 ★【P0】`LayerNorm<Fn, LN::Post>::backward` 的 bias 梯度多乘一次激活导数

`src/rl/layer.h:814-824`：
```
dy[i] = gamma * (e[i]-u) * Fn::df(o2[i]);   // 已经含 df
...
g.b[i] += Fn::df(o2[i]) * dy[i];            // 又乘一次 df ⇒ df²
```
`dz` 与 `g.w` 用的是正确的 `dy`，**只有 `g.b` 错**。
使用方：`src/rl/dpg.cpp:16/18`、`mpg.cpp:22`、`drpg.cpp:15`、`bcq.cpp:22`、`convpg.cpp:30`
——都是"参考实现/旧算法"路径，**当前界面 agent 不走它们**，所以没有污染主链路；
但它是"参考实现"，别人照着写就会继承这个错。

### 3B.3 ★【P0】`token_moe.hpp` 的 top-k 缺 `best < 0` 守卫

`src/rl/token_moe.hpp:362-373`：`int best = -1;` 循环后**直接用**
`taken[(std::size_t)best] = 1;` 与 `sel[...] = best;`。
门控全 NaN（exp 溢出 / `bias` 为 -inf）时 `best` 保持 -1 ⇒ 越界写 + 把 -1 当专家下标。
**同一个文件类型旁边就有正确写法**：`src/rl/sparse_moe.hpp:519-521` 与 `539-541` 都有
`if (best < 0) break;`。⇒ 两处口径不一致，直接补齐即可。

### 3B.4 【P1】`Net` 的浅拷贝构造还在，而它已经害过两次

`src/rl/net.hpp:81-82` 的 `Net(const Net&)` 是**浅拷贝**（共享同一批层对象）。
`src/evagent.cpp:1296-1299` 与 `src/dqnabagent.h:758` 都留着"`Net bak = m_trunk` 只是别名、
回滚会变成空操作"的血泪注释。⇒ 直接 `= delete`，逼调用方写 `copyTo()`。

### 3B.5 【P1】"结构指纹"挡不住"交换两个隐层宽度"

`src/rl/net.hpp:417-426` 的指纹只哈希**层类型序列**，维度靠
`net.hpp:648-655` 的"文件元素总数 == paramCount"兜底 ⇒ 64→128、128→64 交换后总数不变、
指纹不变 ⇒ 静默放行，然后 `layer.h:276` 的 `w = Tensor::fromString(ws)` 整块换形状。
工程里多次宣称"交叉载入会被结构指纹当场拒绝"，但对**同类型不同宽度**这一整类并不成立。
⇒ 指纹里必须带上每层形状（`shape` 序列），而不是只带类型名。

### 3B.6 【P1】`inference` 参数被完全忽略 ⇒ "推理更省"是假开关

`src/rl/layer.h:92-103` 的 `virtual Tensor& forward(const x, bool inference=false)` 里
**从头到尾没读 `inference`**（我核对过）。于是 MCTS 每个叶子的推理照样把缓存写满、
照样建计算图。所有依赖"推理路径更快/不建图"的结论都要重新标定。

### 3B.7 【P1】`iFcLayer` 不可移动 ⇒ 层容器的 noexcept move 收益又还回去了

`src/rl/layer.h:82` 显式声明拷贝构造 + `85` 用户声明虚析构 ⇒ 隐式 move 被抑制，
于是 `src/rl/seq_transformer.hpp:913-919` 往 `std::vector<Layer<Linear>>` 里
`push_back` 每增长一次就把全部 `w/b/g/v/m` **深拷贝**一遍。
`tensor.hpp:541-555` 记着"move 标 noexcept 后 `vector<Tensor>` 增长从 3.08× 降下来"的收益，
在层这一级被原样吃回去了。

### 3B.8 【P1】`MM::ikjk` 的 SIMD 分支在生产里永不触发

`src/rl/simd_ops.hpp:442-450` 的 `mmShapeOk` 要求**每个维度 ≥ 向量宽**，
而 batch=1 时 FC 反向的收缩维恒为 1 ⇒ 权重梯度永远走 `tensor.hpp:1528` 的标量兜底。
这与 README"已修 `ikjk`（2.19~2.57×）"不矛盾（那是加了 `RL_RESTRICT` 的标量路径），
但它说明**批量 > 1 是从架构上被排除的**：各层 `o/e` 在构造时写死成 1 列（`layer.h:63-64`），
唯一的拦截是 MM 的运行时 `abort`（`tensor.hpp:1225-1227`），而不是 API 层拒绝。
§1.1 的"批量叶子前向"（工程自己在 `issues_review.md` P2 第 10 条列为最重要未修项）
卡的就是这一层。

### 3B.9 【P1】`Net::copyTo` / 层间下行转换：24 处裸 `static_cast`，工程内已经有正确范式

`src/rl/net.hpp:376-389` 的 `copyTo` 只按索引配对（**连 `size()` 都不查**），
`src/rl/layer.h:245` 的 `static_cast<iFcLayer*>(layer)` 不校验动态类型 ⇒
类型/数量不匹配时是 UB + **半复制**（比不复制危险得多）。
同一套 `static_cast` 在 `attention.hpp / concat.hpp / moe.hpp / lstm.cpp / ssm.cpp /
mamba.cpp / transformer.hpp` 共 24 处；而 `src/rl/seq_transformer.hpp:1432-1435`
用的是 `dynamic_cast` + 空指针检查（**正确范式已经在工程里了，只是没统一**）。
⇒ `copyTo` 先查两侧 `size()` 与逐层 `type`，下行转换失败即 `abort`。

### 3B.10 【P1】`LayerNorm<*, LN::Def>::backward` 的输入梯度用错了 `dy`（死代码，但同源）

`src/rl/layer.h:658-660` 算出 `e[i] = gamma*(dy[i]-u)`（这才是 dL/dop），
`661` 却拿**未中心化的 `dy`** 去 `kikj(ei, w, dy)`；而 `667` 的 `g.w` 用的又是 `e`
—— 同一函数里两个口径。该特化目前无实例化者（只有 `LN::Pre`/`LN::Post`），属死代码；
但注释与 `LN::Post` 同源，修 3B.2 时应一并修，否则下次谁启用谁中招。

### 3B.11 【P1】`Net::Adam` 的 `alpha_/beta_` 每次调用自乘，且不进权重文件

`src/rl/net.hpp:358-366`：`alpha_ *= alpha; beta_ *= beta;` 是 `Net` 上的**可变成员**
⇒ 每次调用累积、无法按层重置、resume 后 bias correction 的步数 `t` 从头开始
（与 Adam 的语义不同）。`decay` 默认 0 而 `clipGrad` 硬编码 true。

### 3B.12 【P2】其它值得排队修的

* `tensor.hpp:672-681` 的 `operator=(vector<T>)` / `operator=(T)` **只改 `val` 不改 `shape`**
  —— A9/C1 刚消灭的"两套长度源"从这两个口子回来了；而 `1207` 的常驻守卫只查
  `val.size() < shape0*shape1`，**偏大**的一律静默通过。
* `tensor.hpp:885-896` 的 `tr()` 只按 `shape[0]/shape[1]` 取，`SmallShapeVec::operator[]`(220-221)
  无边界 ⇒ 1 维张量上 `tr()` 读越界。
* `tensor.hpp:911-934`、`1725-1728` 的 `operator+=` / `Tensor::dot` 不校验两侧长度。
* `optimize.h:79-88` `SGD` 在 `dw` 为空时照样按下标读 ⇒ 越界；`optimize.h:165-174` 的
  `clamp` 实为"从 U(c0,cn) 重采样"并消耗 RNG（训练轨迹依赖 RNG 状态）。
* `seq_transformer.hpp:1083` 每 block 一次堆分配 + 5760 float 拷贝；`1171` 的 Gelu FFN 反向
  重算一次完整前向 GEMM（`1808`），而 `c.fh` 里正缓存着同一个输出。
* `seq_transformer.hpp:155` 的 `hasGrad()` 只比长度、`285-290` 的 `read` 不校验形状 ⇒
  载入不同 `tokDim` 的权重后 LN 梯度**静默停止累积**。
* `weightio.hpp:157-170` 的 `divertLookup` 在**全局锁内**整块拷贝 146 MB。
* `util.hpp:48-52` 的 `categorical` 每次构造 `discrete_distribution`（堆分配 + 归一化）。

---

## 3C. PPO+MCTS（`ppomcts_agent.*` / `rl/ppo.*`）

### 3C.1 ★【P0】规则判和的局被 `commitEpisode` 提交两次

局内终止分支（将杀 / 困毙 / **判和**同一条）在 `ppomcts_agent.cpp:3407` 提交一次后 `break`（`3435`）；
循环之后的收尾块又在 `3499-3500` 判 `finalResult == ONGOING || == DRAW`，于是**判和局再次命中**，
`3515` 对**同一条没被清空的 `trajectory`** 再 `commitEpisode` 一次。
而 `commitEpisode:1939` 里的 `applyPotentialShaping(trajectory)` 是**原地累加**
（`ppomcts_agent.cpp:467-485`，头文件 `ppomcts_agent.h:584` 明写"只能对同一条轨迹调用一次"）。
后果（全部静默）：①每条样本入池两次；②第二份的 reward 带 2×Φ；③`totalEpisodes++` 做两次
（`3519`）⇒ `getWinRate` 分母虚高；④`gameLog` 每局和棋两行、`finishEpisodePfsp(1)` 双计分。
而按代码自述，训练局里**和棋是大头**（`rl/ppo.h:1106` 记 87%）。
⇒ 收尾条件改成只看 `RESULT_ONGOING`（判和已在局内处理过），或给 `commitEpisode` 加 `committed` 标记。

### 3C.2 ★【P0】截断自举把 Φ 减了两次

`commitEpisode` 声明 `finalOutcome` 是**未塑形**的 `-V(s_end+1)`，所以在 `1949` 统一减
`finalPhiScaled(trajectory)`。但截断路径喂进来的 `bootstrapOutcome()`
（`ppomcts_agent.cpp:1908-1920`）返回的是 `-(float)ppo.value(...)` = **-V′**（critic 学的就是
塑形后的 V′），于是 Φ 被减第二次。目标因此多出 `-γ·α·Φ(s_end+1)`（|·|≤0.99），并经
`r_i − γ r_{i+1}` 以 `(-γ)^k` 交替衰减铺到整条轨迹。
对照：`exploreAndTrain:4158-4161` 那条自举**明确写着"不需要再做势能平移"**并在 `4166` 直接调
`learnSelfPlay`。⇒ **同一语义三条路径、两套口径**，肉眼看不出。`warmupFromCurrent:3903` 同型。
（`potentialShaping` 与 `truncationBootstrap` 默认**都开**：`ppomcts_agent.h:598/1001`，
所以两条 P0 都在生产路径上。）

### 3C.3 【P1】根 Dirichlet 噪声被永久写进孩子先验，与树复用叠加

`pickUntriedByPrior:573-580` 在根上用加噪先验覆盖 `probs`，`priorOut` 于是是加噪值，被存进
孩子的 `prior` 字段（PUCT 的 U 项用它，`2640-2643`）。树复用后这些孩子成内部节点，
噪声**永久**留在树上；而新展开的兄弟拿到的是**新一次** Dirichlet 实现 ⇒ 同一父节点下
U 项尺度不可比。AlphaZero 没有这个问题因为每步弃树。
⇒ 加噪只用于"挑未展开着法"，孩子存网络原始先验。

### 3C.4 ★【P1】`treeNodeCap` 恰好在"复用成功"时被跳过 ⇒ 纯自对弈下树无上限

`ppomcts_agent.cpp:2218`：`if (reused < 0 && nodes.size() >= treeNodeCap) resetSearchTree();`
纯自对弈里"落子到达的局面 = 上一棵树的孩子"，复用几乎 100% 命中 ⇒ 这个 `if` **永不执行**，
而每 ply 仍新增 `simulations` 个节点。60 ply × 1600 sims 可到 ~10⁵ 节点，每节点含
`untriedSteps`（≈40×48 B ≈ 1.9 KB）+ 先验缓存 ⇒ 数百 MB；`nodes` 全文**没有 `reserve`**。
自检面板（`1605-1609`）只报"规则 命中/创建"，不报 `nodes.size()/treeNodeCap` ⇒ 看不见。
⇒ cap 检查移到复用分支之外；面板加一行 `nodes.size()/treeNodeCap`。

### 3C.5 【P1】置换表键不含规则上下文，而复用安全论证的前提已经过期

头文件 `ppomcts_agent.h:315-317` 给树复用写的安全论证是"树内本来就不做终局判定（叶子用 critic）"。
但 `evaluateLeaf`（`ppomcts_agent.cpp:809-817`）现在**用 `getResult()` 判终局**，把
"60 回合 / 三次重复"当终局返回 ±0/±1，而 `m_tt` 的键（`computeHashFull`）不含 `halfMoveClock`
与历史 ⇒ 同一键的两个节点（不同重复计数）可以互换统计，其中一个的 Q/N 来自"已判和"的上下文。

### 3C.6 【P1】名字叫 PPO，机制其实是"带 KL 信任域的蒸馏"

`rl/ppo.cpp:974`：`const float adv = tgt[i] - oldProb[i];` ⇒ **优势由"目标概率 − 旧概率"定义，
与回报无关**，于是 critic/回报对 actor **完全没有梯度通路**。
加上 `exploreAndTrain:4108-4111` 的策略目标是"自己采样动作的 one-hot"、
`entropyCoef = 0.01`（`rl/ppo.h:1114`）恒开不退火 ⇒ 那条路径学的是"自模仿 + 熵正则推向均匀"，
与"搜索把分布变尖"直接对冲。文件里承认了 `A = t − p_old`，但没承认这两条后果。
⇒ 要么改名并在文档里写清"这是蒸馏"，要么把在线目标换成搜索访问分布（`learnFromSearch` 已经是）。

### 3C.7 【P1】`oldProb` 在 20k 条 FIFO 池里必然过期 ⇒ 裁剪项静默清零策略梯度，且无计数器

`rl/ppo.h:659` `replayCapacity = 20000`，样本平均寿命 ≈ 20000/64 ≈ 300 次更新；
`ppo.cpp:972-1006` 的 `rho = p/p_old` 远离 `1±clipEps` 的槽位梯度置 0，全部被裁时
`kSum = 0` ⇒ `dlogit` 全 0。critic 侧有 `CriticDiag`（`ppo.h:1136-1143`），**actor 侧一个计数器都没有**
⇒ "训练不涨"无法区分"搜索目标没信息"与"裁剪吃掉了梯度"。加 `clipActive/total` 即可。

### 3C.8 ★【P1】所有可变状态都是 public ⇒ 不变式无法保护

`ppomcts_agent.h:111-112` 的 `Chess &chess; RL::PPO ppo;`、`292` 的 `nodes`、`504` 的 `m_tt`
全是 public。任何调用方都能 `agent.chess.moveForward(...)` 或 `agent.ppo.replay.clear()`，
绕开树失效、`m_phiInit`、`m_plyInGame`、`m_rootNoiseActive`、`m_tt` 与棋盘一致性等全部前提。
"搜索树与棋盘必须同步"只靠三个入口各自记得先对齐 `sideToMove`。

### 3C.9 其它（性能与可测性，按收益排）

* **`evaluateLeaf` 每模拟做一次完整合法着法生成**：`getResult` → `refreshHash()`（32 子全量 Zobrist）
  + `hasLegalMoves()` → `sample()`（逐着 make/unmake/`isInCheck`），`ppomcts_agent.cpp:809`。
  而同一局面的着法表**上一次模拟刚在展开时算过**（`2675-2680`）。`chess.h:194` 甚至写着
  "搜索热路径不走这里"。⇒ 用孩子的 `untriedActionIndices.empty()` 判将杀/困毙，
  60 回合与重复改用 `hashCached()` + `halfMoveClock`。
* **8100 维掩码每次展开新建 + 两次清零 + 随后丢弃**：`2677-2678`（构造清零）+ `311`（`getLegalActions` 内再零），
  三处搜索循环都有（`2677/3274/3772`）⇒ 1600 模拟 ≈ 3200 次 × 64 KB ≈ 200 MB 纯 memset。
* **状态编码每模拟两次**（`2636` 父、`818` 叶），每次都重算 90 格威胁平面
  （`262-268`：每格 `isAttacked` 扫 16 个敌子 + 同线扫描）+ `repetitionPhase` 里再一次
  `computeHash()`（`chessstate.h:131/145`）。⇒ 威胁平面缓存进节点（`azPriorCache` 已证明前提可用）。
* **`commitEpisode` 为每条样本再跑一次 actor 前向算 `oldProb`**（`2010`/`2078` 镜像亦然），
  TB 骨干 3.59 ms/次 ⇒ 60 ply 的局多付 ≈ 430 ms（约"生成一局 2.4 s"的 18%），
  而搜索在根上**已经算过**同一份合法集概率（`node.priorValues`）。
* `nodes.push_back(newNode)` 深拷贝 + 从不 `reserve`（`2659-2689`）⇒ 增长时搬迁每个节点的 3~5 个 vector。
* `m_phiInit` 每 ply 被覆盖（`3110`），而 `commitEpisode` 只用它算 `trajectory[0]` 的 Φ_before（`476`）
  ⇒ 首样本的 Φ 是"最后一手"的势能，PBRS 的 telescoping 在首样本上不成立（误差 O(1)）。
* `applyRootNoise:2313` 丢弃 `ppo.actionMasked` 的返回值（另两处 `2010/2437` 都检查了）
  ⇒ 失败时根先验变成纯噪声且走完这一手。
* `getPUCT:645-648` 的"未访问 = +∞"分支是死代码（新孩子在同一次模拟里立刻被 backup），
  一旦触发就退化成"按 `childIDs` 顺序挑第一个"；应换成 FPU。
* `std::srand` 在构造函数里调（`ppomcts_agent.cpp:120`，`mcts.cpp:67` 同）⇒ 混合对手的
  `std::rand` 行为取决于**实例构造顺序**；而 `RL::Random` 默认从不播种，两套随机源没统一。

---

## 5. 评测方法学（这一节可能比代码更值钱）

1. **没有绝对锚点**（§1.5）。所有 Elo 是自家人打自家人的相对值。
2. **一切"等预算"**：两侧同模拟数/同墙钟 ⇒ 结构改进（更好的特征、更好的评估）
   在读数上只能表现为"更快"，**不可能**表现为"更强"。所以"哪个骨干更好"这类问题
   在这个台架上**结构上无法回答**——工程文档里反复出现的"inconclusive"
   （`chinesechess/docs/token_moe_agent_2026_10.md` §6.4-6.5、`chinesechess/docs/expert_width_search_2026_10.md`）
   有一部分是台架的问题，不全是模型的问题。
   ⇒ 补一档"**等时间**"（`--budget=ms`）与"**等节点**"的对决，并默认报"单位时间内的
   等价强度"，才能把"更快"换算成"更强"。
3. **样本量与代价不匹配**：PPO+MCTS 1600 模拟 ≈ 4~6 s/步；200 局配对 ≈ 十几小时，
   所以大部分实验停在 20~100 局，置信区间 ±5~7 点，分辨不了 80 Elo（README 自己写了）。
   ⇒ 降低**评测**成本比降低训练成本更急：评测可以用小预算（比如 200 模拟）+ 大样本，
   或用 §3.1 的评估型叶子让 MCTS 标尺更稳。
4. **A/B 配对的种子纪律**：多个 agent 走全局 `std::rand()`（`mcts.cpp:152/258`、
   `evagent.cpp:1264/1353`），"同一 seed 可复现"在这些路径上不成立（`PPO` 有
   `--mcts-srand`，但 MCTS/EVAB 没有）。配对实验的前提是**两侧共享同一批开局与随机流**，
   现在只有开局是共享的。
5. **训练目标本身在带错**：在修掉 §3C.1/§3C.2 之前，任何"训练 n 局 vs 不训练"的
   对比都可能只是在比"哪个目标更错"。建议把这两条排在任何训练实验之前。

---

## 6. 建议的落地顺序

| 阶段 | 内容 | 预期收益 | 风险 |
|---|---|---|---|
| **P0-0** | ★`makeAgentInstance` 的 `shared` 口径（3A.1，`chessboard.cpp:3250/3252`） | **一行**，恢复"评估对局"的可信度 | 极低 |
| **P0-0b** | ★退出保存名单换成遍历 `kWeightAgents`（3A.6） | 删 20 行，堵住"训了不写盘" | 极低 |
| **P0-0c** | ★`token_moe` top-k 补 `best<0` 守卫（3B.3）、`posOf` 加下标个数守卫（3B.1） | 两条越界写从"静默"变"响亮" | 极低 |
| **P0-0d** | ★PPO 判和局重复提交（3C.1）+ 截断 Φ 双减（3C.2） | **修的是所有训练样本的目标**；不修则后面所有训练实验都在带偏的目标上跑 | 低（两处小改） |
| **P0-0e** | ★`treeNodeCap` 移到复用分支外（3C.4） | 纯自对弈时树无上限，会让长时间训练吃光内存 | 极低 |
| P0-1 | §1.2 AB→EVAB 合并 | 标尺强 3~5×，既有 RL 数字重新变得可信 | 低（EVAB 有 A/B 开关与 680 s 测试） |
| P0-2 | §1.1 PPO actor/critic 合轨（可选开） | 每模拟 −50% ⇒ 同墙钟模拟 ×2 | 中（要动机器/权重格式，需逐位对照臂） |
| P0-3 | 建网/读盘移出决策锁（3A.4）+ `aiThinkRaw` 收敛（3A.5） | 去掉秒级 UI 卡顿与"搜错局面"窗口 | 中 |
| P0-4 | §2.1 三份搜索循环合一 | 之后每个搜索修复只改一处 | 低 |
| P1-1 | `AgentSpec` 表（3A.7） | 33 个 switch + 4 张名单 + 43 处 apply 一次收敛 | 中 |
| P1-2 | §2.8/§2.5/§2.3 接口与常量收敛 | 消灭"假状态文字"与隐式契约 | 低 |
| P1-3 | §3.1 MCTS 树复用 + 评估型叶子 | MCTS 标尺不再近似随机 | 低 |
| P1-4 | §1.4 EVAB TT 版本化 + 准入换 arena 门控 | 在线训练从"减棋力"变中性或正 | 中 |
| P1-5 | ★`Net(const Net&) = delete`（3B.4）、指纹带形状（3B.5）、`inference` 真做或删（3B.6） | 消除三类"复制即别名/静默放行/假开关" | 低 |
| P2-1 | §1.3 Policy/Searcher/Trainer 拆分 | 一次性消掉 8 条设计问题 | 高（大改，建议与新功能解耦） |
| P2-2 | §1.5 UCI 外部锚点 | 全工程从相对进步升级为绝对强度 | 低（独立工具，不动主链路） |

---

## 附：做得好的地方（免得下次又"优化"回去）

* 所有"静默失败"都留了**读数**：`selfCheckReport`、`rootDiag`、`TrainDiag`、
  `moeUsageSplit`、`getAspirationResearches`。这个纪律是资产。
* 每处改动都带"默认逐位不变"的对照臂（`clearTTPerMove`、`usePVS/useLMR/useAspiration`、
  `--freeze-critic`、`--token-*`）。**这次审查的建议也应当按同样的纪律落地**：
  每条都要有"关掉开关后与改动前逐位相同"的断言。
* `mixed_opponents.hpp` 把"训练侧与对局侧共用同一个对手分布函数"做成了单一来源
  （`RL::MixedPool`），并且 PFSP 明确保留 MCTS 地板 —— 这是正确的评测设计。
* `RL::WeightIO` 的内存权重 + 原子写 + 结构指纹，解决了"对弈期间不落盘"与
  "载入失败静默成功"两类事故。
