# 中国象棋 (Qt6 + C++17) — 带 AI Agent 与强化学习内核

一个用 Qt6 写的中国象棋程序：完整的棋规、可玩的界面、**7 个可选 AI Agent**（从
Alpha-Beta 到 SAC + MCTS + AlphaZero）、一个**纯 C++ 的强化学习内核**（SIMD 加速、
自带稀疏 MoE），以及一整套**可复现的验证手段**（14 个 ctest 套件 + 8 个界面自动化脚本 +
一批手动基准：`bench_moe` / `bench_ppo_vs_ab` / `bench_ppo_mt` / `bench_policy_agreement` /
`bench_ppo_sims` / **`bench_diag`（诊断仪表盘：搜索健康度 / 战术题库 / value 校准）** /
**`bench_anchor`（固定开局集 + 换先手成对计分 + Elo 置信区间）** / **`train_ppo`（无界面
常驻训练器）** / **`train_bc`（行为克隆训练器：PPO 与 SAC 两条线共用一套口径）** /
**`probe_dqnmcts_aliasing`（DQN+MCTS 的表示能力探针：动作别名 / 状态
不可分性 / 终局奖励通道 / 回放池新信息量）** 等）。

> 这个工程的写法偏"工程审计"风格：每个非显然的决定都写成注释，每个结论都有实测数字，
> 发现的问题（包括自己引入的）都记在 `chinesechess/docs/issues_review.md` 里，包括还没修好的。
> 想快速了解"为什么是这样"，直接看 `chinesechess/docs/` 比看代码快。

---

## 目录

- [快速开始](#快速开始)
- [功能](#功能)
- [AI Agent](#ai-agent)
- [Agent 战绩（实测阶梯）](#agent-战绩实测阶梯)
- [强化学习内核 `RL_CORE`](#强化学习内核-rl_core)
- [测试与验证](#测试与验证)
- [项目结构](#项目结构)
- [文档](#文档)
- [已知限制](#已知限制)

---

## 快速开始

**环境**（这是本机实测通过的组合，其它版本没试过）：

| | 版本 |
|---|---|
| 编译器 | MSVC 2022 (14.44) |
| Qt | 6.9.2 `msvc2022_64`（Widgets + Sql） |
| CMake | 3.30 + Ninja |
| 系统 | Windows 10/11 x64（AVX2） |

**构建**（`build_main.bat` 就是把下面三行包起来，路径按需改）：

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
C:\Qt\Tools\CMake_64\bin\cmake.exe -S . -B chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release ^
    -G Ninja -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64 -DCMAKE_BUILD_TYPE=Release
C:\Qt\Tools\CMake_64\bin\cmake.exe --build chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release
```

或者直接跑 `build_main.bat`。

> **目录结构（2026-12 重组）**：两个游戏现在是两个对等的独立工程 ——
> `chinesechess/`（本文件描述的 Qt 主工程：`src/`、`test/`、`tools/` 与运行期
> `weights/` 都在这一层）与 `intlchess/`（国际象棋，独立构建、不需要 Qt）；
> 共用层在 `rlcore/`。根目录的 `CMakeLists.txt` 只是聚合入口，**构建命令与
> 产物位置都没变**（`cmake -S . -B chinesechess/build/...`，`chess.exe` 在
> `chinesechess/build/...` 根）。


**运行 / 测试**：

```bat
chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\chess.exe
cd chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release && ctest --output-on-failure
```

`ctest` 的 `test_match` 需要 Qt 的 DLL：脚本里用 `ENVIRONMENT_MODIFICATION` 把 Qt 的
`bin` 前置进 `PATH`。**从普通 shell 手动跑 `chess.exe` 时也要自己加**，否则进程以
`0xC0000135`（找不到 DLL）秒退 —— 看起来像"程序打不开"，其实是环境问题。

**CMake 选项**：

| 选项 | 默认 | 说明 |
|------|------|------|
| `CHESS_ENABLE_AVX2` | `ON` | 给 RL 内核加 `/arch:AVX2`；配置期用 `try_run` 做一次 CPUID 探测，不支持会自动关掉并警告 |
| `CHESS_BUILD_TESTS` | `ON` | 编译测试/基准可执行文件并注册进 ctest |
| `CHESS_USE_PCH` | `OFF` | 给 RL 库预编译 `rl/tensor.hpp` + `rl/layer.h` |

---

## 功能

### 棋

* 完整中国象棋规则：走法生成、**应将 / 自杀 / 照面**过滤、将杀与困毙、**三次重复**与
  60 回合自然限着
* 棋盘绘制与交互、悔棋、走法记录、SQLite 棋局库（保存/回放）
* 真界面上的"AI 正在思考"指示器：**沙漏 + 旋转粒子 + 呼吸灯 + 实时耗时**，棋盘顶部另有
  一条状态条（分阶段显示"① 探索+预训练 / ② 搜索决策 / ③ 落子"）

### 对弈与训练（右侧面板）

* **Agent 对 Agent 对弈**：可设局数与每步预训练步数；每局**交换先后手**，胜负按参赛者
  A/B 记（中国象棋先手优势大，固定谁执红只是在测"谁执红"）
* **对弈模式**（2026-09）：`模式` 下拉框决定**这一场到底学不学** ——
  **训练对局**（双方各自学习，默认）、**评估对局**（冻结 B 方、只让 A 方学，比分变化才
  能归因到 A 自己）、**只对弈不学习**（两条学习路径都关掉，比分可直接比较）。
  为什么需要它：在此之前"学不学"没有任何权威开关 —— 实测（`test_match [2.7c]/[2.7d]`）
  `预训步数 = 0` 只关得住 PPO 那类 agent 的**第一条**学习路径，而 SAC+AZ 在 `selectMove`
  里还有第二条（`learnFromSearch`），那个勾选框**压根管不到**（关掉预训后它仍每手更新）。
  对局报告里会写明本场用的模式，并在"不学习"的模式下提示**不能当作棋力结论**。
* **"不学"必须包含"权重不变"**（P0-b，2026-09）：模式只管住"这一手学不学"是不够的 ——
  评估/只对弈模式声称冻结，而权重仍会从三条缝里被改掉：
  1. **后台训练线程**（开机就在跑，每轮把新权重同步回主 agent）。现在非训练模式下它
     **整体停摆**（训练线程每轮开头 + 写权重之前各判一次，见 `isBackgroundTrainingPaused`），
     于是**人机对战那条路**（不在 `matchAgents` 里）与**局与局之间**也覆盖到了；
  2. **A 与 B 是同一个 agent 类型**时它们本来就是**同一个常驻实例** ⇒ A 每学一次，B 用的
     那份权重当场就变。现在评估模式开场会取一份 B 的**权重快照**并用它单独建一个冻结实例，
     B 那一手走这个实例（可选的逐字节审计会把它与开场快照比对后写进报告）；
  3. 人机对战里 AI 作为"冻结的对手"不再学习（AI 执黑，人 = 学习者）。
  对局报告里会写明"B 方冻结口径"（快照 / 独立实例 / 无可训练权重）与后台训练跳过了几轮 ——
  读数自带前提，不用读者自己悟。`test_match [2.7j]/[2.7k]` 钉住（含一个**对照**：
  把快照关掉，那条"权重当场就变"的洞会原样复现）。
* **对手入训**（P1，2026-09，默认关闭）：决定**探索里的"对手那一半"由谁产生**。
  在此之前它由学习方**自己的策略**采样（纯自对弈）—— 于是学到的永远是"怎么跟自己下"，
  真实对手（哪怕选了 Alpha-Beta 当陪练）的着法**从未参与数据生成**。
  打开后学习方每手决策前的探索会去问**真实对手**"在这个局面上你会怎么走"
  （走的是它对局时同一条决策代码），对手的着法**只推进局面、不记成学习方的样本**
  （记了就变成"off-policy 却打着 on-policy 标签"，对 REINFORCE/PPO 是实打实的偏差），
  对手**被问到时也不许学习**。⚠ 问一次对手 = 一次完整决策（SAC+AZ 实测 2.3 s/手），
  所以有手数上限（默认 1 = 只问对手对第一步的应手）；⚠ 打开后价值/策略目标
  **条件化于这个对手**，适合"专门练一个对手"，不适合常开。`test_pretrain`（探索内部三条
  语义）与 `test_match [2.7l]`（对弈里"真的问了 / 对手没偷学 / A 照常学"）钉住。
* **实时比分** + **逐局明细列表**（每局一行，含本局环境奖励**及其口径**与手数）
* **训练损失曲线**（每个 agent 一条线）与**环境奖励曲线**（A/B 两条，**每手一个点**：
  值是"本局累计"的走子方视角奖励，局末再补一个含终局值的点）：
  自绘控件，**双击可放大**到独立窗口（跟随源控件实时同步），支持**导出 CSV**；
  另有单独的**"导出损失曲线"**按钮（只导损失那一段）。导出用的是**全部采样点**，
  而屏幕曲线/读数按 2000 点滚动窗口 —— 两者口径不同是刻意的（见 `metricsview.h`
  的 `Series::history` 说明：拿窗口当整场分析会把结论带偏）
* **奖励曲线取的是"学习口径"**（2026-09）：即 agent **自己**的
  `computeReward()`（材质 ×0.1 + 每步代价）+ 终局值（SAC 开着塑形时是
  ±(1+败方材质/3.5)），曲线名与逐局明细里都标出是哪个口径。**没有学习口径的纯搜索
  agent（Alpha-Beta / MCTS / EVAB）仍是引擎口径（材质 ×1 + 终局 ±1）并标注
  `[引擎口径]`** —— 两个口径差 **10 倍**，同一张图上混着两种口径的线时不可直接比大小
  （见 `chinesechess/docs/sac_learn_reward_2026_09.md` §1.1 与 `chessboard.h` 的 `RewardAccounting`）。
* **对弈期间一个权重文件都不写**（2026-10 用户口径："对弈期间不更新保存模型权重"）。
  范围 = **人机对弈 + 界面"开始对弈"的整场**（两种都算）；程度 = **学习照常**（每手在线更新 +
  后台训练），落盘一律推到**退出时**（`saveAllInstantiatedAgentsOnExit()`，不弹窗；几百 MB 的
  写盘会显示"请稍候"沙漏）。机制：对弈期间把**临时权重路径**（`weights/_temp*` —— 后台训练
  那一轮的往返文件、评估模式的开场快照与逐字节审计）的读写改到**内存**（`src/rl/weightio.hpp`，
  判据落在 `Net::save/load` 上，所以十几个 agent 类自动适用）。
  "人机这一局"的起止点：**从玩家落第一子起**，到**终局**或**按"开局"重摆**止（⚠ 起点刻意
  不放在 `reset()` 里：界面之外十几个 test/bench/probe 的 main 都拿 `reset()` 当"摆回开局"的
  管道，在那里武装改道会让它们后续保存的权重全部改道到内存 —— 盘上什么都不留且不报错）。
  ⚠ 另两条边界：**标准权重路径（`weights/xxx_agent.dat`）不受影响**（把标准路径也改道 =
  "点了保存，退出后全没了"）；**退出保存前强制关掉改道**（用户可能在一局棋下到一半时关窗）。
  代价：一轮训练里该 agent 的临时权重会在内存里多留一份**序列化文本**（稀疏 MoE 那几支
  约 440 MB；**PPO+MCTS 的 TB 骨干最大，两份合计约 1.06 GB**），一轮结束就放掉（峰值 +1 份，
  不累积）。见 `chinesechess/docs/issues_review.md` 零之二点三十二，`test_match [2.22]` 钉住"临时权重目录
  前后完全相同"与"同一段时间后台训练照常跑完"两条（缺后者，前者会被"训练根本没跑"满足）。
  （旧的"对弈结束后静默保存权重"已不存在：唯一的落盘点是退出，见 `mainwindow.cpp` 里那段说明。）
* **后台持续训练**（2026-09 补齐）：当前选中的 agent 在后台线程里持续"自对弈 → 在线更新 →
  写回主 agent"。**九个界面上可选、且有权重可训的 agent 全部接上**（PPO+MCTS / PPO+MCTS-MLP /
  DQN+MCTS / DQN+MCTS-MoE / EVAB / SAC+AZ / SAC+AZ-MoE / SAC+AZ-MoE-MLP / DQN+AB ——
  PPO 的两种骨干、SAC 的三支各自都有独立权重；Alpha-Beta 与 MCTS 没有可训练权重。
  **[2026-10]** PG / DQN / SAC-59e5233 两支也从界面与启动预加载里移除了，见上面那张表）。
  训练**只在"训练对局"模式下**在对弈期间照常进行（每轮把权重同步进主 agent ⇒ 一局之内
  模型会变，这条是明确选择的行为，见 `chinesechess/docs/issues_review.md` 零之二点二十三 §2b；**[2026-10]
  起这条往返的落盘被改道到内存，所以"一局之内模型会变"照旧、"盘上多出文件"不再发生**）；
  **评估/只对弈模式下它整体停摆**（P0-b：那两种模式声称"冻结"，而冻结必须包含权重不变 ——
  否则报告里那句"双方都不学"会被读成"权重也不变"，见 `test_match [2.7k]`）。
  一轮的时长 = 关窗等待时间，各 agent 差两三个数量级（PG/DQN 秒级、SAC+AZ-MoE 与
  DQN+AB 分钟级），可用 `setBackgroundTrainRound()` 调小 —— 但 **maxMoves 不要低于 32**：
  SAC+AZ / DQN+AB 的 `learnBatch` 在"回放池 < batchSize(32)"时直接返回，更短的轮次会
  **一次梯度更新都不做**（且损失曲线上报不出来）。
* **模型自检面板**（2026-09）：选中 agent 后自动显示该 agent 的**结构与口径**读数。
  存在的理由：面板上原来只有损失曲线与逐局明细，而**这两样都不能判断"模型值不值得继续训"**
  —— 损失只说明网络与自己的目标一致（PPO 的 0.003 与 DQN 的 22 量纲不同、都不可比，也都
  与棋力无关），自对弈的胜负里赢家和输家是同一份权重。面板报的是真正的前置判据：
  **权重文件状态**（启动扫描有没有命中、文件在不在、多大）、状态维度与**规则上下文通道数**、
  **动作别名**（同一局面里有多少互不相同的着法被迫共用一个 Q 槽位）、**终局通道**
  （`getResult()` 判出的终局里，旧口径 `isGameOver()` 漏掉了多少局）、搜索/训练口径
  （根搜索展开覆盖率、值门控的 gap 与回滚、MoE 路由直方图……）。
  **界面上的每个 agent 类型都实现了自检**（`enum AgentType` 里现在是 **20 个**，
  2026-10 第三轮新增 `AGENT_PPOMCTS_CONV`、第四轮新增 `AGENT_MIXED_POOL`
  （后者不是真 agent，而是**对局时**每局抽一个真对手的伪类型 —— 它没有权重、没有实例，
  自检按"没有自检项"处理）—— 这个数是数枚举数出来的，别照抄旧文档；数据源
  `AgentBase::selfCheckReport()`，由
  `ChessBoard::getAgentSelfCheck()` 转发），另外纯搜索的那几支（Alpha-Beta 四档
  / MCTS）还会在面板里跑一次**决策合法性自检**（"这一步返回值在合法集里吗"）—— 它正是
  "agent 返回默认 Step 被误读成无棋可走"那类 bug 的回归指示器。
  刷新时机是"选中 agent / 每手预训练之后 / 启动加载完成"；启动时每个已加载的模型也会
  各打一行 `[selfcheck] <名字>: <表示层摘要>`。面板明确写着"这是表示/口径事实，**不是棋力**"。
  按钮 **"全部模型自检"** 会把**界面上实际提供的 13 个** agent 排在一起 —— 编码/口径的差别
  只有横向对比才看得出来。**[2026-10]** 那 4 个被移出下拉框的 agent（PG / DQN / SAC 还原版
  两支）也不再列在这里：它们不再被启动预加载 ⇒ 没有实例，列出来只会是 4 行"尚未被创建"。
  （类的自检实现一个都没删，`test_sacaz` 仍在断言它们的文本。）
  自检面板第一段现在还会报**实测的隐层激活类型**（读 actor 第 2 层，不回显开关）与
  **实际生效的口径**（clampTarget / huberDelta / 叶子估值 / 动作空间）：上一轮那个
  "激活被换成 TanhNorm<Sigmoid>、棋力掉 26 个点"的回归，面板上原本一个字都看不出来。
* **行为克隆入口**（2026-10，用户口径："行为克隆勾选框改成下拉框选择要克隆的 abagent，
  **与将要对弈的对方 agent 或者人类棋手无关**，训练的时候参考下拉框选择的 abagent 的决策
  进行行为克隆训练"）：A/B 面板上一个**下拉框** `行为克隆训练` —— `关 / Alpha-Beta L1 / L2 /
  L3 / (深度=4)`。**老师由它选，与对手是谁无关**：对手是别的 agent、是 AB 的某一档、
  还是人机里的**人**，都照常克隆；场上只要有一支能做 BC 的 agent（PPO 两支 / SAC 三支）就选得动。
  学生的**每个局面**都由所选那一档 AB 现场搜一手当标签，学生每走一手就更新一次**策略头**。
  读数进下面的自检面板（对局中逐次一行，整场一条摘要），对局期间下拉框锁定，
  只在"训练对局"模式下生效。曲线在 `行为克隆 (BC)` 那个 tab 里（双击可放大）。
  真界面验证见 `tools/verify_bc_ui.ps1`（含"场上没有学生时是灰的"负对照、
  "对手刻意选成非 AB"的正面证据、以及"程序真的被关掉"的复查）；**人机那条路**由
  `probe_hvai_flow` 的 `[E]` 节钉住（真实点击 → AI 应手 → 报告里有样本与更新）。
  见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) §6.5。

* **稀疏 MoE 负载控件**（2026-10，`src/moeloadview.{h,cpp}` 的 `MoeLoadView`，就在自检面板
  上方）：每个专家分到多少流量的柱状图 + `1/E` 参考虚线 + `MaxVio`/有效专家读数，**双击可
  放大**到独立窗口。存在的理由与自检面板同源：**路由坍缩是静默的** —— 前向照跑、loss 照降、
  权重照存，只有把"谁分到多少流量"画出来才能看见（实测同一份代码上训练侧 MaxVio 可以是
  **0.963** 也可以是 **0.006**，而其它任何读数都分不出来）。三个刻意选择：**按前向来源分开**
  （训练批 / 搜索）—— 搜索前向在数量上压倒训练批，只看合计会把"搜索访问到的局面分布"当成
  "训练批的路由分布"；**报 MaxVio + 有效专家而不是 max/min**（后者对"最弱专家是 1.1% 还是
  2.7%"过敏）；**画一根 1/E 的参考线**（负载没有"越大越好"，它的意义完全相对于完美均衡）。
  几个关键数字还写进 `accessibleName`，于是 `tools/verify_moe_load_view.ps1` 能直接断言读数
  而不做像素识别。
  **[2026-10 第二轮]** 控件上方另有一个**无锁**实时读数（"此刻哪个专家在工作"的呼吸高亮，
  默认关）：AI 的整段决策都持着 `m_agentMutex`，所以任何**加锁**的读数在思考中会一直阻塞 ——
  而那恰好是唯一想看它的时刻。做法是 MoE 层在每次前向末尾把路由发布进一个 seqlock 探针，
  GUI 线程按 ~15 Hz 无锁读它（见 `chinesechess/docs/moe_gate_experiment_2026_10.md` §11）。

### 工程

* 程序图标（窗口/任务栏 + exe 文件图标，由脚本生成）
* 载入/保存权重时的沙漏等待窗（复用思考指示器；**快的操作不闪窗**，延迟 300 ms 才显示）
* **启动时加载 9 组权重**（名单 = `src/chessboard_agentfactory.cpp` 的 `kWeightAgents`；**E=8/top-2 那一轮的
  实测**：启动到界面可用 ≈40.0 s，其中 PPO+MCTS **17.6 s**（读 2×529 MB）、SAC+AZ-MoE
  建网 2.9 s + 读 3×146 MB 12.0 s、DQN+AB 建网 1.1 s + 读 267 MB 3.7 s 三组占了大头；
  沙漏全程给反馈）。
  **[2026-10 目标/top-k 第二轮，当前生效]** PPO+MCTS 的 TB 专家按用户口径从 E=8/top-2
  **降回 E=4/top-1**（`rl/ppo.h`）⇒ 它的那一步 **17.6 s → ~9 s**、权重 1,057 MB → 530 MB，
  整体启动时间也回到 ~30 s 那一档。⚠ **存量 `weights/ppomcts_agent.dat_*`（530/527 MB）
  与 `weights/sacaz_moe*` 随之作废**：启动日志里那一组会明确打出
  `参数量不匹配 (文件 N 个元素, 当前网络 M 个) … 拒绝载入` —— 这是守卫在正常工作，
  不是载入坏了。
  ⚠⚠ **代价是"这一档的启动读数暂时量不准"**：载入被拒 ⇒ 那一组**跳过读盘**，启动时间会
  量出一个偏小的假读数（本工程在 E=8 那一轮就踩过一次：第一次量到 26.9 s 就是假的）。
  真实读数必须等这一支**重训并重新存盘**之后再量（`tools/measure_startup.ps1`）。
  **[2026-10 第一轮（已回退）]** 当时从 E=4/top-1 提到 **E=8/top-2**：那一步 9.0 s → **17.6 s**
  （权重 530 MB → **1,057 MB**），整体 **29.5~30.0 s → 40.0 s**
  （`tools/measure_startup.ps1 -Tag ppoE8k2b`）。这两轮合起来说明同一件事：**启动时间里
  PPO+MCTS 那一组基本就是它的权重文件大小**。
  **[2026-10 更早那一轮]** 这里原来还有 PG / DQN / SAC-59e5233 两支，按用户口径从下拉框
  与预加载里一起移除 ⇒ 实测 **40.8 s → 29.5~30.0 s**（省下的大头是还原版那个 TB 专家
  骨干：建网 4.5 s + 读 440 MB 6.3 s）。量法：`tools/measure_startup.ps1`。
  ⚠ 拿旧权重要注意：E/top-k 改动会让**存量权重作废**，那时启动日志里那一组会明确打出
  `参数量不匹配 (文件 N 个元素, 当前网络 M 个) … 拒绝载入` —— 用**新鲜存下**的权重才量得到
  真实读数（第一次量到的 26.9 s 就是"载入被拒、跳过读盘"的假读数）。这条在**每次**切
  E/top-k 时都会重演一次（2026-10 两个方向各一次）。
  每组各记一条 `[weights] <名字>: N ms`，保存也记一条（慢了能一眼看出是哪一组）
* 权重文件格式 v2：**逐比特无损** + 结构指纹 + 每张量 CRC32 + **原子写入**，
  并且**兼容旧的十进制文本格式**

---

## AI Agent

界面上可选的 **16 项**（`主界面 → 对战AI / A方 / B方`；其中 Alpha-Beta 四档是同一套搜索的不同深度，
最后一行的"混合对手池"不是一支网而是**每局抽一个真对手**的伪类型 —— 这个数是数 `kAgents` 数出来的，
别照抄旧文档）：

| Agent | 说明 | 每步预算（本机实测） |
|-------|------|---------------------|
| **Alpha-Beta Pruning** | 经典 α-β + 静态搜索 | 深度 4，约 90 ms |
| **Alpha-Beta L1 / L2 / L3** | **同一套搜索的三档弱等级**（只有深度不同：1 / 2 / 3）。**纯搜索、无权重**：既不训练也不上报训练损失。用途是当**陪练与标尺**——棋力可调、且完全不随训练漂移；与深度 4 那一档一起构成一条棋力阶梯 | 每步 0 / 3 / 34 ms |
| **MCTS** | UCB1 蒙特卡洛树搜索 | 800 次模拟 |
| **混合对手池 (MCTS+AB1-4)** `[2026-10 第四轮]` | **对局侧的"B 方混合 agent"**（用户口径："增加 B 方混合 agent"）：它不是一支网 —— 选中它的那一方**每一局**抽一个真 agent（**MCTS 50% + AB-L1/L2/L3/L4 各 12.5%**，均匀分布采样，**抽中谁就下完这一局**）来下这一局。抽签与**训练侧陪练池是同一个函数**（`RL::MixedPool`，唯一定义在 `src/rl/mixed_opponents.hpp`）⇒ 训练与对局的对手分布不会漂开、同 seed 可复现。**比分按抽中的对手分组**报（报告末尾 `混合对手池: 出场 N 局 (逐对手): MCTS(800): … / AB-L2: …`）—— 总分是"对一堆不同强度对手的混合比分"，不看分组就归因不了（报告里也这么写着）。两边都选池子时**各自独立抽一次**；池子**每场对弈重算**（不是 static 缓存）。⚠ 它**没有权重/实例**：不训练、不上报损失、`saveCurrentAgentModel` 返回 false，自检面板报的是"本场构成 + 抽签口径 + 深度→界面档位映射"。见 `chinesechess/docs/mixed_opponent_training_2026_10.md` §9 | 取决于抽签：MCTS ≈ 1.0 s/手；AB-L1 几乎瞬时、AB-L4 = 深度 4（≈ 90 ms/手） |
| **PPO+MCTS** | AlphaZero 风格：搜索访问分布监督 actor；骨干 = 稀疏 MoE + **序列 Transformer 专家**（`SeqExperts`，每专家 91,731 参数；**[2026-10 第二轮] 位置编码 = 可学 2D**，见 `rlcore/docs/seq_transformer_encoding_eval_2026_10.md`）。之前的两档骨干：TB 专家（E=4 top-1，104.3 M 参数）与更早的 MLP 专家。同时默认开着**无辅助损失偏置均衡**（负载均衡见 §12） | **1600 次模拟**（[2026-10 第二轮] 按用户口径**与 MLP 专家对齐**），约 **5.96 s**（seq 骨干实测 3.71 ms/模拟）；TB 骨干同一预算是 17.6 s |
| **PPO+MCTS (稀疏MoE+MLP专家)** | **同一套实现**，骨干换成 `MlpExpert`（E=8 top-2）：便宜 ~17×/模拟、容量小，于是同样 1600 次模拟只要 0.23~0.39 s（**预算已与上面那一支对齐**，于是"哪个骨干更强"在界面口径下可以回答） | 1600 次模拟，约 0.23~0.39 s |
| **PPO+MCTS (卷积残差)** `[2026-10 第三轮]` | **同一套实现**，骨干换成 **conv2d + ResNet 专家**（`ConvExperts`，E=4 top-1）：把状态当 **19 通道 × 10 行 × 9 列**的棋盘图像（另加 4 个坐标/区域通道），`3×3 卷积 + 4 个残差块 + 1×1 输出投影`。每专家 **44,275** 参数（seq 是 91,731）、actor **819,948**；实测 **0.123 ns/MAC**、**2.51 ms/模拟**（比 seq 便宜 1.48×）⇒ 同样预算能多搜约 48%。**对 MCTS 实测 61.0%（Wilson [51.2, 70.0]，100 局 / 50 个配对开局，本工程目前最高的一支）**，与界面现役 seq+2d 的头对头 60.0%（分出胜负的 22 局 17:5）—— 见 `chinesechess/docs/conv_resnet_agent_2026_10.md` | 1600 次模拟，约 **4.0 s** |
| **PPO+MCTS (seq提特征+摘要适配+MLP专家)** `[2026-10 第五轮]` | **同一套实现**，骨干 = **序列 Transformer 提特征 → 全局摘要适配（`SeqSummaryAdapter`：逐平面均值/最大值 38 维 → 逐平面偏置，FiLM 式广播回每个格子）→ 稀疏 MoE(MLP 专家，E=8 top-2)**。要点：① seq trunk 只做特征提取（token 宽度 `seqTokDim`，默认 64）；② router 与 MLP 专家都吃到"token 特征 + 少量全局摘要"；③ 适配层只有 **741 参数/网**（19×38+19），算力 O(1710)；④ MLP 专家宽度与 trunk token 宽度**解耦**（`--seq-tok` / `--expert`）；⑤ 权重前缀独立 `weights/ppomcts_seqmlp_agent.dat_actor/_critic`。每模拟与 seq 同档（约 3.7-4.0 ms，**估算**），预算同为 1600；**棋力读数尚未测**（先做工具层 A/B，见 `chinesechess/docs/seqmlp_agent_2026_10.md`） | 1600 次模拟，约 **6 s**（估算） |
| **PPO+MCTS (seq+token级MoE)** `[2026-10 第五轮]` | **同一套实现**，骨干 = **序列 Transformer，但每个 block 里共享的 FFN（`D→dff→D`）换成"每个 token 各自 top-k 路由"的 E 个小 FFN**（`rl/token_moe.hpp`，见 `rlcore/docs/token_moe_design.md`）。要点：① 路由粒度是**每格**（90 个 token/局面各自选），而不是每局面选一次；② 用 `g+bias` 选 top-k、`g` 加权输出（`bias` = 无辅助损失均衡，不参与反向）；③ 默认 **E=4 / K=1 / 只换最后一层 block**（算力 ≈ 共享 FFN，参数 ×E），`--token-e/--token-k/--token-blocks=last|all` 可调；④ loss-free 偏置默认开、Switch 辅助损失默认关（`--token-aux`）；⑤ 权重文件带 `#TOKMOE:E:K:D:dff:mask` 自描述标记 + 参数量双守卫 ⇒ 与 seq / seqmlp 互不通用；前缀 `weights/ppomcts_tokmoe_agent.dat_actor/_critic`。`test_token_moe` **98 项检查 0 失败**（top-k 不变量 / 全参数 FD / 均衡两条路 / withGrad=false / 往返与三种结构错配拒绝 / PPO 骨干级梯度可达 / **[9] 批量 GEMM == axpy**（前向 6e-8、反向 5e-8）/ **[10] 路由诊断读数**）。**实测**：BC6k-2d 留出 CE **2.7005** / top-1 **34.39%**（对照 `seq` 骨干同口径 2.4686 / 34.89% ⇒ **略差**）；**对 MCTS-800 基线 62.5%**（20 局配对，[40.9, 80.0]）；**"与 MCTS 对弈"的五档微调 + 深 teacher BC 全部没有超过基线**：旧内核四档 40.0/42.5%（策略被拉平，熵 1.96→3.10），修好内核后 800 模拟的 rl5 门禁**首次通过**（留出 CE 2.6945 / top-1 34.56% / 熵 2.05）但棋力 **25.0%（decisive 退化）**，混搭消融显示 actor 与 critic **双双变差**（40.0% / 47.5%）⇒ **BC 保真度 ≠ 棋力**；depth-4 teacher 的 BC 52.5%（teacher 更强但更难模仿）。结论：在此规模下 BC6k（AB depth 3）仍最优，生产权重保持它；全部读数、根因与命令见 `chinesechess/docs/token_moe_agent_2026_10.md` §6.0；每模拟代价 **2.39 ms vs seq 2.07 ms（1.15×）** —— 一次模拟要跑两遍网络（actor trunk + critic 整网），而 FFN 从"逐 token axpy"换成**按专家 gather + 批量 GEMM** 之后每前向由 1.50× 降到 **0.95×**（权重只读一遍 + 批量乘加吃满 AVX2；改之前每前向 +1.61 → +0.97 → 现在打平），`test_token_moe --bench` 可复现；界面预算按墙钟对齐给到 **1400** 模拟（细节见同文档 §5.3）；**[2026-11] 完整思维链档位默认只对这一支开启** —— PV 抽取 + 定招后复核（`verifyPass`）+ 候选带宽 4 + 决策说明第 ⑤ 节读数（`ChessBoard::setCotEnabled(false)` 即回到逐位不变的基线，运行期即生效；其余四支 PPO 骨干**不受影响**）。**代价**：一次决策 = 175 warm-up + 1400 主搜索 + 350 复核 ≈ **1925 次模拟（+37.5%）**，按 2.39 ms/模拟算术折算是 ≈6 s → 8.3 s（**未单独卡表**）⇒ 要拿它与别的骨干**等预算**比棋力，必须关掉这一档、或把 `PPO_TOKMOE_SIMS` 降到约 1020。细节见 [`chinesechess/docs/agent_optimization_plan_2026_11.md`](chinesechess/docs/agent_optimization_plan_2026_11.md) §4 的 C7 | 1400 次模拟，约 **6 s**（**开思维链档位后**一次决策 ≈ 1925 次 / 约 8.3 s，见上一列） |
| **PPO+MCTS (token级MoE/共享trunk)** `[2026-11 O17]` | **同一套实现 + 同一个 token-MoE 骨干，唯一差别是 actor 与 critic 共用一份 trunk**（新类 `RL::SharedTrunkNet`，`src/rl/shared_trunk.hpp`）：① 骨干**前向一次**同时喂策略头与价值头（搜索叶子估值 `evalLeaf`、训练 `backwardDual`）；② 两份损失（策略的裁剪项 + 价值的 MSE）在骨干上**相加后只反向一次**；③ 优化器对骨干**只更新一次**（分离口径下是两条独立的网各学各的，共享口径下更新两次 = 学习率乘 2）；④ 权重仍是两个文件，但 `_critic` 里**只有价值头**（不再复制一份骨干）。**实测**（`test_shared_trunk`，40 断言 0 失败）：参数量（头小到可忽略时）**0.5054x**、头占主导时"分离−共享 == 恰好一份骨干"精确对账；`evalLeaf` 一次调用 = **1** 次骨干前向（不是 2）；**共享 Tanh 的梯度 == 两条链各自反向的梯度相加**（`1.9e-06`）、两个头的梯度**逐位相同**；权重往返逐位一致、跨口径双向拒绝。**每模拟骨干前向 2 → 1** 由计数器读出（`test_ppomcts` 测试 19）。默认**只对这一支**开完整思维链档位（C1/C2/C3/C6，与 tok-moe 同一口径）。**棋力未测**（这一支与 tok-moe 是不同的模型，"逐位相同"不是判据） | 2000 次模拟（每模拟只跑一次骨干 ⇒ 同墙钟能搜更多；要**等预算**对照就显式传 1400），约 **6~7 s（推算，未卡表）** |
| **PPO+MCTS (seq主干/无路由)** `[2026-10 第五轮 · 对照臂]` | **同一套实现**，骨干 = **单 trunk 序列 Transformer + 共享 FFN**（`Backbone::SeqPlain`，`src/rl/ppo.h`）—— **没有棋盘级、也没有每格路由**。它进界面不是为了"更强"，而是**"路由 vs 不路由"的唯一干净对照**：与上一行 `tok-moe` 的差别只有 FFN（算力相同、参数 1 份 vs E 份），与 `seq` 的差别只有"没有棋盘级 MoE"（参数 ×1 vs 整网 ×4）。actor **727,735** 参数；权重前缀独立 `weights/ppomcts_seqplain_agent.dat_actor/_critic`（与 seq 1,009,772 / tok-moe 802,491 都不同 ⇒ 交叉载入会被结构指纹拒）。界面预算 `PPO_SIMS = 1600`（每模拟 ≈ 2.1 ms，与 seq 同档）。**读数**（`chinesechess/docs/token_moe_agent_2026_10.md` §6.5）：BC6k-2d 留出 CE **2.6826** vs tok-moe 2.6512 ⇒ **路由只值 0.031 nats、却要 4 倍 FFN 参数**；E8/K2（2.7092）与 all-blocks（2.7204）都**更差**；200 局配对头对头 **52.8%**（26-15-159，Wilson [45.8, 59.6]，inconclusive）+ **材料差 95% CI [−0.14, +0.08] ⇒ 材料上分不出差别**；每步耗时是 tok-moe 的 **1.01×**（算力确实相同）。`test_ppo_backbone` [3b] 钉住它的参数量/权重守卫/位置编码口径 | 1600 次模拟，约 **6 s** |
| **DQN+MCTS** | 用 Q 值做叶子估值 + 树搜索 | 200 次迭代 |
| **DQN+MCTS (稀疏MoE+TB专家)** | 同一算法的另一个骨干（独立类 `DQNMCTSMOETbAgent`）：稀疏 MoE + TB 专家、规范视角 1263 维、PUCT + negamax 符号、Double DQN + clampTarget/Huber。权重独立（`weights/dqnmcts_moe_agent_*`） | 40 次模拟，约 175 ms |
| **EVAB** | **学会评估的 Alpha-Beta**：置换表/迭代加深/排序 + 学习到的价值网按 `blend` 混合 | 深度 6 + 800 ms 上限 |
| **SAC+AZ** | **SAC + MCTS + AlphaZero**：最大熵 critic 给 PUCT 搜索估值，α 自动调节；每次真实决策还会**从自己的搜索学一次**（不依赖"探索+预训练"勾选框） | 256 次模拟，约 12 ms |
| **SAC+AZ (稀疏MoE+TB专家)** | 同上，骨干换成**稀疏路由 MoE + TransformerBlock 专家**。**[2026-09 dev-sacmoetb] 结构改成"共享骨干 + 三头"**（一份骨干 + 策略/Q1/Q2 三个头，而不是五张各背一套骨干的网），并且修掉了 TB 专家"请求 15 个头却只跑 3 个"的静默降级 —— 每样本训练代价 1/3.59、每模拟搜索代价 1/5.0、参数量 1/2.50，**π/Q/V 数值逐位不变**。权重文件因此换前缀（`weights/sacaz_shared_agent*`，4 个文件），旧权重载不进来 | 40 次模拟，约 160 ms |
| **SAC+AZ (稀疏MoE+MLP专家)** | 同上，骨干换成 `MlpExpert`（E=8 top-2，独立类 `SACAZMoEMlpAgent`）：2.90 M 参数 / ~2.9 ms/模拟 | 40 次模拟，约 160 ms |
| **DQN+AB** | 把 Alpha-Beta 当 DQN 的 planning head：网络给 AB 排序与叶子值，AB 的展开结果当 TD 目标（一步杀局面 8/8 命中，纯 Q-argmax 是 0/8） | 256 个搜索节点，约 0.8 s |

> **[2026-10 用户口径] 下拉框移除了 4 个 agent：`Policy Gradient` / `Deep Q-Network` /
> `SAC+AZ (59e5233 行为还原版)` / `SAC+AZ (59e5233 还原版, 稀疏MoE+TB专家)`** ——
> 目的是**缩短启动时间**。这四个的**类、权重前缀、bench 与测试全都保留**（`test_sacaz`
> [14] 节、`bench_sacaz_vs_ab --legacy`、`test_grad`、`test_dqnab` 仍在用），只是界面不再
> 提供、启动也不再为它们预热。实测（`tools/measure_startup.ps1`，完整冷启动）：
> **启动到界面可用 40.8 s → 29.5~30.0 s（−11 s）**，其中
> `PG 146 ms + DQN 171 ms + 还原版(MLP) 43 ms + 还原版(MoE) 建网 4499 ms + 读 3×146 MB 6300 ms`
> —— 也就是说**省下的大头是还原版那个 TB 专家骨干**（5 个 TB 专家网络 + 440 MB 权重）。
> 还在预加载的是 9 组（PPO+MCTS 9.0 s / SAC+AZ-MoE 15.0 s / DQN+AB 4.8 s 三组占了大头）。
> 代价：界面上再也选不到"当前口径 vs 59e5233 口径"的直接对弈，只能走 bench；那 4 个 agent
> 也不再出现在"全部模型自检"的横向对照里（它们没有实例，列出来只会是 4 行"尚未被创建"）。

> **"只换骨干"的三个配对**（PPO+MCTS 的 MLP/TB 专家、SAC+AZ 的 MLP/TB 专家、
> SAC+AZ-59e5233 的 MLP/TB 专家）刻意共用同一个类与同一份搜索/训练/自检代码，构造时传
> 不同的骨干枚举 —— 界面上并列，就是为了能直接对弈比较，而不是维护两份会漂移的实现。
> 它们的权重文件、agent 名、参数量都不同；PPO 那对**交叉载入会被结构指纹当场拒绝**
> （`test_match` [2.14] 钉住）。
> ⚠ **[2026-10] 第三个配对（59e5233 的两支）已从下拉框移除**（省启动时间）：那个类与两种
> 骨干都还在，`test_sacaz` [14] 节与 `bench_sacaz_vs_ab --legacy` 仍在跑，只是界面上选不到。
>
> **SAC 的两支与上面相反**：SAC+AZ 与 SAC+AZ (59e5233 行为还原版) 是**两份独立实现 +
> 两个互不继承的 C++ 类**（`SACAZAgent` 与 `SACAZLegacyAgent`，后者自带一份 SAC 实现，
> 目的是让前者的默认值/实现改动渗不进还原版），差别在口径。两者的**参数结构完全相同**
> ⇒ 结构指纹**挡不住**串权重，所以隔离只能靠 ① 不同的类、② 不同的文件名
> （`weights/sacaz_agent*` vs `weights/sacaz_old_agent*`；还原版的 TB 专家骨干那一支是
> `weights/sacaz_old_moe_agent*`；**[2026-09 dev-sacmoetb]** 改成共享骨干口径的
> SAC+AZ-MoE 是 `weights/sacaz_shared_agent*` —— 它写 **4** 个文件
> `_trunk/_actorhead/_q1head/_q2head`，与前面几支的 3 文件格式**语义都不同**，
> 所以必须独立前缀，旧权重也载不进这一支），并由 `test_match` [2.11]（文件名清单不同）与
> `test_sacaz` [14]（口径、以及"那一批开关连成员都没有"的探针）钉住。口径差异的完整表在
> `src/sacazlegacyagent.h`，排查记录在 `chinesechess/docs/sac_regression_2026_09.md`。

所有可在线训练的 agent 都遵循同一条决策流程（仿 snakeAI）：**先探索环境 + 预训练一次，
再基于当前局面决策**（`AgentBase::exploreAndTrain()` + `src/agentrollout.hpp`）。探索全程
用 `moveForward/moveBack` 试走并原样回退，对真棋局零副作用（`test_pretrain` 钉住）。

> **"混合对手池"怎么用（2026-10 第四轮）**：把 `B方` 选成"混合对手池 (MCTS+AB1-4)"（`A方`
> 保持要评估的那一支）→ 开始对弈。**每一局**会重新抽一个对手（MCTS 50% + AB-L1..L4 各 12.5%），
> 抽中谁就由谁下完这一局；报告末尾多出一段 `混合对手池: 出场 N 局 (逐对手): …`，把那 N 局
> **按对手分开**给出 胜/负/和 —— 请按那一行看结论，整场那一行总分是**混合比分**。
> 两边都选池子也可以（各自独立抽签，逐对手名字带 `A 方:` / `B 方:` 前缀）。
> 常用的验证命令：`repro_concurrency 6 4 19`（池子当 A 方 vs Alpha-Beta）、
> `repro_concurrency 1 4 19 19`（两边都是池子）；秒级断言 `test_mixed_opponents`（44 条）。

---

## Agent 战绩（实测阶梯）

> ⚠ 上面「AI Agent」表里的**对局读数**是 2026-10 / 2026-11 的（多数在 2026-12 那轮修正**之前**测的，例如
> conv 支的 "61.0%"、tok-moe 的 "62.5%"、seq-plain 的 "52.8%"）；**当前口径的读数以本节的阶梯为准**，
> 完整逐条（含命令 / 种子 / 局数 / CI / 配对检验）见 `chinesechess/docs/agent_strength_fixes_2026_12.md`
> （问题表 + 无效方向 + 遗留问题）、`chinesechess/docs/agent_strength_eval_2026_12.md` §9–§13（原始读数）与
> `chinesechess/docs/tjong_style_training_2026_12.md` §12（2026-12-20/21 的后续读数）。

### 1. 对 **MCTS-800**（等时 1056 ms/步）

2026-12 那轮把叶子估值里"手工评估"的**量纲**（`leafHandK` 400→2.0）、**探索常数**（`c_puct` 1.414→0.7）、
**评估内容**（叶子改用 `evaluatePositional()`：多 将安全/空间/机动性/士象）三处**默认值**修对之后
（**没有训练、没有加参数、没有动网络**）：

| 阶段 | 对 mcts-800 等时 |
|---|---|
| 修之前 | **41.7%** [28.8, 55.7]（2 胜 10 负 36 和、材料 −1.03） |
| 修量纲（K=2.0） | **87.5%** [64.0, 96.5]（12 胜 0 负 4 和、材料 +2.4、Elo +338） |
| + 重扫 `c_puct`（0.7） | **93.8%** [71.7, 98.9]（14 胜 0 负 2 和、材料 +2.6、Elo +470、配对 t=+10.69） |
| + 叶子加局面项 | **96.9%** [75.9, 99.7]（15 胜 0 负 1 和、材料 +2.1、Elo +597、t=+15.00） |

七支 PPO 变体（seq / seq-mlp / seq-plain / mlp-cot / mlp-kill / tok-moe / tok-moe-kill）**并账 48 局
46 胜 0 负 2 和 = 97.9%**（逐支 87.5–100%）；新增的 `AGENT_PPOMCTS_CONV_MOE_COT` 等时 8 局 8-0-0。
⚠ 这一档**在 `b=1.0` 口径下已饱和**（40/40）—— 再拿 mcts-800 当判据分辨不出差别，判据要换成下面的 AB 阶梯。

### 2. **AB 阶梯**（生产口径，1600 模拟 / `b=1.0` / `cot=2`；每档 120 局、同 60 个配对开局、`seed=20261220`）

`weights/ppomcts_mlp_agent.dat`（未训练，作为"base"）：

| 对手 | 得分率 | 95% Wilson | 配对 t | 材料差 | A / B 每步墙钟 |
|---|---|---|---|---|---|
| ab-1（深度 1） | **87.5%** | [80.4, 92.3] | **+18.61** | +0.30 | 105 / 3 ms |
| ab-2（深度 2） | **71.2%** | [62.6, 78.6] | **+6.34** | −0.20 | 108 / 8 ms |
| ab-3（深度 3） | **34.2%** | [26.3, 43.0] | **−5.13** | −0.72 | 108 / 47 ms |
| ab-4（深度 4） | **11.7%** | [7.1, 18.6] | **−15.90** | −1.19 | 105 / **121 ms** |

⇒ **墙落在 depth 2 → 3 之间**；⚠ 注意 ab-4 那一行：**它每步墙钟（121 ms）与本 agent（105 ms）几乎相同，
却赢 88%** ⇒ 差距**不是**预算不足，而是**搜索结构**（浅层 α-β + 剪枝 + 静态搜索 vs AZ 式模拟）。
⚠ 旧文档里"对 AB depth-2 只有 0–2.5%"是 **sims=64/400** 的低预算读数，已作废（`rlcore` 台账 P12 已改）。

### 3. conv 支（300 局/臂，2026-12-20）

| 臂 | 对 ab-3 | 配对 t |
|---|---|---|
| `_t41_conv_attn`（BC 从零 + 空间注意力开） | **37.2%** [31.9, 42.8] | −6.85 |
| `_t41_conv_noattn`（BC 从零 + 注意力关） | **39.3%** [34.0, 45.0] | −5.30 |

⇒ 两支都**决定性负于 ab-3**（v1 的 120 局读数 41.2 / 40.0% 与本次同档，没有回退）；
**"空间注意力有没有用"：按开局配对 `attn − noattn` = −2.2pp（t=−0.83，不显著）⇒ 没有收益证据**。
（per-agent 开关在 `c08a4f6` 落地，两臂可在同一进程里一开一关。）

### 4. 训练侧的读数（2026-12-20/21，对 ab-3，120 局/臂、同一批配对开局）

| 配置 | 先验一致率（vs ab-4） | ρ(V, 搜索 Q) | 对 ab-3 | 按开局配对 vs base |
|---|---|---|---|---|
| base（不训练） | 8.0% | 0.511 | 34.2% | — |
| 300 局自对弈，**旧叶子口径**（`legacy`：b=0 + c_puct 1.414） | **1.0%** | — | **23.8%** | −0.208，**t=−2.66** |
| 300 局，**`--leaf-protocol=prod`**（400 模拟标签） | **22.5%** | 0.097 | **43.3%** | +0.183，t=+2.16 |
| 同上但 `--moves=200`（训练局不再 60 手截断） | 24.0% | **0.584** | 37.9% | +0.075，t=+0.85 |
| 同上但 `--sims=1600`（标签与评测同预算） | 22.0% | 0.213 | **47.5%** [38.8, 56.4] | **+0.267，t=+3.13** |

- **5 个 prod 口径训练臂并账**（400×2 种子、800、1600×2 种子）：配对 vs base 均值 **+0.175 分/对
  ≈ +8.7pp、合并 t=4.72** ⇒ **"训练侧的叶子口径从来没跟上界面"是"训练毁先验"的直接原因**
  （`train_ppo` 直接构造 agent 时写死 `c_puct=1.414` 且用类默认 `b=0`）。
- 最佳臂对 **ab-4** 也从 11.7% 抬到 **17.9%**（配对 +0.125、t=+1.54，方向一致、未过线）。
- ⚠ **种子噪声 ≥ 想要的差别**：同一配置换种子点估计差 6.7pp（47.5% vs 40.8%）⇒ 单臂只能当方向。
- ⚠ **两个"看起来像棋力"的量都不算棋力**：先验一致率对训练 sims 这条轴**完全不敏感**
  （400/800/1600 三档都是 22%），ρ(V,Q) 也不单调（0.097 / 0.716 / 0.213）——结论只能用对局。
- ⚠ **AWR 阶段**（即使换上一个 ρ=0.584 的像样 critic）仍是**中性**（+0.042、t=+0.51）；
  **叶子静态搜索（quiescence）9 个配置全部决定性变差**（34.2% → 10.8…30.4%；另有一个混杂臂
  `--hand-pos=0` 7.9% 不计）⇒ 都已判 No-Go。

### 5. 判据与口径（照这几条读上面的数，否则会读歪）

1. **等时 vs 固定模拟**是两套口径：`--timebox-a/b=MS` 管"同一份时间谁更强"（不可逐位复现），
   `--sims` 管可复现对拍。上面 §2–§4 都是**固定模拟**（两侧同预算）。
2. **同轮、同二进制、同 `--seed`** 才能比：跨批比较在这里不可靠（CI 大面积重叠会把平局打破读成剂量反应）。
3. **有配对就看配对 t**（`--paired-openings` + `--games-csv`）：`|t|>2.04` 才够 0.05；
   池化 Wilson 在配对设计下分辨力差一截，**24 / 40 局的"变强"历史上都翻转过**（75% → 63.7% → 52.1%）。
4. **和棋会吃掉分辨力**：和棋多时**材料差 CI** 往往比得分率更能分辨。
5. 复跑命令见 `chinesechess/docs/agent_strength_fixes_2026_12.md` §9（含 7 条 2026-12-20/21 新增的命令）；
   conv 300 局有脚本 `chinesechess/tools/arena_r16_conv300_2026_12_20.ps1`。

---

## 强化学习内核 `RL_CORE`

`src/rl/` 是纯 C++（**不依赖 Qt**），编译成一个静态库 `RL_CORE`，界面与测试共用。

* **张量 + 自动拼装的反向传播**：`Tensor`、`Net`、`Layer<Fn>`、`LayerNorm`、`MHA`、
  `TransformerBlock`、经典 RL 算法（DQN / DPG / PPO / SAC / BCQ / DDPG / …）
* **SIMD 加速**（`simd_ops.hpp` 分派：标量 / SSE2 / AVX2，内核取自 N-spirits）：
  `Tensor::MM::ikkj` 13.274 → **0.053 ms**（250×）、GEMV 1.059 → **0.099 ns/MAC**（10.7×）、
  归约 8.2×。**反向的 GEMV 没有 SIMD**（0.991 ns/MAC，比前向慢 9.7×）—— 这是训练步的
  真正瓶颈，见 `chinesechess/docs/issues_review.md` C8
* **稀疏路由 MoE**（`sparse_moe.hpp`，本工程自己实现）：上游 `moe.hpp` 的 `forward` 是
  **稠密**的（16 个专家全算），在 d=1260 上不可用；稀疏版只算门控选中的 top-k 个。
  同样 28.7 M 参数下实测 **42.0 → 10.4 ms/模拟（4.1×）**，并配负载均衡辅助损失防坍缩
* **权重文件 v2**：无损（base64 + CRC32）、结构指纹、原子写入、旧格式兼容。
  实测往返**逐比特相同**、体积 **1.78×**、坏文件一律拒绝且不改动网络

---

## 测试与验证

### `ctest`（以 `ctest -N` 的实测数为准：**32 个注册套件 = 27 个默认 + 5 个 `slow`**）

```bat
ctest --output-on-failure
ctest -N                      :: 只列清单: 本仓库的套件数是**实测**出来的, 不靠这份表格记账
ctest -LE slow                :: 默认套件 (= 排除 slow), 与裸 ctest 跑的是同一批
ctest -L slow                 :: 5 个重型套件 (分钟级, [2026-11 O23] 起注册但默认不跑)
```

> **[2026-11 O23] 5 个重型套件进了 ctest, 但默认不跑。**
> `test_pg` / `test_dqn` / `test_ppomcts` / `test_dqnmcts` / `test_evab` 原来**完全不注册**
> （理由成立：它们跑几分钟，进默认套件只会产生一堆看起来像失败的 Timeout）。
> 但完全不注册还有相反的代价 —— "改完记得手跑那 4 个"只存在于文档里，那就等于没做。
> 现在它们带 `EXCLUDE_FROM_ALL` + `LABELS slow`：**裸 `ctest` 一个都不跑**（默认套件
> 仍是 27 条），而 `ctest -L slow` / `ctest -R test_ppomcts` 能直接点到，`ctest -N` 里也看得见。
> TIMEOUT 按实测给（`test_ppomcts` 带 seq/TB 专家后约 1500 s ⇒ 2700）。
>
> **[2026-11 O19] 新增 `bench_uci_anchor_selftest`（0.02 s）进默认套件**：
> 它钉的是 UCI 坐标换算（**全部 8100 个 (起点,终点) 组合往返**）、`bestmove` 的三种形态
> 与开局集可复现 —— 这三条一旦漂，外部引擎的对局读数会静默变成垃圾。

| 套件 | 盯什么 |
|------|--------|
| `test_ab` | Alpha-Beta 搜索正确性与基准 |
| `test_mcts` | MCTS 四阶段 + 树规模（较慢，约 4 分钟） |
| `test_rules` | 棋规回归：走法数 / 应将 / 自杀 / 照面 / 将杀 / 重复 / 限着 + **`Chess::Result` 与 `Stone::Color` 的枚举换算**（两者数值撞号，手写比较会把红胜记成黑胜） |
| `test_diag` | **诊断指标的解析验证**（68 断言，秒级）：熵 / CE / KL / explained variance / 变异系数 / 校准分桶 / `qForParent` 的符号 / CSV 列数与表头一致 / `rootDiag` 的不变量（**根访问数之和 == 模拟次数**）/ **搜索能不能看见一步杀** |
| `test_pretrain` | **探索不得改动真棋局**（逐字段比对） |
| `test_match` | arena 统计（交换先后手 / 比分归属 / 判和 / 中止）+ 每个 agent 的**训练损失上报** + **即时奖励符号约定** + **每手奖励进度与局末奖励同账** + **曲线"换一批线"不残留空线** + **必输局面仍返回合法走法** + 界面每个 agent 类型的自检（枚举里 19 个）+**两支 SAC 的权重文件名必须不同**（[2.11]）+ 五条后台训练支路（含 59e5233 版 SAC 的派生类 clone）+ **自动保存 × 后台训练并发**（[2.15]/[2.16]） |
| `test_grad` | **有限差分核对 SIMD 之后的解析梯度** + MM 内核"累加 vs 覆盖"语义探针 |
| `test_weights` | 权重格式：逐比特往返 / 坏文件拒绝 / 失败不改动网络 / 老格式兼容 |
| `test_gpu` | **可选 GPU 后端**（`CHESS_ENABLE_OPENCL=ON`）的等价性与速率：gemv / 批量 GEMM / **权重梯度（kikj）** / **输入梯度（dX）** 对 double 参考（容差 2e-3）与 CPU(simdops) 成对读数；**无 GPU 型 OpenCL 设备时跳过（exit 0）** |
| `test_sparse_moe` | 稀疏不变量 / 与上游 `MOE` 的等价性 / 反向有限差分 / 辅助损失 / `MOE` 的**专家模板参数**（默认 TB 保兼容、`MlpExpert`、`Layer<Fn>`）与 `copyTo` 是否真的复制专家 / **[11] 实时路由探针**（逐次核对、MLP 门控那一支、热度按时间衰减、**多线程读不撕裂**） |
| `test_scaledconcat` | `ScaledConcat` 的结构不变量：**旧实现的门控上界 e¹ 与新实现的选择性**（有效路数）、门控与特征**逐位解耦**、参数与**输入梯度三条通路**的有限差分、三种专家模板参数、保维残差 / 存取往返 |
| `test_sacaz` | 掩码 softmax 雅可比 / 走法合法性 / 软价值 α 恒等式 / 四种骨干 |
| `test_sac` | SAC 的学习机制（多 epoch 的梯度成比例、优化器只调一次、`resetMoeBatchStats` 真的划出批边界，带正对照） |
| `test_dqnab` | DQN+AB（AB 当 planning head）的口径：标签来源、TD 目标、一步杀命中率 |
| `test_dqnmcts_moe` | DQN+MCTS（稀疏 MoE + TB 专家）独立类的结构/口径（与 `AGENT_DQNMCTS` 不共享权重前缀） |
| **`test_bc`** | **行为克隆的口径与承诺**（**167 断言**，实测 2.2 s）：解析梯度两条独立路径一致 + 中心差分 / **非法列梯度恰好为 0** / 单局面过拟合 P(老师)→1 / **BC 不碰 critic**（权重文件字节摘要：PPO critic、SAC q1/q2、共享口径的 Q 头各自钉住）/ 权重往返逐位相同 / **目标落空的负对照**（老师着法不在合法集 → 丢弃 + 计数，而不是产出一条没有信息却会改权重的样本）/ 两个口径的**归一化差别**（合法列 Σ=1 vs 全量 Z≈0.006）/ SAC-MoE-MLP 冒烟 / **[9] 软目标（多深度一致）**：`Σp == 1`、每项都是合法着法、同着法合并、深度 1 退化成 one-hot（`H(t)=0`）、未归一权重被强制归一、**一个候选不合法 ⇒ 整条样本作废**、单老师重载 == 单候选多老师重载、`CE == H(t) + KL(t‖π)` 的手算对照。见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) |
| **`test_ppo_backbone`** | PPO 骨干的结构与读数（**79 断言**，秒级）：骨干枚举的解析/短名（含 **[3b] `seq-plain` 对照臂**：参数量 == 1 个序列专家 + 两个头、与 seq/tok-moe 两两不同 ⇒ 权重互不通用、1d→2d 的参数量差 == (90−19)×64）、TB 专家的**头数口径**（请求 == 实用，改动前"请求 16 / 实用 15"任何读数都不变）、参数构成三分法、`clipGrad` 的真实语义、**[6] 序列专家位置编码的 Net 级权重往返**（1d/2d/rope + 坏标记仍被拒 + 模式不匹配响亮失败） |
| **`test_transformer`** | **真正的 Transformer 专家**（**89 断言**）：21 组有限差分、关位置嵌入 ⇒ 置换等变、常量 token ⇒ 输出逐位相同、旧 `MultiHeadAttention` 的反向（double 参考 + 中心差分，仓库此前**零覆盖**）、`SeqLayerNorm` 抽类后的单独验证、位置编码三模式（含 `[6f]` 往返**值**比对）、dropout、未接线死代码的守卫。见 [`rlcore/docs/seq_transformer_design.md`](rlcore/docs/seq_transformer_design.md) |
| **`test_mixed_opponents`** `[2026-10 第四轮]` | **混合对手池**（训练侧陪练 + **对局侧 B 方混合 agent**，**44 断言**，秒级）：MCTS 50% + AB-L1..L4 各 12.5% 的池子构成与权重和为 1；**200 局的采样直方图**落在二项分布 5σ 内（"均匀分布采样"的直接证据）；每局换先手；**对手的手不进学习方的样本**（`maxMoves=1` 时 20 局里"对手 10 手 / 学习方 10 手"对账）；默认关 = 纯自对弈；参数越界被纠正而不是静默换分布；**[7] 对局侧与训练侧共用的采样件**（200000 次直方图 + 空池回退 + **深度→界面档位表**：`AGENT_AB_L1 + (深度-1)` 曾把"AB-L4"映射到枚举 16 = SAC+AZ-MoE）。见 [`chinesechess/docs/mixed_opponent_training_2026_10.md`](chinesechess/docs/mixed_opponent_training_2026_10.md) || **`test_conv_resnet`** `[2026-10 第三轮]` | **conv2d + ResNet 专家**（**32 断言**，秒级）：19×10×9 图像口径/参数量（44,275 每专家）/前向 MAC、**7 组解析梯度 == 中心差分**（conv1 / 残差块 / 最后一个块 / head / 输入梯度 —— ResNet 两条反向路与 Tanh 导数写错都**不报错**）、im2col/col2im 自洽（patch 顺序、padding、散加语义）、坐标通道开关会改变参数量 ⇒ 权重不通用、专家级 + **Net 级**往返逐位一致、跨骨干载入被拒。见 [`chinesechess/docs/conv_resnet_agent_2026_10.md`](chinesechess/docs/conv_resnet_agent_2026_10.md) |
| **`test_match [2.7c] 实验3`** | ⚠ **当前是红的，且是既有问题**（`git worktree` 出来的干净 HEAD 复现同样失败）：它要求"只换对手 ⇒ 第一次训练损失相同"，而**回放池不在快照/还原范围内**（`RL::PPO::load` 不碰 `replay`）⇒ 第二场抽到的 batch 天然不同；训练对局模式下后台训练线程还会在对弈期间同步权重。时间线与两条候选机制见 [`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) 的"零之二点三十三"。另外整场 `test_match` 在 2700 s 预算下**超时**（既有记录，属预算过期）。**[2026-10 第三轮 复核]**：把改动全部 `git stash`、重建 HEAD 后仍是**同样 3 条**失败（改动无关）；另有 `[2.22] 对弈期间不落盘模型权重` 一条**对时序敏感**（窗口内出现"开始于对弈之前的保存"就会红，实测抓到的是 `_temp_train.dat` 的 `.tmp → 改名` 横跨 8 秒窗口）—— 已给这条断言加了"红时印出两个快照"的诊断，定位过程见 [`rlcore/docs/seq_transformer_encoding_eval_2026_10.md`](rlcore/docs/seq_transformer_encoding_eval_2026_10.md) §7.1 |
| **`probe_hvai_flow`** | **人机对弈状态机**（走**真实点击路径** `mousePressEvent`）：一局**由 AI 的落子结束**之后按"开局"，红方再走第一步，黑方必须应手；换对战 agent 之后同理；外加沙漏那一行显示的 agent 名。**进 ctest**（约 5–12 s） |
| **`repro_concurrency`** | **"对弈 × 后台训练"并发的最小复现**（对弈跑在独立线程 + 每手刷自检 + 后台训练 + 结束后保存；**故意不进 ctest**）。用法 `repro_concurrency.exe [轮数] [每局手数] [agent枚举值]` |

`test_ppomcts`（盯 PPO+MCTS 的策略目标 / 回放池 / 镜像增广 / 稀疏策略头 / 置换表 /
**PUCT 的 Q 符号** / **`loadModel` 必须报告真实结果** / **根噪声与出招温度**）是一个**构建目标
但不在 ctest 清单里** —— 它在 TB 骨干下约 20 分钟，属于"刻意不进 ctest"的那一类
（`ctest -N` 输出里没有它；需要时 `ctest -R test_ppomcts` 也跑不到，得直接跑 exe）。

另外有 **`bench_moe`**（骨干 A/B/C/D 等时间对弈基准）**故意不进 ctest** —— 它跑真实对局、
依赖随机开局，放进去只是偶发失败：

```bat
chinesechess\build\...\bench_moe.exe --games=4 --plies=30 --budget=60 --pretrain=3
```

**`bench_gate_moe`** 是 MoE **门控变体**的受控实验（同样**不进 ctest** —— 它打印读数与判定，
不是通过/失败，且带多种子）。三段：`[1]` 四条门控路径的解析梯度对有限差分；`[2]` 两个
**可证伪**的合成任务（线性可分 vs XOR 型区域）；`[3]` 真实棋局状态（1710 维真实编码）上的
路由偏斜与**均衡可达性**。完整结论见
[`chinesechess/docs/moe_gate_experiment_2026_10.md`](chinesechess/docs/moe_gate_experiment_2026_10.md)：

```bat
chinesechess\build\...\bench_gate_moe.exe --quick                                  :: 冒烟 (~14 s)
chinesechess\build\...\bench_gate_moe.exe --seeds=8 --steps=2000 --states=1200     :: 正式读数
```

**`bench_ppo_moe_balance`** 是同一个问题的**生产链路**版本（**不进 ctest** —— 跑真自对弈
与真训练，分钟级，打印读数与判定而不是通过/失败）。与 `bench_gate_moe` 的分工：那一份
刻意绕开 MCTS/训练、量"路由机制"（便宜）；这一份跑真 `trainSelfPlay` + 真
`learnFromReplay`，量"**PPO 这条骨干的专家负载到底平不平**"。七个臂 = 线性/MLP 门控 ×
（两条均衡路都关 / 只开辅助损失 / 辅助损失开到 10 / 辅助损失+无辅助损失偏置），
每臂重建 agent、同 seed、同优化器步数，读数按**批边界**拆成训练侧/推理侧。

```bat
chinesechess\build\...\bench_ppo_moe_balance.exe --quick                                   :: 冒烟
chinesechess\build\...\bench_ppo_moe_balance.exe --games=20 --batches=200 --seed=20240901  :: 正式读数
chinesechess\build\...\bench_ppo_moe_balance.exe --backbone=tb --only=aux,lossfree         :: 界面现役配置
```

结论（两种子，20 局 × 30 手，200 次批学习）：**MLP 门控单独用会让负载更偏**
（训练侧 MaxVio 0.364/0.516，是线性对照 0.183/0.186 的 2~3 倍），而**配上无辅助损失
偏置均衡后回到 0.059/0.072（改善 5~7 倍）**；偏置臂在两个种子上都优于现状默认
（0.041/0.046 vs 0.050/0.073）。**本工具不测棋力**，只回答"负载平不平"。
见 [`chinesechess/docs/moe_gate_experiment_2026_10.md`](chinesechess/docs/moe_gate_experiment_2026_10.md) §12。

**`bench_ppo_backbone_tb`** 量的是**骨干本身的代价**（**不进 ctest**，分钟级）——
`src/rl/ppo.h` 的 `PPO_MOE_EXPERTS` / `PPO_MOE_TOPK` 是**编译期常量**，改它们的价格只能
实测，而两种骨干（TB / MLP 专家）在同一个二进制里都能建（`RL::PPO::Backbone` 是运行时
参数），所以一次跑完就能对比。四件事：**参数量 / ms 模拟 + 界面预算下的一步耗时 / 峰值
工作集（由 `tools/measure_peak_working_set.ps1` 按 PID 采样）/ 训练侧负载 MaxVio**。

```bat
cmake --build <build> --target bench_ppo_backbone_tb
<build>\bench_ppo_backbone_tb.exe --quick
:: 峰值内存必须走外部采样器 (windows.h 的 PLANES 宏会撞 agent 的成员名, 见 §13.6)
powershell -ExecutionPolicy Bypass -File tools\measure_peak_working_set.ps1 ^
  -Exe chinesechess\build\...\bench_ppo_backbone_tb.exe -Args "--games=1 --plies=8 --ui-sims=400 --backbone=tb" ^
  -LogFile build\mem_ppo_tb.txt
```

**[2026-10 第一轮，已回退] TB 专家 E=4/top-1 → E=8/top-2 的实测代价**：参数量 76 M →
**207.8 M**、**20.1 ms/模拟**（400 模拟 = **7.99 s/步**）、峰值工作集 **3,301 MB**、
权重 530 MB → **1,057 MB**、界面冷启动 29.5~30.0 s → **40.0 s**。
同一副骨干上的负载 A/B（`train_ppo --lossfree-bias=0|1`，8 局 × 12 手 × 12 模拟）：
训练侧 MaxVio **0.900 → 0.120**。**棋力没有结论**（本工具不测棋力）。见同一份文档 **§13**。

**[2026-10 第二轮，当前生效] 用户口径"TB 专家降为 4、top-k 变为 1"：8/2 → 4/1。**
上面那一整段代价**原路退回**，而且是**当天重新量的**（同一副工具、同一台机器）：

| 读数 | E=8/top-2（上一轮） | **E=4/top-1（现在）** | 比值 |
|---|---:|---:|---:|
| PPO actor+critic 参数 | 207.8 M | **104.3 M** | 1.99× |
| 每模拟 | 20.1 ms | **11.02 ms** | 1.82× |
| 400 模拟 / 步 | 7.99 s | **4.31 s** | 1.85× |
| 峰值工作集 | 3,301 MB | **1,608 MB** | 2.05× |
| SAC 支 `test_sacaz` 整轮 | 324.9 s | **162.9 s** | 1.99× |

而 `PPO_SIMS` 当时**仍是 400**（用户口径"保持 400，恢复到历史配对"）⇒ 每步墙钟减半而
**搜索深度一点没减**（模拟次数是本工程唯一测出过棋力的杠杆，所以省下来的算力刻意**不**换别的）。
（**后来变了**：界面骨干换成 seq 专家之后，[2026-10 第二轮] 按用户口径把 `PPO_SIMS`
提到 **1600** 与 MLP 专家对齐 —— 那时 TB 骨干已经不在这条路径上了，见本文档上面
"界面 AGENT_PPOMCTS" 那两条 2026-10-11 的注记。）
同一改动也落在 SAC 那一支（`SACAZMoETbAgent::MOE_TB_EXPERTS/TOPK`）。
⚠ **两支的存量权重全部作废**（PPO `weights/ppomcts_agent.dat_*`、SAC `weights/sacaz_moe*`），
必须从随机初始化重训 —— 参数量守卫会明确拒绝旧文件，不会静默错读。
量法：`bench_ppo_backbone_tb --games=1 --plies=8 --calib-sims=8 --ui-sims=400 --learn-steps=2
--backbone=tb` + `tools/measure_peak_working_set.ps1`；SAC 那一行就是 `ctest -R test_sacaz`。

**`bench_ppo_vs_ab`** 是 PPO+MCTS 对 Alpha-Beta 的**静默**（无界面、不弹窗、不写权重）
对弈基准，同样是手动跑的：交换先后手、随机开局、可选**等时间**（`--budget` 先标定
ms/模拟再反推每步模拟次数）。**不进 ctest** 的理由同上，而且默认双方是随机初始权重，
几局之内翻转结论是常事。

```bat
chinesechess\build\...\bench_ppo_vs_ab.exe --games=20 --plies=120 --budget=106     # 等时间
chinesechess\build\...\bench_ppo_vs_ab.exe --games=6 --sims=80 --depth=4           # 固定预算
chinesechess\build\...\bench_ppo_vs_ab.exe --load=weights/ppomcts_seq_agent.dat    # 用 GUI 存下的权重
```

> **[2026-10-11] 界面 `AGENT_PPOMCTS` 的骨干换成序列 Transformer 专家**（用户口径：
> "PPO agent 的 TB 专家默认使用 seq transformer"）⇒ 界面这一支的权重前缀从
> `weights/ppomcts_agent.dat` 改成 **`weights/ppomcts_seq_agent.dat`**（上面那条命令要跟着改）。
> 旧前缀（TB 结构，279 MB × 2）留在盘上但界面不再读取；结构指纹不同，硬载会被明确拒绝。
>
> **[2026-10-11 第二轮] 界面 `AGENT_PPOMCTS` 改用 2D 位置编码 + 模拟次数与 MLP 专家对齐**
> （用户口径："chess程序使用2d编码，模拟次数与mlp专家对齐"）：
> * `PPOMCTS_POS_MODE = "2d"`（可学 10 行 + 9 列；`src/chessboard_agentprofile.cpp` 一处常量 +
>   `makePpomctsAgent` 唯一构造入口 ⇒ 7 个构造点不会漏设）；
> * `PPO_SIMS = PPO_MLP_SIMS = 1600`（原来 400，那是 TB 骨干时代的预算）；
>   实测每手 **1.49 s → 5.96 s**（seq 骨干 3.71 ms/模拟 ×1600）；
> * 选 2d 的依据（**不是**"它更强"——棋力上三者打平）：100 局 / 50 个配对开局下
>   1d 57.5% / **2d 57.0%** / rope 53.0% 对 MCTS，头对头 6 场全 inconclusive；
>   而 2d 的**行为克隆留出 CE 两种数据量下都最好**（2.5188 / 2.4750）、过拟合最轻
>   （train/留出差 0.388 vs 1d 0.497）、位置参数 1,216（1d 5,760）。实测与理论见
>   `rlcore/docs/seq_transformer_encoding_eval_2026_10.md`。
> * ⚠ 位置编码是权重自描述的一部分（`POS2D` 标记 + 参数量），换模式后**必须重训**：
>   `train_bc --agent=ppo-seq --pos=2d …` 或 `train_ppo --backbone=seq --pos=2d …`。
>   实测盘上当时没有 seq 存量权重，所以这次切换没有作废任何模型。
> 落地与实测见 `chinesechess/docs/agents_design.md` 的"两种骨干"一节。

实测（2026-09，未训练的随机权重，20 局等时间）：**PPO+MCTS 0 胜 / Alpha-Beta 20 胜，
全部被将死，平均 36 手**；双方耗时 139 vs 143 ms/步。加 20 局自对弈热身仍是 0 胜
（局均手数反而更短）。这与「已知限制」第 1 条一致 —— **它量的是链路的下限，不是棋力**。

**`bench_ppo_mt`** 量的是**多线程分身训练的吞吐**（不是棋力）：串行基线、worker 数扫描、
以及"每线程每模拟成本"。同样**不进 ctest**（跑真实自对弈、依赖线程调度，耗时以分钟计）。

```bat
chinesechess\build\...\bench_ppo_mt.exe --games=12 --sweep=1,2,3,4,6 --sims=80 --repeat=2
chinesechess\build\...\bench_ppo_mt.exe --games=6  --sweep=1,2,3,4,6,8 --batch=2000000000   # 只搜索
```

实测数字与**它暴露出的并行上限问题**（搜索受访存带宽限制，不是 learner 拖后腿）记在
[`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) 的"零之二点十三"，
设计与成因分析见 [`chinesechess/docs/agents_design.md`](chinesechess/docs/agents_design.md) §17.6。

**2026-09 更新（R1，策略头只算合法列）**：那条带宽上限被推后了一截 —— 推理侧改成
`PPO::actionMasked`（`forwardTrunk` + 只算合法着法那几行的 logit + 在合法集上 softmax），
每模拟权重流量 5.81 MB → 3.75 MB。实测：单线程每步 18.3 → 11.0 ms（1.64×）、多线程每线程
ms/模拟 1.4–2.7×、最优配置吞吐 0.87 局/s ≈ 2.0× 串行基线（原来还不到 1×）。语义等价性在
`test_ppomcts` 的"测试11"里逐元素验到 3.7e-09；副作用是先验归一化口径变化带来约 2% 的
选点变化（`bench_policy_agreement --ab=1` 量出来的 97.5–98% 一致率）。全部数字、纠正过的
带宽拆账与 A/B 命令行见 [`chinesechess/docs/training_optimization.md`](chinesechess/docs/training_optimization.md) §9.4。

**同一轮的 R1.5（内核收尾，四项）**：训练步最慢的反向 GEMV（`ei = wᵀ·e`）补上了对称内核
（**1.060 → 0.070–0.098 ns/MAC ≈13×**，`learnFromReplay(64,2)` **490 → 304 ms**）；
SIMD 的 `ikjk`/`kijk` 从"覆盖"改成与标量一致的"累加"（**正确性**：多列输入曾会静默丢梯度）；
`MM::*` 入口加了 `NDEBUG` 下的形状契约断言（用 `/UNDEBUG` 重编测试跑通，并当场抓到 `lstm.cpp`
一处越约调用）；DQN 的 Q 头从 `Sigmoid` 改成 `Linear`（奖励含负项，旧头结构上装不下负 Q）。
细节与可复核命令见 [`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) 的"零之二点十五"。

**再同一轮之后（B-5，置换表 + 子树复用）**：PPO+MCTS 不再每 ply `nodes.clear()` —— 子局面按
Zobrist 键登记进置换表，下一步落子走到同一局面就直接**换根复用**那棵子树（子树/先验/访问
计数/Q 全接着用）。跨局靠"≤2 步可达"判据与显式 `resetSearchTree()` 失效，`treeReuse=false`
可逐字复现旧行为（A/B 用）。**实测是"机制成立、决策中性"**：命中率 ~90%、每手白拿 ~10% 有效
模拟，但 80/400 模拟下复用开/关的选点 **100% 相同**（1200 模拟下 97.5%），对 AB 的一致率三档
预算完全相同 —— 因为 `getPUCT` 给未访问孩子 +∞，搜索先把 40 多个孩子全铺一遍，深挖余量只有
`sims − 分支数`。数字、方法与"为什么中性"见 [`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md)
的"零之二点十六"（`test_ppomcts` 测试12 + `bench_policy_agreement --reuse-ab=1`）。

**R2（训练侧也只算合法列）**：R1 只改了推理；R2 换的是**学习问题** —— 训练时的 softmax
分母也只覆盖该局面的合法着法（Z ≡ 1）。`PPO::accumulateGradSparse` + `Net::backwardFrom`
把"头只算合法列 + 只更新合法行 + 梯度只从合法行往下传"做实；解析梯度对着中心差分验到
1.1e-3（头）/3.5e-4（骨干），且**非法行的梯度恰好为 0**（全量口径下是 1.9e-04）。副作用确认：
R2 权重上"全量 softmax"已无意义（Z≈0.005，非法槽位从未被训练）—— 所以 `PPO::action()`、
`sparsePolicyHead=false`、`--ab=1` 这些不要在 R2 权重上用。**c_puct 重扫的结论是"扫不出
落点"**（80 模拟下 6 个取值选点逐位相同，400/1200 下落进 ±6% 噪声），保持 1.414。
[2026-10] 缺口"BC 蒸馏路径仍是旧口径"**已解决**：新工具 `train_bc` 把这件事实现在**生产路径**上
（合法列掩码口径、与在线训练同一个学习问题，并且把 critic 那一路整段剥出去 —— 所以"BC 不碰
价值头"是可断言的），同时给 **SAC 三支补上了此前完全没有的 BC 路径**。
`bench_ppo_distill` 保持原样（§7.7~§7.11 引用它的全量口径历史读数），那条口径作为
`train_bc --masked=0` 的**对照臂**保留。见
[`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) 与
[`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) 的"零之二点十七"。

### 行为克隆训练器 `train_bc`（2026-10）

**本工程唯一一条"从监督信号出发"的训练路径**：老师 = `ABAgent` 深度 D 的根选点（one-hot），
学生 = agent 的**策略头**（actor），损失 = 该局面**完整合法集**上的掩码交叉熵
（`dL/dz = π − t`，非法列恒为 0）。

**两条入口，一份口径**：

* **界面（主入口）**：A/B 对弈面板上一个**下拉框** **`行为克隆训练`** ——
  `关 / Alpha-Beta L1(深1) / L2(深2) / L3(深3) / (深度=4)`，它选的**就是老师**，
  **与对手是谁无关**（对手是别的 agent、是 AB 某一档、还是人机里的**人**，都照常克隆）。
  学生的**每个局面**都由所选那一档 AB 现场搜一手当标签（在局面副本上搜，不碰对局棋盘），
  学生每走一手就当场更新一次**策略头**。
  读数贴进下面的**模型自检面板**（对局期间逐次一行 `samples= / updates= / CE= / teacher-depth=`，
  整场结束后一份摘要 `match-summary: …`）。对局中下拉框锁定（选择是**这一场**的），
  只在"训练对局"模式下生效（评估/只对弈模式下权重必须不变，而 BC 是学习）。
  这条路由 `tools/verify_bc_ui.ps1` 在真界面上验证（含"场上没有学生时是灰的"负对照，
  而且**对手刻意选成 MCTS** —— 用来证明老师不是从对手身上继承的）；
  **人机那条路**由 `probe_hvai_flow` 的 `[E]` 节（训练本身：真实点击 → AI 应手 → 报告里有样本）
  **加上** `verify_bc_ui.ps1` 的 human game 段（曲线本身：真点棋盘下一局 → 断言面板出现
  `chart-armed … [mode=human]`，并在走满 8 手时断言曲线真的画出了点）一起钉住。
  ⚠ **曲线在人机模式下每局清零**，而保真度第一个点要 **≥8 手**（AI 每应一手算一条样本）——
  一局没下满 8 手就是空的（那是口径，不是缺陷）；验证脚本盲走红兵会被 AI 将军/将死，
  所以那一段默认只跑 75 s。
  ⚠ **没有**"单独跑一次 BC"的按钮（用户口径："不另外单独做行为克隆训练"）。
* **能和"探索+预训练"（rollout 预训练）同时开吗？能**（2026-10 用户提问）：两者**互相独立** ——
  BC 那条路一行都没碰 `preTrainCheck`，反过来预训练也不影响 BC 的下拉框。两条路各自改**同一张
  策略头**，所以读数分开给：BC 的在面板/BC tab（`samples= / updates= / CE=`），在线训练的在
  损失曲线。报告里的 **`onlineSteps=`** = 这一场在线训练上报过多少次损失 ⇒
  `0` 就是"没跑"（实测：预训练关掉时 `onlineSteps=0`，与 BC 同开时 `onlineSteps=8`，
  而 BC 自己的 `updates=8` 在两种情况下都成立）。代价两条：**读数会混**（损失曲线是在线训练的
  口径，别与 BC 的 CE 比大小），**每手更慢 ⇒ 同样时间里 BC 更新更少**。
  量它用 `tools\verify_bc_ui.ps1 -KeepPreTrain`（默认路径刻意把预训练关掉，只为了让检查跑得快）。
  详见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) §6.5.1。
* **命令行**：`train_bc`（参数全开，含 `--save`、`--masked=0` 对照臂）。
  两条路用的是**同一套口径**（`BCSample` + 合法集上的掩码交叉熵 `dL/dz = π − t`）。
* **原理**（"为什么这些式子写出来就是行为克隆"）：目标 = 老师的 one-hot 选点，BC = 在这个目标上做
  **最大似然**，而最小化 CE ≡ **逐状态最小化到老师的（前向）KL**；一条样本的解析梯度就是
  `∂L/∂z = π − t`（非法列**恰好 0**），"目标落空"**不是**零梯度（`L ≡ 0` 但 `dL/dz = π ≠ 0`）；
  只训策略头是**原理要求**（数据里没有回报，拿去训 critic/Q 就是灌噪声）。
  三个读数也由它推出来：**A（一致率）= 目标的硬侧**、**P(老师) = 软侧**、**CE = 目标函数本身**，
  而 `A − P = q(1−m₁) − (1−q)m₀` ⇒ **A 在 P 上方 = 分布尖（果断）、P 在 A 上方 = 摊平**。
  见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) **§2.5**。
* **软目标（多深度一致）—— "不直接用 onehot、先算个概率分布会不会更好？"**（2026-10 用户提问）：
  老师下拉框**右边**多了一个复选框 `软目标 (多深度一致)`，**默认不勾**。勾上之后老师不再只给
  "最深那一层的一手"，而是 **深度 1..D 各投一票**（票数/D 当概率）—— 于是损失仍是合法集上的
  交叉熵，但它的**下界变成 H(t)**：`CE = H(t) + KL(t‖π)`，**永远降不到 0**。
  所以报告里多印一行 `targetH=`，实时行多一个 `soft=1`：**软目标的 CE 与 one-hot 的 CE 绝对值
  不可比**（一次 A/B 里 H(t) ≈ 0.44~0.48），要比就比 `CE − H(t)` 或 top-1。
  **为什么不用"根分值 softmax"**：`ABAgent` 的根循环是窗口写法（`beta = r / alpha = r`），
  非最优孩子返回的是**界**而不是精确分值 ⇒ 拿它做 softmax 等于在裁剪 artifact 上克隆。
  实测（4000 局面 / 深度 3 / 8 epoch / **4 个种子**成对比较，两臂只差 `--soft=1`）：
  **两个指标方向相反，两个都必须报** ——
  可比口径 **留出 KL（`CE − H(t)`）4/4 个种子都更低**（均值 2.379 → 1.866，−21%），
  而硬口径 **留出 top-1 略低**（38.59% → 36.78%，−1.8 pp，3/4 个种子且单种子符号不一致
  ⇒ 只能算"没变好"，不能说"变差"）；**`train − 留出` 差 4/4 都更小**（0.427 → 0.280），
  策略熵不塌，代价约 **+12~14%** 打标签时间 ⇒ 落成**可选开关**，默认关
  （换默认等于**悄悄换掉所有人读数的口径**：软目标的 CE 与 one-hot 的 CE 不是同一把尺）。
  命令行对应 `train_bc --soft=1 [--soft-depths=N]`；口径的 105 条断言在 `test_bc [9]` 段
  （含 `CE == H(t) + KL` 的手算对照、"深度 1 必须退化成 one-hot"、"一个候选不合法 ⇒ **整条**样本作废"）。
  详见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) **§9**。

**效果怎么看（可视化）**：右侧"训练损失"那一格现在是一个 **三个 tab** 的控件（`训练损失 (loss)` / `行为克隆 (BC)` / `价值评估 (value)`）—— BC 那个 tab 画 **一致率（策略头 top-1 == 老师那一手）**
与 **P(老师着法)** 两条线（同为百分比，一根纵轴不混量纲；CE 与它们不同量纲 ⇒ 放图下的读数行），
横轴 = actor 更新次数，每 4 次更新一个点、窗口 = 最近 64 条样本。**双击曲线弹出放大窗口**
（900×560 可缩放可移到别的屏幕，与损失/奖励那两张同一个入口；窗口里的读数与图下那行**逐字一致**，
含不在曲线上的 CE —— 它是个回调，所以窗口开着时 CE 跟着对局更新）。导出 CSV 里多一段
"行为克隆保真度"。每场开始时换线；**没选老师（下拉框 = 关）或场上没有学生时不建线**
（两条空平线会被读成"保真度 0"）。
**[2026-10] 人机对弈也画**：那条路原先**没有建线**（人机没有 `matchStarted`），而
`CurveChart::addPoint` 在序列不存在时是**静默 return** ⇒ "BC 在训练、曲线一直空"。现在由
`ChessBoard::humanGameStarted`（玩家落下本局第一子）触发建线，两种模式共用同一份
`MainWindow::armBcChartSeries`，并在面板里留一行机器可读的状态：
`[BC] 曲线已建线 (chart-armed): 老师=… [teacher-depth=N] [mode=human|match]`。
⚠ 人机模式**每局清零**（横轴 = 本局第几次 actor 更新），而保真度第一个点要 **≥8 手** —— 一局没下满 8 手就是空的。
曲线控件的**无障碍名**（`accessibleName`）末尾带 `· n=<点数>`：Qt 的 UIA 桥不暴露 Description，
所以这是"曲线真的在长"唯一的机器可读通道（脚本据此断言人机那条路真的画出了点）。
⚠ 一致率是 BC 的**训练目标本身**：它是**代理指标，不是棋力**（实测过"一致率涨 9 倍而胜率不动"，
棋力只有 `bench_anchor` 能回答）—— 这句话写在那张图的标题里。
见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) §6.6 / §6.6.1。

**`价值评估 (value)` tab（2026-10，用户口径："增加一个 tab 显示价值评估曲线"）**：画的是 critic 的
**两条无量纲质量曲线**，**不是**损失 —— 损失（critic 的 MSE）的目标是**自举**的，"损失在降"可与
"价值是错的"并存。**线 1 = EV(z = 真实胜负 ±1/0)**（"V 能不能预测胜负"）；**线 2 = ρ(z = 引擎口径
折扣回报 γ=0.99)**（"V 与'子力+胜负'的走向是否同向"，**尺度无关**）。读数行给 `EV_eng`、校准误差、
两个 `Var(z)`、`pairs`、第几局，以及**为什么没有点**。
**0 = 没有信息，1 = 完美，< 0 = 反着**（0 线天然在图里）。实测两次：
`PPO+MCTS-MLP vs MCTS`：ρ = **+0.346…+0.508**、`EV_eng +0.117`、pairs 249；
`PPO+MCTS-MLP vs Alpha-Beta L3`：ρ = **+0.609…+0.631**、`EV_eng +0.164`、pairs 62。
⚠ 三条实测踩出来的规矩（都写进 `chinesechess/docs/training_optimization.md` §11）：**z 必须用引擎口径逐手
累加**（用"学习/引擎两本账"的 `reward*` 会在一局内混口径 ⇒ 与 AB/MCTS 对弈时读数被拉到负数）；
**跨口径要用 ρ 而不是 EV**（EV 尺度敏感，实测被尺度差拉到 −24.3）；**只覆盖 PPO 两支**（SAC 的
批评家是 Q(s,a)、口径不同 ⇒ 不采，界面上说明），只在对局那条路采样，**EV/ρ 好 ≠ 棋力好**。
见 [`chinesechess/docs/training_optimization.md`](chinesechess/docs/training_optimization.md) §11。

```bat
:: 界面: 启动 chess.exe -> A/B 面板把"行为克隆训练"选成某一档 Alpha-Beta (老师, 与对手无关)
::       -> 场上至少一侧是 PPO/SAC (学生) -> 开始对弈 (或人机对弈)
:: 命令行:
cmake --build <build> --target train_bc
<build>\train_bc.exe --agent=ppo-mlp --positions=4000 --depth=3 --epochs=8 --opening=8 --save=weights/bc_ppo
<build>\train_bc.exe --agent=sac     --positions=4000 --depth=3 --epochs=8 --opening=8 --save=weights/bc_sac
<build>\train_bc.exe --agent=ppo-mlp --masked=0 ...      :: 全量 8100 维口径的对照臂
<build>\train_bc.exe --agent=ppo-mlp --positions=4000 --depth=3 --epochs=8 ^
                    --seed=20240901 --soft=1 --soft-depths=3   :: 软目标 (多深度一致), 见 §9
```

* 软目标的开关在界面上是老师下拉框右边的 `软目标 (多深度一致)` 复选框（默认关）；
  命令行是 `--soft=1 [--soft-depths=N] [--soft-linear=0|1]`。**读数纪律**：
  软目标的 CE 下界是 `H(t)`（`CE = H(t) + KL`），所以它的 CE 与 one-hot 的**不可比绝对值**，
  报告里的 `targetH=` 必须一起看。成对 A/B（4 个种子）：可比口径的**留出 KL 4/4 都更低**、
  硬口径的 top-1 略低（3/4，符号不一致）、`train−留出` 差 4/4 更小，代价 +12~14% ⇒ 默认关。
  见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) §9。

* `--agent=` **ppo**（TB 专家，界面现役，建网/内存最贵）/ **ppo-mlp**（便宜 ~25x）/
  **sac** / **sac-moe-mlp** / **sac-moe**（TB）；`--shared=1` 切 SAC 的共享骨干口径。
* **只动策略头**：PPO 的 BC 路径整段不含 critic 前向/反向（也不写 `lastLoss`）；
  SAC 独立口径下 `q1`/`q2` 逐字节不变；SAC **共享**口径下骨干会变（共享表示的固有代价）
  而 **Q 头自己的权重不变** —— 三种情形在 `test_bc` 里分开断言。
* **三个"静默失败"各有读数**：目标落空（`bcTargetMisses`，注意它**不是零梯度**：
  `L ≡ 0` 而 `dL/dz = π`）、口径静默退回全量（`bcSparseSteps` vs `bcSamples`）、
  critic 被顺手训了（权重文件字节摘要 + `lastLoss`）。
* **实测**（4000 局面 / AB 深度 3 / 8 epoch，同数据同老师同种子）：留出集 prior top-1
  PPO **2.26% → 35.71%**、SAC **1.38% → 41.73%**，留出 CE 分别降 1.42× / 1.58×，
  train−留出 CE 差 0.53~0.57 nats（落在"数据受限"区间）；
  **全量口径对照臂**的留出 top-1 只有 21.68%、训练时间翻倍（87.6 s vs 43.5 s）——
  R2 之后要存 BC 权重就该用合法列口径。
* **边界**：这是**模仿**，上限就是老师；`top-1/CE/P(老师)` **都不是棋力证据**
  （§7.10 实测过"一致率涨 9 倍而胜率不动"）；棋力只有 `bench_anchor` 能回答。
  详见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md)。

### 诊断仪表盘 `bench_diag`（2026-09）

棋力是**滞后指标** —— 本轮实测过：4 局对 AB 的得分率三次都压在 **0%** 地板上，这个协议
什么也答不了。`bench_diag` 量的是**中间量**，让"哪一层设计错了"当场可读：

```bat
:: 小网络冒烟（几十秒）
chinesechess\build\...\bench_diag.exe --games=2 --plies=40 --sims=40 --hidden=16 --expert=16 --tactics=20

:: 真实权重 + CSV（逐手宽表 + TensorBoard 长表）
chinesechess\build\...\bench_diag.exe --games=6 --plies=80 --sims=80 --tactics=20 --tactic-sims=80 ^
    --dirichlet-ab=10 --print-root=1 --csv=diag --load=<工作区>\weights\ppo_bc_d4
```

| 区块 | 量什么 |
|---|---|
| 搜索（老师） | 分支数 / 展开覆盖率 / top-1 访问份额 / 访问熵 / 先验熵 / **KL(访问‖先验)** / **吃子 vs 退让的 Q 分组** |
| 行为 | 每手材质变化 / 选到吃子的比例 / 叫将率 / 被将率 / **每手 V 增益**（附 `std(V)` 与 `corr(V_before,V_after)`，否则常数偏置会被读成"越走越差"） |
| value 校准 | **EV（explained variance）** + 分桶表（预测区间 → 实际胜率）。全和棋时显式提示"**EV 无定义**"而不是报 0 |
| 战术题库 | **自动生成**一步杀 / 白吃子题（随机造局面 + 扫描合法着法自校验，不需要手工摆局面）；命中率是硬指标 |
| Dirichlet 有效性 | 同一局面开/关根噪声，比较吃子着访问份额 —— 判断"噪声救不救得了" |
| 自对弈生态 | 红/黑/和比例 / 平均手数 / 开局种类数（第 8 手局面哈希去重） |

**它上线当天就抓到一个真缺陷**：一步杀命中 **0/20 = 0%** —— 根因是三个搜索入口都无条件
用 critic 估叶子、**从不判终局**（`SACAZAgent` 有 `terminalValue()`，PPO 这条没有）。
修 `evaluateLeaf()` 后 **20/20 = 100%**，而自对弈读数**一点没变**（外科式修复的回归证据）。

同一份仪表盘给出的**当前瓶颈定位**：KL(访问‖先验)=1.32（搜索不是白跑），但 **EV = −0.0293 < 0、
283 个样本里 281 个落在同一个校准桶** ⇒ V 是常数偏置 ⇒ **Q(吃子)−Q(退让) = −0.098** ⇒
白吃子命中率 10%。而噪声实测**救不了**（开/关差 −0.0037）。
**结论：下一轮的杠杆在 value，不在搜索参数。** 全部数字与三条"会让诊断说谎"的坑见
[`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) 的"零之二点二十"。

### 无界面训练器 `train_ppo` 与锚点评测 `bench_anchor`（P0，2026-09）

这两个工具补的是同一件事的两半：**"这一轮自对弈到底在下什么样的棋"** 与 **"棋力到底涨没涨"**。
方案与优先级见 [`chinesechess/docs/rl_plan_optimized.md`](chinesechess/docs/rl_plan_optimized.md)（Part 6 是实施记录）。

```bat
:: 常驻训练（一个进程连跑 K 局, 每局零磁盘往返 —— GUI 路径是每局 3 趟 x ~555 MB 权重往返）
chinesechess\build\...\train_ppo.exe --games=20 --sims=400 --moves=60 --opening=8 --csv=run1

:: P1.1 的 PBRS 消融: 同一批参数跑两次, 比报告里的吃子与和棋构成
chinesechess\build\...\train_ppo.exe --games=40 --opening=8 --no-shaping            --csv=shaping_off
chinesechess\build\...\train_ppo.exe --games=40 --opening=8 --shaping-alpha=0.25    --csv=shaping_25

:: 锚点对局（固定开局集 + 换先手成对计分 + 95% 区间; 对 AB 可等时间）
chinesechess\build\...\bench_anchor.exe --a=weights/run_10k --b=weights/run_5k --openings=20 --plies=8
chinesechess\build\...\bench_anchor.exe --a=weights/run_10k --ab-depth=4 --budget=100 --openings=20
```

| 工具 | 量什么 |
|---|---|
| `train_ppo` | 和棋**分原因**（三次重复 / 60 回合自然限着 / **台架截断**）/ 手数 / 吃子 / 开局多样性 / 吞吐（局/小时）/ value MSE / MoE 专家负载；逐局 + 汇总写进 TB 长表 CSV |
| `bench_anchor` | 固定开局集（确定性生成 + FNV 指纹，**指纹不同即不可比**）→ 每个开局换先手下两局 → 得分率、**Elo 差与其 95% 区间**、和棋构成、双方 ms/步；`--budget=MS` 把 PPO 的模拟次数按 AB 实测耗时标定成等时间 |
| `train_bc` | **行为克隆**（老师 = AB 深度 D 的选点，学生 = 策略头）：标注成本 ms/局面 + 三个"不合格"分桶（老师无有效着法 / 局面无合法着法 / **老师着法不在合法集**）+ 训练/留出两套读数（prior top-1 / P(老师) / CE / 策略熵）+ **过拟合证据**（train−留出 CE 差）+ 口径自检（`bcSparseSteps` vs `bcSamples`、目标落空条数、critic 未被碰）；PPO / SAC 四支 agent 共用一套口径，见 [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) |
| `train_bc` 的两个**变体**目标（2026-10） | `train_bc_sacaz_seq`（`--agent=sac-moe --shared=1`：SAC 支的**序列专家**那一档，宏见 CMakeLists）与 `train_bc_dqn`（`--agent=dqnab \| dqnmcts-moe`：两个 **Q 类 agent**，本轮新加的 BC 胶水 `src/bcdqnagent.hpp`）。**两支都必须自己编 agent 源文件并带宏**（专家类型与 `STATE_DIM` 是编译期量），不能链 `CHESS_CORE` |
| `tools/sweep_expert_width.ps1` | **宽度扫描驱动**：给 `-Hidden/-Expert` 两个列表就按网格并发跑出几十个臂，每个臂留完整日志、汇总成 CSV；`-Tag/-Seed/-Positions` 保证同批读数同协议。用它扫出了"`hiddenDim` 的最优值 ≈ 24、`tokDim` 保持 64"，见 [`chinesechess/docs/expert_width_search_2026_10.md`](chinesechess/docs/expert_width_search_2026_10.md) |

### 外部引擎锚点 `bench_uci_anchor`（2026-11 O19）—— **绝对**强度

上面所有"Elo"都是**自己人打自己人**的相对值（`bench_anchor` 也是）：它回答"A 比 B 强多少"，
回答不了"我们离能下棋还有多远"。这个工具用一个**外部 UCI 引擎**（Pikafish / EleEye 一族）
当绝对锚点。

```bat
:: 离线自检 (秒级, **不需要引擎**) —— 已进默认 ctest
chinesechess\build\...\bench_uci_anchor.exe --self-test

:: 接上新引擎时**先跑这个**: 对开局问一手, 并当场判定它在我方棋盘上合不合法
chinesechess\build\...\bench_uci_anchor.exe --probe --engine=C:\path\to\pikafish.exe

:: 对局: 固定开局集 (与 bench_anchor 同源) + 成对换先 + 得分率/Elo/95% 区间
chinesechess\build\...\bench_uci_anchor.exe --engine=C:\path\to\pikafish.exe ^
    --agent=ab:4 --openings=20 --plies=8 --movetime=100
```

| 读数 | 说明 |
|---|---|
| 得分率 + Elo 差 + Wilson 95% 区间 | 与 `bench_anchor` 同一套换算（`eloFromScore`） |
| **`非法/解析失败` 计数** | 引擎的着法在我方棋盘上不合法 ⇒ **坐标口径写错了**（这是唯一能当场报警的判据） |
| **`引擎无响应` 计数** | 没等到 `bestmove`（超时不能被当成和棋） |
| 退出码 **3** | 上面任一计数非零 —— 让"跑完了但数据不可信"能被脚本抓住 |

* `--agent` 只支持"构造即用"的三支：`ab:<depth>` / `mcts` / `evab:<depth>:<ms>`
  （它们不依赖 GUI 的实例管理与权重路径，所以这个工具能完全脱离 `chessboard_*` 那一族 TU）。
* 坐标口径：`file = 'a' + y`、`rank = '0' + (9 - x)`，着法写成 `from+to`。
  **本机没有引擎二进制 ⇒ 对局模式未实测**；第一次接引擎请先 `--probe`，
  它会直接告诉你这套映射对不对。细节与验收见
  [`chinesechess/docs/agent_optimization_plan_2026_11.md`](chinesechess/docs/agent_optimization_plan_2026_11.md) 的 O19。

**它们第一次运行就报出了最重要的一件事**：60 ply 手数上限下，训练里的"和棋"几乎全是
**台架截断**（`截断 1.000`），而规则里的 60 回合自然限着需要 120 半回合 —— 在 GUI 的训练
配置下**根本不可达**。也就是说"和棋率高"在这套台架里首先是**手数上限**问题，不是规则问题、
更不是"棋力到顶"；`Aggregates` 现在会直接打印这个判读。另外 `bench_anchor` 会明确说出
"6 局分辨不了 Elo，区间跨过 50% —— 没测出差别"，而旧的 4~6 局随机开局 bench 只会给一个
看起来像结论的数字。

### DQN+MCTS 表示能力探针 `probe_dqnmcts_aliasing`（2026-09）

**它回答的是"这个 agent 值不值得继续训"，而不是"它有多强"。** 起因是一个具体的困惑：
`DQN+MCTS` 报出"50 胜 0 负 50 和"、训练损失 22，而这些数字**无法**说明模型学没学会下棋。
探针把三类**与训练量无关**的结构事实量出来：

```bat
cmake --build <build> --target probe_dqnmcts_aliasing
chinesechess\build\...\probe_dqnmcts_aliasing.exe --positions=48 --plies=24
```

| 段 | 量什么 | 实测（本机） |
|---|---|---|
| [1] | **动作别名**：同一个局面内的合法着法 -> 128 个 Q 槽位 | 标准开局 44 个着法只落在 **38** 个槽位上（挤掉 6 个，最挤槽位背 3 个着法）；中局 96 个局面平均挤掉 **5.16** 个，最挤槽位 **4** 个着法。跨局面累计碰撞率只有 0.03（**这一条否掉了"128 槽位是灾难"的推测**：槽位本身够用） |
| [2] | **状态不可分性**：棋子分布相同、规则状态不同的局面，`encodeState` 是否区分 | 走子方 / 重复 1 次 vs 3 次 / 无吃子 0 手 vs 120 手 —— **三种情况编码逐字节相同**。90 维 = 一格一个子力值，规则上下文通道数为 **0**（PPO 是 19 平面） |
| [2d] | **终局检测口径**：`evaluateLeaf` 用 `isGameOver()` 判终局 | 已判和的局面上 `isGameOver()=COLOR_NONE` 而 `getResult()=RESULT_DRAW` ⇒ 判和与将杀**都不是终局**，叶子继续走 `max_a Q(s,a)` |
| [3] | **终局奖励通道**：自对弈里有多少局真走到了终局 | 6 局 x 200 手：`isGameOver` 看见 **0** 次终局，`getResult` 看见 1 次，**5 局撞手数上限** |
| [4] | **回放池里的"新信息"** | 1440 个 ply 里互不相同的局面 **1426** 个（去重率 **99.0%**）；`Transition` 约 1.23 KB/条 ⇒ 4096 条约 5.0 MB、20000 条约 24.6 MB |

> **[4] 段为什么存在**：它回答"把 DQN 的 replay 从 4096 提到 20000 能不能加速收敛"。
> 实测的 99% 去重率说明**容量装的确实是新信息**（否掉了"只是多存重复"这个猜测），但结论
> 仍然是**不会更快**，因为需求侧用不满：一局写 60 条、却抽走 15x32 = **480 条**，而 4096 条
> 要 **68 局**才淘汰一轮 —— 前 68 局里容量对训练轨迹的影响严格为零。真正的杠杆是
> `chinesechess/docs/agents_design.md` §10.4 那条**没做**的建议：「DQN 系"每步一次更新"破坏回放缓冲的
> i.i.d. 假设，建议改成**只写回放、攒批更新**」。

**这几条合起来是"前置闸门"**：过不了就不该拿这个 agent 的训练曲线（包括"50 胜"与损失 22）
去推断棋力。判据本身也在文档里：`chinesechess/docs/training_optimization.md` §10 与
`chinesechess/docs/agents_design.md` §20.4。棋力仍然只有 `bench_anchor` 能回答 —— 实测同一时期的
PPO 权重对 AB 深度 4 是 **0 胜 1 和 23 负**（Elo 差 −669），与"自对弈 50 胜"并不矛盾：
自对弈里的"胜"只是同一个网络赢了自己。

### 界面自动化（PowerShell + Windows UI Automation）

| 脚本 | 验证什么 |
|------|----------|
| `tools/verify_match_ui.ps1` | 真界面选 agent → 开局 → 断言比分/逐局明细/曲线有数据/**静默保存权重**/**双击放大窗与源控件逐字一致**；`-TwoMatches` 再打一场，断言奖励读数**仍然只有两条线**（每场换线不留空线）。**[2026-10]** 默认参数这条路是"开局 3 s 就按停止"的冒烟：它只该验"起得来 / 读数在动 / 按钮能回来"，**逐局明细行要 `-Full` 才检查**（逐局行只在局末落一条，0 局的场次本来就一条都没有 —— 旧版把它当失败，于是默认路径恒 `RESULT: FAIL` 且日志里找不到任何一条 FAIL 行）。默认 `-StartupTimeoutSec` 也从 30 提到 **120**（实测冷启动 ≈ 40 s，30 s 必然假失败）。两条的来龙去脉见 `chinesechess/docs/issues_review.md` 零之二点三十四 |
| `tools/verify_thinking_ui.ps1` | 采样像素：思考中状态条出现、空闲/结束后干净。**[2026-10 两处]**：① 沙漏控件从 200 px 缩到 136 px（用户口径）之后这条检查照常 PASS（`thinking_ctrl_animating = 3/29`、`max_diff = 2382`）；② 它原来用 **下拉框下标** 选 agent（`Select-AgentItem 0 1` + 注释"index 1 = MCTS"），而 2026-10 把 PG/DQN 移出下拉框之后 **index 1 变成了 Alpha-Beta L1**（整步搜索 ~1 ms）⇒ 状态条来不及被采样，脚本报 `thinking_strip_frames = 0 / 90` —— 一条与控件毫无关系的假 FAIL。现在改成**按名字选**（`Select-AgentItemByName 0 "MCTS"`），列表再被编辑也不会静默选错 |
| `tools/verify_busy_ui.ps1` | 启动载入权重时弹沙漏、载完收起（**不残留**） |
| `tools/verify_eager_load.ps1` | **启动时加载所有模型**的两个后果：启动沙漏出现并收起；首次使用稀疏 MoE 变体**不再**弹沙漏（回到懒加载就会 FAIL），且对局确实在推进 |
| `tools/verify_agent_combo.ps1` | **每个 agent 都能在界面上被选中**：把 `src/mainwindow.cpp` 的 `kAgents` 解析出来当期望值，展开三个下拉框，逐条断言它们**可见**（只"在模型里"不算 —— Qt 的 `maxVisibleItems` 默认 10，第 11 项曾被折叠在滚动区里，见 `issues_review.md` C23） |
| **`bench_sac_learn`** | **"SAC 边下边学"的受控复现**：每手 `exploreAndTrain()` + `selectMove()`（与界面 `preTrainThenDecide` 逐条同协议），对 MCTS 打 N 局，报**胜负和 / 和棋成因（手数上限·60 回合·重复）/ 分胜负的终局类型（吃将·将死·困毙）/ 两种口径的奖励累计 / 损失曲线点数与均值最大值 / 训练后 critic 的 \|Q\| 尺度与策略熵**。带 `--legacy`（59e5233 口径）、`--reward-shape=0\|1\|2`、`--no-search-learn`、`--entropy-ratio/--alpha-lr/--clamp/--huber/--no-sparse-leaf` 等消融旋钮。详见 `chinesechess/docs/sac_learn_reward_2026_09.md` |
| `tools/verify_app_icon.ps1` | ICO 结构 / 字形真的渲染 / 运行时加载 / exe 图标是"我们的" |
| `tools/verify_chess_saves_weights.ps1` | 真界面跑完一场【Agent 对弈】，断言权重**真的写到标准路径**（对弈起来 → 对弈结束 → `weights/` 下出现非空的标准命名文件） |
| `tools/verify_human_vs_ai.ps1` | 真界面**人机对弈**：脚本自己执红走到终局 → 点"开局" → 再走一步，看黑方还会不会应手（依赖 UIA 能定位到棋盘控件；状态机那条判据现在由 `probe_hvai_flow` 覆盖，见 `chinesechess/docs/agents_design.md` §22） |
| `tools/verify_moe_load_view.ps1` | 真界面里的**稀疏 MoE 负载控件**：控件在无障碍树里、位置/尺寸可用、`accessibleName` 带机器可读摘要（`state=…/maxvio=…`）；`-SelectMoe` 还选中一个带稀疏 MoE 的 agent 并断言它不再报"不适用"；**`-PpoMoe`** 改为选中 **PPO+MCTS** 那一支，并额外断言摘要里带 `train=` 字段（训练侧/推理侧拆分就绪 —— 那是"均衡机制有没有生效"的唯一依据；`RL::PPO::finalizeMoeBatch()` 一旦漏接，控件照常画柱子而 `train=` 永远停在 `noforward`）；**`-Live`** 驱动一场对局，分四段钉住"**呼吸高亮**"开关（中间那一列的勾选框，**默认关**）：默认 `Off` → 关着时摘要 `hl=off` 且**完全没有 live 字段**（关 = 连探针都不读）→ 勾上后出现 `live=on live_serial=… live_top=…` 且**前向序号持续前进** → 取消勾选后 live 字段消失。那条读数走的是**无锁**探针（整段决策都持着 `m_agentMutex`，加锁的读数在思考中会一直阻塞），把它改回锁内这条检查就会红。见 `chinesechess/docs/moe_gate_experiment_2026_10.md` §11/§12 |
| `tools/verify_ppo_moe_selfcheck.ps1` | 真界面里的 **PPO 自检面板**（2026-10）：选中 PPO+MCTS → 点"全部模型自检" → 从面板文本（UIA 的 `ValuePattern`）断言五件事：这段文本**属于 PPO**（不是 SAC 或别的 agent —— 面板内容跟着"棋盘最后建出来的那个 agent"走，只改下拉框是不够的，本脚本第一版就因此读到了 SAC 的文本）、**均衡口径那一行**报出 `Loss-Free`（偏置是非参数缓冲：不进权重/不进参数量/不进指纹，"这一支到底开没开"在别处一个读数都看不出来）、报 **MaxVio**、**训练侧/推理侧分开**、且**不再回退到 max/min**。见 `chinesechess/docs/moe_gate_experiment_2026_10.md` §12 |
| **`tools/verify_bc_ui.ps1`** | 真界面里的**对局中行为克隆**（2026-10，口径改后重写）：选 A = PPO+MCTS(MLP 专家)、**B = MCTS（刻意选一个非 AB 的对手）** → 断言**没有**"单独跑 BC"的按钮了、**旧勾选框也没了**（换成老师下拉框）→ 断言下拉框列出 `关 (off)` 与四档 Alpha-Beta → 负对照："场上没有学生"（MCTS vs Alpha-Beta L1）时下拉框**是灰的** → 换回这一对断言下拉框亮起（**对手不是 AB 也亮** —— 这就是新口径的核心证据）→ 断言**软目标复选框存在且默认不勾** → 在下拉框里选 `depth=2`（**勾上"软目标 (多深度一致)"** —— 老师用 depth=2 是刻意的：depth=1 只有一票，软目标会退化成 one-hot，`targetH>0` 这条断言就必然是假失败）→ 关掉每手预训练 → 开始对弈 → 断言对弈期间下拉框**锁定** → 从面板读到**第一条实时行**（`samples= / updates= / CE= / teacher-depth=2 soft=1`，实测 `samples=1 updates=1 批=1 CE=2.3068`）→ **等到 ≥8 次 actor 更新**（保真度读数的下界）→ 主动按"停止"结束这一场 → 读**本场汇总**与报告正文（`match-summary: … soft=1` + **`软目标 (soft targets …): 软样本=8/8 targetH=0.1733`** —— `targetH>0` 就是"目标真的变成了分布"的证据）→ **切到 tab 页**断言 BC 保真度曲线与它的读数行都在（`bcChart` / `bcValueLabel`，读数行里带 CE）→ **双击曲线**断言放大窗口弹出、读数与源标签逐字一致、关得掉 → 断言下拉框解锁 → **杀掉进程并复查 `Get-Process chess` 为空**。整场约 1.5~3 分钟。脚本是 ASCII-only（无 BOM 的 .ps1 会被按 ANSI 解码，代码里的中文会直接把脚本解析坏）—— 产品侧的汇总行、实时行、两个 tab 的文字因此刻意带 ASCII 记号（`match-summary` / `teacher-depth=` / `(loss)` / `(BC)`）。**人机那条路**由两半钉住：它驱动不了决策那条状态机（`probe_hvai_flow` 的 `[E]` 节负责：真实点击 → AI 应手 → 报告里 `samples=1 updates=1 targetMissed=0 [teacher-depth=1]`，再把下拉框拨回"关"断言样本不再增长），而**曲线本身**由本脚本最后的 **human game 段**负责（⚠ 该段可用 **`-SkipHuman`** 整段关掉，见下）：选"对战AI" = PPO+MCTS-MLP、老师 = `depth=2`、按"开局" → **真的点棋盘**下这一局（盲走红兵，会被 AI 将军/将死 ⇒ 终局弹窗自动关掉并开新局，默认只跑 75 s）→ 断言面板出现 `[BC] 曲线已建线 (chart-armed): … [teacher-depth=2] [mode=human]`（**这条就是"曲线显示"本身的证据**）→ 断言这一局有 `samples=` 行 → **若面板走到 `samples=8`，则断言曲线真的画出了点**（`bcChart` 的无障碍名末尾 `· n=<点数>`，实测 `n=1`；没到 8 手时打印"跳过 + 原因"，因为人机曲线**每局清零**、第一个点要 ≥8 手）。六条踩坑记在 `chinesechess/docs/behavior_cloning_2026_10.md` §6.5（最关键的三条：**必须等启动加载完成再断言**、**隐藏 tab 页里的控件在 UIA 树里不存在，得先切 tab**、**读对局中的读数要读实时行（报告正文只在面板刷新时机重写）**）。**[2026-10] `-SkipHuman`**：人机段会**真的在屏幕上下一局棋**（盲走红兵，用户会看着自己被将军/将死），用户口径"不进行人机对弈测试" ⇒ 该段可整段跳过；跳过时**不产生任何断言**（不是"当成通过"），日志里留一行 `info  跳过 human game 段 (-SkipHuman)` |
| **`tools/verify_value_curve.ps1`** | 真界面里的**价值评估曲线**（2026-10，用户口径"增加一个 tab 显示价值评估曲线"）：选 A/B = **PPO+MCTS 两支**（只有它们有标量 V 头）→ **把 2 局真打到底**（`verify_bc_ui.ps1` 会中途 abort，而 EV 只在**局结束时**算）→ 切到 `价值评估 (value)` tab → 读三样：曲线的点数（无障碍名末尾 `· n=<点数>`）、读数行（两种 z 口径的 EV + 校准误差 + 两个 `Var(z)` + `pairs` + **为什么没有点**）、面板里的 `[value] …` 行。断言刻意落在"**状态必须自描述**"上：曲线空着是**合法结果**（见 `chinesechess/docs/training_optimization.md` §11.2 的三种原因），真正的 bug 是**空白且不说原因** |
| `tools/make_app_icon.ps1` | 生成程序图标（改了能重跑，二进制资源可审） || `tools/measure_startup.ps1` | **启动时间到底是多少、花在哪**：启动到"界面可用"（`selfPlayBtn` 可用 = `startupComplete`）的墙钟秒数 + 应用自己打的每条 `[weights] <名字>: N ms` + 启动自检里**实际加载了哪些模型**。README 里"40.8 s → 29.5~30.0 s"这个数字就是它量的（移除 PG/DQN/SAC 还原版两支那一轮）。注意 redirected stderr 是块缓冲的，脚本在杀进程前会等 3 s 把日志尾巴冲出来 |

> 脚本有两个"血泪规则"写在注释里：**无 BOM 的 .ps1 会被 Windows PowerShell 按 ANSI 解码**，
> 所以要么纯 ASCII（窗口名用码位拼），要么带 BOM；两者混用会直接解析失败。
> `verify_moe_load_view.ps1 -PpoMoe` 那次又验了一遍这条：新加的中文断言消息让整个脚本
> 变成 `The Try statement is missing its Catch or Finally block` —— 注释里的中文没事，
> **代码里的**中文才会（它被拆成非法字节，误导引号配对）。

---

## 项目结构

```
chess/
├── CMakeLists.txt          # 聚合入口: enable_testing + add_subdirectory(chinesechess)
├── build_main.bat          # vcvars64 + cmake 配置/构建 (产物落到 chinesechess/build/)
├── chinesechess/           # 中国象棋主工程 (Qt6 Widgets+Sql; src/rl 编成 RL_CORE 静态库)
│   ├── CMakeLists.txt      # 全部目标定义 (chess / 32 个 ctest 目标 / bench / probe)
│   ├── src/
│   │   ├── main.cpp            # 入口 (设置程序图标)
│   │   ├── mainwindow.*        # 主窗口: Android 风格右侧面板 (曲线/明细/对弈设置)
│   │   ├── chessboard.*        # 棋盘控件 + AI 线程 + Agent 对弈 (arena)
│   │   ├── chess.* stone.* pos.*   # 棋规 / 棋子 / 坐标
│   │   ├── thinkingindicator.* # "AI 正在思考" 指示器 (沙漏/粒子/呼吸灯)
│   │   ├── busydialog.*        # 载入/保存权重时的"请稍候"弹窗 (复用上面的沙漏)
│   │   ├── metricsview.*       # 自绘折线图 + 双击放大窗口
│   │   ├── *_agent.* / abagent.* / mcts.* / evagent.*   # 9 个 agent
│   │   ├── bcagent.hpp                                 # 行为克隆的 agent 胶水层 (PPO + SAC 三支共用一套口径)
│   │   ├── sacazlegacyagent.h                          # 第 10 个 agent: 59e5233 还原版 (派生于 sacazagent)
│   │   ├── app.rc app.ico app.png res.qrc              # 程序图标与资源
│   │   └── rl/                 # RL 内核 -> RL_CORE (纯 C++, 不含 Qt)
│   │       ├── tensor.hpp net.hpp layer.h ...          # 张量/网络/层
│   │       ├── simd_ops.hpp simd/ cpuinfo.hpp          # SIMD 分派与内核
│   │       ├── moe.hpp sparse_moe.hpp                  # 稠密 / 稀疏 MoE
│   │       ├── bc.h bc.cpp                             # 行为克隆的口径层 (BCSample / 掩码 CE 与它的解析梯度)
│   │       ├── diag.h                                  # 诊断指标核心 (熵/CE/KL/EV/校准 + 和棋原因分桶 + CSV)
│   │       └── dqn.cpp dpg.cpp ppo.cpp sac.cpp ...     # RL 算法
│   ├── test/                   # 32 个注册 ctest 套件 (27 默认 + 5 个 -L slow) + 手动基准
│   │                           #   (bench_moe / bench_ppo_vs_ab / bench_ppo_mt /
│   │                           #    bench_policy_agreement / bench_ppo_sims / bench_diag /
│   │                           #    train_ppo / train_bc / bench_anchor / probe_dqnmcts_aliasing
│   │                           #    / **bench_uci_anchor**)
│   │                           #   `bench_uci_anchor` 用**外部 UCI 引擎**当绝对强度锚点
│   │                           #   (`--self-test` 秒级且不需要引擎, 已进默认 ctest;
│   │                           #    对局模式要引擎二进制 —— 本机没有 ⇒ 未实测, 见 chinesechess/docs 的 O19)
│   ├── tools/                  # 界面验证脚本 + 图标生成
│   ├── weights/                # 运行期权重 (被 .gitignore 忽略; 每个文件约 15 MB)
│   └── docs/                   # 设计/审查/同步/理论分析 (见下)
├── intlchess/              # 国际象棋 (独立工程, 不依赖 Qt; 自己一份 CMakeLists)
└── rlcore/               # 两个工程共用的深度强化学习 / 搜索层
```

代码量：`chinesechess/src/` 约 **2.9 万行**，`chinesechess/test/` 约 **0.5 万行**。

---

## 文档

| 文档 | 内容 |
|------|------|
| [`chinesechess/docs/encoding_safety_for_agents_2026_11.md`](chinesechess/docs/encoding_safety_for_agents_2026_11.md) | **文本编码铁律（写文档/改注释前先读）**：2026-11 一次编码往返事故把一份 22.8 k 字文档的 850 个字符位置写成乱码（UTF-8 被按 CP936 解码、非法字节对换成 `?`，每处吃掉 2 字节 ⇒ 连行尾/空格/数字一起消失）。本文给出 R1–R8 硬性禁止清单（中文只经 `write`/`edit` 落盘、禁止 `Set-Content`/`Out-File`/`>`/"读出来写回去"、禁止隐式 `-Encoding`、不要"修复"没确认损坏的文件、BOM 约定）、写完必须跑的自检、以及"已经踩了怎么按字节反向重建"的完整流程。配套工具 `tools/check_text_encoding.ps1` |
| [`chinesechess/docs/agents_index.md`](chinesechess/docs/agents_index.md) | **每个 agent → 实现类 → 权重前缀 → 设计文档**（**29 个 `AgentType` 一个不落**，2026-12-21 整理）：带每步预算（`agentbudget.h`）、盘上检查点实测（哪 13 组有 / 哪 8 组没有）、"加或改一个 agent 要同步的 5 处代码 + 2 件事"、以及文档口径陷阱（枚举改指向、预算注释过期、2d 与共享 trunk 的载入开关）。**查"某个 agent 的设计文档在哪"先看这一篇** |
| [`chinesechess/docs/agents_design.md`](chinesechess/docs/agents_design.md) | 各 agent 的设计与实测（**编年体**：覆盖 ABAgent / MCTS / PGEagent / DQNAgent / PPOMCTSAgent / SACAZAgent / EVAB / DQNABAgent / DQNMCTSAgent + PPOMCTS-MLP；较新的 agent 有独立文档，见 `agents_index.md`）；§12 参数量理论分析；§13–16 界面可视化/EVAB 修复/沙漏等待/静默保存与图标；**§17 PPO 系列训练效率改造（P1–P7）与实测**（梯度累积/回放池/访问分布目标/镜像增广/多线程分身及其访存瓶颈）；**§20 完备 MDP 的公共化与推广**；**§21 DQN+MCTS 的表示闸门与自检面板**（探针四个读数 + 为什么损失与自对弈胜率都答不了"值不值得继续训"）；**§22 人机对弈的状态机**（应手线程的生命周期 / 终局两条路的区别 / 沙漏那一行 agent 名的语义 / 怎么把这条 UI 路径变成可自动化的断言） |
| [`chinesechess/docs/issues_review.md`](chinesechess/docs/issues_review.md) | **问题清单与修复进度**（A/B/C 编号）、优化方法汇总（含实测数字）、当前待办。**零之二点十九**：PPO+MCTS 正确性审计（PUCT 的 Q 符号反了 / `loadModel` 静默成功 / 枚举混比 / 模拟数退化 / 搜索看不见将杀）；**零之二点二十**：诊断指标矩阵与当前瓶颈定位（EV<0 ⇒ 该修 value 而不是搜索参数） |
| [`chinesechess/docs/agent_strength_fixes_2026_12.md`](chinesechess/docs/agent_strength_fixes_2026_12.md) | **棋力线一页速查**（README「Agent 战绩」的详版）：问题清单 1–20（症状 / 根因 / 优化方法 / 读数 / 提交 / 回退开关）、**无效方向**（quiescence 11 配置、K≥4、T2 根选点、拟合评估权重、AWR …）、**遗留问题**、复跑清单、回归闸门、全部开关 |
| [`chinesechess/docs/agent_strength_eval_2026_12.md`](chinesechess/docs/agent_strength_eval_2026_12.md) | 棋力线的**原始读数台账**：口径 / CI / 配对检验 / 逐条命令；§9–§13 是 2026-12 的修复与逐 agent 对局（页首那份"先说结论"是修复前的状态，已标注） |
| [`chinesechess/docs/tjong_style_training_2026_12.md`](chinesechess/docs/tjong_style_training_2026_12.md) | **训练侧**：Tjong 风格奖励层（和棋稠密化 / fan backward）、AWR 阶段、辅助任务、SFT→RL 退火；**§12** 是 2026-12-20/21 的后续读数（R1–R17 逐条、critic 塌陷、**AB 阶梯**、叶子静态搜索 No-Go、训练侧 `--leaf-protocol=prod` 与标签预算） |
| [`chinesechess/docs/training_optimization.md`](chinesechess/docs/training_optimization.md) | **训练流程优化总结（Phase 0–5）**：奖励量纲摆正、自举、势能塑形（PBRS）、棋盘局面价值评估（将安全/空间/机动性）、搜索展开按先验选；每阶段的实测数字、两档评估的工程决策、明确列出的未做项。**§9.5** 是 2026-09 的诊断矩阵与负面结果；**§7.7–7.11** 是行为克隆那一整条线的来龙去脉（价值头蒸馏没用 → BC 是杠杆 → 数据 scaling → 代理指标涨 9 倍而胜率不动）；**§11** 是 2026-10 的界面**价值评估曲线**（EV/校准接进 GUI：两种 z 口径、"为什么没有点"、"整局累计回报当 z 会把 EV 拉到 −24"那个坑） |
| [`chinesechess/docs/behavior_cloning_2026_10.md`](chinesechess/docs/behavior_cloning_2026_10.md) | **行为克隆（PPO + SAC）**：四层结构（口径层 `rl/bc.*` / 内核层 `rl/ppo.*` / 胶水层 `bcagent.hpp` / 工具 `train_bc`）、**§2.5 原理**（最大似然 = 逐状态最小化到老师的前向 KL；`∂L/∂z = π − t` 与"目标落空不是零梯度"；只训策略头是原理要求；两种训练分布；**A/P/CE 三个读数与 `A − P = q(1−m₁) − (1−q)m₀`**，即"一致率在 P 上方 = 分布尖"）、口径（老师 = AB 选点、合法列掩码 CE、只动策略头）、稀疏内核被在线与 BC 共用的那次重构及回归证据、**实测读数表**（PPO 留出 top-1 2.26%→35.71%、SAC 1.38%→41.73%；全量口径对照臂 21.68% 且慢一倍）、三个"静默失败"与各自的读数、边界与已知缺口 |
| [`chinesechess/docs/tb_expert_training_2026_10.md`](chinesechess/docs/tb_expert_training_2026_10.md) | **TB 专家骨干"更难训练"的实测归因 + 四处改动**（用户口径："用 TB 专家的 PPO agent 比 MLP 专家的更难训练"）。**结论与直觉相反**：受控 BC A/B 里两骨干的 CE 轨迹**几乎相同**（训练 3.649→2.046 vs 3.662→2.068、留出 top-1 31.5% vs 30.0%），差的是**代价**——同一个脚本的训练段 TB **159.8 s** / MLP **4.5 s**（35.5×，56 次更新、空载顺序跑）。实测根因：一个 TB 专家 **90.4% 的参数是注意力**（11.70 M / 12.94 M），而这条支路在初始化时**只占块输出方差的 1.45e-06**（`softmax(z)` 是**全局**归一 ⇒ 单头输出 ∝ `|v|/d_k`；实测 `|x|=11.53, |attn_out|=0.017, |ffn_out|=8.16`）⇒ 实际在跑的是"恒等残差 + 一个 360 宽 GELU FFN"。顺带修掉一处**静默降级**（`PPO_MOE_TB_HEADS` 写 16、`HonorHeads` 默认 false ⇒ 实际只跑 15 头；改成 15 + 显式 true，参数不变、存量权重可载）。**改动**：① 头数口径；② BC 路径接上 `finalizeMoeBatch()`（此前 BC 期间**完全没有** MoE 均衡回路，仓库自己列过这个缺口）；③ 三档梯度裁剪口径 + **新增梯度范数读数**（实测证明 `clipGrad` 其实是"逐张量单位范数归一"，而 RMSProp 的逐坐标归一会把整张量的等比缩放**全部抵消** ⇒ 换裁剪口径**不是**训练问题的解药）；④ 新骨干 `LayerExperts`（无 MHA 的廉价专家，复用已有 `ExpertFactory<Layer<Fn>>`）：**同一次更新便宜 2.8×，克隆保真度每一项都更好**（留出 CE 2.546 vs 2.685、top-1 32.5%、KL 1.989）。另加：`bench_agent_arena --backbone-ppo-a/-b`（**等模拟**的"只换骨干"对弈）、`test_ppo_backbone`（35 条断言，秒级进 ctest）、自检面板新增"请求/实用头数 + 注意力参数占比 + 裁剪口径 + 梯度范数"读数。**§9 是 `TransformerBlock`/`MultiHeadAttention` 的实现审计**：用 double 参考前向 + 中心差分**首次**验证了注意力反向（8 个非平凡项最差相对误 8.3e-7、输入梯度 1.4e-6 —— 仓库的 `test_grad` 只覆盖 FFN/LN/门控，注意力四栏从来没被查过），并给出七条结构判定（没有 token 轴 / 全局 softmax 的 1/d_k 衰减 / 参数比重倒挂 9.5:1 / q·kᵀ 秩 1 却按全矩阵算 / `Attention<N>` 与 `PositionalEncoder` 是死代码 / batch=1 不可重入 / `backward` 不清 `ei` 的调用方契约）。**§10 是实现真正的 Transformer**：新增 `src/rl/seq_transformer.hpp` 的 `SeqTransformerExpert<SeqLen,Heads,Blocks>`（按格 token 化 T=90 / 可学位置嵌入 / `Q Kᵀ/√d_k` 按 key 轴**逐行** softmax / Pre-LN 残差堆叠 / 逐格输出投影回 1710），接成 PPO 第四种骨干 `Backbone::SeqExperts`（`--agent=ppo-seq`）。**每专家 91,731 参数**（旧 TB 是 12,936,510；actor 1.01 M vs 52.4 M = **小 51.9×**），验证：21 组有限差分最差 2.28e-3、关位置嵌入时对 token 置换等变（2.9e-6）、常量 token 输出逐位相同（全局 softmax 会破坏这条）、开位置嵌入置换不再等变（正对照）、权重往返逐位一致 —— `test_transformer` **33 条断言**进 ctest（含 `SeqLayerNorm` 抽类后的单独验证：归一不变量 / 累加语义 / 写序）。**四臂同协议 BC 读数**（1000 局面 / AB 深度 4 / 软目标 / 104 次更新）：MLP 留出 CE 2.6917 / TB 2.6600（347.0 s）/ 廉价专家 2.5460（47.0 s）/ **序列 Transformer 2.6510（145.1 s，重测值；最初那轮 `2.6545/140.9 s/31.0%` 的 seq 臂跑的是"位置嵌入梯度还没修"的**旧二进制** —— 把那个错法重新注入当前树后读数逐位复现了旧值，§10.7 末尾有全过程）** ⇒ 把结构改对**不牺牲保真度**，而且 actor 小 51.9×、训练快 2.39× |
| [`rlcore/docs/seq_transformer_design.md`](rlcore/docs/seq_transformer_design.md) | **`SeqTransformerExpert` 设计文档**（真正的 Transformer 专家：按格 token 化 T=90 / 逐行 softmax / Pre-LN 残差 / 可学位置嵌入；每专家 91,731 参数 = TB 的 1/141）—— 结构账、逐项对照、验证读数、未做项 |
| [`rlcore/docs/seq_transformer_encoding_eval_2026_10.md`](rlcore/docs/seq_transformer_encoding_eval_2026_10.md) | **序列编码 A/B（1d / 2d / rope）+ 两个权重载入缺陷的修复**：`Net::load` 不认 `POS2D`/`POSROPE` 标记行、`SeqPosEnc::read` 在 ROPE 下多读一行（off-by-one）；三种编码在**同一协议**下对 MCTS 的棋力（100 局 / 50 配对开局：57.5 / 57.0 / 53.0%，**分不出来**）、界面选 `2d` 的依据、**"40 局那个 decisive 是开局样本假信号"** 的完整定位、三种编码的理论分析（323 种盘内位移被光栅下标折成 179 个 Δt 等） |
| [`chinesechess/docs/expert_width_search_2026_10.md`](chinesechess/docs/expert_width_search_2026_10.md) | **序列专家的两个宽度（`hiddenDim` / `tokDim`）的最优值**（用户口径："寻找各个 agent transformer 专家的 hiddenDim 的最优数值"）：四个 agent（PPO / SACAZ_MOE / DQNMCTS_MOE / DQNAB）各扫 `hidden ∈ {8..128} × tokDim ∈ {32..256}`，判据是**同 teacher / 同数据 / 同 seed 的 BC 留出 CE**（两 seed × 1000 局面 / 200 条留出）⇒ **`hiddenDim` 的最优值 ≈ 20~24（现役 64 在过拟合那一侧，留出 CE 差 0.09~0.19 nats）、`tokDim` 保持 64（128 只值 0.003 nats 却慢 2.55×）**；100 局配对棋力验证（`h=32` vs `h=64`：53.5% +24 Elo inconclusive；`tokDim=128` vs 64：**恰好 50.0%**）；新增 `tools/sweep_expert_width.ps1`、两个变体训练器、`src/bcdqnagent.hpp`（两个 Q 类 agent 的 BC 胶水，含"V 头梯度恒为 0"的指纹守卫）；**§6 修掉一个真事故**：界面那四个 `*_MOE_EXPERT_SEQ` 宏只加在 `chess` 自己的源文件上，而建 agent 的 `chessboard.cpp` / 四个 agent 的 `.cpp` 都在 `CHESS_CORE` 里 ⇒ 下拉框写着"序列专家"、实际跑的是 **TB 专家**（现改为游戏层编两份 + `test_gui_seq_wiring` 10 条断言钉住） |
| [`chinesechess/docs/conv_resnet_agent_2026_10.md`](chinesechess/docs/conv_resnet_agent_2026_10.md) | **新 agent：conv2d + ResNet + 稀疏 MoE 的 PPO+MCTS**（用户口径"19x9x10 特征输入"）：`ConvResNetExpert`（19 通道 × 10 行 × 9 列 + 4 个坐标/区域通道、3×3 卷积 + 4 个残差块 + 1×1 输出投影、每专家 44,275 参数、**im2col + `MM::ikkj` 实测 0.123 ns/MAC**）、32 条断言（含 7 组有限差分）、**对 MCTS 61.0%（Wilson [51.2, 70.0]，工程里最高）**、与界面现役 seq+2d 头对头 60.0%（17:5）、界面接线（`AGENT_PPOMCTS_CONV`）、以及**没做的那几项消融**与确切命令 |
| [`chinesechess/docs/seqmlp_agent_2026_10.md`](chinesechess/docs/seqmlp_agent_2026_10.md) | **新 agent：序列Transformer提特征 + 全局摘要适配 -> 稀疏MoE(MLP专家)**（用户口径："整理以上方法实现新的 agent，实现全新的 Transformer 适配方案，MLP 专家也同样适配优化"）：新层 `SeqSummaryAdapter`（逐平面均值/最大值 38 维 → 逐平面偏置，FiLM 式广播回每个格子；**741 参数/网**，O(1710) 算力）、新骨干 `Backbone::SeqThenMlpExperts`、界面 agent `AGENT_PPOMCTS_SEQMLP`（权重 `weights/ppomcts_seqmlp_agent.dat_actor/_critic`）、`seqTokDim` 与 `expertHidden` 两个宽度旋钮解耦、`setExpertPosMode/Dropout` 遍历整条链（trunk 在 MoE 外面也能设 2d）、`test_seqmlp` **54 项断言 0 失败**（适配层解析梯度 == 中心差分 / copyTo / 四个参数量指纹 / Net 级往返 + 跨骨干拒绝 / 梯度真的到 trunk 与适配层），以及**诚实的边界**（棋力未测、摘要相对 MLP 门控增量小、代价 ≈ seq 一档、A/B 命令） |
| [`rlcore/docs/token_moe_design.md`](rlcore/docs/token_moe_design.md) | **Token 级 MoE 设计**（"每个 token/格子各自选专家"，而不是每个局面选一次）：把每个 block 的共享 FFN（`D→dff→D`）换成 **按 token top-k 路由的 E 个小 FFN**；路由输入 = token 隐表示（可选少量全局摘要，默认关）；**k=1 时算力与现状持平、参数 ×E**；门控 `g+bias` 选 top-k、`g` 加权输出；按专家分组做批量 GEMM（不逐 token 调 `Layer`）；均衡用 aux + 无辅助损失偏置；给出前向/反向公式、实现落点（`src/rl/token_moe.hpp` + `SeqTransformerExpert` 的 opt-in 成员、marker 与权重守卫）、参数量/MAC 账、**10 条验证清单**（默认关闭逐位不变 / FD / top-k 不变量 / 置换等变 / dropout / 往返 / 跨结构拒绝 / 统计与偏置 / withGrad=false / 合成路由任务）、A/B 方案（last-block E=4 top-1 先做）与被否决的备选 |
| [`chinesechess/docs/token_moe_agent_2026_10.md`](chinesechess/docs/token_moe_agent_2026_10.md) | **新 agent：序列Transformer + token 级 MoE**（用户口径："按设计实现新的 agent"）：把每个 block 共享的 FFN 换成**每格各自 top-k 路由**的 E 个小 FFN —— `TokenMoEFFN`（运行时 E/K、逐 token softmax + top-k、专家 FFN、含 softmax 雅可比的反向、loss-free 偏置、Switch 辅助损失、按 block 的 opt-in）、`Backbone::SeqTokenMoe`（短名 `tok-moe`）、界面 agent `AGENT_PPOMCTS_TOKMOE`（权重 `weights/ppomcts_tokmoe_agent.dat_actor/_critic`）、默认 **E=4 / K=1 / 只换最后一层**、`--token-e/-k/-blocks/-aux` 四个旋钮、权重里的 `#TOKMOE:E:K:D:dff:mask` 自描述标记 + `tensor_codec` 白名单、**§5.3 内核第三轮（按专家 gather + 批量 GEMM）**：每前向 1.50× → **0.95×**、每模拟 1.9× → **1.15×**（界面预算 800 → 1400），`test_token_moe` **98 项检查 0 失败**（含 [9] "批量 GEMM == axpy"：前向 6e-8 / 反向 5e-8 / GEMM 路径上重做中心差分 2e-6）、**§6.3 路由诊断**（专家 × 格子 热图 + 路由纯度；BC6k 上实测纯度 **0.452** vs 随机基线 0.25 ⇒ 弱到中等分工，且是**按棋盘位置**出现的，不是棋理分工）、**§6.4 三件棋力实验（200 局配对头对头，双方同预算）**：BC 数据翻倍留出 CE 2.65 → **2.48**（过拟合差减半）但 **50.5%**、材料差 CI [−0.15,+0.04]；**冻结 critic**（`--freeze-critic`）**48.8%**、不冻结的 rl5 **50.5%** ⇒ **三支臂与 BC6k 全部 inconclusive**（§6.0 那次 "rl5 = 25% decisive 退化" 是 20 局 + 对 MCTS 的读数，200 局头对头不重复；同一支臂 100 局→200 局自己就摆动 4~5 点）；**蒸馏 MCTS-800 访问分布**（`--teacher-sims`）标签 top-1 仅 **5.00%**、H(t)=3.63 ⇒ 那个分布近乎均匀、等于在教均匀分布；**§6.5 同 FLOPs 无路由对照臂 `seq-plain`**（**已接界面**：界面 agent `AGENT_PPOMCTS_SEQPLAIN`、下拉框"PPO+MCTS (seq主干/无路由)"、权重 `weights/ppomcts_seqplain_agent.dat_*`、预算 `PPO_SIMS = 1600`）：CE 2.6826（tok-moe 2.6512 ⇒ 路由只值 **0.031 nats**、却要 4 倍 FFN 参数；E8/K2 与 all-blocks 都**更差**），200 局头对头 **52.8%**、材料差 CI [−0.14,+0.08] ⇒ 棋力上分不出差别；**§6.6 评估装置**：`bench_agent_arena --temp=F` + **终局材料差 95% CI**（200 局的分辨力从胜负率 ±7 点提到材料差 **±0.1 子力值**）、**实现期三个坑**（`unique_ptr` 不能 `assign` / dropout 反向不能就地乘 `dCUR` / `#TOKMOE` 不加白名单会"存得下、载不回"）+ **本轮抓到的两个新坑**（`train_ppo` 从来没有 `--lr` 开关 ⇒ 文档里的 rl3/rl4/rl5 其实都跑在默认 1e-3 上；"冻结"只设 `lr=0` 不够，`decay` 也会动权重） |
| [`chinesechess/docs/mixed_opponent_training_2026_10.md`](chinesechess/docs/mixed_opponent_training_2026_10.md) | **混合对手池：训练侧陪练 + 对局侧 B 方混合 agent**（用户口径："实现 mcts, abagent-1,2,3,4 混合对局 …" 与 "增加 B 方混合 agent"）：每局抽一个对手的两条边界（**对手的手不进学习方样本** / 每局换先手）、44 条断言与 200 局直方图、为什么池子的构造单独一个 TU、"新增 .cpp 要加到每个直接列源文件的目标"这个 CMake 坑（本轮又踩一次）、代价（MCTS 800 次迭代 ≈ 1.0 s/手 ⇒ 每轮多 ~30 s）、界面勾选框"混合对手池"与每轮一行 qInfo 读数（实测界面路径 17 s → 50 s）、**§9 对局侧的 `AGENT_MIXED_POOL`**（每局抽一个真 agent 下完整局 / 两边都选池子时各自独立抽样 / 胜负按对手分组记进报告 / 池子每场重算而不是 `static` 缓存）与 **§9.3 那处真实事故**（`AGENT_AB_L1 + (深度-1)` 把"AB-L4"映射成 `AGENT_SACAZ_MOE_MLP`，靠奖励口径变成"学习口径"才暴露；现在由 `RL::MixedPool::matchAbLevelOfDepth()` 显式列出并进断言） || [`chinesechess/docs/conv_resnet_moe_analysis.md`](chinesechess/docs/conv_resnet_moe_analysis.md) | **conv + ResNet + MoE 作为主干的理论分析**（2026-10；§0 已按实测回填）：为什么"conv 是修一个建模错误"、ResNet 为什么是 conv 的必要条件、`LayerNorm`/`BatchNorm` 为什么都不能用、MoE 在 conv 之后是否还值得（**该判断本轮仍未证实/证伪**） |家）：全景数据流与形状表（T=90 每格一个 token / featDim=19 / tokDim=64 / Heads=4 / dk=16 / Blocks=2 / 注意力矩阵 90×90）· 单层内部与公式（**按 key 轴逐行** softmax，输出量级与 T/dk 无关 —— 与旧实现 `1/d_k` 衰减的对照）· 反向的逐步推导与代码函数逐一对应（含按行 softmax 的雅可比）· 参数清单逐项对账（**91,731**/专家；注意力 33,280 / FFN+嵌入 57,939 / LN 512）与初始化口径 · 乘加分解表（**9.67 M**，FFN 占 45.8%）与缓存表（≈1.1 MB/专家）· **12 条设计决策与各自的被否决备选**（D1 为什么新写类而不是改旧的 / D2 为什么按格切 token / D3 为什么逐格投影输出 / D8 为什么要重跑前向才能复用 `Layer<>` 的反向 / D10 为什么主体用裸 `float` 数组 / D11 为什么不整除就 abort …）· 与旧 `TransformerBlock` 的逐项对照 · 验证清单（**33 条断言**：21 组有限差分、输入梯度取 `\|ei\|` 最大坐标、置换等变、常量 token、往返、参考审计、**`SeqLayerNorm` 单独验证**）· **§8.1/§8.2**：两个 LayerNorm 抽成 `SeqLayerNorm` 类（10 处接线 → 一行循环）之后的**逐字符等价证据**（FNV-1a 权重指纹 `9a5483d39a42a333` 与 21 组 FD 读数全同）＋ 抽类时抓到的**一处真实数值差别**（旧 `lnFwd` 的 `(float)((x−m)/s)` 是 double 除法，改成 float 就会动数值）· 代码地图与**必须守住的不变量表** · **§8.4 计时口径**（同机同二进制也会漂 5~6 倍 ⇒ 只比"同一进程同一轮"的成对比值 + 对照通道；含 `start /affinity … /wait` 的假读数坑）· **§9.2 代价分解**（反向 = 前向的 7.4~8.1 倍；其中 84% 是 14 次 `fcBwd`、而 `fcBwd` 的 ~85% 是 `MM::ikjk` 的标量分支 —— 实测比手写慢 **12~25×**，两种写法逐位等价）· 已知限制与提速路线（按实测收益重排：先修 `ikjk`，整批 FC 只值 1.00~1.13×）· **§9.4~§9.6 补的三项未做结构项**：**位置编码三种模式**（`SeqPosEnc`：可学 1D=默认逐位不变 / **可学 2D 行列** / **RoPE**（无参数、相对位置），权重文件**自描述**、模式不匹配就 abort）· **dropout**（注意力概率 + 两条残差支路，默认 0 = 不消耗随机数；反向用**同一张** mask，`dV` 必须用乘过 mask 的 P —— 漏掉时冻 mask 的有限差分给出 wq 偏大 15.6%/embed 偏大 24.6%）· **未接线死代码守卫**（`requireWired`：默认禁止 `Attention<N>`/`PositionalEncoder`/`Dropout<Fn>`，并删掉 `net.hpp` 一条与 `else` 一字不差的空分支）⇒ 断言数 33 → **72**|
| [`chinesechess/docs/rl_sync.md`](chinesechess/docs/rl_sync.md) | 与上游 snakeAI `rl/` 的同步、chess 侧的差异、SIMD 之后梯度是否仍正确 |
| [`chinesechess/docs/xiangqi_capacity.md`](chinesechess/docs/xiangqi_capacity.md) | "多少参数量才能覆盖象棋求解空间"（~10⁴⁰ 参数 → 物理上不可能） |
| [`chinesechess/docs/agent_review_2026_11.md`](chinesechess/docs/agent_review_2026_11.md) | **2026-11 的 agent 层代码审查**（agent / RL 内核 / 界面装配三条线）：七条"当场的错"（冻结对手 `shared` 口径、判和局双提交、截断 Φ 双减、top-k 越界、`posOf` 下标、决策锁里读权重…）+ 三个天花板（对象模型 / 评测方法学 / 只做一半的优化）+ 每条都带 `文件:行` |
| [`chinesechess/docs/agent_optimization_plan_2026_11.md`](chinesechess/docs/agent_optimization_plan_2026_11.md) | **上文的可执行计划与执行台账**（30 项：O1–O26 工程项 + C1–C7 思维链项；C7 = 把整套思维链接进 PPO+token-MoE）：每项六个字段（现象 / 证据 / 改法 / **默认口径** / 验收 / 状态）；含逐项编译与套件读数、**O25 的 critic 步长定位**、O19 外部锚点的用法、O17/O18 为何仍挂着 |
| [`chinesechess/docs/code_structure_optimization_plan_2026_11.md`](chinesechess/docs/code_structure_optimization_plan_2026_11.md) | **工程代码结构优化建议（2026-11）**：全仓唯一超 1 万行的文件 `src/chessboard.cpp`（**10639 行**，最近 50 次提交被改 **47 次**、churn 第 1）怎么办。**结论是"先治增长、再搬文件"**：阶段 0 纯文件内部改造（PPO 家族收敛成**一张 spec 表 + 一个工厂**、4 个靠人肉同步的注册 `switch` 改表驱动并**去掉 `default:`** 让漏改变成编译错误、`backgroundTrainLoop` **1216 行**拆 6 段 + 20 个 `bgTrainRound_*`），阶段 1–4 再按功能搬成 **13 个 TU + 1 个内部头**（`chessboard.h` **API 面一位不动**）。含结构地图（9 个功能域 + 6 个 >300 行函数）、跨 TU 符号三类清单（**模板必须进头**否则 `LNK2019`）、CMake 只有 2 处要改、**四道校验**（行数守恒 / **注释逐字守恒** / `dumpbin` 符号集 / `test_match` 314 断言 + 权重哈希）、9 条风险与 5 条止损条件。**另附 PPO 家族的判定**：10 个 agent 类型应为 **2 个类 + 1 张表**，**不要一 agent 一子类**——本仓库在 `SACAZLegacyAgent` 上已经用一次漂移事故（F1 目标网同步率）+ 一条 `static_assert` 把继承封死过 |
| [`chinesechess/docs/rl_plan_optimized.md`](chinesechess/docs/rl_plan_optimized.md) | **三轮讨论收敛出的可执行方案**（过强对手/信心崩塌、和棋率、更新器与回放容量）：逐条"原建议 → 优化后"、数字按本机吞吐重算、明确不做清单、验收标准；**Part 6 是 P0 实施记录**（改了什么 / 怎么跑 / 实测数字 / 下一步） |
| [`chinesechess/docs/tensor_optimization_plan.md`](chinesechess/docs/tensor_optimization_plan.md) | **`Tensor` 优化方案（2026-10，待执行）**：把四轮讨论（对齐后要不要换 `std::vector` / 自建内存池能否提速 / 重新设计该加什么删什么 / 参考 Caffe-PyTorch 有没有更好的办法）合并成 P0–P6 可执行阶段，每条带落点 `文件:行`、依据、代价、风险与**验收标准**，Part 6 是执行台账（没实测数字不算完成）。要点：**内存池上限仅 0.04%**、【实测】构造一次 `Tensor` 恰好 **3 次堆分配**（(19,1) 947~1036 ns）、move 没标 `noexcept` ⇒ `std::vector<Tensor>` 增长 **3.08×**（增长部分 16×）、`embedding` 拷 4 个 float 要 **457~489 ns**（memcpy 的 270~440×）；而**最大的机会不在 `Tensor` 类里** —— seq 骨干 forward 有 **76% 不在 GEMM 上**（注意力 39% + 逐 token 搬运 37%），正好是 Caffe 的 `im2col→GEMM` 与 PyTorch 的 `strides` 视图从架构上就不产生的部分 |
| [`chinesechess/docs/agent_evab_design.md`](chinesechess/docs/agent_evab_design.md) | EVAB 专篇 |
| [`chinesechess/docs/sac_regression_2026_09.md`](chinesechess/docs/sac_regression_2026_09.md) | **SAC 与 59e5233 的回归排查**：根因（隐层激活被换成 `TanhNorm<Sigmoid>`，-26 点）、等价性证明（逐手相同 + 黄金基准）、§7 方法学（评测器不可复现等） |
| [`chinesechess/docs/sac_learn_reward_2026_09.md`](chinesechess/docs/sac_learn_reward_2026_09.md) | **"SAC 边下边学"的实测复核**：用户两份 CSV 的两个口径陷阱、奖励塑形实验（含"最终棋子数"为什么在即时奖励上不可实现）、**§9 训练为什么有害 + α 口径定位（37.5%→82.5%）** |
| [`chinesechess/docs/session_2026_09_sac.md`](chinesechess/docs/session_2026_09_sac.md) | **本轮会话交接件**：P1~P13 问题清单（现象/根因/证据/状态）、①~⑩ 优化清单（依据与效果）、**四项待验证清单（含命令与验收标准）**、方法学教训 |
| [`chinesechess/docs/dev_sacmoetb_2026_09.md`](chinesechess/docs/dev_sacmoetb_2026_09.md) | **分支 `dev-sacmoetb`：TB 专家骨干的结构/收敛/棋力优化** —— ① TB 专家"请求 15 个头却只跑 3 个"的静默降级（`STATE_DIM = 1263 = 3 x 421`）与修法；② "五张网各背一套骨干" → 共享骨干 + 三头；实测每样本训练 3.59x、每模拟搜索 4.99x、参数量 2.50x，**π/Q/V 逐位不变**；权重前缀/默认值的兼容性表。**§2.5 单独回答三个"为什么"**（独立骨干为什么难训练 / 共享骨干为什么有效 / 共享的 8 条代价与副作用），每条都标了【实测】/【本工程已记录的实测】/【推理】/【未测】；§6 列**本轮明确没有得出的棋力结论** |
| [`chinesechess/docs/dev_sacmoetb_architecture.md`](chinesechess/docs/dev_sacmoetb_architecture.md) | **上面那一轮的架构图**：8 张 ASCII 图 —— 改动前（5 张独立网）与改动后（共享骨干 + 三头）的整网结构、`SparseMoE` 与 `TransformerBlock` 专家内部、头数被静默降级的机制、一次 MCTS 叶子估值的前向次数、一个训练样本的梯度流、两个口径的权重文件布局、一次决策的调用总览 |
| [`chinesechess/docs/dev_sacmoetb_strength_2026_09.md`](chinesechess/docs/dev_sacmoetb_strength_2026_09.md) | **上面那一轮的棋力验证（对 MCTS 与 ABAgent level=1 对弈）**：新工具 `bench_sacmoetb_train`（固定开局集 + 成对换先 + 95% 区间 + 材料差诊断，且**逐行可复现**）；**十二条训练臂（各 60 局自对弈）没有一条量出棋力改善**；**等时间配对实测：对 MCTS 的得分率从 38.1% 提升到 47.5%（配对差 +9.4 个百分点，t=2.35，p≈0.021，80 局配对；胜局 0 → 10），对 AB L1 只有 +1.9%（t=0.54，不显著）** —— 也就是说第一轮那 6.45 倍提速（175 ms 预算下 8 次 → 55 次模拟）是一条**实测显著**的棋力提升；并把"训练推不动"从"数据不够"变成可读机制 —— **熵偏置 α·H ≈ 1.9 是游戏值域的两倍**，把 44% 的 TD 目标顶到钳位边界、把 0.029 量级的子力信号淹掉，而拿掉它 critic 又会塌成 0（两件事耦合）。另含：**§7 逐条实测了"critic 用 tanh / 奖励用 tanh 塑形 / α 用 Gumbel 调"三个提议**（都不能解决问题 —— ① 让 Q 间距掉 68%、② `tanh(0.029)` 就是恒等、③ 让被夹比例从 6.4% 涨到 23.7%），并由此得到 §7.3 那条反直觉结论：**`αH` 现在不是要拆掉的东西，而是唯一让 critic 不塌成 0 的脚手架**，真正的出口是"让 `E[minQ]` 在低数据量下非零"（更多数据 / 把子力或引擎评分蒸馏进 critic）；以及 §5.0 的一个工具缺陷修正：`MCTS` 构造函数会 `srand(time())` 覆盖 `--mcts-srand`，修之前所有 MCTS 读数都不是配对的 |
| [`chinesechess/docs/sacmoetb_independent_classes_2026_09.md`](chinesechess/docs/sacmoetb_independent_classes_2026_09.md) | **把 SAC+AZ+MCTS 的稀疏 MoE 两支拆成"独立类"（用户口径）**：`SACAZMoETbAgent`（TB 专家）/ `SACAZMoEMlpAgent`（MLP 专家）与 `SACAZAgent`（纯 MLP）/ `SACAZLegacyAgent`（59e5233 还原版）**互不继承**，改一个文件碰不到另一个；全链路接线（CMake 14 个目标 / chessboard 注册 / **界面下拉新增 `AGENT_SACAZ_MOE_MLP`** / 5 个 bench 工具抽成模板 / 测试），工具侧接线收敛到 `test/sacaz_variants.h` 一处（变体枚举 + `withSacazAgent()` + `MoeInfo`/`TbHeadInfo` trait + `AnySac`）。**验证**：① 四个骨干的指纹与拆分前**逐行相同**（`bench_sacaz_vs_ab --depth=1`，含专家路由直方图）；② 训练侧**逐字节证据** —— TB 支拆分后存下的权重哈希与拆分前**完全相同**；③ `test_sacaz` **385 项断言 0 失败**（`[15b]` 奖励断言对三个类各跑一遍）；④ 全量构建 339/339；⑤ `ctest` 13/14（唯一失败是 `test_match` 的**预算过期** Timeout，改动前日志同一条，实测 314 断言 0 失败/1608 s，已把 TIMEOUT 900→2700 并写明依据）。**接线时抓到两个真 bug**：① `moeDense` 构造之后赋值 = 静默空操作（`dense-tb` 实际跑的是稀疏，topK=1/3305 次前向 vs 拆分前 topK=4/13804 次）；② 逐字副本让三个类**共用同一个 `sharedWeightPrefix()`** ⇒ 拆分后两个骨干会互相覆盖权重（已按类分开，且 TB 保留历史值以不动界面存量模型）。另含 §6 回答"**mlp 专家用独立骨干会不会更好**"：共享骨干参数少 2.48x、每步快 5.0x、训练快 2.7x，棋力上独立骨干无任何优势证据（16 局 34.4% vs 37.5%，分辨不了） |
| [`chinesechess/docs/moe_gate_experiment_2026_10.md`](chinesechess/docs/moe_gate_experiment_2026_10.md) | **MoE 门控优化方案与受控实验**（`bench_gate_moe`，新工具）：把三个门控变体做进 `RL::SparseMoE`（**线性/MLP × softmax/标准 logistic × 无辅助损失偏置均衡**，默认路径**逐位不变**），并分三段验证。**[1]** 四条路径的解析梯度对有限差分**全部通过**（相对误差 1e-4~3e-3；MLP 模式下 `wg/bg` 两侧**恰好为 0** = 线性门控确被旁路）——过程中该工具**自己抓出一个真 bug**：`MM::ikkj` 是累加语义，MLP 分支的 `hGatePre` 漏了清零，导致门控输出跨前向次发散。**[2]** 两个**事先写下预测**的合成任务（线性可分 vs XOR 型区域 × 8 种子）：**MLP 门控确实买到"路由纯度"**（0.625→0.866；0.407→0.718）**但代价是负载更不均衡**（MaxVio 0.30→1.43~1.79、有效专家 3.9→2.0~2.5）——"更好的路由"与"更均衡的负载"在这份代码上**相互拉扯**；一条预测**被推翻**（线性可分任务上 MLP 并非无收益）。**[3a]** 同一门控、同一输入模长、**只换分布**：真实棋局状态 MaxVio 均值 **2.438** [1.10, 2.99]、有效专家 **1.60**，同尺度高斯 **0.134**、**4.00**（15 次里 15 次都是 4）⇒ **不均衡是状态分布几何的性质（真实状态随机对平均余弦 0.9032，几乎共线），不是门控结构的性质**，且用 14 秒、不用 TB 专家、不跑 MCTS 就复现了生产 agent 的偏斜读数。**[3b]** 把均衡当**唯一目标**优化门控：softmax + 辅助损失**即使 coef=10 也拉不动**（MaxVio 恒为理论最大 3.000、有效专家 1.00，而"门控迁移量"0.46~1.02 说明**梯度确实在动**），根因是**梯度正比于饿死专家自己的门控概率（≈0）**，放大系数乘的仍是 0；而**无辅助损失偏置**（不改梯度、只改 argmax 比较项）做到 **MaxVio 0.29~0.32、有效专家 4.00**。**更正一条先前推理**：softmax 耦合减项的"自动救援"只在**未饱和**区间成立，一旦饱和 `dz_c ∝ g_c → 0` 恰好失效。**回归**：`test_sparse_moe` 82/0、`test_sacaz` 452/0，同命令两次**逐行相同**（显式 `Random::setSeed`）。**明确没有得出的**：棋力结论（未跑 60 局训练臂与锚点 Elo）、[3b] 的 lossfree 档门控按构造冻结（隔离而非完整训练）、[3] 用的是随机走子而非 MCTS 分布。**§8 第二轮：把建议 1 落到两个 MoE agent 上** —— `SACAZMoETbAgent` 与 `SACAZMoEMlpAgent` 都加了 `lossFreeBias` / `lossFreeBiasRate`（默认关）与训练侧/推理侧分离计数；载具分别是 `bench_sacmoetb_train --lossfree-bias=1`（TB）与 `bench_sacaz_vs_ab --backbone=moe-mlp --lossfree-bias=1`（MLP，它是唯一支持四个骨干变体的工具，走新增的 `MoeBias<T>` trait）。**端到端实测**：TB 支训练侧 MaxVio **0.963 → 0.009**（最小份额 0.129 → 0.247）；MLP 支（8 专家、20 局热身、aux 保持构造默认 0.1）**0.318 → 0.006**（最小份额 0.102 → 0.124），推理侧也一起改善（0.250 → 0.225）；**偏置与 aux 可叠加**，不必先关掉辅助损失。**过程中修掉一个测量缺陷**：第一版按 `forward(x, inference)` 的标志位拆训练/推理，跑出来"推理侧"恒为 **0** —— 因为几个 SAC 骨干的搜索路径调的是 `trunk.forward(state)`（`inference` 用默认 false），改成**批边界**口径（`accumulateTrainBatch()` 在 `learnBatch` 训练循环之后累计）才正确。**默认值故意没翻**（本工程"默认逐位不变"的惯例，翻转是一行，见报告 §8.5）。回归：`test_sparse_moe` 82/0、`test_sacaz` 452/0。**§8.5 `chess` 程序已开启**：类的默认值仍是 `false`（bench 工具与历史读数保持可比），但**界面这一层已按建议 1 开启** —— `chessboard.cpp` 里与 `applyRewardMethod` 同形的 `applyLossFreeBias()`（常量 `SACAZ_MOE_LOSSFREE=true` / `RATE=0.01f`）被调在**四个点**上（两个构造工厂 + 两个后台训练 clone；漏掉 clone 会让训练用的那一支与决策实例不是同一个东西，而权重往返看不出来 —— 偏置不进权重/不进 `paramCount`/不进指纹）。`SACAZMoETbAgent::selfCheckReport()`（界面"模型自检"面板）新增路由均衡口径与训练侧/推理侧分离负载，让开关可审计。`SACAZLegacyAgent`（59e5233 还原版）**故意不加**（那个类的意义就是复现旧行为）。`chess.exe` 已重建并启动冒烟通过 |
| [`chinesechess/docs/llm_asm_borrow_plan_2026_12.md`](chinesechess/docs/llm_asm_borrow_plan_2026_12.md) | **借鉴 `llm.asm`（纯 x86-64 NASM 的 LLM 推理/训练工程）的优化方法评估（2026-12）**：结论是**只有 2.5 条可借鉴，且最强的一条不是"纯汇编内核"而是"权重存储位宽"**。**【实测】**（同机配对，探针 `test/probe_llm_asm_cpu_main.cpp` / `test/probe_llm_asm_gpu_main.cpp`，两者都带 fp64 参考对拍）：GEMV 换 Q8_0(int8×int8) 在 2.4 MB 权重上 **2.83×**、16 MB 上 **7.13×** —— 而 fp32 在那个形状上已经跑到 **32.4 GB/s / 9.25 GB/s**，说明瓶颈是字节不是算力，正是 `agents_design.md:2568-2577` 那堵墙的另一种形态（L3 常驻区加累加器只值 1.11×，DRAM 区 0.97×）。`matMul64` → **6×16 / 12 累加器**实测 **1.31–2.06×，且与现装内核 `max|err|` 每一位相同**（每个输出元素仍按 k 升序累加 ⇒ 不动 golden 值；**已实施 ＝ R1.6 + R1.7，见该文 Part 11 / Part 12**：`matMul64` / `kikj` / `ikjk` 三个内核共 40+ 形状**字节级**相同、`ctest` 40/40、`probe_seq_cost` 端到端 fwd+bwd **1.59×**（其中 `fcBwd` **1.68×**）；顺带修掉一个基建事故 —— `CMakeLists.txt` 的头文件依赖 glob 漏了 `src/rl/simd/` 与 `src/rl/gpu/`，改 SIMD 内核时 `ninja` 会报 "no work to do"（该构建树里 612 个 obj 全是 `#deps 0`））；`dot()` 换 4 累加器 1.38–2.24×（会动舍入）；**`useBlocked` 的 `≥128³` 门槛让分块内核在本仓库实际形状上从不生效**（`90×64×192 = 1.10M`、`90×48×48 = 0.39M` MAC）。**GPU 侧结论与直觉相反**：`__local` 分块 **0.89–0.99×**、fp16 权重 GEMM **0.54×**（反证 `rl_gemm_batch` 已到 894–1021 GFLOP/s 且**不是带宽受限**，而是发射/寄存器受限 ⇒ `gpu_acceleration_recommendations_2026_11.md:72` 的"3–7× 空间"对它不成立），唯一白捡的是 **GEMV 按 K4 分派**（K=1710 用"一行一 workgroup + `__local` 归约" **1.96–3.08×**，而 K=64 的策略头反而**慢 3.2×**）。**明确不做**：零 libc 线程池（已 4–6 worker + 带宽墙 ⇒ 负收益，`agents_design.md:2553-2560`）、2 MiB 大页、手写 PTX/SASS、INT8 训练路径、用 x86 汇编优化宿主侧 enqueue（10.4 µs 是驱动+PCIe 固定成本）。**FP16 旁挂副本的 parity 已过（R1.9，`probe_fp16_parity`）**：真实权重（`weights/ppomcts_agent.dat`，530 MB / 104M 参数）做 fp16 往返后 `max|Δp|`=**5.4e-5**、`max|Δv|`=**8.3e-5**、**40/40 局面策略 argmax 与 MCTS 选点都不变**、零溢出；对照通道（不舍入）`Δp=0` 证明装置本身无差异；**200 局 fp32-vs-fp16 对打：得分率 50.2% ± 1.8%**（3 胜 2 负 195 和）⇒ 差异上界约 ±12 Elo。**已实现并实测（R1.10–R1.13，env `CHESS_FP16=1` / `CHESS_Q8=1`）**：`iFcLayer` + 注意力 `wq/wk/wv/wo` 全部 fp16 常驻、前向走 `gemvHalf`（`vcvtph2ps`）⇒ fp16 常驻：critic 前向 **4.94→3.36 ms（1.47×）**、端到端 **5.42→3.91 ms**；**INT8 Q8_0 常驻（R1.13）**：critic 前向 **5.06→2.30 ms（2.20×）**、端到端每模拟 **5.03–5.24→2.40–2.43 ms（≈2.1×）**，40 局面 argmax **40/40**、`max|Δp|=8.2e-5`、**200 局 A/B 对打得分率 50.2% ± 1.8%**（±12 Elo 内无差异，同时 B 快 2.13×）；两个开关**默认关 ⇒ 逐位不变**，也可按 agent 指定（`useQ8Resident` + 再 `loadModel`）。**训练一律 fp32**：实测 6 步更新后探针 V 的 \|ΔV\| 少 **37%**、训练侧 MoE 路由 MaxVio **+52%**（量化前向 + fp32 反向 = 前后向不一致）。所有结论与待办已收敛到该文 **Part 17 唯一台账**。**profile 已落地（R1.8，`probe_sim_cost`）**：本机 **35 ms/模拟**的去向查清了 —— **84.5% 是一次前向（4.54 ms），而这 4.54 ms 是纯带宽**（TB 专家 49.4 MB ÷ 4.54 ms = **11.3 GB/s**，算力只用了峰值 0.2%）；`encodeStateFor` 只占 **0.1%**（3.2 µs）、走法生成 0.8%、树操作 14.5% ⇒ **位宽（FP16/Q8_0）成为唯一的大杠杆**，`dot()` 加累加器降级为可选；顺带修掉 `bench_ppo_sims` 的"总和 ÷ 局数"读数 bug（它把 6.884 ms/模拟 报成了 20.583 —— 历史文档里引它的 ms/步 要 ÷每方步数 重读） |
| [`chinesechess/docs/loop_transformer_agent_2026_12.md`](chinesechess/docs/loop_transformer_agent_2026_12.md) | **用循环 Transformer（Loop Transformer）实现 agent 的可行性分析（2026-12）**：结论分三档 —— ① **内核/接线可行且便宜**（在 `SeqTransformerExpert` 上把"块堆叠"换成"块循环 ×K（权重共享）"，复用现成 BPTT/优化器/存盘，估算 ~1 天内核 + 1 天接线与测试）；② **棋力低预期**（本工程唯一测出过棋力的杠杆是模拟次数 40/64/120 → 42.2%/50.0%/62.5%，循环 K 次把每模拟代价乘 ~K，与 MCTS 抢同一份预算；token-MoE 与共享 trunk 等结构增量在 200 局配对上全部 inconclusive）；③ **"Ouro 式 LLM agent"不在本栈**（收益来自 7.7T tokens 级预训练）。给出四个单变量 A/B 臂（A0 1 块 / A1 2 块堆叠 / A2 1 块循环 ×2 / A3 2 块循环 ×2）、权重自描述 `LOOP:k` 标记（**A3 与 A1 的 paramCount 相同** ⇒ 不加标记会静默加载新语义，与 `POS2D`/`#TOKMOE` 同一坑）、P0–P3 探针路线与 Go/No-Go 闸门（等模拟 vs 等墙钟双口径、decisive ≥ 40 / 胜率 ≥ 55%）、以及"明确不做"清单（不动 C7 默认档、不替代 MCTS、不提前接界面）。**【外部】**证据：Ouro（R=4 / 7.7T tokens / T=4 最优、T>4 外推下降 / 退出门与 1/4 KV 缓存）、Huginn 循环深度（3.5B / 800B tokens、测试时扩到 ~50B 等效算力）、Universal Transformer ACT、Looped Transformers as Programmable Computers。**§8 追加 2026-12 问答记录**：预计推理时间（A2 与现役同墙钟 ≈6 s、A3 ≈12 s 或降 sims 保持 ~6 s）、"对象棋值不值得"按目标分档（棋力不值得优先做、探针值得做 1 周）、循环在象棋里的四个落点（叶子 critic / 扩张先验 / 根策略 / 训练前向）与优势排序（等算力深度旋钮 + 隐式迭代加深假设）。**【2026-12 已实现】**：`test_loop_transformer` **34 断言 0 失败**（loopK=1 与堆叠**逐位相同** / 共享参数 K 次迭代的梯度**累加**经中心差分（A2 最差 3.4e-3、A3 7.9e-3）/ `#LOOP:k` 标记两个方向错配均 abort（退出码 3）/ 每迭代增量 ‖X1−X0‖²=8.3e2、‖X2−X1‖²=1.2e3 且 FIN==X2 逐位）；`Backbone::SeqLoop`（1 块 × `--loop-k`，SeqLoop 上 <1 响亮 abort）+ `train_bc --agent=ppo-seqloop` / `train_ppo --backbone=seq-loop` / `bench_agent_arena --backbone-ppo-a/b=seq-loop --loop-k-ppo-a/b` 已接；**P1 冒烟**（300 局面软标签 BC，三臂同协议、训练段均 2.9 s）：A0 seqplain / A2 seqloopK2 / A1 seq 的留出 CE = 3.0107 / **2.9378** / 3.0225（A2 vs A1 −0.085 nats、top-1 同 21.67% ⇒ **inconclusive**）；下一步只看 P2 等预算 arena 200 局闸门（§6），不过就按 §4.4 止损，不接界面。**P2 等模拟 gate 已跑（2026-12，200 局配对、同 sims=200、两侧各自 BC300 载入）**：A2 seq-loop K=2 vs A1 seq = **67 胜 / 64 胜 / 69 和**，得分率 **50.7%**（Wilson [43.9%, 57.6%]），decisive 131，材料差 95% CI **[−0.13, +0.05]**，每步耗时 1.00x、总 56.2 min ⇒ **No-Go（50.7% < 55%，CI 跨零）**：按计划**停**（不接界面 / 不动 C7 默认档），结论记 **inconclusive**（与 P1 的 −0.085 nats 同向；未跑口径 ② 与 A3，理由见文档 §9.4）。**【2026-12 接入界面】**：用户口径要求"接入 chess 程序" ⇒ 新 agent **`AGENT_PPOMCTS_SEQLOOP`**（下拉框 "PPO+MCTS (seq主干/循环深度)"）已接：`Backbone::SeqLoop`（1 块 × loopK=2 权重共享）、权重 `weights/ppomcts_seqloop_agent.dat_actor/_critic`（`#LOOP:2` 标记，与 seq/seqplain 互不通用）、预算 `PPO_SIMS`、2d 位置编码、**不拿** C7 思维链档位；接线落点 11 个文件（枚举 / `kPpoVariants[]` / 实例 / 存读 / 预加载 / 后台训练 / 决策 / BC / 自检 / 主窗口 / test 的登记表）。验证：`test_gui_seq_wiring` **89 断言 0 失败**、`train_bc --pos=2d` 存盘 → `bench_agent_arena --pos-ppo-a=2d --load-a=...` **载入成功**（`POS2D` 与 `#LOOP:2` 并存）、GUI 启动 10 s 存活；**棋力结论仍是 §9.4 的 inconclusive**（接界面只代表可对弈/可训练/可读数的通道已通）。 |

**§12（同一份文档）＝ 同一套均衡落到 PPO 骨干上**（用户口径："目前 ppo agent 的 MOE 负载不均衡，先修复这个问题"）。此前 PPO 这条**只有辅助损失** —— `RL::PPO` 里没有任何偏置回路，`PPOMCTSAgent` 也没有门控结构开关，于是 §3b 那条"只靠辅助损失拉不动负载"的结论在它身上**完全没被处理**。新增：`RL::PPO::moeLossFreeBias` / `moeLossFreeBiasRate`、`finalizeMoeBatch()`（批边界 = "记训练侧计数 + 走一次偏置回路"，且**必须在 `addAuxGradient` 之前** —— 后者末尾会清批统计）、`applyMoeBiasUpdate()`、`moeUsageSplit()`、`moeBiasSnapshot()`、`enableMlpGate()`，三条学习路径（`learnFromReplay` / `learnSelfPlay` / `trainStep`）都接了 `finalizeMoeBatch()`；`PPOMCTSAgent` 上同名的转发（`setLossFreeBias` / `enableMlpGate`（含幂等守卫）/ `moeUsageSplit` / `moeBiasSnapshot` / `resetMoeBatchStats`）；界面侧 `chessboard.cpp` 的三个常量（`PPO_MOE_LOSSFREE` **默认开** / `PPO_MOE_LOSSFREE_RATE=0.01` / `PPO_MOE_MLP_GATE_HIDDEN` **默认关**）+ `applyPpoBalance()` 唯一一处写法，接在 **14 个** PPO 构造点上（两个预加载、工厂两个 case、决策路径兜底 ×4、按需建网 ×2、后台兜底 ×2、训练 clone ×2 —— 漏掉 clone 会让"训练用的那一支"与决策实例不是同一个东西，而权重往返**看不出来**）。新工具 `bench_ppo_moe_balance`（七个臂 = 线性/MLP 门控 × 两条均衡路都关 / `aux=0.1` / `aux=10` / `aux`+偏置）跑**真自对弈 + 真 `learnFromReplay`**，读数按**批边界**拆训练侧/推理侧。**实测（两种子 20240901/777，各 20 局 × 30 手 × 24 模拟采数据 + 200 次批学习；MaxVio 0 = 完美均衡，E=8 时理论最大 7）**：`none` 0.183/0.186、`aux`（**现状默认**）0.050/0.073、`auxStrong` 0.020/0.029、**`lossfree` 0.041/0.046（最小份额 12.1%/12.1%）**、`mlp` 0.265/0.331、**`mlpFree` 0.059/0.072**、`mlpNone` 0.364/0.516。⇒ ① **MLP 门控单独用反而更偏**（是线性对照的 2~3 倍，与 §3[2] 的预测同向），**配上偏置均衡后回到 0.06~0.07（改善 5~7 倍）**；② 偏置臂在两个种子上都优于现状默认。**明确没有得出的**：棋力结论（**本工具不测棋力**，只回答"负载平不平"）；也**不能**说"辅助损失没用" —— 本工具里 `aux=10` 同样把训练侧拉到 0.02~0.03（口径与 §3b 的"冻结数据、只优化门控"合成设定不同），偏置胜在"用 1/1000 的系数、且**不往主目标注入任何梯度**"。还复现了 SAC 支那条提醒：**"偏置均衡"不等于"到处都均衡"**（推理侧由门控初始化与状态分布主导 —— 种子 777 的 MLP 支采集期推理侧 MaxVio 直接是理论最大的 **3.000**，训练批的均衡拉不动它）。**同轮又一次栽在"读数会说谎"上**（这是该文档第三次）：第一版把训练侧按 `moeUsageSplit` 的逐批增量算，跑出"`none` 臂训练侧 158 万次前向、推理侧 0"与"另一臂训练侧 0、推理侧 22160 次"**两种都错**的读数 —— 根因是 `usageBatch` = "自上次复位以来**所有**前向"，采集期的推理前向被算进了第一个训练批；修法两条缺一不可：在"采集/学习"边界显式划一刀（`PPOMCTSAgent::resetMoeBatchStats()`，**不影响任何数值**）+ 逐批改用 `moeUsage` 增量。回归钉：`test_ppomcts` **§[14]** 四条断言（`setLossFreeBias` 必须落到 `ppo` 的真源、`enableMlpGate` 幂等（第二次调用后骨干逐位不变）、开偏置后 `biasGate` 必须被推动而关时无快照、同种子两次关偏置跑出的最大份额与前向数完全相同）。**顺带回答用户那条口径**（"参考 SAC agent 使用三层 MLP 作为 MoE 的 gate 网络"）：已落地（三层 `d_model -> hidden(tanh) -> E`，与 SAC 两支同一个接口）但**默认仍关** —— 它不是均衡手段（方向相反）、会让存量权重作废（形状变了 ⇒ `Net::load` 拒载）、棋力无结论；正确用法是**与偏置均衡配对**。要开就改一处：`PPO_MOE_MLP_GATE_HIDDEN = 0` → `64`，然后必须重训这两支 PPO 权重 | **§13 ＝ PPO 的 TB 专家与 top-k：4/1 → 8/2**（用户口径："增加 ppo agent 的 TB 专家与 top-k 数量"，与 §9 对 SAC 的要求同型）。改的是 `src/rl/ppo.h` 顶部两个**编译期常量**（`PPO_MOE_EXPERTS` 4→8、`PPO_MOE_TOPK` 1→2），所以存量 `weights/ppomcts_agent*` 全部作废（`Net::load` 的参数量守卫**明确拒绝**）。 **实测代价**（新工具 `bench_ppo_backbone_tb` + `tools/measure_peak_working_set.ps1`，§13.2）：参数量 **76 M → 207.8 M**（actor 104,141,772 / critic 103,615,337）、**20.1 ms/模拟**（界面 400 模拟 = **7.99 s/步**）、批学习（批 32）2.9 → **5.8 s**、峰值工作集 **3,301 MB**、权重 530 MB → **1,057 MB**、界面冷启动 **29.5~30.0 s → 40.0 s**（PPO 那一组 9.0 → 17.6 s）。 **负载：E 越大越偏，所以 §12 的偏置均衡是配套前提** —— 同一副新骨干上的 A/B（8 局 × 12 手 × 12 模拟，每局 8 次批学习）训练侧 MaxVio **0.900 → 0.120**（最小份额 8.7% → 11.2%），推理侧反而略差（0.674 → 0.852），又一次复现"训练侧均衡不能外推到推理侧"。 **§13.5 那个取舍必须说清楚**：top-k 那一半是拿**模拟次数**换容量，而模拟次数是本工程唯一测出过棋力的杠杆（40/64/120 → 42.2%/50.0%/62.5%）；`PPO_SIMS` **故意没跟着改** —— 400 模拟 = 8.0 s/步，降到 **160 ≈ 3.2 s/步**（深挖余量只剩 4× 分支数），想"又快又深"就换 `PPO+MCTS (MLP专家)` 那一支（0.22 ms/模拟，1600 模拟 ≈ 0.35 s/步）。 **明确没有得出的**：棋力（本工具不测棋力；§9 在 SAC 支上量过同型问题，32 局只分出 4 局胜负、两组 95% 区间全跨 50%）。 **§13.6 两个"不报错只是结果不对"的坑**：① `#include <windows.h>` 的 `wingdi.h` 有 `#define PLANES 14`，而 `ppomcts_agent.h` 有一个成员 `PLANES`（19 个平面）—— 一撞之后**报错点在 agent 头文件里**（`error C2059`），病灶却在测量工具的 include 上，所以内存改由外部采样器量；② `learnFromReplay` 的步数**必须封顶**（每步要为 64 条样本各跑一遍 actor+critic 的前向+反向，207.8 M 参数上是 GB 级权重流量），第一版工具"能学多少学多少"跑了 **16 分钟还没结束**，并补上 `setvbuf(_IONBF)`（块缓冲会让被 kill 的进程一个字节输出都不留）。 |

| [`chinesechess/docs/sacmoetb_pos_reward_2026_09.md`](chinesechess/docs/sacmoetb_pos_reward_2026_09.md) | **按局面动态分配"吃子 / 杀将"两个奖励权重（`rewardShape = 3`）**：用户口径"前期加强吃子奖励、后期重杀将奖励，两者都不应忽视"，以及**第二轮的修正**——"分阶段太过思维定势，因为局势是反复变化的，参考棋子的**数量与价值**评估局面来动态调整比例"。做法：把单调的"阶段钟"换成**局面评估 e**（`f_值` 剩余价值 + `f_数` 剩余**个数** + `f_势` **相对**子力差，默认三因子等权），两个倍数 `m_mat = 1 + matBoost·(1−e)` / `m_mate = 1 + mateBoost·e` 在默认 0.5/0.5 下**之和恒为 2.5** —— 即"固定奖励预算按局面动态分配"；两条都**永不归零**。含：为什么"个数"是独立一维（同样 1.0 价值，两个车 vs 十个兵对杀棋难度不同）、为什么优势用**相对差**（局势反复时 e 会**回摆**）、量纲不变量（`matBoost < 1.857`，默认 0.5 → 0.525 < 1.0）、以及**已知代价**：终局加权与 γ=0.99 折现方向相反，"磨到残局再杀"在 `Δ < 100·ln(1+boost)` 手内折现价值更高（b=0.5 → 40 手）。工具：`bench_sacmoetb_train --reward-shape=3 --pos-mat-boost=.. --pos-mate-boost=.. --pos-score-mode=..`；回归：`test_sacaz` **[15b]** 的 39 条断言；默认路径与 9706e82 **逐行相同**（只多一行配置打印）。**实测四条臂（各 60 局自对弈 + 16 局/锚点）**：吃子那一半有作用（对 AB 材料差 −2.51 → −2.26、对 MCTS +0.19 → +0.51，得分率一正一负都在噪声里、**没有棋力结论**），**杀将那一半完全没作用**；根因是一条新发现 —— **训练里"终局通道"极稀疏（当时实测为 0，§10.4 已更正为"协议特定、0 ~ 0.14%"）**：`TrainDiag` 新增的 `doneSamples/decisiveSamples` 实测 12 局自对弈（11296 样本）**done 样本 = 0**（`trainSelfPlay` 走到 120 手截断、截断步 `done` 仍为 false），于是 `mateBoost` 从 0 开到 10 存下来的权重**逐字节相同**（同一口径下 `matBoost` 0 vs 0.5 权重立刻不同，是阳性对照；换到 MoE-MLP / 60 局热身那个协议上 done 有 53/37504 = 0.14%，同一对照下权重**不同**：`221FB956…` vs `D419EF76…`）。⇒ **"后期重杀将"在自对弈里的作用面极窄（信号在万分之一的样本上），不是加权不够**；出路四条：让自对弈打到真终局（残局课程/换陪练）、把杀将信号搬到**即时**通道（将军/威胁的每步塑形）、把评分蒸馏进 critic、或**走人机对弈那条终局通道**（**§11**：人把 AI 将死时也会交付终局样本，`TrainDiag::externalTerminals` 是它的读数）。 |

---

## 参考优化仓库（GPU / 张量内核）

本工程的张量内核与 GPU 评估借鉴/对照过两个外部仓库。**只作参考，代码不是它们的拷贝**
（例外是 `src/rl/simd/` 下那两对 SIMD 内核头文件 —— 它们从上游原样引入，来源在文件头已有标注）：

| 仓库 | 用在哪 | 判定 |
|------|--------|------|
| [FluidX3D](https://github.com/ProjectPhysX/FluidX3D)（C++17 + OpenCL 的 LBM 求解器） | `src/rl/gpu/opencl_dyn.hpp` 的调用序列（枚举平台 → Context/Queue → 缓冲 → kernel）与 `src/rl/gpu/backend.*` 的"权重一次性上传、常驻设备"思路；逐项可行性评估见 `chinesechess/docs/gpu_opencl_port_feasibility_2026_11.md` | **只移植方法、不移植内核**（它的流-碰撞 stencil 与这里的 GEMV/GEMM 不是同一类问题）；许可证是 **non-commercial**（见其 LICENSE.md：禁止商用/军用），商用需重写封装 |
| [N-spirits](https://github.com/WorldEditor50/N-spirits) | `src/rl/simd/` 的 SSE2/AVX2 张量内核与 `simd_ops.hpp` 的分派结构**原本就来自它**（`basic/simd/tensorsi.hpp` + `expt.hpp`）；其 `simcl/` 的 OpenCL 封装**评估后不采用**（每算子同步往返、`localWorkSize = {1}`、unary 路径用未初始化缓冲 —— 实测 `Exp` 直接访问冲突） | CPU SIMD 侧参考；GPU 侧只作反面教材 |
| 本机探针（自写） | `.r1build/gpu_probe/gpu_probe.cpp`（临时目录，gitignored）：启动开销 / 上传带宽 / GEMV、GEMM 的成对读数 | 决定 GPU 方案取舍的实测基线 |

对应交付物：

* **可选 GPU 后端**：`-DCHESS_ENABLE_OPENCL=ON`（**默认开**）会编译 `src/rl/gpu/backend.cpp`；
  运行时经 `LoadLibrary("OpenCL.dll")` / `dlopen("libOpenCL.so")` 加载，**不链接任何
  OpenCL SDK/头文件**。没有 GPU 型 OpenCL 设备的机器上 `RL::gpu::probe().available == false`，
  所有入口返回 false、调用方回退 CPU —— 不改变任何既有行为，也不改变任何既有逐位测试。
* **验证**：`ctest -R test_gpu`（或直接跑 `build/.../test_gpu.exe`）；GPU 不可用时自动跳过
  并 `exit 0`。
* **实测**（`test_gpu`，本机 RTX 4060 / i5-10400F，同轮成对）：权重上传 11.15 MB ≈ 5.5 ms
  （一次性）；GEMV 1710×1710 GPU **61.9 µs** vs CPU 684 µs（**~11×**）；批量 GEMM
  64×1710×1710 GPU **807 µs** vs CPU 39.9 ms（**~50×**）；小批量 16×90×64 GPU 60 µs vs
  CPU 6.8 µs —— **GPU 慢 8.8×**（启动开销主导）。等价性：与 double 参考的最大相对误差
  ≤ 2e-5（容差 2e-3）。⚠ 读数会随负载漂（仓库纪律 `rlcore/docs/seq_transformer_design.md` §8.4），
  只作量级参考。
* **训练批路径的验证**（生产路径未改动；读数见 `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md` §3.2）：
  `bench_ppo_backbone_tb --backbone=tb` 实测 `learnFromReplay(64, 1)` = **2784.6 ms/次**；
  `probe_tb_fwd_bwd` 在真实 `RL::PPO(TbExperts)` 上量到单样本前向/反向 = **4.995 / 13.638 ms**
  （actor；bwd/fwd = **2.73**）⇒ 前向+反向占更新的 **84%**，其余 16%（优化器/清零）是
  "GEMM 变免费也存在的地板"。`test_gpu [3]` 按真实层形状（策略头是 **64→8100**，不是
  8100→1710）测得 64 样本前向 actor **6.89 ms** / critic **4.93 ms** ⇒ 前向+反向的 GPU 估计
  **~44 ms**：**只搬前向/反向 ≈ 5.7×（448 ms 地板），连同梯度/优化器一起留 GPU ≈ 23–47×**。
  `test_gpu [4]`：CPU 逐样本→整批 GEMM 只有 **0.86–1.10×** ⇒ CPU 批量化省不出量级；
  `test_gpu [5]`：200 MB 权重重传一次 **129.8 ms**（actor+critic 每步 +260 ms）⇒ 权重必须常驻。
* **FP16 权重存储（P1'）的实测**（`probe_fp16`，真实形状）：1710² 的 CPU GEMV 带宽 15.7 → 12.8 GB/s
  （**1.63×**），小形状只有 0.8–1.3×（L2 命中 / 短 K 反而更慢）；权重量化漂移 **1.5e-3–6.4e-3**
  （half 的固有精度，是否可接受要 A/B 训练漂移验收）；529.7 MB 权重文件热读 1.3 GB/s（half 存储 ⇒
  加载约减半）。⇒ **有条件落地**（与 P1/P2 乘性叠加，先有 GPU 路径再谈它）。
* **验证矩阵**：24 个优化验证项（V1–V24）的汇总、读数与判定见
  `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md` §8。
* **P1 最小切片（FC 层全设备训练步）**（`probe_gpu_train_step`）：1710²、batch=64、2 步含 RMSProp，
  Y **2.1e-5** / dX **4.2e-4** / 两步后 W **7.6e-8**（容差 2e-3）**等价性通过**；CPU 198.1 ms vs
  GPU **29.5 ms（含回读）= 6.7×**。链路 = `gemm_batch`(前向) → `gemm_batch_t`(梯度**留设备**) →
  `gemm_batch_x`(输入梯度) → `rmsprop_update`(设备侧优化器)。⚠ RMSProp 冷启动 v=0 时更新量是
  `lr·sign(g)`、g≈0 的格子会因末位差异翻转符号（不是内核错）——探针用 v0 播种规避。
* **P1 层链（两层 + tanh + 两个 RMSProp）**（`probe_gpu_mlp_chain`）：FFN 形状 1710→360→1710、
  batch=64、2 步，out **4.4e-5** / dH **3.4e-6** / dX **7.3e-5** / W1·W2 **~4e-8**（容差 2e-3）
  **通过**；CPU 47.7 ms vs GPU **16.2 ms = 2.94×**（中间量仍经主机中转，直连后更快）。
  ⚠ 验证时**不要**用 `dOut = out − target` 当上游梯度：量级相近时抵消会把 4e-5 的 out 误差放大到
  dX 的 1.5e-2（`test_gpu [7]` 已把 `gemm_batch_x` 单独钉在 2e-6，证明那不是内核错）。
* **设备侧 softmax（actor 头的 `Layer<Softmax>`）**（`probe_gpu_softmax`）：平坦版（8100/1710/64）
  前向/反向误差 **4.2e-09 / 2.3e-09**（容差 2e-3）；**行式** `softmax_rows_forward/backward`
  （64 行 × 8100，每行一个 workgroup、一次往返）与逐行平坦版**逐位相同**，fwd **2.0 ms** /
  bwd **3.3 ms**，而逐行调用要 **31 ms/31 ms** ⇒ **每行 0.49 ms 的设备往返是主要成本**，
  生产形态必须用行式接口（这条与 GEMM 的"批量 + 常驻"是同一条教训）。
* **设备常驻链（零主机往返）**（`probe_gpu_chain_dev`）：新增 `GpuAct`（设备端 [rows][cols] 激活，
  列补齐到 64）+ `gemm_batch_acc` / `gemm_batch_t_acc` / `gemm_batch_x_acc` / `tanh_act` /
  `tanh_grad_act`，FFN 链只有入口 upload、出口 download 两个主机边界：out **3.8e-5** /
  dX **5.6e-5** / W1·W2 **~4e-8**（容差 2e-3）**通过**，CPU 47.5 ms vs GPU **15.2 ms = 3.12×**
  （主机中转版 16.2 ms）。⚠ **只省 ~6%**：大 GEMM 主导的链上，省往返不值钱 ——
  收益要到"很多小层"（attention 头、TanhNorm、MoE 的小专家）才显现。
* **设备侧 TanhNorm\<Sigmoid\>（高频小层）**（`probe_gpu_tanhnorm`）：对照**生产层**
  `RL::TanhNorm<RL::Sigmoid>` 的 forward/backward（1710→360，batch=64）：o **6.6e-6** /
  ei **1.3e-6** / g.w **9.3e-7** / g.b **3.4e-7**（容差 2e-3）**通过**，CPU 16.5 ms vs
  GPU **5.0 ms = 3.30×**。设备侧 = `gemm_batch_acc` + `tanhnorm_act` + `tanhnorm_grad` +
  `gemm_batch_x_acc` + `gemm_batch_t_acc` + `col_sum`，一个 360 维层只多 2 次元素级启动 + 1 次归约。
  ⚠ `Sigmoid::f` 的斜率是 **1.702**（`df(o)=1.702·o·(1-o)`），内核逐字照抄。
* **设备侧多头注意力（MHA 块，TB 专家 90.4% 的参数量所在）**（`probe_gpu_attention`）：
  对照**生产层** `RL::MultiHeadAttention<15,true>`（d_model=1710 = 15 头 × d_k=114，z 是
  12996 元素的**整块** softmax），batch=64：
  * [A] 权重 ×0.05（训练量级）：max|Δ|/RMS ≤ **1.7e-05**，CPU 938.9 ms → GPU **78.2 ms（12.0×）**；
  * [B] 权重 ×1.0（uniform(-1,1) 原值）：max|Δ|/RMS ≤ **6.2e-04**，CPU 3578.2 ms → GPU **76.8 ms（46.6×）**。
  设备侧只用 6 类算子拼出整条 MHA（没有逐 head 往返）：`gemm_batch_acc`（q/k/v/o）、
  `outer_device`（q·kᵀ、e·vᵀ）、`softmax_rows_act`（整块 softmax）、`matvec_device`/
  `matvec_t_device`（z·v、dz·k、zᵀ·e、dzᵀ·q）、`copy_cols_device`（head↔拼接缓冲）、
  `gemm_batch_x_acc`/`gemm_batch_t_acc`（ei 与各 W 梯度）；新增内核 `rl_small_outer` /
  `rl_small_matvec` / `rl_small_matvec_t` / `rl_copy_cols`。⚠ 两个口径教训：① [B] 的**逐元素**
  相对误差 2.6e-03 不是超标——softmax 近似 one-hot 时大量 `dz≈0`，`|Δ|/(1+|ref|)` 的分母是 0，
  同组数据的尺度归一化误差只有 1.9e-04，所以判定一律用 `max|Δ|/RMS`；② 加速比随权重口径
  在 12×↔46.6× 之间变，而 GPU 侧耗时几乎不变（78.2/76.8 ms）——**报加速比必须同时报 GPU 绝对耗时**。
* **设备侧 MoE 路由 / gather-scatter（E=4, top-1）**（`probe_gpu_moe`）：对照**生产层**
  `RL::SparseMoE<Layer<Linear>,4,1>`（d_model=1710，batch=64）：o **3.5e-6** / ei **7.8e-6** /
  gate **7.3e-7** / g_wg **3.2e-6** / g_bg **1.7e-6** / g.w_e **1.7e-6** / g.b_e **1.2e-6**
  （max|Δ|/RMS，容差 2e-3）**通过**，且**路由逐项一致**（每样本选中下标 + 每路负载计数：
  CPU 16/18/10/20 = GPU 16/18/10/20）；CPU 221.8 ms vs GPU **37.5 ms = 5.91×**。
  设备侧形态 = "**按专家 gather 成子批**"：`gemm_batch_acc`+`add_bias`+`softmax_rows_act`（cols=4）
  → `moe_route`（argmax，并列取第一个，与生产 `gate[i] > bestV` 同口径）→ `moe_order`/`moe_slot`
  （专家分组与反向映射，**不用原子** ⇒ 组内样本序确定）→ 每路 `moe_gather` → 专家前向 →
  `moe_scatter`；反向 `row_dot`+`put_indexed`+`softmax_rows_bwd_act` 得门控梯度，专家侧
  `moe_gather`（行缩放=gate）→ `gemm_batch_t_acc`/`gemm_batch_x_acc` → `moe_scatter` 归并 dX。
  ⚠ 两个坑都记在文档里：① 下标/计数这类 `[S][1]` 小向量的**行跨距是补齐后的 64**，核里必须显式
  收 `STRIDE`（第一版按平坦寻址，路由结果 20/0/0/0 而 gate 概率却一位不差 —— 这就是那个 bug 的指纹）；
  ② E=4/top-1 下每路只有 ~16 个样本，但子批 GEMM 仍按 64 行补齐网格 ⇒ **每路算了 ~4 倍无效行**，
  当前 5.91× 里含着这份浪费。
* **设备侧完整 TransformerBlock 专家（TB<15,360>，前向+反向）**（`probe_gpu_tb`）：对照**生产层**
  `RL::TransformerBlock<15,360,true>`，batch=64、生产初始化（`scaleExpertInit`）：o **1.4e-6** /
  ei **1.3e-6** / LN 四个统计量 ≤ **7.1e-7** / 四个 LN 梯度 ≤ **7.9e-6** / FFN 两组梯度 ≤ **3.2e-6** /
  `attn.g.wo` **1.0e-5** / 15 头 `g.wq` **1.7e-5**（max|Δ|/RMS，阈值 2e-3）**通过**；
  CPU 逐样本 1080–1400 ms vs GPU 批量 **约 65–70 ms（前向 ~38 + 反向 ~28）= 16–21×**。
  新增 `layernorm_forward/backward`（mu/var/sig 按行缓存 + gamma/beta 跨样本累加）、
  `gelu_forward/backward`、`vec_add`（残差）。⚠ **一条关键口径教训**：`Layer<Gelu>` 是**特化类**
  （`rl/layer.h:404`），把 pre-activation 缓存在 `op` 里、反向用 `Gelu::df(op)`；而**通用模板**
  `Layer<Fn>` 用的是 `Fn::df(o)`（对**输出**）。第一版按通用模板写，整条 FFN 梯度差 2.7 倍 ——
  探针里留了一个独立单层实验把这条钉死（生产 `g.w` 与 df(pre) 差 **3.2e-07**、与 df(out) 差 **2.3e+00**）。
  `PROBE_TB_SCALE=0` 可跑"原值 uniform(-1,1)"的压力量级（不判定，理由同多头注意力那节的 ①）。
* **设备侧层链调度器（`DeviceMLP`）**（`probe_gpu_mlp_net`）：`src/rl/gpu/mlp.hpp/.cpp` —— 给一张
  形状表（in → out + 激活），设备侧自动分配缓冲、串前向/反向、权重梯度留设备、RMSProp 在设备侧跑
  （偏置那一小段仍在主机，代码里标注了）。对照生产 `Layer` 链逐样本实现、2 步 RMSProp（v 两边同时播种）：
  * [A] actor 头 1710→64(Tanh)→8100(Softmax)：o **4.3e-6** / dX **1.3e-5** / gW·gB ~1e-5 /
    **2 步后权重 5.1e-11、偏置 0**；CPU 45.9 → GPU **16.6 ms（2.77×）**
  * [B] 混合链 1710→360(GeLU)→360(Tanh)→64(Linear)：各项 ≤ **3.1e-6**；CPU 47.1 → GPU **10.6 ms（4.46×）**
  ⚠ 这两条是**小头**，倍数被每次调用的固定开销摊薄（2.8–4.5×），**不能**当成"训练能加速多少"；
  大 GEMM / MHA 才是 12–46× 那一档。两个踩过的坑：① `ei` 的形状必须是"这一层的输入维"
  （拿上层输出缓冲复用会让 `MM::kikj` 越界 fail-fast）；② RMSProp 的 `v` 必须两边同时播种，
  否则偏置那侧冷启动（v=0）首步更新变成 `lr·sign(g)/√(1-ρ)`，两步后偏差 1.3e+01。
* **复合层（`src/rl/gpu/block.hpp/.cpp`）：TB 专家 + MoE**（`probe_gpu_moe_tb`）：
  `DeviceTB`（TB 专家对象化）与生产 `TransformerBlock<15,360,true>` 对得上（全批 64 行 **1.5e-06**、
  子批 15 行 **1.4e-06**，且**重复前向逐位相同**）；`DeviceMoE`（4 路 TB 专家 + top-1）与生产
  `SparseMoE<TransformerBlock<15,360,true>,4,1>` 等价：o **2.2e-6** / ei **2.6e-6** / gate **8.2e-7** /
  g_wg **3.1e-6** / 每专家 Wo·FfnUp·γ1·β1 ≤ **1.3e-5**、**1 步 RMSProp 后 γ1 与 FFN bias 逐位相同**；
  路由与负载计数逐项一致；CPU 1247 → GPU **53.0 ms（稳态）= 23.5×**（冷启动那一步 257 ms，含首次缓冲分配）。
  ⚠ **已知缺陷（已收口，2026-11）**：原先约 **1/3** 次运行里，某个专家的 **γ/β 梯度或门控梯度**会出现
  单格离群（`max|Δ|/RMS` 0.09–2.5），其余量仍是 1e-6–1e-5，`probe_gpu_moe_tb` 因此偶发 exit 1。
  **根因是"global size 补 64 引出的越界写"**：`softmax_rows_act` / `softmax_rows_bwd_act` / `moe_gather`
  的 global size 取 `roundup(rows*cols,64)`，核里只算 `r = gid/COLS` 却没有 `gid >= rows*COLS` 的守卫，
  多出的 <64 个 work-item 会算出 `r == ROWS`（越界一行），直接写到缓冲末尾之外，落到相邻分配
  （正是 MoE 门控的 dW 缓冲）的头部 —— 于是 28 格被覆盖。三个核现已各加 `ROWS` 参数与守卫。
  另外"偶发"其实是**数据/形状相关**：`RL::Random` 的线程引擎默认由 `thread::id` 播种，每次运行的
  专家权重都不同；给探针加 `PROBE_SEED` 固定种子后即可确定性复现（修复前 20 个种子里稳定失败
  **15/17/19**，修复后 1..20 全绿）。回归配方：`for s in $(seq 1 20); do PROBE_SEED=$s ./probe_gpu_moe_tb || exit 1; done`。
  已排除（按排查顺序）：权重快照不同源、`preActivation` 访问器、生产层 forward 非纯函数、
  新建缓冲未初始化（已补零填充）、读回时机/竞争（同快照重跑**逐位相同**）。
  诊断手段留在代码里：`CHESS_GPU_DEBUG=1` 时 `gemm_batch_t_acc` 会把调用点参数与输入输出钉进
  `gpu::dbg::gemmTLog()`，探针据此判定"设备看到的输入"是否等于事后回读到的输入
  （详见 `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md` §3.2 ㉘）。
  ⚠ 这一块第一版**报过 5.0e+01**，是两个原因：① **探针**把"更新前的参考"与"更新后的设备权重"混着比
  （跨后端对照必须显式管理**权重快照时刻**）；② **设备侧真 bug**：LN 的 γ/β 梯度原先只由 `update()`
  发布，`backward()` 之后读会得到 0 —— 现在 `State::fetchVectorGrads()` 放在 backward 末尾。
  另外新增 `probe_tb_state` 证明生产 TB 的 `forward` 是**纯函数**（连跑/穿插 backward 都逐位相同），
  排除了"生产侧状态污染"的猜测。4.40× 偏低的原因是"子批补齐"：每路只 ~16 个样本却按 64 行网格算，
  4 个专家各付一遍（约 4×）—— 已在本轮修掉（见下一条）。
* **PPO 的 actor/critic 头（整条链）**（`probe_gpu_ppo_head`）：
  `SparseMoE(4×TB<15,360>) → Tanh Linear(1710→64) → Softmax(64→8100)`（actor）/
  `Linear(64→1)`（critic），设备侧由 `DeviceMoE` + `DeviceMLP` 拼成（`moe.forward → mlp.forward`，
  反向 `mlp.backward → moe.backward`）。actor：tanh 输出 **7.6e-6**、头 logits **3.9e-6**、
  **策略分布逐行 TV max 1.0e-5 / 平均 5.1e-6**、dX **3.2e-4**、头/ tanh / MoE 各组梯度 ≤ 7.3e-4；
  critic：各项 ≤ **2.8e-5**；路由与负载计数逐项一致；CPU 1165–1286 → GPU **53–62 ms（稳态）= 20–22×**。
  判定用 **L2 相对误差 ≤2e-3**（dX 是"15 头 × 3 个 Wᵀ·d 相加后大幅抵消"的量，max 指标对它不公平）。
  ⚠ **偶发项（已解释并修复）**：4 次里约 1 次 actor 的 dX 出现**单格离群**（max|Δ|/RMS 0.16，L2rel 5.3e-3，
  其余样本 ≤2e-5）。2026-11 定位到同一根因 —— `softmax_rows_*` / `moe_gather` 的 global size 补 64
  后多出的 work-item 越界写到相邻缓冲（见上面 MoE 那条）。修复后 `PROBE_SEED=1..20` 全绿。
  补充（2026-11）：**列维度必须按 64 对齐**（`cols_pad = roundup(cols,64)`，float4 与分块都靠它）；
**行维度不需要对齐**，但 GEMM 的"一个线程 4 行"会让 `s0+3` 读出缓冲末尾 —— 已统一把行号夹到 `S-1`
（消除越界读，语义不变）。
  本轮"继续验证"的三件事：① **给探针加固定种子**（`PROBE_SEED` + `Random::seedCurrentThread`），
  之前"偶发失败"因此可复现 —— 并由此查出下面那个**真正的越界写**；② **新建的设备缓冲一律清零**
  （补齐列的残值会经 GEMM 的补齐列参与累加，实测让重复前向不再逐位相同，差异 4.8e-05 → ~1e-06）；
  ③ **越界写已修**（`softmax_rows_*` / `moe_gather` 的 global size 守卫，见上一条）：修复后
  `probe_gpu_moe_tb` 在 `PROBE_SEED=1..20` 上全绿，13 个 GPU 目标全部通过；③' 之前那条
  "actor 链逐位相同、critic 链差 1.6e-06–1.2e-05"的设备噪声也一并消失（同一根因）。
  探针把这类自检的护栏设在 2e-4 并打印实测值，不掩盖。
  ⚠ 两条口径经验：① 策略头输出是**分布**，`max|Δ|/RMS` 在 8100 个桶上会失真（第一版 3.4e-3，
  而 logits 只差 3.9e-6）——**概率输出要报逐行 TV**；② 头 logits 的 CPU 参考必须用
  `mm_ikjk(x, W)`（右操作数按行取转置），写成 `mm_ikkj` 会差 6.6 倍（V20 也栽过同一处）。
* **抹掉"子批补齐"浪费**（`pick_local_y`）：GEMM 的 work-group 在样本维上原先一律 `local=16`（覆盖 64 行），
  而 MoE 子批只有约 16 行 ⇒ 每路都按 64 行算。改成按实际行数挑 `local_y ∈ {4,8,16}`、核内用
  `get_local_size()` 之后：MoE 4 路前向 = 单专家全批的 **2.70×**（原约 4×），一步 **53.0 ms**。
  ⚠ 同时更正了一个**计时口径**：之前报的 "4.4–4.9×" 是**冷启动**那一步（含首次缓冲分配 257–264 ms），
  稳态是 **19.9–23.5×**（MoE / actor 头 / critic 头）。**报加速比必须写清"稳态"还是"冷启动"。**
* **整批训练路径（`src/rl/gpu/ppo.hpp/.cpp`）**（`probe_gpu_learn_ab`）：把
  "MoE 骨干 + 全连接头"的**前向+CE 梯度+反向**整批搬到设备（`HeadTrainer`），梯度回读后累加进生产层的
  `g`，优化器仍用生产 `Net::RMSPropMode`（裁剪/衰减口径与 CPU 同源）。A/B（同数据同种子、每步同起点）：
  **权重类梯度 L2rel 5.3e-06–8.1e-06**、**γ/β/bias（相消型）max|Δ| 1.7e-05–2.6e-05**（按混合判据）、
  批 CE 差 **6e-6**、**一步 RMSProp 后权重漂移 5.9e-05**；`PROBE_SEED=1..8` 全通过。
  ⚠ 三条踩过的口径：① CE 要喂 **`e=−t/p`**（复合版 `p·Σt−t` 会被头层的 softmax 雅可比再乘一次）；
  ② `gemm_batch_t_acc` 是**覆盖**语义而向量梯度是**累加**语义 ⇒ 每批要显式 `zeroVectorGrads/zeroGrads()`；
  ③ 本批 0 样本的专家没跑过 backward、梯度缓冲是 null，读回要**跳过**而不是报错。
  ⚠ "主机持权重 + 每步两次 76 MB 搬运"这个切法**没有收益**（端到端 0.45–0.6×），于是补了
  **设备常驻优化器**：`GpuMatrix::rmsprop_update(..., decay, clip)` 带**逐张量单位范数裁剪**
  （两段归约核 `rl_norm2_part`/`rl_norm2_final`）与**权重衰减**（核 `rl_rmsprop_clip`），
  `DeviceTB/DeviceMLP/DeviceMoE::update` 与 `HeadTrainer::applyUpdate` 一路透传；权重与 `v` 全程留设备，
  **每步零搬运**，只在收尾/存档时 `downloadMoEWeights` 一次。实测（`PROBE_RESIDENT=1`）：
  **优化器保真度 3.67e-08**（同一份梯度下与生产 `RMSPropMode` 的权重差，0 个张量超标）、
  5 步末尾批 CE 相对差 **2.0e-06**；**B=64：设备 221.5 ms/步 vs CPU 1520 ms/步 = 6.86×**
  （前反向 194.2 + 裁剪/衰减 RMSProp 27.3），B=16 时 3.64×。
  ⚠ 还没到 23×，但**原因已由分项计时查清**（不是算子慢）：纯设备微基准 `benchMoe` 里
  MoE 前向+反向只要 **17.5 + 7.8 ms**（含排空的真实吞吐 25.4 ms），而在训练环里同一段要
  92.6 + 34.9 ms —— 差在 `DeviceMoE::forward` 里的 `countA.download(counts)`（子批要按行数分配），
  在 in-order 队列上那是一次**全流水线刷**，把上一步 RMSProp（76 MB × 3 遍访存）的尾巴算进了这一步的前向。
  头层（8100 softmax）只要 3.6+3.4 ms、关掉报 CE 墙钟不变 ⇒ 这两条猜测已排除；
  "每次重建子批缓冲"也实测排除（改成复用后 92.2 → 92.6 ms，噪声内）。
  再往下追（㉜）还发现**显存占用本身就是成本**：同一条链在训练前（只有 w+g 常驻 152 MB）是
  **25.4 ms/次**，训练后（多一个优化器的 `v`，共 228 MB）变成 **57.1 ms/次**。
  **已接进 chess 程序**（`PPOMCTSAgent` 构造函数，默认启用、`CHESS_GPU_TRAIN=0` 关掉；`CHESS_GPU_TRACE=1` 打印回退原因）。
  程序级 `bench_ppo_backbone_tb`（64 局 / 8 手 / 16 模拟 / 批 64 / 4 次批学习）：批学习 **2901 → 2194 ms/次（1.32×）**，
  自对弈那 55.5 s 两边一致（在 CPU 上）。孤立探针同配置是 3.86×，缺口待查（见 §3.2 ㊴）。  **已接进 `PPO::learnFromReplay`**（`enableGpuLearning(true)`，默认关闭）：结构探测（只认 MoE→Tanh→头三段，
  其余 `sharedTrunk_`/别的骨干/维度不符一律回退 CPU）+ 攒批 + 多 epoch 设备累加 + 梯度回读进生产 `g`
  + **原封不动**调 `applyGradients(lr)`。端到端验收（`PROBE_PPO=3`）：设备路径生效、3 步后权重 L2rel **1.94e-03**。
  去掉两次 152 MB 搬运后（优化器上设备、设备为权威副本、权重下载按需）：
  **`PROBE_PPO` B=64/epochs=2 实测 5243 → 1404 ms/步 = 3.73×**，末尾 `lastLoss` 相对差 **2.7e-03**（B=16 时 2.61×）；
  推理侧 `predictBatchGpu` 用常驻权重，B=64 已验 **9.2×**。  **多 epoch 累加**也打通了（生产 `replayEpochs` 默认 **2**，而设备侧的 `gemm_batch_t_acc` 原本是覆盖语义）：
  `rl_gemm_batch_t` 加 `ACC`、`GpuMatrix::gemm_batch_t_acc(..., accumulate)` + `zero_grad()`、
  三层 `backward(..., accumulate)` + `zeroTensorGrads()`、`HeadTrainer::beginStep()`。
  验收（`PROBE_EPOCHS=2`）：CPU 连做 2 次 vs 设备 `beginStep`+2 次（第 2 批 `+=`）——
  **梯度 L2rel 7.35e-06、超标 0、CE 两侧同为 30.5999**。  **MoE 辅助负载损失（L_aux）**这个语义缺口也补上了（生产 `moeAuxCoef` 默认 0.1，原先设备路径没有）：
  三个小核 `rl_aux_stats`/`rl_aux_dz`/`rl_aux_outer` + `DeviceMoE::addAuxGradient(coef)`，
  与生产逐位对上（`dz` 与 `g_wg` 增量均为 **5.96e-08**）；`HeadTrainer::setMoeAuxCoef()` 按生产顺序
  （MoE 反向之后、优化器之前）注入，`PROBE_AUX=0.1` 的 A/B 仍是 **7.35×**、保真度 3.67e-08。  借鉴 `MetaNN` 的两条设计（它只实现 CPU，但把设备维度做成了可插入接缝）已落地：
  **①设备缓冲的分桶复用池**（对应它的 `Allocator<TDevice>`；`GpuAct`/`GpuMatrix` 内部缓冲都走池，
  约定"块内容未定义 + in-order 队列保证复用安全"）⇒ 裁剪/衰减 RMSProp 27.3 → **21.7 ms/步**；
  **②推理快路径 `HeadTrainer::predict()`**（权重常驻、一次批量前向、只回读头输出）实测：
  B=1 **0.61×** / B=4 0.87× / B=16 **2.78×** / B=64 **9.63×**（TV ≤1.2e-5）——
  ⇒ **推理要快就必须批量**：MCTS 的单叶子评估留在 CPU，只有"一次评一批叶子"才值得上设备。
  训练常驻模式（B=64）**7.18×**（1505.7 → 209.7 ms/步；前向+反向 187.9 + RMSProp 21.7），
  优化器保真度 3.67e-08、末尾 CE 相对差 3.5e-05；详见 §3.2 ㉝。  所以下一步按"①把裁剪用的 ‖g‖² 融进产生梯度的 GEMM 核（省掉一遍 76 MB 读 + 240 次发射）
  ②让子批行数在设备侧消费（去掉每个前向一次的全流水线刷）③把 w/g/v 收进 arena，让 RMSProp
  合成 3 次发射"的顺序做；详见 `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md` §3.2 ㉛/㉜。
* **结论与路线图**：`chinesechess/docs/gpu_acceleration_recommendations_2026_11.md`（P0–P3 优先级、执行
  顺序与验收口径；本轮落地的是 P2 的基础件 + P1 的逐块层链接线验证 —— FC/链/激活/softmax/
  TanhNorm/多头注意力/MoE 路由/TB 专家（LN+GeLU）/层链调度器/MoE+TB 复合层/PPO actor·critic 头/RMSProp 都已在设备侧对照过，
  并且**整批训练路径（`HeadTrainer`）在 A/B 下已等价**、**设备常驻优化器**（逐张量裁剪 + 权重衰减）
  也已落地并验到 3.7e-08；
  剩下的接线（与 agent 的接线、`learnFromReplay` 里切到常驻路径）仍未做；
  §4 末尾给出了按实测重排的后续顺序）。

---

## 已知限制

诚实列一下（细节与实测数据都在 `chinesechess/docs/`）：

1. **RL agent 的棋力（2026-12 更新）**：PPO+MCTS 这条线在 2026-12 修好三处叶子估值默认值之后
   **已经能赢 MCTS-800（等时 96.9%）与 AB depth-1/2（87.5% / 71.2%）**，但**仍然打不过
   AB depth-3 / depth-4（34.2% / 11.7%，见「Agent 战绩」§2）** —— 而且 ab-4 的每步墙钟与本 agent
   相当，差距在**搜索结构**（见 `chinesechess/docs/agent_strength_fixes_2026_12.md` §8.2 的遗留清单）。
   ⚠ 这条列表里其余仍成立的：**SAC+AZ / DQN 两支的权重没有非临时检查点**，
   界面上未训练的 SAC+AZ 仍会被 Alpha-Beta 在十几手内将死；**SAC/DQN 家族没有棋力读数**
   。这个工程的价值在**链路完整、可训练、可测量**，PPO+MCTS 那一条现在额外多了"实测阶梯 + 判据 + 回归闸门"。
2. **稀疏 MoE 没有棋力结论**。等参数下稀疏路由确实快 3.85 倍（42.0 → 10.4 ms/模拟），
   但 A/B/C/D 等时对弈**全是和棋**（参赛者都是随机权重），所以只能说"机制通了、能赢棋了"。
   **[2026-09 dev-sacmoetb]** 这条路径上的两个结构缺陷已经修掉（TB 专家的头数被静默降级 +
   五张网各背一套骨干），每样本/每模拟的代价各降 3.59x / 4.99x，参数量降 2.50x，
   而且**数值逐位不变**。随后又补了**对局验证**（对 `AGENT_MCTS` 与 `AGENT_AB_L1`）：
   **十二条训练臂（各 60 局自对弈）没有一条量出棋力改善**；唯一测得出强度效果的是
   **搜索预算** —— 对 MCTS，40/64/120 次模拟给出 42.2% / 50.0% / **62.5%** 的得分率，
   只有 120 次的 95% 区间不跨 50%。也就是说第一轮那 5.0x 的速度收益是这条路径上
   **目前唯一有实测支撑的强度改动**（它让同一 175 ms 预算下的模拟数从 ~8 变成 ~40）。
   完整实测、"为什么训练推不动"的机制（熵偏置 α·H ≈ 1.9 是游戏值域的两倍）
   与"没有得出什么"见 `chinesechess/docs/dev_sacmoetb_2026_09.md` 与
   `chinesechess/docs/dev_sacmoetb_strength_2026_09.md`。
3. **`bench_moe` 的对局样本太小**（每配置几局），单局偶然性足以翻转结论 —— 文档里标明了
   哪些结论能下、哪些不能下。
4. **[2026-10 重测，替换原来"反向 GEMV 没有 SIMD"那条] `MM::ikjk` 的标量分支才是训练步的热点**：
   `iFcLayer::backward` 每次调用都做一次 `MM::ikjk(g.w, e, x)`，batch=1 时 `kdim == 1`（单样本外积），
   而 `MM` 的 SIMD 派发要求每个维度 ≥ 一个向量宽（AVX2=8）⇒ `x1Col == x2Col == 1` 一定走标量分支；
   那一支在 `j` 循环里**重复读 `x1row[k]`**，三个指针又**没有 `__restrict`** ⇒ 既提不出去也向量化不了。
   实测（`probe_seq_cost [H]`，同轮成对）：**12~20 ns/MAC**，比**同语义的手写循环慢 12~25×**
   （`(360×1710)` 上 7.4~12.7 ms/次 vs 0.58~1.02 ms/次；`(64×64)` 上 ≈50~65 µs vs 2.3~2.6 µs），
   而两种写法**逐位等价**（`[H]` 里最大差 = 0.000e+00，只是把读提前、不动累加顺序）。
   序列专家一次 backward 里 84% 是 `fcBwd`、`fcBwd` 里 ~85% 是它 ⇒ 单项改动值 3 倍量级，
   且影响**所有骨干**（PPO 四条 / SAC-AZ / DQN 的全部 FC 反向）。见
   `rlcore/docs/seq_transformer_design.md` §9.2 与 `chinesechess/docs/tb_expert_training_2026_10.md` §10.8。
   **[2026-10 已修并 A/B]**：`MM::ikjk` 标量分支加 `RL_RESTRICT` + `kdim == 1` 特判 + 单位步长内层
   （纯写法，逐位等价）；两棵源码树两个二进制的 BC A/B（32 次更新、四臂顺序跑）实测
   **`ppo-seq` 训练段 277.5 → 127.0 s（2.19×）**、**`ppo-mlp` 17.2 → 6.7 s（2.57×）**，
   两臂的 CE / top-1 / P(老师) / 熵 / 梯度范数**逐字符相同**（去掉墙钟行后差异 = 0）。
   ⚠ §10.3 与 seq 文档 §5.3 那两张四臂表的训练段时间是**修之前**的读数，引用前按 2.2~2.6× 重估或重测。
   （原来那条"反向 GEMV（`kikj`）没有 SIMD"已在 2026-09 R1.5 补上对称内核，
   实测 0.29~0.48 ns/MAC —— **不再是瓶颈**；`kikj` 在 `fcBwd` 里只占 2~3%。）
5. **偶发的无效走法**：arena 里约每 200 次决策出现 1 次 agent 返回 `valid == false`
   （arena 会用第一个合法走法兜底并计数，不影响胜负归属），**根因未定位**，见
   `chinesechess/docs/agents_design.md` §14.9。
6. **MM::ikjk/kijk 的 SIMD 内核是"赋值"而标量是"累加"**：当前所有调用点 kdim=1
   走不到那条路径，但一旦改成多样本批量就是静默丢梯度的坑，见 issues_review C7。
7. 训练量不足以谈棋力：本机实测 `learnBatch(32)` 在 28.7 M 参数的骨干上要约 0.9 s，
   "每个参数喂一个样本"这种极度乐观的预算下也要 10⁹ 秒量级，见
   `chinesechess/docs/xiangqi_capacity.md`。**[2026-09 dev-sacmoetb]** 同一台机器上实测
   `learnBatch(4)` 从 835.0 ms 降到 232.7 ms（3.59x）、`selectMove` 从 20.05 降到
   4.02 ms/模拟（4.99x）—— 量级没变，但那一节里的墙钟估计要按 3.6 倍重算。
8. **TB 专家的反向没有被这一轮优化到**：`ScaledDotProduct::backward` 里有一项
   `~6 x d_model²`（qkv 的权重梯度 + 对输入的梯度）与头数无关，所以"头数口径"这条修复
   在前向上拿到 3.07x、在反向+前向上只有 2.15x。这是下一轮最大的单点收益，见
   `chinesechess/docs/dev_sacmoetb_2026_09.md` §7。
9. **critic 的"每步位移"与信号大小无关**（2026-11 定位，`chinesechess/docs/agent_optimization_plan_2026_11.md` O25）：
   `Optimize::RMSProp` 是 `w -= lr·dw/(sqrt(v)+1e-9)`，逐坐标归一之后**每个参数的步长恒等于 `lr`**。
   实测（`test_ppomcts` 的回放池一节，256 条样本价值目标全是 0.75）：`lr=0.005` 时 V 从
   −0.105 一路冲到 **+2.23** 再振荡回 −0.70（**方向对、幅度失控**）；同一份样本把 `lr`
   降到 0.0005 ⇒ **V = 0.683**（目标 0.75，误差 0.07）。
   ⇒ 工程里记过的那些 critic 症状（"|Q| 趴在 0.035 的常数" / "V 无区分度、EV<0" /
   "α·H ≈ 1.9 是整个游戏值域的两倍"）与"逐坐标步长恒定"是同一根因的两个侧面：
   信号小到 1e-2 时，`lr=1e-3` 的固定位移照样把它淹掉。
   出路（**都没做**）：① critic 的 lr 按信号量级缩放；② 换 Adam（一阶矩让持续同向的坐标
   走得更快、噪声方向互相抵消）。**不要**再试"换裁剪口径" —— `optimize.h` 已实测证明对
   RMSProp 无效。

---

## 说明

* `src/rl/` 的内核与上游 snakeAI 工程的 `rl/` 同源（同步过程与差异记在
  `chinesechess/docs/rl_sync.md`）；本工程在其上做了 SIMD 分派、稀疏 MoE、权重格式 v2 与若干正确性修复。
* 权重文件默认放在运行目录的 `weights/` 下（`chess.exe` 的工作目录）。
