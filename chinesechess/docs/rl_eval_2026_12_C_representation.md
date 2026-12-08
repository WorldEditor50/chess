# RL 表示层 / 奖励 / 训练台架 / 工程化 审计（2026-12 · C 轮）

> 审计对象：中国象棋 Qt6/C++17 工程的 RL 部分（`src/` + `test/` + `chinesechess/docs/`）。
> 审计范围：**表示层（状态编码 / 动作编码）、奖励信号、训练台架与工程化、数据效率、可复现性**。
> 约束：**未修改任何生产代码**，只新增本文件；`test/` 与 `src/` 一行未动。
> 方法：逐条读源码 + 跑 `build/` 下**已存在**的 `probe_*` / `bench_*` 可执行文件取实测读数
> （未重编译）。所有"实测"读数都在 §8.1 / §8.2 给出二进制路径、命令行与原始输出摘录。

## 0. 一页结论（5 条，带严重度与证据）

1. **C1［严重·动作别名］** 128 槽哈希 `(id*37 + nextPos.x*13 + nextPos.y*7) % 128` 仍在 **PG / DQN / DQN+MCTS / DQN+MCTS-MoE / SACAZ(改前表示)** 五支上生效；本轮实跑 `probe_dqnmcts_aliasing.exe`：同一局面内**平均挤掉 4.92 个着法**、**96.9% 的局面**至少有一对撞槽、单槽最挤 **3** 个不同着法，同局面碰撞率 **0.0352**（判据下限 `1/37.9 = 0.0264`，超 34%）。PPO+MCTS / DQN+AB / SACAZ(对齐) 已是 8100 双射 ⇒ **动作空间不同构**，"算法对照"与 CE 蒸馏都受影响〔证据：`src/dqnmcts_agent.cpp:207`、`src/pgagent.cpp:89-96`、`src/dqnagent.cpp:107-110`、`src/dqnmctsmoetbagent.cpp:210`、`src/sacazagent.cpp:654-663`；读数 §8.1〕。
2. **C2［严重·状态不可分］** 90 维编码对**走子方 / 重复局面计数 / 半回合时钟**三条规则历史**零通道**：本轮实跑三组对照编码**逐字节完全相同**（`(a) 轮红 vs 轮黑`、`(b) 重复 1 次 vs 3 次`、`(c) 无吃子 0 手 vs 120 手`）⇒ V(s) 不是 s 的函数，Bellman 备份前提失效〔证据：`src/dqnagent.h:35`、`src/dqnmcts_agent.cpp:161-177`、`src/pgagent.cpp:47-61`；读数 §8.1〕。
3. **C3［严重·状态语义错］** 90 维的"值通道"用 `PIECE_VALUES[7] = {1,2,3,4,5,6,7}` 按 `Stone::Type` **序数**取，而 `Type` 的顺序是 车0/马1/炮2/兵3/帅4/仕5/相6 ⇒ 编码里 **相(1.0) > 帅(0.714) > 兵(0.571) > 车(0.143)**，真实价值是 车0.5 > 相0.2 = 兵0.1 ⇒ **"兵比车贵 5.7 倍"**〔证据：`src/dqnmcts_agent.h:36-38`、`src/dqnagent.cpp:12-18`、`src/stone.h:253-269`、`src/dqnmctsmoetbagent.h:222-225`（仓库自己已记录此错）〕。
4. **C4［高·奖励通道 + 台架］** 训练路径一局上限 **60 ply**（`BG_TRAIN_MAX_MOVES = 60`），而规则的自然限着是 **120 半回合** ⇒ **规则判和在训练中不可达**（`chess.h:28-29` 自己写明；`bench_draw_stat` 的判读段把它做成断言；本轮 `bench_anchor` 实跑 3/3 和棋**全部是台架截断**）；同时 DQN+MCTS 树内终局判据是 `isGameOver()`（只认"将被吃"），判和与将杀都不终止，6 局 × 200 手实跑**终局信号 0 条**〔证据：`src/chessboard_internal.hpp:258-259`、`src/chess.h:27-33`、`src/dqnmcts_agent.cpp` 的 `evaluateLeaf`、`test/probe_dqnmcts_aliasing_main.cpp:405-423/449-521`〕。
5. **C5［高·奖励口径］** PPO 的 PBRS 塑形**不是**教科书式 `γΦ(s')−Φ(s)`，实现是 `r + Φ(s_i) + γΦ(s_{i+1})`；在 negamax 逐手翻号口径下它等价且**策略不变**（推导 `src/stone.h:918-930`，本轮独立复核成立），但单步塑形幅度上限 **±(1+0.99)=±1.99**（`greedyKill` 口径 α=2 ⇒ **±3.98**）＞ 终局 **±1**，且这条通道**只有 PPO 有**（SAC/DQN/EVAB 全无）⇒ 跨 agent 的"奖励"不可比〔证据：`src/stone.h:936-951`、`src/ppomcts_agent.h:615/626/752`、`src/ppomcts_agent.cpp:590-609`、`src/sacazagent.cpp:783-866`〕。

> **Top3 = C1 / C2 / C3。** 这三条都是"训练量再大也消不掉"的结构性上限，且**都不依赖权重与训练轮数**，
> 可以当下一次改动的**前置闸门**（判据与读数见 §4 与 §8.1）。
> 补充一句必须说清的话：以上都不是棋力读数。棋力只有带区间的配对锚点能回答（§5、§8.2）。

## 1. ① 动作空间对照表

### 1.1 七个 agent 家族的动作编码（逐条核实）

| Agent 家族 | 定义处 | `ACTION_DIM` | 索引公式（逐字） | 是否规范视角 | 同局面别名 |
|---|---|---|---|---|---|
| PPO+MCTS | `src/ppomcts_agent.h:108` | **8100** | `fromCell*90 + toCell`（`ChessState::actionIndexOf`，`src/chessstate.h:75`） | ✅ 两侧都 `canonicalCell` | **无**（双射），`ppomcts_agent.cpp:1889-1894` 有自检断言 |
| DQN+AB | `src/dqnabagent.h:181` | **8100** | `from*CELLS + to`，`src/dqnabagent.cpp:388-393` | ✅ | **无** |
| SACAZ（`ALIGNED_REPR=1`） | `src/sacazagent.h:130-131` | **8100** | `ChessState::actionIndexOf(canonical(from), canonical(to))`，`src/sacazagent.cpp:660-662` | ✅ | **无** |
| SACAZ（默认改前表示） | 同上 | **128** | `(id*37 + nextPos.x*13 + nextPos.y*7) % 128`，`src/sacazagent.cpp:654-658` | ❌ 用棋子 id（与颜色相关） | **有** |
| SACAZ-Legacy / SACAZ-MoE-MLP / SACAZ-MoE-TB | `src/sacazlegacyagent.h:291-293`、`src/sacazmoemlpagent.h:131-133`、`src/sacazmoetbagent.h:160-162` | 128（或对齐时 8100） | 同上（同一段注释与同一公式） | 同上 | **有**（默认档） |
| DQN+MCTS-MoE | `src/dqnmctsmoetbagent.h:253` | **128** | `(id*37 + x*13 + y*7) % 128`，`src/dqnmctsmoetbagent.cpp:210-213` | ❌ | **有**（自检写"标准开局 44 → 39 槽"，`dqnmctsmoetbagent.h:250-251`） |
| DQN+MCTS / DQN / PG | `src/dqnmcts_agent.h:35`、`src/dqnagent.h:38`、`src/pgagent.h:38` | **128** | 同上，`src/dqnmcts_agent.cpp:204-213`、`src/dqnagent.cpp:107-110`、`src/pgagent.cpp:89-96` | ❌ | **有** |

**结论（动作表示一致性）**：公式本身在五支 128 槽实现里**逐字一致**（同一个三元组哈希），
但**动作空间维度有 128 / 8100 两种、坐标帧有"规范视角/绝对坐标"两种** ⇒ 至少 **2×2=4 种口径并存**。
另外 `SACAZAgent` 还有第三个开关 `legacyHashAction`（`src/sacazagent.cpp:654`），
在**对齐表示下也能单独退回 128 哈希**，用于隔离"动作空间"这一个变量 —— 它意味着
"同一个类实例"的动作空间在运行期可变，权重文件的语义因此依赖构造参数（见 C7）。

### 1.2 动作别名的实测比例（本轮实跑）

二进制：`build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release/probe_dqnmcts_aliasing.exe`
命令：`probe_dqnmcts_aliasing.exe --positions=32 --plies=20 --seed=20240901`（原始输出见 §8.1）

| 指标 | 本轮实测（64 次"局面×走子方"枚举，2426 个合法着法） | 仓库既有记录 |
|---|---|---|
| 合法着法/局面 | 最少 **8**、最多 **52**、平均 **37.9** | "根节点平均 38.7 个合法着法"（`src/chessboard_agentprofile.cpp:1100`） |
| 同局面内碰撞率 `Σn_i²/n²` | 平均 **0.0352**、最小 **0.0264**、最大 **0.1250** | — |
| 判据下限（无别名时 `1/n`） | **0.0264**（= 实测最小值，正好是"每个着法独占一槽"） | — |
| 至少一对撞槽的局面 | **62/64 = 96.9%** | — |
| 平均被挤掉的着法数 | **4.92** | 中局平均 **5.16**（`chinesechess/docs/agents_design.md:3165`、`chinesechess/docs/issues_review.md:2019`） |
| 单局面最挤槽位 | **3** 个不同着法共用一个下标 | 标准开局 44 着法 → **38** 槽（挤掉 6、最挤 3）；MoE 那支记 44→39 |
| 跨局面累计 | 128/128 槽全部被用到，单槽最多累计 **65** 个着法 | 跨局面碰撞率 0.03（`chinesechess/docs/agents_design.md:3127`） |
| 静态上界比 | 16×90=1440 → **11.2×** 过载；90×90=8100 → **63.3×** 过载 | "平均 22 个走法挤一槽"（2880/128，`chinesechess/docs/agents_design.md:699-700`） |

**判读（重要，别读成"128 槽是灾难"）**：在平均 37.9 个合法着法、只有 128 个槽的前提下，
碰撞率的**理论下限就是 1/37.9 ≈ 0.0264**（每个着法独占一槽也不可能更低）。
实测 0.0352 相对下限高 **34%**，对应"每个局面平均有 4.92 个着法（13%）拿不到自己的槽"。
所以正确的表述不是"63 倍别名"，而是：**约 13% 的着法在每个局面里丢掉了自己的输出列**，
而其中至少一对是"同一局面内的互斥选择"—— 这才是梯度层面真正有害的那部分。
审计结论等级：**动作别名 = 已确认、可复现、结构性（训练量无关）**；严重度按"对策略目标的影响"定为 **严重**（见 C1）。

### 1.3 别名的理论后果（逐条）

1. **梯度叠加（策略梯度 / CE 蒸馏）**：槽位 `a` 里挤了 `k` 个不同着法，目标分布把它们**求和**到同一列
   （`bcagent.hpp:426-448`、`bcdqnagent.hpp:294-318` 都是"往 `ACTION_DIM` 稠密 π 的槽里写"）。
   于是 `∂L/∂z_a = π_a − Σ_{i∈a} q_i`：`k` 条本应独立的梯度在同一列上叠加，且会把该列的 softmax
   质量整体推高（分母只有一份）—— **没有参数能把这份质量再分配回具体着法**。
2. **不可辨识（non-identifiability）**：目标量是 `Q(s, move_i)`，可训练的量只有 `Q(s, slot_a)`。
   若两个同槽着法真实价值相差 0.3（"吃车"vs"送兵"），**不存在任何参数取值**能同时满足两个目标
   ⇒ 存在**不可消除的损失下界**。这是"损失降到某个数就不动、棋力也不动"的一种结构性解释（与学习率无关）。
3. **执行层消歧是任意的**：`selectedAction` 转回 `Step` 是**取第一个匹配**（`src/pgagent.cpp:204-207`，
   命中即 `break`）⇒ "选对了槽"可能**走出该槽里最差的那个着法**。MCTS 那两支按访问数选着法，
   不受这一条影响（`chinesechess/docs/agents_design.md:700`："落子本身仍然正确"）。
4. **跨算法对照失效**：PPO 是 8100 双射、SACAZ 默认是 128 哈希 ⇒ "PPO 比 SACAZ 强"里混进了
   "动作空间分辨率"这个变量（仓库自己也把这条列为必须一起改的理由：`chinesechess/docs/arena_sac_vs_ppo_report.md:17`、
   `chinesechess/docs/agents_design.md:1059`）。
5. **自检/探针的一致性风险**：`aliasActionIdxOf()`（`src/dqnmcts_agent.cpp:82-90`）是 `stepToActionIdx()`
   的第二份拷贝（刻意如此，探针会两份对一遍）—— 这类"两处必须同步"的写法在本仓库有前科。

## 2. ② 状态表示对照表

### 2.1 五种并存的 `STATE_DIM`

| 编码 | 定义处 | 维数 | 平面/通道构成 | 视角 | 规则历史通道 |
|---|---|---|---|---|---|
| **90 维** | `src/dqnagent.h:35`、`src/pgagent.h:35`、`src/dqnmcts_agent.h:34` | 90 | 10×9 每格**一个标量** = `±PIECE_VALUES[type]/7`（红负黑正） | **绝对坐标 + 黑为正**（无镜像） | **0 个** |
| **1263 维** | `src/sacazagent.h:120`（`ALIGNED_REPR=0`）、`src/dqnmctsmoetbagent.h:246-247` | 1260+3 | 14 棋子平面（one-hot，规范视角）+ **3 个标量** `[halfmove, repeat, check]` 追加在尾部 | 规范视角 | 3 个（标量） |
| **1530 维** | `src/evagent.h:35-41` | 17×90 | 14 棋子平面 + `PLANE_HALFMOVE(14)/PLANE_REPEAT(15)/PLANE_CHECK(16)` | 规范视角 | 3 个（整平面） |
| **1710 维（PPO 口径）** | `src/ppomcts_agent.h:93-103` | 19×90 | 14 棋子 + **14 被对方攻击** + **15 己方子被攻击** + 16 halfmove + 17 repeat + 18 check | 规范视角 | 3 个（整平面）+ 2 个威胁平面 |
| **1710 维（DQNAB / 对齐 SACAZ 口径）** | `src/dqnabagent.h:170-181`、`src/sacazagent.h:116-120` | 19×90 | 14 棋子 + **14 material + 15 tempo + 16 halfmove + 17 repeat + 18 check**（`ChessState::CTX_*` 顺序） | 规范视角 | 5 个（整平面） |

**关键陷阱（C7）**：PPO 的 1710 与 DQNAB 的 1710 **维度相同、元素总数相同，但第 14/15 平面的语义完全不同**
（威胁平面 vs `CTX_MATERIAL`/`CTX_TEMPO`）。`Net::load` 的守卫只比较**元素总数**
（`src/rl/net.hpp:831-834`：`if (fileElements != paramCount())`），
所以这两类 1710 维权重**可以互相载入而不报错**，网络会拿"被攻击格"当"子力比例"来读。
这不是理论风险：两者都是稠密 MLP/TB 骨干时层结构相同、参数量相同。

### 2.2 五个上下文标量的定义（`src/chessstate.h:51-56, 89-165`）

| 常量 | 平面序号 | 定义 | 归一化 | 取值范围 |
|---|---|---|---|---|
| `CTX_MATERIAL` | 0 | 双方非将子力 / `full=7.0` | 线性 clamp | [0,1] |
| `CTX_TEMPO` | 1 | `history.size() / REWARD_MAX_PLIES(120)` | 线性 clamp | [0,1] |
| `CTX_HALFMOVE` | 2 | `halfMoveClock / 120.0`（60 回合规则） | 线性 clamp | [0,1] |
| `CTX_REPEAT` | 3 | `min(repetitionCount,3)/3`，与 `Chess::isRepetition()` **同窗口同判据** | 线性 | {0, 1/3, 2/3, 1} |
| `CTX_CHECK` | 4 | 走子方是否被将军 | 0/1 | {0,1} |

`ChessState::encodePiecePlanes`（`:181-199`）写 14 个 **0/1 one-hot** 平面；
`encodeWithContext`（`:214-234`）按 `ctxMask` **紧凑**写出上下文平面
（`CTX_ALL=5 平面` / `CTX_RULES=3 平面`）。`chessstate.h:207-209` 记录了一次真实事故：
EVAB 曾经用"无脑写 5 个"的入口写到 19 个平面，而 `STATE_DIM=1530` 只留了 3 个 ⇒ **越界写 180 个 float，堆损坏崩溃 `0xC0000374`**。

### 2.3 马尔可夫性核查（逐条）

| 规则历史量 | 是否进 90 维 | 是否进 1263 | 是否进 1530 | 是否进 1710(PPO) | 是否进 1710(DQNAB/SAC) | 是否影响终局 |
|---|---|---|---|---|---|---|
| 走子方 | **否**（编码与 `sideToMove` 无关） | 隐含（规范视角，红/黑映射到不同向量） | 隐含 | 隐含（+`PLANE_CHECK` 用 `me`） | 隐含 | 决定"该谁走" |
| 重复局面计数 | **否** | 是（标量） | 是 | 是 | 是 | 是（3 次判和） |
| 半回合时钟（60 回合） | **否** | 是 | 是 | 是 | 是 | 是（120 半回合判和） |
| 是否被将军 | **否** | 是 | 是 | 是 | 是 | 间接（将杀） |
| 子力/阶段 | 否（值通道里隐含但**序数错**） | 否 | 否 | 否（只从棋子平面隐含） | 是（`CTX_MATERIAL`） | 间接 |
| 总手数 | 否 | 否 | 否 | 否 | 是（`CTX_TEMPO`） | 台架截断相关 |

**结论（马尔可夫性）**：
- **90 维：不满足马尔可夫性**（实测三组不可分，见 §8.1）⇒ `V(s)` 不是 s 的函数，`P(s'|s,a)` 的前提破。
- **1263 / 1530 / 1710：对"本引擎实际实现的规则集"是马尔可夫的**，理由可以写清：
  引擎的和棋判据只有两条 —— 三次重复（需要的是**计数**，而 `repetitionCount()` 就是该局面的充分统计量，
  且与 `isRepetition()` 同窗口）与 120 半回合自然限着（需要的是 `halfMoveClock`）。
  两者都已经在编码里，所以"同一向量 ⟺ 同一规则后果"。**这个成立是有前提的**：
  前提是"引擎没有长将/长捉判负"（`src/chess.h:25-26` 明确记录本工程没有），
  一旦加上长将判负，`CTX_REPEAT` 这个"计数"就不再是充分统计量（需要**谁在长将**）。
- 一个仍然存在的非马尔可夫残留：`CTX_TEMPO` 的归一化分母写死 120，而训练台架一局只走 60 ply
  （见 C4）⇒ 这个通道在训练里**取值范围只有 [0, 0.5]**，另一半刻度永远见不到。

### 2.4 归一化方式（各支不同）

| 编码 | 棋子通道 | 上下文通道 | 备注 |
|---|---|---|---|
| 90 维 | `±PIECE_VALUES[type]/7` ⇒ 取值域 **{±1/7, ±2/7, …, ±1}** | 无 | 量程窄（大多数子 ≤ 0.14），且**序数错**（C3） |
| 1263 / 1530 / 1710 | **0/1 one-hot**（不乘任何系数） | 线性 [0,1] | 首层初始化必须按 `1/sqrt(fan_in)` 重缩（`chinesechess/docs/agents_design.md:685-687`） |
| EVAB 的手工评估 | — | `tanh(hand / EVAL_SCALE=3.0)` ∈ (-1,1)（`src/evagent.cpp:166-170`） | 与网络 blend（`blend`） |
| 终局/势能 | — | `potentialReward = tanh(eval / REWARD_POTENTIAL_SCALE=2.0)`（`src/stone.h:939-941`） | 见 §3 |
| **`tanh(·/127)` 这种写法** | — | **全仓库不存在** | 审计结论：无此归一化方式；实际是 `/7`（90 维）、clamp（上下文）、`tanh/2`、`tanh/3` 四种 |

### 2.5 "状态不可分"的实证（本轮实跑，§8.1 原文）

| 对照 | 编码结果 | 附带读数 |
|---|---|---|
| (a) 同一棋子分布，轮红 vs 轮黑 | **完全相同（不可分）** | — |
| (b) 同一局面，重复 1 次 vs 3 次 | **完全相同（不可分）** | `isRepetition 0→1`，`getResult 3→3`，`drawReason 2→1` |
| (c) 同一局面，无吃子 0 手 vs 120 手 | **完全相同（不可分）** | 120 手 `getResult=3`、`drawReason=1`（= `DRAW_NO_CAPTURE60`） |
| (d) 已判和的局面 | — | `isGameOver()=2`（`COLOR_NONE`）而 `getResult()=3`（`RESULT_DRAW`）⇒ **判和不会被 `evaluateLeaf` 当成终局** |

## 3. ③ 奖励清单表

### 3.1 全部 `REWARD_*` 常量（`src/stone.h`）

| 常量 | 值 | 定义处 | 含义 / 用途 | 是否满足 PBRS |
|---|---|---|---|---|
| `REWARD_MATERIAL_COEF` | **0.1** | `stone.h:852` | 吃子奖励系数：`0.1 × victim->value` ⇒ 兵 0.01 / 仕相 0.02 / 马炮 0.03 / 车 0.05；一方全材质 **0.35** | 塑形但不是 PBRS（非势能差） |
| `REWARD_TERMINAL` | **1.0** | `stone.h:853` | 终局量级（胜 +/负 −，`outcomeForMover` 换算到走子方视角） | 环境真值，非塑形 |
| `REWARD_STEP_COST` | **−0.001** | `stone.h:854` | 每步代价；120 手累计 −0.12（"慢赢不算输"，`stone.h:841-846`） | 非 PBRS（常数偏置，但**不改最优策略**；它改的是"等价着法里挑更快的"） |
| `REWARD_MAX_PLIES` | **120** | `stone.h:855` | `CTX_TEMPO` 的归一化分母 | — |
| `REWARD_FULL_MATERIAL` | 7.0 | `stone.h:876` | 双方非将子力合计 | — |
| `REWARD_FULL_PIECE_COUNT` | 30.0 | `stone.h:877` | 双方非将棋子数 | — |
| `REWARD_FULL_MATERIAL_DIFF` | 3.5 | `stone.h:878` | 一方全部非将子力（= 满盘一半） | — |
| `REWARD_POTENTIAL_SCALE` | **2.0** | `stone.h:936` | `Φ = tanh(eval / 2.0)` ⇒ (-1,1) | 势能本身 |
| （隐含）`shapingAlpha` | **1.0** | `ppomcts_agent.h:626` | 势能强度 α | — |
| （隐含）`greedyShapingAlpha` | **2.0** | `ppomcts_agent.h:752` | `greedyKill` 口径下的 α | — |

不变量（`stone.h:848-850`，由 `test_reward_diag` 断言）：
`|REWARD_TERMINAL| > 一方全材质 × 0.1`（1.0 > 0.35 ✅）与 `|REWARD_TERMINAL| > 120 × |STEP_COST|`（1.0 > 0.12 ✅）。

### 3.2 `computeReward` 全部实现（8 处）

| Agent | 定义处 | 实现 | 视角 | 与 `stepReward` 一致 |
|---|---|---|---|---|
| `stepReward`（唯一公共实现） | `stone.h:895-901` | `!captured ⇒ STEP_COST`；`capturedJiang ⇒ STEP_COST`；否则 `0.1*victimValue + STEP_COST` | 走子方 | — |
| `PPOMCTSAgent` | `ppomcts_agent.cpp:449-505` | `greedyKill` 时走 `greedyStepReward`，否则 `stepReward` | 走子方 | ✅（另有旋钮） |
| `SACAZAgent` | `sacazagent.cpp:783-866` | `rewardShape==0` → `stepReward`；`==1` → 只留步代价；`==3` → `0.1*value*mul(e) + step`；另有 `rewardScale`/`rewardTanhGain` 旋钮 | 走子方 | ✅（默认档），旋钮档**改变目标函数** |
| `SACAZ(3 个同源类)` | `sacazlegacyagent.cpp:757`、`sacazmoemlpagent.cpp:846`、`sacazmoetbagent.cpp:961` | 与 SACAZAgent 同构（三份实现，非继承） | 走子方 | ✅ |
| `DQNABAgent` | `dqnabagent.cpp:417` | `stepReward` | 走子方 | ✅ |
| `DQN / PG / DQN+MCTS` | `dqnagent.cpp:128`、`pgagent.cpp:105`、`dqnmcts_agent.cpp:216` | `stepReward`（**注意**：`dqnmcts_agent.cpp:213-215` 的注释仍写"每步代价 −0.005"，实际常量是 −0.001 ⇒ **注释漂移**，见 C10） | 走子方 | ✅ |
| `DQNMCTSMOETbAgent` | `dqnmctsmoetbagent.cpp:621` | `stepReward` | 走子方 | ✅ |
| EVAB（无 `computeReward`） | `evagent.cpp:151-200` | 用 `tanh(hand/3.0)` 做 TD-leaf 标签 + `blend` 混合网络 | 走子方 | 不适用（`chessboard_agentmeta.cpp:202` 明确说明） |

视角统一这件事本身做成了：`stone.h:786-816` 的 `moverRewardToBlackFrame()` 是**老 agent 的显式换算**，
`chinesechess/docs/agents_design.md §17` 记录过一次"红方视角反号"的真实缺陷。

### 3.3 终局与塑形

| 项 | 实现 | 数值 |
|---|---|---|
| 终局（走子方视角） | `outcomeForMover()`（`chess.h:177`，`chessstate.h:250` 引用），三处收尾统一走 `getResult()` | 胜 **+1** / 负 **−1** / 和 **0** |
| SAC 塑形 `rewardShape=2` | `sacazagent.cpp:904-919` | `base × (1 + 败方剩余非将子力 / 3.5)` ∈ **[1,2]**（对方一个子没少就被将死 → 2.0） |
| SAC 塑形 `rewardShape=3` | `sacazagent.cpp:840-849` + `:892-894` | 吃子系数 × `m_mat(e)`、终局 × `m_mate(e)`，`e` 由**棋子数/价值/子力差**算出（`sacazagent.h:948`） |
| PPO 势能塑形 | `applyPotentialShaping`（`ppomcts_agent.cpp:590-609`）+ `shapedStepReward`（`stone.h:948-951`） | `r' = r + αΦ(s_i) + γαΦ(s_{i+1})` |
| PPO 势能定义 | `potentialOf()`（`ppomcts_agent.cpp:513-550`） | `Φ = tanh(±evaluatePositional() / 2.0)`；`greedyKill` 且 `greedyPosWeight=0` 时退化为**纯材质差** `tanh(Δmat/2.0)` |

**PBRS 核查（C5 的完整判定）**：

- 教科书式 PBRS（Ng/Harada/Russell 1999）是 `F(s,a,s') = γΦ(s') − Φ(s)`，在**单一回报帧**里。
- 本工程实现的是 `r'_i = r_i + Φ(s_i) + γΦ(s_{i+1})`，在**逐手翻号的 negamax 口径**下：
  代入 `V(s_i) = r_i − γV(s_{i+1})` 与 `V' = V + αΦ` 得 `V'(s_i) = r'_i − γV'(s_{i+1})` ✅
  —— 本轮**独立复核了这个等式成立**（`src/stone.h:918-924` 的推导正确）。
- 同时 `Q'(s,a) = r'_a − γV'(s_a) = Q(s,a) + αΦ(s)` ⇒ **同一局面内各着法的排序不变** ⇒ 策略不变 ✅。
- **但三点必须写清**：① 它与教科书式**相差一个整体符号**（等价于把势能换成 `−Φ`，仍是 PBRS 类，
  但"照着 `γΦ(s')−Φ(s)` 去找"的人会认定实现是错的 —— 文档必须把这条差异说清楚，现在只说在代码注释里）；
  ② `Φ` 出现在**奖励**里，且**每步振幅上限 ±(1+γ)=±1.99**（α=1）/ **±3.98**（贪婪口径 α=2），
  比终局 ±1 **更大**；它之所以不改变策略，全靠 critic 的**目标整体平移**（`V' = V+Φ`），
  也就是把"能否学会"从策略头转移到了价值头 —— 而 `test_reward_diag [4]` 记录的正是价值头学不动
  （改动前 `|value target| > 0.1` 的样本占比 **0%**，`stone.h:907-910`）。
  ③ 只有 PPO 有这条通道；SAC/DQN/EVAB 的奖励里**没有势能项** ⇒ **跨 agent 奖励口径不可比**（C5）。
- **边界项曾经算错**：`ppomcts_agent.h:1422-1434` 记录 `outcomeAlreadyShaped` 的引入（截断自举路径
  `bootstrapOutcome()` 返回的已是 `-V'`，原来又减了一次 `Φ` ⇒ 价值目标多出 `-γ·α·Φ(s_end+1)` 并沿轨迹
  以 `(-γ)^k` 交替传播，"看起来像价值头没学会"）⇒ **塑形的边界处理是高发错点，改动必须带"逐位不变"的 A/B**。

## 4. ④ 发现清单 C1..C10

> 每条给：现象 / 证据（文件:行号，均已实读）/ 后果 / 建议。
> 严重度定义：**严重** = 训练量无关的结构性上限（不解决则永远学不到）；**高** = 会系统性误导读数或决策；
> **中** = 有明确代价、可量化、可延后；**低** = 文档/注释漂移或体验问题。

### C1［严重］128 槽哈希动作别名仍在 5 支 agent 上生效，且与 8100 双射并存

- **现象**：同一局面内平均 **4.92** 个合法着法拿不到自己的输出列（96.9% 的局面至少一对撞槽），
  而 PPO/DQNAB/SACAZ(对齐) 已是无别名的 8100 双射 ⇒ 动作空间不同构（§1.1、§1.2）。
- **证据**：`src/dqnmcts_agent.cpp:204-213`、`src/dqnagent.cpp:107-110`、`src/pgagent.cpp:89-96`、
  `src/dqnmctsmoetbagent.cpp:210-213`、`src/sacazagent.cpp:654-658`；实测 §8.1；
  `src/chessstate.h:22-24`（"平均 22 个走法挤一槽"的原始表述与改用双射的理由）。
- **后果**：CE/策略梯度在多列上叠加（§1.3）；存在**不可消除的损失下界**；DQN/PG 的贪心执行
  可能"选对槽、走错子"（`src/pgagent.cpp:204-207` 取第一个匹配）；跨算法对照被污染。
- **建议**：① 把 128 槽这一档**冻结为历史基线**（保留代码 + 权重，标注"不可与新动作空间对照"）；
  ② 新实验一律用 8100 双射；③ 若要保留 128，最小改动是**按"桶内最优"训练**（把目标从"求和"改成
  "该桶的 max/最可能成员"）并在自检里打印这个差额 —— 但更便宜的是直接换维度。

### C2［严重］90 维状态对规则历史零通道（走子方/重复/半回合时钟都不可观测）

- **现象**：三组"规则状态不同、棋子分布相同"的局面**逐字节编码相同**（§2.5、§8.1）。
- **证据**：`src/dqnmcts_agent.cpp:161-177`（`encodeState` 只写 `state[pos.x*9+pos.y]`）；
  `src/dqnagent.h:35`、`src/pgagent.h:35`（`STATE_DIM = 90`）；
  探针 `test/probe_dqnmcts_aliasing_main.cpp:334-435` + 本轮实跑输出。
- **后果**：`V(s)` 不是 s 的函数、Bellman 备份前提失效；三次重复与自然限着的回报**学不到**
  （不是学得慢）；红黑先手在同向量下混为一谈（先手优势巨大）。
- **建议**：这三支（PG/DQN/DQN+MCTS）在"要不要继续训练"的决策上，先把状态升级到
  `ChessState` 口径（1263 或 1530），或者**明确标注为历史基线、不再投入训练预算**。
  升级的代价已经量化：**旧权重会被维度守卫明确拒绝**（`src/rl/net.hpp:831-834`、`chinesechess/docs/agents_design.md:3136-3139`）。

### C3［严重］90 维"值通道"的子力顺序是反的（相 > 帅 > 兵 > 车）

- **现象**：`PIECE_VALUES[7] = {1,2,3,4,5,6,7}` 按 `Stone::Type` 序数取；`Type` 顺序是
  车0/马1/炮2/兵3/帅4/仕5/相6 ⇒ 编码值 相=1.0、帅=0.714、兵=0.571、车=0.143，
  而真实价值 车 0.5 > 相 0.2 = 兵 0.1 ⇒ **兵被编码成比车贵 5.7 倍的输入特征**。
- **证据**：`src/dqnmcts_agent.h:36-38`、`src/dqnagent.cpp:12-18`、`src/pgagent.cpp:55`
  （`pieceTypeValue`）、`src/stone.h:253-269`（枚举 + 真实 value）；
  **仓库自己已记录**：`src/dqnmctsmoetbagent.h:222-225`（"子力顺序是反的（兵比车'值钱'5.7 倍）"）。
- **后果**：这不是"表示不够强"，是**输入特征是错的**：网络看到"兵的输入幅度 = 车的 4 倍"。
  三个用 90 维的 agent 的评估/贪心都被这一条系统性地拉偏；也解释了"为什么这三支学不出像样的
  子力观"的一部分（与 C2 的缺通道是两个独立原因，不能互相解释）。
- **建议**：若保留 90 维，**必须**把 `PIECE_VALUES` 改成真实 `Stone::value`（车0.5/马炮0.3/相仕0.2/兵0.1，
  将单独给一个最大的哨兵值），并加一条断言"编码表与 `Stone::value` 单调一致"。
  一行代码，但**会让所有旧 90 维权重失效**（值域变了），所以必须与 C2 的升级一起做。

### C4［高］训练一局 60 ply 上限 vs 规则自然限着 120 半回合 ⇒ 规则判和口径空转

- **现象**：`BG_TRAIN_EPISODES = 1`、`BG_TRAIN_MAX_MOVES = 60`；而自然限着是 **120 半回合**
  （`REWARD_MAX_PLIES = 120`、`halfMovePhase = halfMoveClock/120`）。
  ⇒ **训练路径上规则判和不可达**。仓库自己写明（`src/chess.h:28-29`："GUI 训练一局上限只有 60 ply,
  所以这条在训练路径上根本不可达"）。
- **证据**：`src/chessboard_internal.hpp:258-259`；`src/chess.h:27-33`；
  `test/bench_draw_stat_main.cpp:286-299`（把"规则判和 0 局"做成判读分支，并引用 V12：
  **60 ply 上限下 19/20 局是截断、规则判和 0 局**）；本轮 `bench_anchor` 实跑：
  `和棋构成: 三次重复 0 | 自然限着 0 | 台架截断 3 (占和棋 1.00)`（§8.2）。
- **后果**：① 和棋相关的奖励项/判据在训练里**恒不触发**（"空转"）；
  ② 轨迹的终局信号来自"截断"而不是规则，价值目标要么恒 0（旧口径）要么靠自举
  （`truncationBootstrap`，`ppomcts_agent.h:1446-1458`）；
  ③ `CTX_TEMPO` 在训练里只用得到 [0,0.5]；
  ④ 与 DQN+MCTS 的 `evaluateLeaf` 用 `isGameOver()`（只认将被吃）叠加后，
  **树内判和/将杀都不终止**（`test/probe_dqnmcts_aliasing_main.cpp:405-423`）；
  实测 6 局 × 200 手：`isGameOver()` 看见 **0/6**、`getResult()` 看见 **0/6**、**6/6 撞上限**（§8.1）。
- **建议**：① 明确二选一并写进文档：**要么**把训练上限提到 ≥120 ply 让规则判和可达（代价：单轮时长 ×2），
  **要么**承认"截断=和棋"是一个**设计决定**（并统一 `END_TRUNCATED` 与 `RESULT_DRAW` 的记账）；
  ② `evaluateLeaf` 的终局判据必须改到 `getResult()`（DQNAB/PPO 已这么做了，
  `test/probe_dqnmcts_aliasing_main.cpp:519-520` 记录了这一点）。

### C5［高］PBRS 形式与教科书不同、振幅大于终局、且只有 PPO 有

- **现象**：实现 `r' = r + Φ(s_i) + γΦ(s_{i+1})`（非 `γΦ(s')−Φ(s)`）；单步振幅 ≤±1.99（α=1）/±3.98（α=2）＞ 终局 ±1；
  SAC/DQN/EVAB 无势能项。
- **证据**：`src/stone.h:916-951`（推导 + 实现）、`src/ppomcts_agent.h:615/626/752`（`potentialShaping=true`、
  `shapingAlpha=1.0`、`greedyShapingAlpha=2.0`）、`src/ppomcts_agent.cpp:590-609`（逐手写轨迹）、
  `src/ppomcts_agent.cpp:513-550`（Φ 的定义：`tanh(±evaluatePositional()/2)`，贪婪口径退化为纯材质差）。
- **后果**：① 策略不变性成立，所以**不是错**，但"照着教科书写法 review"的人会误判 —— 这条差异只写在代码注释里；
  ② 它把信号搬到了价值头（`V' = V+Φ`），而价值头恰好是被诊断为"学不动"的那一半；
  ③ 跨 agent 的奖励不可比（SAC 的 `±(1+败方材质/3.5)` 与 PPO 的 `±1.99/步` 是两种不同的"稠密化"）；
  ④ 边界项是高发错点（`ppomcts_agent.h:1422-1434` 记录过一次"Φ 被减两次"的真实错）。
- **建议**：① 在 `chinesechess/docs/` 里补一节"PBRS 的符号约定"（把 negamax 翻号的推导写进去，并明确与教科书式的等价关系）；
  ② 加断言：`|Φ_i + γΦ_{i+1}|` 的实测分布 vs 终局 ±1（现在只有"量纲一致"的定性说法）；
  ③ 如果要做 PPO vs SAC 的算法对照，必须显式写明"奖励不同构"这一条。

### C6［中］1710 维有多份互相冲突的平面语义，守卫只查元素总数

- **现象**：PPO 的 19 平面 = 14 棋子 + 2 威胁 + 3 规则；DQNAB/对齐 SACAZ 的 19 平面 = 14 棋子 + 5 上下文。
  两者 `STATE_DIM` 都是 1710、参数总数相同 ⇒ `Net::load` 的守卫**放行**。
- **证据**：`src/ppomcts_agent.h:93-103`、`src/dqnabagent.h:170-181`、`src/rl/net.hpp:831-834`
  （判据是 `fileElements != paramCount()`，注释明确说"只查元素总数，**不含维度**"）。
- **后果**：一次"拿 PPO 权重去初始化 DQNAB"的实验会**静默成功**，然后把"被攻击格"当"子力比例"读，
  读数毫无意义但不报错 —— 这正是本工程最怕的失效类别（`src/rl/net.hpp:780-790` 的注释就是为这个写的）。
- **建议**：给权重文件加一个**表示指纹**（平面语义哈希 + `STATE_DIM` + `ACTION_DIM` + 是否规范视角），
  与结构指纹一起校验。成本极低（一行元数据 + 一次比较），收益是"跨表示的载入**必然**报错"。

### C7［中］数据效率：每样本平均只被看 1.07 次，生成成本是重放成本的 26.9 倍

- **现象**：`replayBatchSize=64`、`replayEpochs=2`、`learnStepsPerEpisode=1` ⇒ 一局 120 条样本时
  `R = (64×2×1)/120 = 1.07`；实测生成 **1101 ms/条** vs 重放 **40.9 ms/draw** ⇒ **26.9×**。
- **证据**：`src/ppomcts_agent.h:1201-1202, 1215, 1228-1230`；`src/rl/ppo.h:1034-1036`
  （"容量 20000 与 240 的 R 完全一样 (1.07)——容量在'每轮只学 1 遍'的节拍下对复用没有贡献"）；
  `chinesechess/docs/optimization_master_plan_2026_11.md:1370`（D0.2 的 5.47 ms/模拟 + 12.31 ms/决策）。
- **后果**：算力几乎全部花在**生成**上；提高复用的杠杆（`reuseTarget`）默认关闭（=1）。
- **建议**：先抬 `reuseTarget` 到 4~8（已知代价：`R=4.27` 时 clip 坐标 **38.4%**，
  `ppomcts_agent.h:1232-1235`），并同时把 `replayCapacity` 按 `capacityForReuse()` 收窄
  （`src/rl/ppo.h:1043-1051`：R=1 时容量 ≈1920、内存 −90%）。**不要**在没有抬 R 的情况下先扩容量。

### C8［中］权重磁盘往返：PPO TB 一份快照 1.06 GB，一轮跑 4 次序列化

- **现象**：`weights/ppomcts_agent.dat_actor = 529.7 MB` + `_critic = 527.0 MB` ⇒ **1.057 GB**；
  后台训练的一轮 = `saveModel(主) → loadModel(clone) → saveModel(clone) → loadModel(主)`。
- **证据**：`src/rl/weightio.hpp:18-25`（往返的四个步骤逐字写在注释里）、`:51-53`
  （"PPO+MCTS 的 TB 骨干是最大的一支：两份合计 **~1.06 GB**"）、实测文件大小（`weights/` 列表，§8.3）。
- **后果**：① 每轮 ≈4.2 GB 的序列化 I/O（当前已用 `RL::WeightIO` 把 `weights/_temp*` **改道到内存**规避，
  `weightio.hpp:32-45`，代价是**内存峰值 +1 GB**）；② 标准路径仍走磁盘（`:42-45`），退出/对局中保存是真实写盘；
  ③ 任何"多进程并行训练"的方案在这个体积下都不可行。
- **建议**：① 把"一轮 4 次序列化"降到 2 次（clone 直接共享内存权重指针 + 只回传增量，
  仓库已有 `shareLayersFrom()` 的先例，见 `chinesechess/docs/agent_optimization_plan_2026_11.md:572` 的 O9b）；
  ② 落盘格式从 base64 文本换成二进制（体积与解析时间都会明显下降）；
  ③ 持续记录 `divertedWrites / divertedBytes`（`weightio.hpp:101-103`）并设上限。

### C9［低］可复现性：训练侧默认仍由墙钟播种，`CHESS_SEED` 只覆盖 `std::rand()`

- **现象**：`CHESS_SEED` 是"跨进程可复现"的唯一入口，但**只覆盖 `std::rand()`**；
  `RL::Random` 必须显式 `setSeed()`；`MCTS` / `PPOMCTSAgent` 构造函数曾经（并在部分老代码里仍）用
  `std::srand((unsigned)std::time(nullptr))`。台架侧则完全可复现（开局集由 `(seed,index)` 决定 + FNV 指纹）。
- **证据**：`src/rl/util.hpp:30-63`（`baseSeed`/`seedCurrentThread`/`envSeed`/`seedLegacySrand` 的全部说明，
  含两次真实事故：`800 次选点 vs 800 次重跑 = 0/12 相同`、把一条不存在的趋势量了出来）、
  `test/opening_book.h:12-19, 44-84`、`test/test_seed_determinism_main.cpp`（子进程跑两遍比对走法）、
  `src/ppomcts_agent.h:870-872`（`openingPlies/openingSeed`，默认 `openingPlies=0` ⇒ 与改动前逐位相同）。
- **后果**：GUI 后台训练的"这一轮"本身不可跨进程复现；但**评测路径**（`bench_*`）是可复现的
  —— 这个不对称是有意的，必须写清（否则"复现不出来"会被误当成 bug）。
- **建议**：① 在自检面板/训练日志里打印本轮使用的 `baseSeed` 与 `openingSeed`；
  ② 给 `trainSelfPlay` 的入口加一条"未显式 setSeed 且 `CHESS_SEED` 未设"的警告行（不改变行为）。

### C10［低］文档/常量漂移 + "改目标函数"的旋钮在读数上看不出来

- **现象**：① `src/dqnmcts_agent.cpp:213-215` 写"每步代价 **−0.005**"，实际 `REWARD_STEP_COST = −0.001`；
  ② `src/evagent.h:23-26` 写"(1260 -> 48 -> 1)"，而 `STATE_DIM = 1530`（`evagent.h:41`）；
  ③ `test/probe_dqnmcts_aliasing_main.cpp:432` 写"PPO 用 19 平面 = 14 棋子 + 5 上下文"，
  PPO 实际是 **14 + 2 威胁 + 3 上下文**（`ppomcts_agent.h:96-102`）；
  ④ SAC 的 `rewardShape ∈ {0,1,2,3}` / `rewardScale` / `rewardTanhGain` 改变的是**学的是什么**
  （`==2` 的 `×(1+败方材质/3.5)` 与 `==3` 的动态加权**方向相反**，`src/sacazagent.cpp:886-890` 自己写明），
  但两次不同 `rewardShape` 的训练在损失曲线与自检面板上**看不出差别**。
- **证据**：上列各处 + `src/sacazagent.h:888-915`、`src/sacazagent.cpp:828-866, 892-919`。
- **后果**：复核者会按错的口径去核；不同 `rewardShape` 的 A/B 会被当成"同一任务的两个超参"。
- **建议**：四条注释一起修（纯注释）；把 `rewardShape` 当前值打进 `selfCheckReport()` 与 CSV 表头；
  再加一个 grep 级的"文档维度常量 vs 代码常量"静态检查。

## 5. ⑤ 台架能力矩阵

### 5.1 `test/` 下的评测手段清单（已核实存在且可跑）

| 工具 | 文件 | 回答什么 | 关键口径 | 本轮是否实跑 |
|---|---|---|---|---|
| `probe_dqnmcts_aliasing` | `test/probe_dqnmcts_aliasing_main.cpp` | 动作别名 / 状态可分性 / 终局通道 / 回放池去重率 | 纯结构，**不依赖权重与训练量** | ✅ 实跑（§8.1） |
| `bench_anchor` | `test/bench_anchor_main.cpp` | 配对锚点：得分率 + Elo 差 + **95% 区间** + 和棋构成 | 固定开局集（`(seed,index)` + FNV 指纹）、每个开局下两局**换先手**、温度 0、**关根噪声**、`ΔElo = −400·log10(1/S−1)`、区间用 `±1.96·SE`（`bench_anchor_main.cpp:432-446`） | ✅ 实跑（§8.2） |
| `bench_draw_stat` | `test/bench_draw_stat_main.cpp` | **决胜率** / 和棋分桶（重复/自然限着/**截断**）/ 平均手数 / "该赢没赢" | 截断**不**算和棋（与 `rl/diag.h` 的 `END_TRUNCATED` 同口径）；子力差用 agent 自己的 `materialOfColor`；温度 0 ⇒ 同 seed 逐局可复现（`bench_draw_stat_main.cpp:267-301`） | 未实跑（需权重，见 §8.3 说明） |
| `bench_ppo_sims` / `bench_agent_arena` / `bench_policy_agreement` / `bench_ppo_distill` | `test/bench_*_main.cpp` | 模拟预算 vs 决策质量 / 多 agent 混合对局（`--sims=` 显式预算对齐）/ 策略一致性 / 蒸馏保真度 | 开局集共用 `opening_book.h`；`--probe-positions` 给出根节点合法着法数（38.7） | ✗ |
| `test_seed_determinism` | `test/test_seed_determinism_main.cpp` | **跨进程**可复现（子进程跑两遍比对 8 手走法） | 依赖 `CHESS_SEED` | ✗（有 ctest 覆盖） |
| `test_reward_diag` | `test/test_reward_diag_main.cpp` | 奖励不变量 + 塑形前后的 value target 分布 | `stone.h:848-850` 的两条不变量 | ✗（有 ctest 覆盖） |
| `selfCheckReport()` | 各 agent | 表示层/口径事实（别名槽数、规则通道数、MoE 路由） | 契约：只读、可重复、**不动棋盘**（`chinesechess/docs/agents_design.md:3184-3189`） | 通过 GUI 面板 |

### 5.2 **能回答**的问题

1. **表示层的结构性缺陷**（别名比例、状态可分性、终局通道是否漏）—— 与训练量无关，可作前置闸门。
2. **"A 比 B 强"在给定预算下是否测得出来** —— 但只能回答"有没有超过区间"（见 5.3 第 1 条）。
3. **和棋是"规则和"还是"台架截断"**（`bench_draw_stat` 的四分桶 + `bench_anchor` 的和棋构成行）。
4. **搜索预算/骨干/超参的 A/B 是否改变了决策**（`bench_policy_agreement`、`bench_ppo_sims`、`--sims=` 显式对齐）。
5. **确定性/可复现性**（固定开局集指纹 + 跨进程 `CHESS_SEED`）。
6. **工程化回归**：权重载入的维度守卫、改道计数、自检面板的逐字节一致性（`test_match [2.11]`）。

### 5.3 **不能回答**的问题（必须写清，否则读数会被当成结论）

1. **"差多少 Elo"**：`bench_anchor` 的区间宽度由对局数决定。本轮实跑 4 局（2 开局 × 换先手）
   得 `得分率 0.3750 区间 [0.1628, 0.5872]`、`Elo −88.7 区间 [−284.4, +61.2]` ⇒ **区间跨过 50%，没测出差别**。
   要分辨 80 Elo（≈61.5% 得分率）需要显著更多开局；程序自己在 `SE > 0.02` 时打印
   "区间偏宽: 想分辨 80 Elo 需更多开局"（`bench_anchor_main.cpp:442-443`）。
2. **"强于人类/强于 AB"**：`bench_anchor` 的对手是 `ABAgent` 的**固定深度**（本工程 AB 深度 4 实测
   63–169 ms/手，`src/chessboard.cpp:83`），深度即强度上限，不是 Elo 标定过的对手池。
3. **"训练在变强"**：自对弈胜率是**自己赢自己**（`test/probe_dqnmcts_aliasing_main.cpp:632-635`
   记录了"自对弈 50 胜"与"锚点 24 局 0 胜 1 和 23 负、Elo −669"并存的事实）。
4. **"奖励改动有效"**：所有 bench 都不度量"奖励是否对齐真实目标"；能测的只有"策略变了多少"
   （`bench_policy_agreement`）与"终局分布变了多少"（`bench_draw_stat`）。
5. **"90 维 vs 1530 维哪个好"**：没有同预算、同训练量的对照工具；`chinesechess/docs/agents_design.md:363`
   明确说过"1440 与 1710 两种维度是**不干净**的对照"。
6. **"训练一轮要多久"**：只有注释里的实测数字（§6），没有自动化基准；
   且按 AGENTS.md 规则 3，跨会话的绝对值不可比。

## 6. ⑥ 数据效率估算（全部给出处）

### 6.1 一局产生多少条样本

| 路径 | 一局手数 | 样本数 = 手数 | 出处 |
|---|---|---|---|
| GUI 后台训练一轮 | **60 ply**（`BG_TRAIN_MAX_MOVES=60`，1 局/轮） | **60 条** | `src/chessboard_internal.hpp:258-259` |
| `bench_*` / 训练脚本 | 120 ply（`--plies` 默认 120 或 `maxMoves=120`） | **120 条** | `src/ppo_selfplay_mt.hpp:64`（`maxMoves = 120`）、`src/rl/ppo.h:1039`（"R=1 时容量 ≈1920"= 16 局 × 120） |
| SACAZ/DQN+AB 的 `trainSelfPlay` 默认 | `maxMoves = 200`（旧口径）/ 后台 60 | 200 / 60 | `src/sacazagent.h:1265-1269` |

### 6.2 每样本多少字节

| Agent | 一条样本的组成 | 字节数 | 出处 |
|---|---|---|---|
| DQN+MCTS | `state(90) + action(128) + nextState(90)` = 308 float | **≈1.23 KB** | `test/probe_dqnmcts_aliasing_main.cpp:595-603`（注释里的逐项计算） |
| PPO（稠密状态） | `state(1710) × 4B` = 6.84 KB + 稀疏策略目标（非零项）+ reward/return/action | **≈7 KB 量级** | `src/rl/ppo.h:1024-1026`（"20000 × 1440 × 4B ≈ 115 MB"；1710 维更多，`:1036`） |
| PPO（稀疏状态，进池时转稀疏） | 14 平面里只有 ~35 个非零格 + 稀疏 π | 远小于稠密 | `src/ppomcts_agent.cpp:2520-2521`（"20000 条 × 1440 状态 ≈115 MB；π 若按 8100 稠密存 = 32 KB/步 ⇒ 20000 条 640 MB"） |
| SAC/AZ | `Transition` 含 state + π（`ACTION_DIM` 稠密）+ 双 Q 目标 | `ACTION_DIM=8100` 时 π 一项就 32 KB | `src/sacazagent.h:335-348` |

⇒ **一局 60 手的 PPO 样本 ≈ 60 × 7 KB ≈ 0.42 MB**（稠密）；**一局 DQN+MCTS ≈ 60 × 1.23 KB ≈ 74 KB**。
按"20000 条容量"算：PPO 稠密 ≈ **137 MB**、DQN+MCTS ≈ **24.6 MB**（后者可忽略，`probe` 注释原话）。

### 6.3 每轮训练更新多少次

| 项 | 值 | 出处 |
|---|---|---|
| 每局优化器步数 | **1**（`learnStepsPerEpisode=1`） | `src/ppomcts_agent.h:1204-1215` |
| 每步覆盖的样本抽取 | `replayBatchSize(64) × replayEpochs(2) = 128` 条 | `src/ppomcts_agent.h:1201-1202` |
| 复用率 R（每样本平均被学几次） | **R = (64×2×1)/120 = 1.07** | `src/ppomcts_agent.h:1228` |
| 20 局会话的总优化器步数 | **≈20 步** | `src/ppomcts_agent.h:1206-1209`（"一次 20 局的会话总共只有约 20 步"） |
| 关键含义 | 逐张量 L2 归一化把每步位移定死在 ~lr ⇒ **"把损失乘一个常数"完全无效，唯一杠杆是步数** | 同上（`rl/optimize.h`、`net.hpp` 的 `clipGrad`） |

### 6.4 一局耗时（注释里的实测数字，逐条注出处）

| 配置 | 每手 | 一局 60 手 | 出处 |
|---|---|---|---|
| PPO TB 骨干（5.2e7 参数） | **~3.2 s**（400 sims × ~8 ms/sim） | **~192 s（3.2 分钟）** | `src/chessboard_agentprofile.cpp:1111-1113` |
| PPO seq 骨干 | 400 sims × 3.71 ms ≈ 1.48 s | **~89 s** | `src/chessboard_bgtrain.cpp:324-326` |
| PPO MLP 专家骨干 | **0.35 s** | **~21 s** | `src/chessboard_bgtrain.cpp:328-329` |
| SAC+AZ MLP（0.05 ms/模拟） | 400 sims = 20 ms | **~1.2 s** | `src/chessboard_agentprofile.cpp:1151-1154` |
| SAC+AZ 稀疏 MoE（10.9 ms/模拟，64 sims） | ~0.7 s | **~42 s** | `src/chessboard_agentprofile.cpp:1156-1161` |
| EVAB（depth 3+4） | ~0.17 s | **~10 s**（depth 4+5 ≈ 17 s） | `src/chessboard_agentprofile.cpp:1142-1148` |
| DQN+MCTS（旧 90 维） | — | 秒级（`hiddenDim` 小、128 槽） | `src/chessboard_agentprofile.cpp:1139-1140` |
| 对手池 MCTS-800 额外开销 | ~1.0 s/手 | 一局多 **~30 s** | `src/chessboard_agentprofile.cpp:1135-1136` |

**样本吞吐换算**（按上表，一局 60 条）：PPO TB **≈60 条 / 192 s ≈ 0.31 条/s**（≈1100 条/小时）；
MLP 骨干 ≈ **2.9 条/s**（≈10 000 条/小时）。这与 D0.2 实测的"生成 1101 ms/条"独立吻合
（400 sims @ 5.47 ms/模拟 + 12.31 ms/决策 ⇒ 1.10 s/条，`chinesechess/docs/optimization_master_plan_2026_11.md:1370`）。

### 6.5 与"10^44 状态空间"相比，数据规模够不够

- 中国象棋的合法局面数常被引用为 ~10^44 量级（这是状态的**上界**，与"访问分布"无关）。
- 当前吞吐：PPO TB 骨干 **≈1.1×10^3 条/小时** ⇒ 24 h ≈ 2.6×10^4 条；一年 ≈ **9.6×10^6 条**
  （MLP 骨干快 10 倍 ⇒ 一年 ≈ 10^8 条，但受**单局 60 ply 与 R=1.07** 限制）。
- 对照 AlphaZero 量级（国际象棋/将棋的公开数）：**10^7~10^8 局**、**10^9~10^10 个局面**的自我对弈
  ⇒ 当前规模低 **2~3 个数量级**，而**每样本只被学 1.07 次**意味着这些样本几乎没有被榨干。
- 多样性也一样受限：一局只有 60 条且**一半来自同一个网络的对手**。`probe` 实测去重率 **99.1%**
  （`1422 ply → 1409 个互不相同局面`）说明"池里装的确实是新信息"，但同时说明**容量不是瓶颈**
  —— 与 `chinesechess/docs/agents_design.md:3168` 一致（"4096 条要 68 局才换血 ⇒ 前 68 局里容量影响为零"）。
- **审计结论**：以当前台架（60 ply/局、1 局/轮、1 次优化器步/轮、R=1.07），数据规模**不够**回答
  "这个网络能不能学会下象棋"；够回答的是"表示层有没有结构性缺陷"（C1~C3）与"A/B 有没有可测差异"。

## 7. ⑦ 建议（按投入产出排序）

| # | 建议 | 解决的发现 | 代价 | 判据（改完怎么看成功） |
|---|---|---|---|---|
| R1 | **动作空间统一到 8100 双射**，128 槽那五支冻结为历史基线 | C1、C5 的一部分 | 改权重头宽度 + 全部旧权重失效（维度守卫会明确拒绝） | 自检面板"同局面槽位 44 → 44（无别名）"；`probe_dqnmcts_aliasing [1] 平均被挤掉 0.00` |
| R2 | **状态统一到 `ChessState` 19 平面（PPO/DQNAB 语义对齐）**，90 维三支停止投训练预算 | C2、C3、C6 | 旧权重失效；首层要按 `1/sqrt(fan_in)` 重缩 | `probe [2]` 三组全部"不同（可分）"；新增一条"PNG 平面语义指纹"载入校验 |
| R3 | **修 `PIECE_VALUES`**（若保留任何 90 维通道） | C3 | 一行代码 + 值域变化的说明 | 断言"编码表与 `Stone::value` 单调一致" |
| R4 | **终局与和棋口径统一**：`evaluateLeaf` 改用 `getResult()`；明确"截断算不算和棋"并写进文档 | C4 | 中（要动搜索叶子与三处收尾） | `bench_draw_stat` 的"规则判和"从 0 变成非 0；`probe [3]` 的 `isGameOver()/getResult()` 两行一致 |
| R5 | **把训练上限提到 ≥120 ply**（或明确接受截断口径） | C4 | 单轮时长 ×2 | 和棋分桶里出现"自然限着"非零 |
| R6 | **抬 `reuseTarget` 到 4~8 + 用 `capacityForReuse()` 收窄容量** | C7 | 便宜；代价是 clip 坐标 38.4%，需配 D5 | R 从 1.07 → 4~8；同墙钟下 Elo 区间下界抬升 |
| R7 | **权重往返降到 2 次 + 二进制落盘**；记录 `divertedBytes` 上限 | C8 | 中 | 一轮的序列化字节数从 4.2 GB 降到 <1 GB；内存峰值不涨 |
| R8 | **补一节"PBRS 符号约定"文档 + 势能振幅的实测断言** | C5 | 便宜（纯文档 + 一个打印） | `test_reward_diag` 多一行"|Φ_i+γΦ_{i+1}| 的 P50/P99 vs 终局 1.0" |
| R9 | **修注释漂移（4 处）+ 加常量一致性 grep 检查，并把 `rewardShape` 打进自检与 CSV** | C10 | 极便宜 | `check` 脚本通过；自检面板/CSV 出现该字段 |
| R10 | **训练日志打印本轮 `baseSeed`/`openingSeed`** | C9 | 极便宜 | 任意一轮日志里能看到两个种子 |

**优先级**：R2（状态）→ R1（动作）→ R4/R5（终局与限着）→ R6（复用）→ 其余。
理由与仓库自己的结论一致（`chinesechess/docs/agents_design.md:3127-3129`）：
"真正必须先动的是状态里那 0 个规则上下文通道，不是动作空间宽度"——
但本审计补充一条：C3（子力顺序反了）**必须与 C2 一起修**，否则升级到 1530 维却仍带着错的
90 维那三支，"表示升级"的收益会被这一条吃掉。

## 8. 附录：本轮实跑的读数、二进制与命令

> 遵循 AGENTS.md 规则 3：这些是**同一轮内**的读数。绝对值跨会话会漂，比值可比。

### 8.1 `probe_dqnmcts_aliasing.exe`（实跑，exit 0）

- 二进制：`E:\home\code\chess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\probe_dqnmcts_aliasing.exe`
- 命令：`probe_dqnmcts_aliasing.exe --positions=32 --plies=20 --seed=20240901`
- 日志：`build\rl_eval_aliasing_run.log`（本轮生成）

```
=== probe_dqnmcts_aliasing: DQN+MCTS 表示能力探针 ===
  STATE_DIM = 90, ACTION_DIM = 128
--- [1] 动作别名 (真实合法走法 -> 128 个动作下标) ---
  局面 x 走子方 : 64 次枚举
  合法走法总数  : 2426, 合法走法/局面 最少 8 最多 52
  被用到的下标  : 128 / 128 (跨局面累计; 桶大小 最小 1 最大 65)
  同局面内碰撞率 (这是判据, 见 AliasStat 的说明):
    平均 0.0352 | 最小 0.0264 | 最大 0.1250
    碰撞率 >= 0.999 的局面 : 0 / 64
    至少有一对走法撞槽    : 62 / 64 (96.9%)
    平均被挤掉的走法数    : 4.92
    单局面内最挤槽位      : 3 个不同走法共用一个下标
  动作空间上界  : 静态 16x90=1440, 全盘 90x90=8100, 实际槽位 128
  => 静态走法空间 / 槽位 = 11.2 倍, 全盘走法空间 / 槽位 = 63.3 倍
--- [2] 状态不可分性 (encodeState 是否区分规则状态) ---
  (a) 同一棋子分布, 轮红 vs 轮黑        : 编码 **完全相同 (不可分)**
  (b) 同一局面, 重复 1 次 vs 3 次       : 编码 **完全相同 (不可分)** (isRepetition 0 -> 1; getResult 3 -> 3, drawReason 2 -> 1)
  (c) 同一局面, 无吃子 0 手 vs 120 手   : 编码 **完全相同 (不可分)** (120 手 getResult=3, drawReason=1)
  (d) 已判和的局面                      : isGameOver()=2 (COLOR_NONE=2) vs getResult()=3 (RESULT_DRAW=3)  <== 判和不会被 evaluateLeaf 当成终局
--- [3] 终局奖励通道 (自对弈 6 局 x 200 手上限) ---
  被 isGameOver() 看见的终局 : 0 / 6 局
  被 getResult()  看见的终局 : 0 / 6 局
  撞 200 手上限而"没终局"   : 6 / 6 局
  逐局结束码 (0=截断,1=红胜,2=黑胜,3=和): 0 x6
--- [4] 回放池: 12 局 x 120 手上限, 量"新信息"有多少 ---
  走了 1422 个 ply, 其中**互不相同**的局面 1409 个 (去重率 99.1%)
    前   500 个样本 ->   496 个互不相同的局面 (99.2%)
    前  1000 个样本 ->   992 个互不相同的局面 (99.2%)
  存储: 约 1.23 KB/条 -> 4096 条约 5.0 MB, 20000 条约 24.6 MB (可忽略)
  换血: 4096 条 x 60 ply/局 ≈ 68 局才淘汰一轮; 20000 条约 334 局
```

**注**：`[2]` 的 (b) 行里 `drawReason 2 -> 1` 是探针打印的顺序（`dr1` 是"重复 3 次+halfMove=120"那一侧
被 `getResult` 先判成 `DRAW_NO_CAPTURE60`），与"重复判和"不矛盾 —— 两条判据同时成立时引擎先报自然限着。

### 8.2 `bench_anchor.exe`（实跑，exit 0）

- 二进制：`...\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_anchor.exe`
- 命令：`bench_anchor.exe --a=weights/ppomcts_agent.dat --ab-depth=2 --openings=2 --plies=4 --max-plies=16 --sims=4 --seed=20261201`
- 全程墙钟 **10.4 s**（含 1.06 GB 权重载入 ≈9 s）

```
=== bench_anchor (P0.3 固定锚点评测) ===
  锚点 A : weights/ppomcts_agent.dat
  对手 B : Alpha-Beta 深度 2
  开局集 : 2 个 x 4 手 | seed=20261201 | 指纹 05393DBB8AD1EA96
           (指纹变了 = 开局集变了, 两次运行**不可比**)
  每步   : A 4 次模拟 | 手数上限 16 ply | 每开局下 2 局 (换先手)
  开局  1/2 (指纹已固定): A-red 和 (0.5) A-blk 和 (0.5) -> 该开局 A 得分 1.00/2
  开局  2/2 (指纹已固定): A-red 黑胜(0.0) A-blk 和 (0.5) -> 该开局 A 得分 0.50/2
=== 锚点评测结果 ===
  对局 4 局 (0.9 s, 平均 0.2 s/局)
  A 得分 0.3750  (胜 0 / 和 3 / 负 1)
  得分率 95% 区间 [0.1628, 0.5872]  (SE 0.1083 —— 区间偏宽: 想分辨 80 Elo 需更多开局)
  Elo 差  -88.7  (区间 -284.4 ~ +61.2)  <- 区间跨过 50%: 没测出差别
  和棋构成: 三次重复 0 | 自然限着 0 | 台架截断 3 (占和棋 1.00)
  每步耗时: A 27.1 ms (30 手) | B 1.4 ms (30 手)
```

**这两段读数的用处**：证明台架**确实能跑、确实带区间与和棋分桶**，同时证明
"4 局的分辨力 ≈ ±150 Elo"（区间宽 0.42 得分率）—— 即 §5.3 第 1 条。

### 8.3 权重体积（`weights/` 目录实测）

| 文件 | 大小 |
|---|---|
| `ppomcts_agent.dat_actor` | **529.7 MB** |
| `ppomcts_agent.dat_critic` | **527.0 MB** |
| `dqnmcts_moe_agent_trunk` 等（13 个） | 各 **146.3 MB**（SAC+AZ-MoE/DQN+MCTS-MoE 一支 3 份 ≈ 440 MB，与 `weightio.hpp:51` 一致） |
| `seqmlp_bc_actor` / `_critic` | 12.9 / 10.2 MB |
| `ppomcts_seq_agent.dat_actor` / `_critic` | 5.0 / 2.4 MB |

（`bench_anchor --a=weights/seqmlp_bc / seqmlp_bc_actor` 两种写法都报"A 载入失败"，
说明**跨骨干/跨 agent 的权重前缀不能混用** —— 这本身是 `Net::load` 的维度/结构守卫在起作用，
符合预期，不是缺陷。）

## 9. ⑧ 未覆盖范围（诚实清单）

1. **未逐个审 `SACAZLegacy / SACAZMoE-MLP / SACAZMoE-TB` 的完整实现**：只核对了它们的
   `STATE_DIM`/`ACTION_DIM`/`computeReward`/`stepToActionIdx` 四处（与 `SACAZAgent` 同构），
   其余（软备份、双 Q、目标网更新、MoE 路由均衡）未审。
2. **未审 `rl/` 下的算法实现细节**（PPO 的 GAE/裁剪、优化器、SIMD/GPU 内核）。本报告只把
   `rl/ppo.h` 的**回放池与节拍**当作数据效率证据引用。
3. **未做"跨 agent 同预算对打"**：`bench_agent_arena` 未运行（需要更多权重与时间），
   因此"128 槽 vs 8100 双射的棋力差"**没有实测数字**，只有结构论据。
4. **未运行 `bench_draw_stat`**：它需要 `--load=<prefix>` 一个能载入的 PPO 权重，且默认
   `--games=20 --sims=200 --plies=60` 会跑很久；本报告引用了它源码里的判读分支与 V12 的既有读数
   （19/20 截断、规则判和 0 局），但**没有本轮的新读数**。
5. **未验证"势能 Φ 的对称性"**：`chinesechess/docs/agents_design.md:3130-3132` 把
   "`Φ_red(s) = −Φ_black(flip(s))` 是否成立"列为**未量过**的待办，本轮也没有量
   （需要构造 `flip(s)` 并对 `evaluatePositional()` 做镜像对比）。`potentialOf()` 的写法
   （走子方视角取符号）**看起来**满足，但"看起来"不算证据。
6. **未评估奖励尺度对优化动力学的影响**：只核对了"常量与实现"，没有做
   "改 `REWARD_MATERIAL_COEF` 训练 N 轮看 Elo"这类实验（需要多小时训练 + 锚点对局）。
7. **未审 Qt/GUI 侧的训练调度与跨机耗时**（`chessboard_bgtrain.cpp` 只读了注释里的耗时数字）：
   §6.4 的秒数全部来自注释里的**既有实测**，本轮只复测了 §8.1/§8.2 两个读数
   （AGENTS.md 规则 3：跨会话绝对值不可比）。

## 10. 一句话速查（常量与入口）

`STATE_DIM` ∈ {90, 1263, 1530, 1710}（§2.1）；`ACTION_DIM` ∈ {128, 8100}（§1.1）；
`CELLS=90`、`PIECE_PLANES=14`、`CTX_*` 五个上下文 —— 全在 `src/chessstate.h:44-56`；
`canonicalCell`（`:61-70`）、`actionIndexOf`（`:75`）、`stepReward`（`src/stone.h:895-901`）、
`shapedStepReward`（`stone.h:948-951`）、`outcomeForMover`（`src/chess.h:177`）、
后台一轮 = 1 局 × 60 手 × 400 模拟（`src/chessboard_internal.hpp:258-259`）。
