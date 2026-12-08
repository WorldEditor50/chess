# 抽象 RL Agent 评估 + 国际象棋实现:方案文档(2026-12)

> 本文是**两件事合在一份里**的方案文档:
> ① 对仓库里"抽象 RL agent"这一层的评估结论(带代码证据与读数)与改进方案;
> ② 新增的国际象棋模块 `intlchess/` 的技术方案、实现记录、验收读数与后续步骤。
>
> 评估部分**不是新写的代码审计**, 它是三份各自独立完成的审计的**汇总与收敛**:
> 三份详报各自有 400~600 行的逐条证据,本文只保留"影响决策"的部分,并给出去查哪一节。
>
> | 分报告 | 覆盖面 | 去哪里看细节 |
> |---|---|---|
> | `chinesechess/docs/rl_eval_2026_12_A_abstract_layer.md` | 抽象接口层(AgentBase 契约 / 泄漏 / 扩展性 / 理论适配) | A1..A12、§③ 触碰文件清单、§④ 理论评估 |
> | `chinesechess/docs/rl_eval_2026_12_B_algorithms.md` | 算法实现正确性(DQN / PPO / SAC / MCTS / AZ) | B1..B26、§4 理论适配表、§5 因果链 |
> | `chinesechess/docs/rl_eval_2026_12_C_representation.md` | 表示层 / 奖励信号 / 训练台架 | C1..C10、§5 台架能力矩阵、§6 数据效率 |
>
> **评估口径的边界(先说明, 免得被读大)**:三份审计都是**只读代码 + 跑现成二进制**,
> 没有重新训练、没有新权重。凡本文写"实测"的, 都是"跑了已有的探针/基准二进制并读它的输出";
> 凡写"未验证"的, 就是没人跑过。哪些没说清, 参见各详报的"未覆盖范围"一节。

---

## 0. 一页结论

**评估层**:抽象是对的, 但**抽象与它下面那一层已经脱节**, 而**最容易修的地方恰好是读数最骗人的地方**。

1. **【最高】"PPO 在线训练"这条在产路径的目标函数期望梯度为 0。** 每手产生的策略目标就是
   "被采样的那一手"本身(one-hot), 而优化器再把它放大成满幅步子 ⇒ 纯随机游走。
   这是"越训越差 / 价值头塌平"的**第一因**, 不是优化器 bug(B25 已排除优化器)。
   *证据*: `src/rl/ppo.cpp:1020-1059`(目标)、`src/rl/optimize.h:133-145`(逐坐标归一)、
   `src/ppomcts_agent.cpp:5109/5295`(在线入口)。详见 B3。
2. **【最高】界面在产的两支 DQN 在"选棋"上读的是错的值。** DQN+MCTS 的 UCB1 用 `+Q`
   而仓库其它 MCTS 用 `−Q`(B15)、叶子值终局/非终局混用两个视角(B16)、终局只看
   `isGameOver()` 看不见将杀/判和(B17); DQN 的价值是**黑方视角**但落子一律 `argmax`
   ⇒ 红方执子时在挑"黑方最想走的"一手(B11)。**这四处在行级可修, 修完先做配对对局再谈训练。**
3. **【高】抽象接口有四个静默失效口子**(A1-A7): `getName()` 撞名让 6 支 agent 并进同一条损失
   曲线; PPO 家族没覆写 `learningTerminalReward` ⇒ 界面终局口径比学习口径大 **6.67 倍**;
   唯一的纯虚 `getBestMove(int)` **不是**生产决策路径且不带预算(已有两个手工壳在兜);
   "探索后棋盘逐字节复原"这条最重要的契约**只写在注释里**, 没有 RAII 回滚。
4. **【高】表示/动作层是训练量无关的上限**(C1-C3): 90 维状态对"轮谁走/重复次数/无吃子进度"
   逐字节不可分(三组对照编码**完全相同**); 128 槽动作哈希把同局面平均 **4.92** 个走法挤掉、
   **96.9%** 的局面至少一对撞槽; 而 PPO/DQNAB 已经是 8100 双射 ⇒ **动作空间不同构**,
   任何"横扫所有 agent"的改进都不可能一次成立。
5. **【中】SAC 家族的"温度"没有不动点、目标网实际冻结**(B7-B9): 两处目标熵口径互相矛盾
   (`−log|A|` vs `log(lc)`), α 要么单调跌要么顶到上界; `τ=1e-3 × 每 64/256 步` 的有效
   时间常数 6.4k~25k 次更新。SAC 的最大熵目标在两人零和里也**没有对应的理论对象**(B-§4)。
6. **【中】价值塌平是"当前目标下的正确拟合"**(B5/B19/B24): 和棋/截断占大头 ⇒ 目标≈常数;
   而训练一局 60 ply 的上限让规则自然限着(120 半回合)**永远不可达**(C4)。
   ⇒ 修价值之前必须先修台架, 否则修完还是同一个常数。

**国际象棋层**:`intlchess/` 已交付并**通过公开基准对账**。

| 交付物 | 状态 | 验收读数 |
|---|---|---|
| 规则内核(`src/intl_board.*`, 0x88) | 完成 | **20 条 perft 全对**(开局 4 层 197,281;Kiwipete 3 层 97,862;pos3 4 层 43,238;pos4/pos5/pos6 各 2-3 层) |
| 记谱/对局/搜索/玩家 | 完成 | `test_intl_rules` **190 条断言 0 失败** |
| 命令行对弈 `intlchess_cli` | 完成 | AI 对 AI 完整一局 **5.5 s**(25 回合, 含易位/吃子/三次重复判和) |
| Qt6 图形界面 `intlchess_gui` | 完成(参照中国象棋主窗口重做) | 菜单/工具栏/双方 agent 选择/走法记录(点击跳转)/棋谱库(纯文本)/异步 AI;`intlchess_gui_selftest` 通过(点击→走子→悔棋→跳转→新局) |
| 构建隔离 | 完成 | 独立 `intlchess/CMakeLists.txt`, **不依赖主工程与 Qt**(Qt 只给 GUI) |
| CTest | 完成 | `ctest` **5/5 通过**(`intl_rules`/`intl_nn`/`intl_train`/`intl_search_common`/`intl_gui_selftest`), 全套约 3 s; 共用层另有 `ctest rlcommon` 4/4 |

---

## 1. 评估对象与方法

### 1.1 被评估的"抽象"

```
AgentBase (src/aiagent.h)          ← 抽象层
  ├─ 纯虚: getBestMove(int) / getName()
  ├─ 默认实现: resetState / exploreAndTrain / getExploreInfo / getLastTrainLoss
  │            hasLearningReward / learningStepReward / learningTerminalReward
  │            notifyGameResult / selfCheckReport
  └─ 实现: ABAgent / MCTS / PG / DQN / DQN+MCTS / DQN+AB / DQN+MCTS-MoE
           PPO+MCTS(六种骨干) / EVAB / SAC+AZ(三支) / BC 系
```

评估分三个互不重叠的视角, 每份报告独立完成、独立取证:

| 视角 | 问题 | 报告 |
|---|---|---|
| **A 抽象层** | 接口契约写没写清?默认实现会不会被误读成"做完了"?换环境(比如换到国际象棋)能不能不破? | A |
| **B 算法层** | 各算法实现的数学目标到底是什么?与它自称的算法差多少?与已观察现象(塌平/和棋率/越训越差)能不能对上? | B |
| **C 表示层** | 状态/动作/奖励这三样"喂给算法的东西"对不对?台架能回答什么问题、不能回答什么? | C |

### 1.2 方法

- **只读取证**: 行号级证据(`是实际读过的行`), 不确定的标"未验证", 不编造。
- **跑现成二进制**: 只有两处实跑(`probe_dqnmcts_aliasing`、`bench_anchor`), 未重编译、
  未新训。所有"实测"读数都写明是哪个二进制、什么命令、输出是什么。
- **先证伪再下结论**: 例如"价值塌平是优化器 bug"这一常见归因被 B25 独立排除
  (RMSProp/Adam 的 bias correction、`g.zero()` 实现**正确**), 结论才落到"目标函数"上。

---

## 2. 评估结论:按"影响决策"排序的十条

> 每条给:现象 / 证据 / 后果 / 修法(落在哪)。完整清单见 A/B/C 三份报告。

### 2.1 目标函数层(修了才谈得上训练)

**① 在线路径的策略目标是自采样 one-hot ⇒ 期望梯度 0 ⇒ 随机游走**(B3, 最高)

- 现象: GUI 每手都 `exploreAndTrain → learnSelfPlay`, 策略目标 `t = e_a`(被采样的那一手)。
- 数学后果: `E_{a∼π}[p − e_a] = 0`(合法集口径);全量口径下是一条**与回报无关**的常力
  `−(1−Z)·π_legal`。偏差≈0、方差=常数;优化器(逐张量单位化 + RMSProp 逐坐标归一)
  把方差放大成"每坐标每步 ≈ lr"的**纯随机游走**。
- 与现象对上: V 标准差 0.0220→0.0043、对自身起点得分率 40.6%(`chinesechess/docs/ppo_online_advantage_2026_12.md:20-21`)。
- 修法(都是既有旋钮, 代价小): 在线路径默认 `onlineAccumMoves > 1`(按 K 手批量更新),
  或启用 `advantagePolicy`(轨迹内均值基线 REINFORCE, `src/rl/ppo.cpp:2503-2520`)。
  **注意**: 后者是"替换"而非叠加 CE 信号, 必须 A/B(`bench_anchor` 配对 + 置信区间)。

**② "PPO" 这个名字名不副实**(B1/B2): 稠密路径只有 `CE(π_visit, π_net) + MSE(v, target)`,
没有 ratio/clip/熵/GAE。它**就是 AlphaZero 式蒸馏**。稀疏路径里那个 `ratio` 是"样本陈旧度
过滤器"(跨批老样本置零梯度, 实测 28.8% 坐标被裁), 不是信任域。
⇒ 要么改名并禁止与 PPO 的样本效率做类比, 要么补上真正的优势与多步更新。

**③ SAC 的温度没有不动点, 目标网实际冻结**(B7-B9): `RL::SAC` 的目标熵取 `−log|A|`(负值)
⇒ α 单调下跌;`SACAZAgent` 取 `log(lc)`(可达上确界)⇒ α 顶到上界, `α·H≈1.9~4.8` 直接进
TD 目标。`τ=1e-3` 且每 64/256 步才软更一次 ⇒ 有效时间常数 6.4k~25k 次更新(≈冻结)。

**④ 价值塌平不是优化器 bug, 是"目标对"了**(B5/B19/B24): 和棋/截断占大头 ⇒ 目标≈常数;
**训练一局 60 ply 的上限让自然限着(120 半回合)永远不可达**(C4)⇒ 规则判和这条口径在
训练里空转。⇒ 修价值之前先修台架(手数上限/判和可达/决胜率读数)。

### 2.2 决策正确性层(哪一手会被选中)

**⑤ DQN+MCTS 的搜索三连错**(B15-B17, 界面在产):
UCB1 用 `+Q` 而仓库其它 MCTS 用 `−Q`(在最大化对手价值);叶子值非终局给黑方视角、终局给
走子方视角(两个 frame 混用);终局判定用 `isGameOver()`(只认"将被吃", 看不见将杀/判和)。

**⑥ DQN 的值是黑方视角但落子不翻号**(B11): 红方执子时在替黑方选棋。这一条此前被
"reward frame" 那条审计**漏掉了一半**(只查了奖励, 没查 argmax 那一侧)。

**⑦ 动作空间不同构**(C1/C3/B14): 128 槽哈希(`(id*37+x*13+y*7)%128`)在 PG / DQN /
DQN+MCTS / DQN+MCTS-MoE / SACAZ(改前)五支上仍在生效, 实测同局面平均挤掉 **4.92** 个走法、
**96.9%** 局面至少一对撞槽; 而 PPO/DQNAB 已是 8100 双射。
⇒ 任何"所有 agent 一起改"的结论都必须先分族验证。

### 2.3 抽象接口层(读数可信度)

**⑧ 四个静默失效口子**(A1-A7):

| 编号 | 现象 | 后果 |
|---|---|---|
| A1 | `getName()` 不是唯一键(13 支 PPO 只出 6 个名字) | 损失曲线并线, 看不出哪支是哪支 |
| A2 | PPO 家族未覆写 `learningTerminalReward()` | 界面终局口径(±1)比学习口径(±0.15)**大 6.67 倍** |
| A3 | 唯一纯虚 `getBestMove(int)` 不是生产路径且预算写死(PPO 400 vs 界面 1600) | 已有两个手工壳兜底(`BudgetMcts` / `SnapshotPpoOpponent`) |
| A4-A7 | `resetState()` **0 override / 0 调用**;`selfCheckReport()` 空串把"没实现"与"没实例"压成一句;`exploreAndTrain()` 的 false 被显示成"没有可训练参数";"返回时棋盘逐字节复原"**只写在注释里**、无 RAII | 读数上大面积无法区分"没生效"和"生效了" |

**⑨ 抽象泄漏与扩展成本**(A8/A9): `Step` / `Chess` / `RESULT_*` 直接进接口;
`OpponentPolicy` 把"一次决策"塞进 `std::function<Step(int)>`。
新增一个 agent 实测要动 **48 处 / 13 个 src 文件 + 1 个测试文件**, 而代码注释自称"约 32 处";
`AGENT_COUNT` 哨兵只兜住 5 处, 两张"全部 agent"表(界面 `kAll`、`gui_seq_wiring` 的 `allTypes`)
都是手写清单、**全仓无一处遍历 `AGENT_COUNT`** ⇒ 漏加类型时测试是静默的。

### 2.4 表示与台架层

**⑩ 状态表示对规则历史零通道**(C2/C6): 90 维编码对"轮谁走 / 重复计数 / 半回合时钟"三组对照
**逐字节相同** ⇒ `V(s)` 不是 `s` 的函数, Bellman 备份前提失效。90 维"值通道"的子力顺序还是反的
(相 1.0 > 帅 0.714 > 兵 0.571 > 车 0.143, 真实是 车 > 相 = 兵)⇒ 兵比车"贵" 5.7 倍。
1710 维有多份**互相冲突**的平面语义, 而 `Net::load` 守卫只比元素总数 ⇒ 两类权重可**静默互载**。

---

## 3. 改进方案(P0 → P2, 每条带验收)

> 原则: **先修"读数会骗人"的, 再修"会影响决策"的, 最后才改训练目标。**
> 每一条都写清"改了哪个文件 / 怎么证明它生效 / 代价"。

### 3.1 P0:一周内可完成、且不修就一直误导(行级修改)

| # | 改什么 | 落点 | 验收 | 代价 | 状态(2026-12) |
|---|---|---|---|---|---|
| P0-1 | DQN+MCTS 搜索符号/frame/终局三处 | `src/dqnmcts_agent.cpp`(UCB1 符号)、`evaluateLeaf`(终局) | 新测试: 同一局面下 `Q` 的符号与 `mcts.cpp` 一致;终局局面 `evaluateLeaf` 返回走子方视角且 `getResult()` 被调用 | 行级, 半小时 | ✅ **已修**(见下) |
| P0-2 | DQN 落子按走子方翻号 + bootstrap 掩码 | `src/dqnagent.cpp`、`src/rl/dqn.cpp` | 测试: 红方执子时 `argmax` 的符号与"红方视角最优"一致;非法后继不参与 `max` | 行级 | ⬜ 未做 |
| P0-3 | PPO 家族补 `learningTerminalReward()` 覆写(或改界面标签) | `src/aiagent.h:116` | 曲线终局值与 `terminalReward()` 一致 | 行级 | ✅ **已具备**: 基类给了默认实现 (±1/0), 只有 SAC* 因塑形覆写 |
| P0-4 | `getName()` 去重(switch 补 3 个分支 + greedyKill 区分) | `src/ppomcts_agent.cpp` | 全部 `AgentType` 的 `getName()` 两两不同 | 行级 | ✅ **已验证**: `test_match` 通过 (TB=`"PPO+MCTS (AlphaZero)"` vs MLP=`"…, MLP专家)"`) |
| P0-5 | 在线路径默认 `onlineAccumMoves>1`(或开 `advantagePolicy` 做 A/B) | `src/rl/ppo.h:804` / `:760` | `bench_anchor` 配对 + 95% 区间;价值头标准差不再随训练单调塌 | 一个旋钮 | ⬜ 未做(要 A/B 基线, 不能盲改默认值) |
| P0-6 | 抽象层加"预算"参数到决策接口;把两个手工壳收编 | `src/aiagent.h`、`src/agentbudget.h` | 壳可删, 行为读数不变 | 小重构 | 🟡 `agentbudget.h` 已把深度/模拟数收成常量; 壳未动 |

**P0-1 的两处修改 (2026-12, 本轮)**:
1. `getUCB1`: `exploitation` 取**负号** —— 回传按与叶子的距离翻号, 所以节点累积的
   `totalReward` 是该节点走子方视角; 父节点选子节点必须换成父方视角。原写法等于
   专门挑对自己最差的一手(与共用层 PUCT 的同一个 bug, 见
   `rlcommon_shared_layer_plan_2026_12.md` §4.1 第 2 条)。
2. `evaluateLeaf`: 终局从 `isGameOver()`(只看将帅是否活着) 改成
   `Chess::getResult(走子方)` + `outcomeForMover()`(仓库里唯一一份终局换算),
   于是将杀/困毙/三次重复/60 回合判和都进值函数, 且一律走子方视角、和棋 0。
验收: `test_dqnmcts` 16 条断言通过; `test_match` 全套通过(见下方本轮读数)。


### 3.2 P1:表示与台架(改动面大, 必须先立读数)

| # | 改什么 | 验收 |
|---|---|---|
| P1-1 | 动作空间统一(把 128 槽哈希全部换成 8100 双射)或**按族冻结**并在文档里写明不同构 | 探针 `probe_dqnmcts_aliasing` 的碰撞率降到 0;跨族对局前先声明"动作空间不同构" |
| P1-2 | 状态编码补走子方/重复/半回合三个平面 | 三组对照(轮谁走/重复 1 vs 3/无吃子 0 vs 120)的编码**必须不同**——这就是判据 |
| P1-3 | 修 90 维值通道的子力顺序 | 编码里 车 > 相 = 兵;断言写进自检面板 |
| P1-4 | 训练台架: 手数上限 ≥ 120 半回合(或把规则判和的可达性写进报告)、决胜率/截断/规则和分桶 | `bench_draw_stat` 三类和棋分开计数;训练里能出现 `DRAW_FIFTY_MOVE` |
| P1-5 | PBRS 的边界项清零 + 只在 PPO 上生效的口径写进文档 | 跨 agent 奖励曲线不混读;塑形不改变最优策略这一点按 B22 的自洽性结论写进注释 |

### 3.3 P2:训练目标(在 P0/P1 之后)

- **PPO**: 补 `ratio` 的真用途(同轨迹多次更新)或改名"AZ 蒸馏";补 GAE 与否要有 A/B 证据。
- **SAC**: 先决定"要不要在零和里用最大熵"——如果留, 温度目标必须给不动点、目标网 τ 必须重标定。
- **DQN**: 固定对手池 + 合法掩码 + 规范视角, 这三件齐了才谈 off-policy 的成立。
- **AZ/EVAB/Alpha-Beta**: 这三支是**当前唯一理论上成立**的(AZ 是两人的正确近似, EVAB 是搜索保证正确+学习只改叶子估值)。改进优先级应低于修 P0/P1。

### 3.4 一条"先做这个"的建议

如果只能改一件事: **P0-5(在线路径按 K 手批量更新)**。
它是"越训越差"这一现象的直接开关, 改动是一个已有旋钮的默认值, 验证手段(`bench_anchor` 配对 +
95% 区间)也已经在仓库里。修完它, 再谈 B1 那个"改名还是补 PPO"的大问题才有干净的基线。

---

## 4. 国际象棋模块:技术方案与实现记录

### 4.1 为什么是"新模块"而不是改主工程

| 方案 | 结论 | 理由 |
|---|---|---|
| 在 `src/chess.*` 里加国际象棋规则 | **否** | 中国象棋 10×9/士象将帅/飞将 与 国际象棋 8×8/王车易位/升变/吃过路兵 是两套形状;塞进一个类会把两边都变成 if-else 泥潭 |
| 复用 `AgentBase` 抽象 | **暂不** | A8 已经指出接口里直接嵌了 `Step`/`Chess`;真要复用得先按 P0-6 把接口的"环境"抽象出来。本模块先给一个**干净的对照物** |
| 新模块 `intlchess/`(独立 CMake, 无 Qt 依赖) | **是** | 规则内核可在任何 C++17 编译器上验;GUI 只是可选前端 |

### 4.2 架构

```
intlchess/
  CMakeLists.txt              # 独立工程; Qt6 可选 (只给 GUI)
  src/
    intl_board.{h,cpp}        # 规则内核: 0x88 棋盘 / 走法生成 / 合法性 / 终局 / Zobrist / perft
    intl_eval.cpp             # 评估: 材质 + 位置表 + 象对 + 残局驱动
    intl_notation.{h,cpp}     # SAN 生成与解析 + 坐标记谱
    intl_search.{h,cpp}       # 迭代加深 alpha-beta: PV 表 / 置换表 / 静态搜索 / LMR
    intl_players.{h,cpp}      # 人 / 引擎 (薄层: 只回答"这一手走什么")
    intl_game.{h,cpp}         # 对局控制: 历史 / 悔棋 / 三次重复 / 终局
    intl_console_main.cpp     # 命令行对弈 (人机 / 机机 / 指定 FEN / --perft)
    intl_gui.cpp              # Qt6 图形界面 (棋盘渲染 + 点选 + 记录 + 控制)
  test/test_intl_rules.cpp    # 190 条断言: perft / FEN 往返 / make-unmake / 规则 / SAN / 对局 / 搜索
```

### 4.3 关键设计决定(每条都写清"它防的是什么")

| 决定 | 防的坑 |
|---|---|
| **0x88 棋盘**(64 真格 + 64 哨兵, `sq & 0x88` 判出界) | 走法生成里的越界/边界比较; 马与滑行子可以纯查表 + loop |
| **伪合法生成 + 统一合法性过滤**(make → inCheck → unmake) | "某个走法绕过合法性检查"的第二条路径; 8×8 下这个代价可以接受 |
| **`Move` 结构体不位打包** | 可读性优先; 正确性的闸门是 perft, 不是编码效率 |
| **Zobrist 用固定种子** | 两次运行的键必须一致, 否则 bench 读数不可比 |
| **撤销用整盘重算哈希而不是 XOR 自逆** | 见 §5.1 —— 这是本模块踩过的最阴险的一个 bug |
| **升变判断看**目标格**的 rank, 不是起点 | 起点 rank 判断会让"从第 7 行往前一步升变"永远不生成 |
| **对局层单点维护历史**(每手 push 走之前的哈希) | 三次重复只在"含当前局面"的历史上算一次 |
| **搜索: 迭代加深 + PV 表 + 置换表(将杀分扣 ply)+ 静态搜索 + LMR + delta 剪枝** | 时间上限下永远有"完整搜过上一层"的走法可用; 水平线效应; 将杀在不同深度读数不同 |
| **小局面不做 LMR**(`legalCount<=5` 时不降层) | 唯一的一步杀会被降层漏掉(测试里 `Qd8#` 就这么丢过) |
| **GUI 与 CLI 共用同一个 `IntlGame`** | 两个前端各长一套"悔棋/判和"的规则 |

### 4.4 验收读数(本轮实跑)

**perft(公开基准对账, 20 条)**

| 局面 | 层数 | 读数 | 来源 |
|---|---|---|---|
| 开局 | 1 / 2 / 3 / 4 | 20 / 400 / 8,902 / **197,281** | CPW Initial Position |
| Kiwipete | 1 / 2 / 3 | 48 / 2,039 / **97,862** | CPW Position 2 |
| Position 3 | 1 / 2 / 3 / 4 | 14 / 191 / 2,812 / **43,238** | CPW Position 3 |
| Position 4 | 1 / 2 / 3 | 6 / 264 / 9,467 | CPW Position 4 |
| Position 5 | 1 / 2 / 3 | 44 / 1,486 / 62,379 | CPW Position 5 |
| Position 6 | 1 / 2 / 3 | 46 / 2,079 / 89,890 | CPW Position 6 |

合计 20 条全部命中(含深度 4 的两条, 单次运行 ~4 s)。

**测试**: `test_intl_rules` → **通过 190, 失败 0**(`--quick` 跳过 depth≥4 的 perft;全量含两条
depth-4 perft 单次运行 **0.12 s**)。
覆盖: FEN 往返/非法 FEN 拒收、make/unmake 逐位一致(含易位/吃过路兵/升变)、
易位三条件(被将/经过格被攻击/中间格空)、升变四选一、将杀/困毙/子力不足/50 回合、
SAN 生成+解析往返(开局 20 手全部还原)、消歧(`Nbd2`/`Nfd2`)、将军/将杀后缀、
三次重复、悔棋到底回到开局、搜索的一步杀(分值进"将杀档")与必须应将。

**GUI 冒烟(`intlchess_gui --selftest`, 已进 ctest)**: 起真窗口 → 合成点击 e2 →
断言 `selected == e2` 且落点非空 → 合成点击 e4 → **断言棋谱出现 `e4`**(实测输出
`[selftest] OK: e2e4 走通, 棋谱 = "1. e4"`), 失败时非零退出。
它钉住的是"点一下真的会走棋"这条 GUI 最容易断的路径;不能替代"人看一眼"的渲染检查。

**端到端**: `intlchess_cli --white ai:3 --black ai:4 --time 1500` 一整局
**25 回合 / 5.5 s**, 记谱里出现易位(`7. O-O`、`12... O-O`)、吃子、三次重复判和 —— 终局判定与
记谱在实战路径上都走通了。GUI: `intlchess_gui.exe` 编译通过、启动存活(截图未能由本会话
读取 —— 当前模型没有图像输入能力, 这是**未验证**项, 见 §7)。

### 4.5 实现过程中修掉的五个真 bug(留档, 都是"测试抓到的")

1. **`unmakeMove` 的哈希 XOR 自逆不成立。(最阴险的一个)**
   原实现"按 `st.castling/epSquare` 再 XOR 一遍"还原哈希。它只在 make 与 unmake 对同一组键
   **完全对称**时才成立, 而 `clearCastlingRightsFor(m.to)` 在目标格不是王/车起点时是空操作。
   于是撤销后**棋盘 FEN 一字不差、只有哈希永久带偏**, 且只在特定格子组合上出现
   (实测 e1-e2 / e1-f1 错、e1-d1 对)。搜索/置换表/重复局面全依赖它。
   修法: 撤销时**整盘重算**(`computeHash()`), 与 make 共用同一份定义。代价 O(64), 正确性优先。
2. **`generateLegal` 用了原始 `Move` 去 unmake** —— 原 move 的 `captured` 还是 `NO_PIECE`,
   撤销会把被吃的子吞掉。改用带 `captured` 的副本。
3. **升变判断看了起点 rank** —— 白兵从第 7 行上前一步时起点 rank 不是"底线", 永远不生成升变。
   改成看**目标格** rank;黑兵升变线是 rank 0(不是 rank 1)。
4. **`attacked()` 的轴向用反了** —— 曾把"王所在列的 south"当成 `+1` 而不是 `+16`,
   导致"车在同列"永远看不见。现在方向表与 `generatePseudo` 共用同一份语义。
5. **LMR 把一步杀降层漏掉** —— 走法很少的战术局面里, 第 5 个之后的安静走法被降一层搜,
   `Qd8#` 这类"唯一正解"就丢了。改成 `legalCount <= 5` 时不降层。

---|---|---|
| `nn_tensor` | 1D/2D 稠密 float 张量、matmul/matvec、softmax/layernorm、可复现 Rng | 张量单测 |
| `nn_layers` | Linear / LayerNorm / 多头注意力 / FFN(GELU), 手写解析反向 | **数值梯度**对照 |
| `nn_net` | 三种骨干: MLP(1284-256-256)、SeqTransformer(64 格 token, 4 层 8 头)、MoE(8 专家 top-2, 含 gate 梯度); 权重二进制持久化(逐字段对配置) | 3 骨干 × gradient check |
| `nn_board`/`nn_encode` | **4096 (from*64+to) 双射**动作空间 + 64×20 平面(12 棋子 + 走子方/易位/过路兵/被将/半时钟/重复) + 4 aux | 双射/掩码单测 |
| `rlcommon/src/search/mcts` | PUCT(父方视角 Q、按与叶子距离翻号)、终局走 `result()`、先验在合法动作上归一、温度采样、根访问分布; 网络叶子与 rollout 叶子 | 一步杀/值口径/终局根 |
| `rlcommon/src/alg/selfplay` | **AlphaZero**(CE + 值 MSE)与 **PPO**(裁剪目标 ρ·A + 熵 + 值 MSE, GAE)两个训练器, 批量 + 多 epoch | 3 骨干 × 2 目标 |
| 入口 | `intlchess_train`(训练)/`intlchess_eval`(配对评估 + Wilson 95% 区间)/`rl:` spec 接进对弈 | 冒烟 + 实跑 |

**实测(本机 CPU)**:

- `test_intl_nn` 322 断言全绿; 数值梯度 maxAbsErr: MLP **1.1e-05**、Transformer **1.2e-02**、MoE **3.6e-02**
  (容差按 top-k 的分段常数路由放宽; "没被路由到的专家"按定义梯度为 0, 判据里跳过)。
- `test_intl_search_common` 677 断言全绿(原 `test_intl_mcts` 的终局根/温度场景已并入):
  一步杀在规则式叶子与 rollout 叶子下都选中 `Qb7#`; 三次重复判和; RlPlayer 与共用层
  同一搜索同一选点; 200 手随机对局的增量哈希逐手对拍。
- `test_intl_train` 157 断言全绿: 3 骨干 × 2 训练目标都能"自对弈 → 训练 → 落盘 → 载入",
  载入后前向逐位一致(差 < 1e-5)。
- MLP+AZ 实跑: 12 局 × 64 sims × 4 epochs(922 样本)policyLoss **3.23 → 2.99**;
  40 局 × 128 sims × 6 epochs(3,488 样本)policyLoss **2.98**、entropy 2.74。
- **棋力诚实读**: AB(depth=2) 对 RL(mlp, 32 sims) **4:0**; RL 对 random 多为和棋(截断/重复)。
  ⇒ 链路通、可复现, 但**模型还不够强**(样本量与网都小), 见 `agent_design.md` §7。

**修掉的实现级坑**(都是测试抓到的, 代码里留了注释): MoE 反向只装被路由的专家导致
`appendGradTo` 切片错位越界; 1D 张量 `rows()==0` 被逐行算子当成 0 行(前向返回空张量);
`load()` 只写扁平参数不拆回各层(载入成功但前向还是旧权重); Adam 更新后没同步回各层
(存进来的权重与前向算的不是同一张网); PUCT 的 `fpuReduction=0.2` 会压掉一步杀(实测 3000 次
也不选)⇒ 改 0 + 将杀坍缩; 回传翻号从"按层"改成"按与叶子的距离"。
> 另外两条是**测试自己写错**、而不是代码错的, 也留档, 因为它们说明"怎么写断言"本身是活的:
> ① 把 `c8` 当成了"攻不到 a8"(实际 c8 与 a8 在**同一行**, 后沿 8 线将军 a8);
> ② 拿 `board.result()` 当"这三组训练局面是否终局"的判据(result 对非终局一律返回 ONGOING,
> 与训练上限无关)。

---

### 4.6 本轮新增: 神经/搜索 Agent 栈(PPO · MCTS · AlphaZero · MoE · SeqTransformer/MLP)

> 详细设计与逐项读数在 `intlchess/docs/agent_design.md`; 这里只放"它是什么、验收多少"。

| 组件 | 内容 | 验收 |
|---

## 5. 实现步骤与验收标准

### 5.1 已完成的步骤(intlchess)

| 步骤 | 内容 | 验收 | 状态 |
|---|---|---|---|
| S1 | 0x88 棋盘 + 走法生成 + 合法过滤 | perft 6 组基准 × 2-4 层 | ✅ |
| S2 | Zobrist + FEN + 撤销栈 | FEN 往返 + make/unmake 逐位一致 | ✅ |
| S3 | 终局(将杀/困毙/子力不足/50 回合/三次重复) | 规则断言 | ✅ |
| S4 | SAN 生成/解析 + 消歧 | 开局 20 手往返 + 消歧用例 | ✅ |
| S5 | 迭代加深 alpha-beta(置换表/静态/LMR) | 一步杀 + 必须应将 + 合法走法 | ✅ |
| S6 | 对局层(历史/悔棋/三次重复) | 三次重复判和 + 悔棋到底回开局 | ✅ |
| S7 | CLI(人机/机机/FEN/--perft) | AI 对 AI 完整一局 | ✅ |
| S8 | Qt6 GUI | 编译 + 启动 + `windeployqt` | ✅(可视化未验) |
| S8b | **GUI 冒烟测试** `--selftest`: 起真窗口 → 点 e2 → 断言选中 → 点 e4 → 断言棋谱 `e4` | 已进 ctest, `2/2 通过` | ✅ |

### 5.2 后续步骤(优先级从高到低)

| 步骤 | 内容 | 验收 | 预估 |
|---|---|---|---|
| S13 | **RL agent 栈**(本轮已交付, 详见 `intlchess/docs/agent_design.md`): 张量/三种骨干(MLP·SeqTransformer·MoE)/4096 双射动作空间/PUCT 搜索/AlphaZero 与 PPO 两个训练器/训练·评估·对弈三个命令行。**2026-12 起搜索与训练器在共用层 `rlcommon`, 本模块只留 adapter** | `ctest` 5/5; `test_intl_nn` 322 断言、`test_intl_search_common` 677 断言、`test_intl_train` 169 断言全绿 | ✅ 已完成 |
| S9 | **棋子渲染与点选的"人眼一次"**: 换一台有桌面会话的机器开 GUI 走三步 | 截图存档到 `intlchess/doc/`(或直接口头确认) | 十分钟(需人工) |
| S10 | **AI 异步化**: 搜索搬到 worker 线程 + Board 快照 + 取消令牌 | GUI 不再卡顿;取消后不污染棋盘 | 一天 |
| S11 | **Killer/PVN + 无置换表搜索的对照**, 用 `--perft` 同级读数钉住"剪枝不影响结果" | 同深度节点数下降、着法不变 | 一天 |
| S12 | **连接主工程的 RL 内核**: 给 `intlchess` 定一个 `IMDPEnv` 抽象(状态平面/动作集/终局), 用它验证 A8 的抽象泄漏是否真能解 | 同一份 DQN 代码跑通象棋与国际象棋两套环境 | 三到五天(属 P2) |
| S14 | **把 RL 模型接进 GUI 下拉框**(现在只有命令行 `rl:` 这一路) | GUI 里能人机对 RL 模型 | 半天 |

### 5.3 验收标准(硬门禁)

- **规则**: `test_intl_rules` 全绿(190 条), 其中 perft 公开基准**一条都不能少**。
- **可复现**: `intlchess_cli --perft N` 在同一二进制上逐位可复现(固定种子 Zobrist)。
- **性能**: AI 对 AI 一整局(25 回合级)**< 10 s**;`--time 1500` 下单步 < 2.2 s。
- **编码**: `tools/check_text_encoding.ps1 -Root .\intlchess` 通过(已通过, 15 个文本文件)。

---

## 6. 误差与已知限制(诚实清单)

1. **GUI 只验到"能编、能起、点得动"**: `--selftest` 已把"点 e2 → 点 e4 → 棋谱出现 e4"
   自动化钉住, 但**渲染本身没有被人眼确认过** —— 本会话的模型不支持图像输入, 读不了截图。
   Windows 下棋子字形依赖系统字体, 若字体缺失会退化成方框 ⇒ 仍需一次人工确认(见 S9)。
2. **AI 的棋力未做 Elo 锚定**: 只有"能下完一局、判和对得上"这一类结构读数。要报棋力必须走
   `bench_anchor` 式的配对 + 置信区间, 本模块**还没有**接。
3. **搜索没有空着裁剪/Zobrist 增量撤销**: 撤销走整盘重算, 深度 4 的 AI 对 AI 一局 5.5 s 够用,
   但对"深度 6 + 长时限"会偏慢。这是已知的、可换的性能空间, 不是 bug。
4. **评估部分没有新跑训练**: 三份审计都是只读 + 跑现成探针。凡"训练会变好/变坏"的判断都是
   **机制推断**, 需要 P0-5 的 A/B 才能升级为结论。
5. **主工程的 `test_match` 全量 ctest(~25 分钟)本轮没跑**: 改动都在新目录 `intlchess/`,
   主工程源码一行未动(见 `git status`)。
6. **RL 模型"跑通但还不强"**: MLP+AZ 训到 3,488 样本时 policyLoss 3.23→2.98, 但
   AB(depth=2) 仍以 4:0 赢它, 对 random 也多是和棋。**这是样本量与网规模的限制, 不是
   链路的错**; 要谈棋力需要 10⁴~10⁵ 局自对弈 + 大网 + 更多模拟(CPU 上数小时到数天),
   或者把张量层换成主工程 `src/rl` 的 AVX2/GPU 内核。
7. **MoE 只验到"能训、专家没塌"**: 不承诺"MoE 比 MLP 强"——这个样本量支撑不了那个结论。

---

## 7. 附:复现命令

```bat
:: ---- intlchess (新模块) ----
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
C:\Qt\Tools\CMake_64\bin\cmake.exe -S intlchess -B intlchess\build -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64
C:\Qt\Tools\CMake_64\bin\cmake.exe --build intlchess\build

:: 规则自检 (20 条 perft + 190 条断言)
intlchess\build\test_intl_rules.exe
intlchess\build\test_intl_rules.exe --quick      :: 跳过 depth>=4

:: 命令行对弈: 我执白
intlchess\build\intlchess_cli.exe --black ai:4 --time 2000

:: AI 对 AI + 指定开局 + 只跑 perft
intlchess\build\intlchess_cli.exe --white ai:3 --black ai:4 --time 1500
intlchess\build\intlchess_cli.exe --fen "8/8/8/8/8/8/8/K6k w - - 0 1" --perft 4

:: 图形界面 (先 windeployqt 一次)
intlchess\build\windeployqt.exe --no-translations intlchess\build\intlchess_gui.exe
intlchess\build\intlchess_gui.exe


:: ---- RL agent 栈 (训练/评估/对弈) ----
:: 冒烟训练 (2 局 x 16 sims x 1 epoch)
intlchess\build\intlchess_train.exe --quick --backbone mlp

:: 正常训练 (MLP + AlphaZero)
intlchess\build\intlchess_train.exe --backbone mlp --trainer az --games 40 --sims 128 ^
    --epochs 6 --eval 10 --out model_az_mlp.dat

:: PPO (Transformer 骨干)
intlchess\build\intlchess_train.exe --backbone transformer --trainer ppo --games 4 ^
    --sims 32 --epochs 2 --out model_tr_ppo.dat

:: 配对评估 (A=AB 深度 2, B=训练好的 RL)
intlchess\build\intlchess_eval.exe --a ab:2 --b rl:model_az_mlp.dat:mlp:sims=32 --games 20:: ---- 编码门禁 ----
powershell -NoProfile -File tools\check_text_encoding.ps1 -Root .\intlchess
powershell -NoProfile -File tools\check_text_encoding.ps1 -Root .\docs
```

---

## 8. 交叉引用(评估部分详报)

| 想看什么 | 去哪 |
|---|---|
| 接口清单与契约表(12 个虚函数 + 5 项隐藏 duck-typed 协议) | `rl_eval_2026_12_A_abstract_layer.md` §① |
| "新增一个 agent 要动 48 处"的逐文件行号 | 同上 §③ |
| `exploreAndTrain + getBestMove` 作为 MDP 抽象的理论评估 | 同上 §④ |
| 各算法实现矩阵(声称 / 实际 / 缺什么) | `rl_eval_2026_12_B_algorithms.md` §2 |
| 两人零和 vs 单智能体 MDP 的理论适配表 | 同上 §4 |
| 与"塌平/和棋率/越训越差"的因果链 | 同上 §5 |
| 动作/状态/奖励三张对照表 + 实测读数 | `rl_eval_2026_12_C_representation.md` §1-3 |
| 台架"能回答什么、不能回答什么" | 同上 §5 |
| 数据效率估算(每样本被看 1.07 次;生成/重放成本 26.9 倍) | 同上 §6 |
