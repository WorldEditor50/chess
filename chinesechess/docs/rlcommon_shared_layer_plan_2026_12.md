# RL 公共层方案（rlcommon）：把深度学习/RL 算法抽成两游戏共用

> 状态: **第一阶段已执行**(2026-12)。本文既是方案, 也是执行记录:
> 第 1 节说明"为什么/边界", 第 2 节是目录布局, 第 3 节是接口契约,
> 第 4 节是迁移步骤与当前进度, 第 5 节是算力账, 第 6 节是已知风险。
>
> 相关文档: `chinesechess/docs/rl_eval_2026_12_*.md`(旧栈评估)、`intlchess/docs/agent_design.md`
> (国际象棋的神经/搜索栈)、`chinesechess/docs/rl_eval_and_intlchess_plan_2026_12.md`(总方案)。

---

## 0. 一句话方案

**把"张量/层/网络/优化器/损失/训练循环/搜索"抽成 `rlcommon/` 一个纯 C++17 静态库;
把"状态编码/动作空间/奖励/终局"留在各自的游戏适配器里; 两个游戏都只依赖前者。**

新目录在仓库根 (`rlcommon/`), 不碰主工程 `CMakeLists.txt`(它有一千多个目标), 也
不放进 `intlchess/`(那是国际象棋模块)。主工程接入作为第二阶段, 用"加一个
`add_subdirectory` + 一个 adapter"的方式, 不重排现有目标。

---

## 1.0 为什么本轮不迁 `src/rl`(先回答最容易被问的那句)

一句话: **`src/rl/` 不是"算法层", 而是"中国象棋的 RL 实现"** —— 它把算法和环境焊在
一起, 直接搬过去只是把中国象棋的耦合搬进"公共层", 违反 §1 的判据。

### 1.0.1 它有多"象棋": 66 个文件 / 1.3 MB / 约 1.5 万行里, 真正通用的只有 ~3300 行

| 类别 | 文件 | 行数 | 判断 |
|---|---|---|---|
| **纯算法/内核(可共用)** | `ppo.cpp/h` 目标、`sac.cpp/h`、`dqn.cpp/h`、`tensor.hpp`、`layer.h`、`net.hpp`、`optimize.h`、`loss.h`、`annealing.hpp` | **约 3,300 行**(其中 ppo 目标只占一部分, 大头是包在训练循环里的象棋数据获取) | 算法本身可共用,**但实现体里直接调 `Chess`/`Step`/`sample()`** |
| **象棋环境/表示(不可共用)** | 90 维/1530/1710 编码、128 槽哈希、`isRepetition`、`outcomeForMover` | 散落在各 `*-agent.cpp` | 必须留在象棋侧 |
| **象棋特有的数据管道(不可共用)** | `samplebank.hpp`、`mixed_opponents.hpp`(PFSP)、`diag.h`(诊断口径含象棋终局分类)、`seq_adapter.hpp`(把象棋局面喂给序列骨干) | **约 1,600 行** | 环境相关 |
| **象棋 agent 壳(不可共用)** | `SACAZAgent`/`PPOMCTSAgent`/`DQNAgent`/`EVABAgent` 等 ~10 支 | 数万行 | 各自绑定 `Chess&`、`Step` |

⇒ **本轮搬的是"已确认纯数学的那 1,500 行"**(`intlchess` 的 nn 三件套); `src/rl` 的
3,300 行"算法"要搬, 前提是先把它们从 `Chess`/`Step` 上**切下来**(S5~S9 的工作),
而不是整目录 mv。

### 1.0.2 搬 `src/rl` 现在会立刻造成三件麻烦

1. **主工程构建会断**: `CMakeLists.txt:83-116` 的 `RL_SOURCES` 显式列出这 17 个 `.cpp`,
   并挂了一堆编译期宏(`CHESS_ENABLE_OPENCL`、`PPO_MOE_EXPERTS`); 37 个 ctest 目标 +
   一批 `bench_*`/`probe_*` 都 `#include "rl/xxx.h"`。整目录搬 = 主工程配置失败,
   而"全量 ctest 基线"本身要 25 分钟 —— **没有基线就动 1.3 MB 的库, 违反规则 2。**
2. **会把四个已知缺陷原样搬进公共层**: 评审 C1(动作别名)、C2(状态不可分)、B1(PPO
   实为蒸馏)、B7-B9(SAC 温度/目标网)、B15-B17(DQN+MCTS 符号/帧/终局)。公共层一旦
   收了这些, 后面"修一次两边生效"就变成"搬进去的错两边都继承"。
3. **违反"公共层不 include 游戏头"的判据**: `ppo.cpp` 的 `learnFromReplay` 直接操作
   `Chess&` 与 `Step`; 搬进 `rlcommon` 后这条规矩当场就破了。

### 1.0.3 而且"搬"不是目的, "切"才是

真正要做的是: 把 `src/rl` 里的**算法目标**(PPO 的 ratio/clip/GAE、SAC 的双 Q/温度、
DQN 的 TD)**从训练循环里剥出来**, 改成只认 `IEnv`; 象棋侧保留"环境 adapter +
数据管道 + agent 壳"。这正是 §4 的 S7/S8, 顺序刻意排在 S5/S6 之后 ——
**先在 `intlchess`(小、可快速全量测试)上把 `IEnv` 接口和迁移流程跑通, 再碰主工程**。
本轮把 S1~S4 做掉, 就是为了让"接口能不能装下两个游戏"这件事**先有答案**。
## 1. 边界: 共用什么、不共用什么

| 层 | 内容 | 共用 | 理由 |
|---|---|---|---|
| **张量/算子** | `Tensor`、matmul/matvec、softmax/layernorm、Rng | ✅ | 纯数学, 与游戏无关 |
| **网络层** | Linear / LayerNorm / 多头注意力 / FFN / MoE / Transformer 骨架 | ✅ | 只是形状不同 |
| **优化器/损失** | Adam/RMSProp、CE/MSE/Huber、熵正则、梯度裁剪 | ✅ | 纯数学 |
| **RL 算法** | PPO(ratio/clip/GAE)、SAC(双 Q/目标网/温度)、DQN、AlphaZero(蒸馏+值回归) | ✅ | 算法本身不分游戏 |
| **搜索骨架** | MCTS/PUCT 的树遍历、备份、访问分布 | ✅ | 节点/叶子由环境提供 |
| **环境接口** | `IEnv` / `IGameEnv`(见 §3) | ✅ | 这是"共用"的定义性文件 |
| **状态编码** | 90 维(象棋)、64×20 平面(国际象棋) | ❌ | 各游戏自己的表示 |
| **动作空间** | 128 槽哈希 / 8100 双射 / 4096 双射 | ❌ | 各游戏/各族不同, 且**必须先修 C1 再统一** |
| **奖励/终局** | `REWARD_*`、将杀/困毙/重复判定 | ❌ | 规则语义 |
| **具体 agent 类** | `SACAZAgent` / `PPOMCTSAgent` / `RlPlayer` | ❌ | 绑定各自的 `Move`/`Step` |

**判据(防止抽象泄漏)**: 公共层**不允许** `#include` 任何游戏头文件; 任何
`Chess`/`Step`/`Board`/`Move` 出现在 `rlcommon/` 里都算回归。

---

## 2. 目录布局

```
rlcommon/                          # 新增: 纯 C++17 静态库, 无 Qt/无游戏依赖
  CMakeLists.txt
  README.md
  src/
    nn/                            # 神经内核 (从 intlchess/src 迁入, 见 §4)
      nn_tensor.{h,cpp}            #   张量 + Rng
      nn_layers.{h,cpp}            #   Linear/LayerNorm/注意力/FFN
      nn_net.{h,cpp}               #   MLP / SeqTransformer / MoE 三种骨干
    env/
      ienv.h                       # IEnv: 游戏无关的"一步交互"接口
                                   # IGameEnv: 在 IEnv 之上加"可搜索/可编码"
    search/                        # (S6 ✅) 游戏无关的 PUCT 骨架
      mcts.{h,cpp}                 #   Evaluator / NetEvaluator / RolloutEvaluator
                                   #   SearchOptions / SearchResult / searchPuct
                                   #   terminalValueFor (终局值换算, 只此一处)
    alg/                           # (S5 ✅) 训练器
      selfplay.{h,cpp}             #   自对弈循环 + Adam + 落盘 + AZ/PPO 两种目标
  test/
    test_rlcommon_env.cpp          # IEnv 能驱动的随机对局
    test_rlcommon_nn.cpp           # 三种骨干前向 (含 aux==nullptr 契约) + 存/载往返
    test_rlcommon_search.cpp       # 玩具环境(取石子)测 PUCT: 胜负判定/π 目标/收敛表
    test_rlcommon_alg.cpp          # PPO 裁剪目标梯度(数值差分) + GAE(手算级数)
```

`intlchess/` 保留: 规则内核、编码/动作空间、`intl_chess_env` adapter、CLI/GUI。
它的旧搜索与旧训练器 (`nn_mcts.*` / `nn_train.*`) **已删除** (S8 收尾): 现在仓库里
只有一套 PUCT (`rlcommon/src/search`) 与一套训练器 (`rlcommon/src/alg`),
`RlPlayer`(CLI `rl:` / GUI 下拉 / `intlchess_eval`) 与 `intlchess_train` 都走这一套。
主工程 `src/rl/` 暂不动, 第二阶段接入。

---

## 3. 接口契约

### 3.1 `IEnv` —— 最小的一步交互

```cpp
class IEnv {
public:
    virtual ~IEnv() = default;
    virtual void reset() = 0;
    /* 当前局面编码 (调用方给缓冲; 返回实际长度) */
    virtual void encodeState(float *out) = 0;
    virtual int  stateDim() const = 0;
    /* 合法动作 (动作索引, 由环境定义自己的索引空间) */
    virtual const std::vector<int> &legalActions() const = 0;
    /* 落子; 返回即时奖励与是否终局 */
    struct StepResult { float reward; bool done; int result; };
    virtual StepResult step(int action) = 0;
    /* 终局判定 (ONGOING 时 = 继续) */
    virtual int  result() const = 0;
    /* 值函数视角的"轮到谁" (0 = 先手) */
    virtual int  sideToMove() const = 0;
    /* 规则历史 (重复局面判定 / 置换表键) */
    virtual uint64_t hash() const = 0;
};
```

**契约(必须写进注释, 因为它是两边都会踩的坑)**:
1. `encodeState` **不得**修改局面; 缓冲由调用方提供, 环境不得保存指针。
2. `step` 只接受 `legalActions()` 里的索引; 越界/非法是调用方 bug。
3. `result()` 必须同时区分"和棋"与"进行中"——不要把"王被吃"当终局(评审 B17)。
4. `sideToMove` 是值函数的**视角**; 任何帧翻转都只能在环境侧发生一次, 不能在算法层再翻。

### 3.2 `IGameEnv` —— 给搜索/训练用的扩展

在 `IEnv` 之上加: `newGame/undo/plyCount/moveToIndex/indexToMove/applyAndStep`。
搜索要用"撤销"做 make/unmake, 训练要用"着法->索引"做 π 目标, 所以它们必须是
一等公民而不是外部约定。

---

## 4. 迁移步骤与进度

| 步骤 | 内容 | 状态 |
|---|---|---|
| **S1** | 建 `rlcommon/` 目录与 CMake; 立"公共层不 include 游戏头"的规矩 | ✅ 本轮 |
| **S2** | 把 `nn_tensor/nn_layers/nn_net` 从 `intlchess/src` **移动**到 `rlcommon/src/nn/`; 去掉 `nn_net.h` 对 `nn_board.h` 的唯一依赖(`kActionDim` → `NetConfig.actionDim`) | ✅ 本轮 |
| **S3** | `intlchess` 改为链接 `rlcommon`; 它的测试(数值梯度等)继续跑, 验证"搬家不破功能" | ✅ 本轮 |
| **S4** | 落 `IEnv` / `IGameEnv` + 一个"随机对局驱动"测试(证明公共层能独立驱动一个游戏无关的循环) | ✅ 本轮 |
| **S5** | 把 `nn_train` 的自对弈循环参数化到 `IGameEnv` 上(象棋/国际象棋各写 adapter) | ✅ 国际象棋侧已完成: `alg/selfplay` 通用训练器 + `intlchess/src/intl_chess_env` adapter; 中国象棋侧等 S7 |
| **S6** | 迁 `nn_mcts` 的树骨架到 `rlcommon/src/search/`(叶子/合法集由 adapter 提供) | ✅ `search/mcts.{h,cpp}` + `test_rlcommon_search`(玩具环境); 见 §4.1 |
| **S7** | 主工程接入: `add_subdirectory(rlcommon)` + `XiangqiEnv` adapter, 先只接 PPO 一条线 | 🟡 **环境层已接通** (本轮): 主 `CMakeLists.txt` 末尾加了 `add_subdirectory(rlcommon)` + `XIANGQI_ENV` 库 + `test_xiangqi_env`; `src/xiangqi_env.{h,cpp}` 用 **183 维走子方视角状态 + 8100 from-to 双射动作**; 测试证明 rlcommon 的 PUCT 与 AlphaZero 训练器**不认识中国象棋任何类型**也能把它下完 (37 条断言)。**未做**: 把主工程 PPO 的内部算法换成本层 (要动 `ppomcts_agent.cpp` 的搜索/训练内核 + 41 个 ctest 基线兜底) |
| **S8** | 等价性测试: 同种子/同样本, 公共层与旧实现前向+梯度逐位一致 | ✅ 神经内核是**同一份代码**(S2 是 move 不是 copy); 搜索层对拍过 **规则式叶子上三个局面选点完全一致**(Qb7# / Ra8# / Rxb8#), 随机网络上"选点一致"**不作判据**(早先那次 g3/g3 是巧合, 见 §4.1 第 8 条); `RlPlayer` 与 `intlchess_train` 都改走共用层后, 旧的 `nn_mcts.*`/`nn_train.*` **已删除**, `test_intl_mcts` 的两个独有场景(终局根/温度)并入 `test_intl_search_common` |
| **S9** | 把评估里的 P0 修复写进公共层(而不是先修旧栈再抽) | ✅ 三条"只有一个正确答案"的口径写进 `search/mcts.h` 并被测试固定(值一律走子方视角/终局只认 `result()`/π 只落合法动作且先验归一 → B15/B16/B17 覆盖); PPO 只留**一套**语义: `ppoPolicyGrad`(裁剪目标的解析梯度, 数值差分 3.1e-4 对齐)+ `computeAdvantagesGae`(与手算级数逐位一致), 见 `test_rlcommon_alg`; 价值/策略损失的读数补齐(旧实现里 PPO 的 policyLoss 恒为 0)。C1/C2 属 adapter 责任, 见 §6 |

**为什么按这个顺序**: S2/S3 是"移动文件"级别的低风险动作, 却建立起了"公共层
可独立编译/可被两个项目链接"的事实; S5 之后才是真正让算法环境无关(那要动
`nn_train` 的 600 行, 风险比搬家高一档)。

### 4.1 S5/S6 实测抓到的 5 个 bug(全部是"旧实现里一直存在, 表面上跑得动")

玩具环境 `rlcommon/test/test_rlcommon_search.cpp`(单堆取石子: 每次取 1..3, 取最后者胜;
剩 4 的倍数为必败 —— 最优值有闭式解)把搜索骨架的语义钉死之后, 下面这些全部暴露:

| # | Bug | 症状(实测读数) | 修法 |
|---|---|---|---|
| 1 | 叶子在**根局面**上展开(`expand` 用的是调用方的 `game` 而不是沿路径走到的局面) | 深度 >1 的子树全错: 每个叶子拿到根的先验/合法集/终局判定, 策略损失照样在下降 | `expand(IGameEnv&, Node&)` 显式收当前局面 |
| 2 | 选择时漏负号(节点值存本节点走子方视角, PUCT 要父方视角) | 必败局面 `pile=4` 报 `bestValue=+1.000`; 搜索专挑对自己最差的一手 | `q = -(childValue)`; `bestValue` 也换成根方视角 |
| 3 | `RolloutEvaluator` 用**终局**局面的 `sideToMove` 查终局值表 | 终局时走子方是输家 ⇒ 每次 rollout 都是 -1(调试输出里根到叶子整条路径全 -1) | 改成用**叶子局面**的 `sideToMove` |
| 4 | 先验未在合法动作上归一 | rollout 叶子先验全 0 → 被 `1e-6` 兜住 → 探索项 u≈0 → 未访问兄弟与已访问节点打平, tie-break 永远选第一个孩子(pile=7 一直"取 1", visits=372,1,27) | 先验在合法动作上归一(无先验时退化为均匀) |
| 5 | `Board::makeMove` 的增量 Zobrist: 侧键只在"**新**方为黑"时 XOR | 黑方走完后旧的黑方键没摘掉: ply2 增量=61d67c78dc125515 / 重算=4ec6332334faa8fa(差正好是 `g_sideKey`); 被 `unmakeMove` 的完整重算盖住, 但**历史里推的是错值** ⇒ 三次重复永远判不出来 | 侧键每手无条件 XOR 一次(与 `computeHash` 口径一致); 新增 200 手随机对局逐手对拍 |

训练侧(S5)另外修了两处: `dpromo == nullptr` 时梯度布局缺 4×(hidden+1) 个元素(直接抛异常
→ terminate/0xC0000409); `backward` 从"覆盖"改成"累加"(覆盖语义下"一个 batch"等于
"最后一条样本", 白丢 63/64 的梯度)。

S9 又补两处(P0 级, 都在算法层):

| # | Bug | 症状 | 修法 |
|---|---|---|---|
| 6 | PPO 的"策略梯度"写成 `-A·ρ·p_i`, 既不是软策略的策略梯度、也不是裁剪目标的梯度; 两套旧目标(稠密 CE / 稀疏 clip)分叉 | 能跑、损失会动, 但方向和幅度都不对 | 收成一份: `ppoPolicyGrad` = 裁剪代理目标 `min(ρA, clip(ρ)A)` 的解析梯度 `ρA(1[a]−p_i)`, 数值差分 **max\|Δ\|=3.1e-4** |
| 7 | PPO 优势 = "终局回报 − V" 再按局标准化; AZ 的 policyLoss 也没算 | 40 手之后的结果去解释第 1 手; 读数缺失 | 换成 GAE(γ=0.99, λ=0.95), 视角先统一到根局面走子方再翻回; 与手算级数逐位一致 (A=[−0.9176, −0.8300, −1.0000]) |
| 8 | 下降循环写错: 展开孩子之后**继续循环**, 而"遇到空 children 才停"的条件永远不成立 | 一次模拟从根一路下到终局(国际象棋实测深度约 86 步): `leafEvals=5531 / 64 次迭代`, 搜索退化成"用网络做一次完整 rollout", 慢 **90 倍**, 而选点看起来仍然正确 ⇒ 玩具环境完全发现不了 | 未展开 ⇒ 展开并 break; 已展开 ⇒ 按 PUCT 下降。修后 `leafEvals=64 / 64 次迭代`, 开销 0.19 ms/模拟 (旧实现 0.16) |
| 9 | Transformer/MoE 骨干的 `forward()` 无条件 `std::copy(aux, aux+n)` | `aux == nullptr`(通用 `NetEvaluator` 的调用方式)直接空指针越界 ⇒ **transformer/moe 一开训练就 0xC0000005**; MLP 分支当时补了判空, 这两个分支漏了 | 三个骨干统一口径: 先建全 0 的 aux 张量, 非空才覆盖; `test_rlcommon_nn` 新增契约断言 `forward(feat,nullptr) == forward(feat,zeros)` (逐位 < 1e-6) |
| 10 | MoE 辅助损失的梯度落点算错: 用了 **ffn** 的 paramCount 而不是**块**的 | 梯度写到专家权重的尾巴上 (实测区间 `[3472..3539]`, 正确是 `[4624..4691]`) ⇒ 训练时"损失不变、路由不变", 表面完全看不出来 | 用 `b.moe->paramCount()` 定位 (ffn 是块的最后一段); 测试新增两条自检: "扰动梯度非零位置 L 必须变" + "全部参数 x1.05 L 必须变" |
| 11 | AVX2 点积的主循环按 8 个一轮却载入 `a+i` 与 `a+i+4` | `a[i+4..i+7]` 被算两遍、`a[i+8..i+11]` 重复进下一轮 ⇒ 与标量差 **5.8e-3**(不是末几位), 而且"更快"这件事会掩盖它 | 每轮吃 16 个 (两次 8-float 载入 = 4 个 4-double 部分和); 测试断言两通道差 <= 1e-5, 并对逐元素通道断言**逐位相同** |
| 12 | `DQNMCTSAgent::evaluateLeaf` 返回绝对口径的 `max_a Q` | MCTS 回传按"与叶子的距离"翻号 (= 把叶值当成**该叶子走子方视角**), 而 Q 是"黑正是负"的绝对口径 ⇒ 红方走子的叶子把"黑方最好的那一手"当成自己的收益, **整棵子树的值符号反了** (与 `getUCB1` 同族, 但那一处只影响选择, 这一处影响值) | 抽出 `RL::leafValueInMoverFrame`: 黑方 = max_a Q, 红方 = max_a(−Q) = **−min_a Q**, 无合法位 −1, 钳到 [−1,1]; `test_dqn` 用手造 Q 钉住 (第一版写成 −maxQ, 被单测抓出来) |
| 13 | `NetEvaluator` 把策略头的 **logits 当概率**交给下游 (`out.prior = o.policy.vec()`) | 两个下游都按"概率"用: ① PUCT 的先验归一 (`searchPuct`) 只累加正值再除以总和 ⇒ **负 logit 的走法先验恒为 0**(永远不探索), 正 logit 之间也不成比例; ② PPO 的 `p_old` 走 `normalizeMasked`(负值截 0 再归一) ⇒ **rho 在第一次参数更新之前就不是 1**。实测: PPO `clipFrac` 在 `epochs=1 / 单 batch`(理论上必为 0)下是 **0.975**、小玩具环境上 **1.000** —— 也就是说"PPO"一直在用错的比率、裁剪一直生效、策略梯度被截断 | 修在**源头一处**: `NetEvaluator::evaluate` 用 `nn::maskedSoftmax` 出"合法位上的概率"(契约写进 `Evaluation::prior`); `normalizeMasked` 加注释禁止喂 logits。新增两条门禁: (a) `logits[a] − ln(prior[a])` 在合法位上必须是**同一个常数**(softmax 的定义式, 不是"看起来像分布"); (b) PPO 首次更新前 `clipFrac` 必须为 **0**。**负向对照**: 把修复回退后 (a) 报 `prior 不是 logits 的 softmax (跨度 6.7e-02)`、(b) 报 `clipFrac=1.000` —— 门禁确实咬得住 |

第 8 条是"性能对照"那一栏量出来的, 也是本轮最值得记的一条: **它不改变"能不能走对",
只改变搜索是什么东西**。修完之后 AZ 的策略损失从 3.1957 掉到 **3.0254**(熵 3.202→3.031,
因为 π 目标从"整盘 rollout 的平均"变成真正的根访问分布), 同一份 `rl:` 对局评估
2 局 × 60 手 × 32 模拟的墙钟从 **53.2 s 降到 1.56 s**。

**PPO 冒烟读数 (原文, 当时的判断是错的)**: `intlchess_train --quick --backbone mlp
--trainer ppo` → `policyLoss=-0.0220 valueLoss=0.1171 entropy=3.031 clipFrac=0.984`,
当时写作"80 条样本、一次 Adam 之后几乎所有样本已出信任域 ⇒ 更新过大"。
**2026-12 查明这个归因是错的**: 1 epoch、更新**之前**那一次前向的 rho 必须恒等于 1,
真值只可能是 0 —— 0.984 只可能来自 `p_old` 不是采样时的分布, 即第 13 条。
修完后同一配置的读数是 `clipFrac=0.000`(epochs=1) / `0.094`(epochs=2, 第二遍开始才裁),
`entropy` 基本不变。教训: **"看起来合理"的读数 (更新过大) 会掩盖实现错误**, 判据应当是
"这个数在什么条件下必须是多少", 而不是"这个数像不像正常".

**第 13 条的棋力影响 (训练端, 同一轮 A/B)**: 为了不让"修好了吗"变成跨轮比较, 加了一条
实验通道 `RLCOMMON_PRIOR_LEGACY=1` (退回旧行为, 生产路径不设; 与 `CHESS_DQNMCTS_LEGACY_LEAF`
同一套路), 于是可以在**同一台机器、同一份代码、只差先验口径**的条件下各训一臂再配对打。
双臂都是 MLP + AZ, `400 局 × 64 sims × 2 epochs × lr 1e-3`, 同一 `--seed`:

| 臂 | 自对弈样本 | avgPlies | policyLoss | valueLoss | entropy | 对 random (同锚点) |
|---|---|---|---|---|---|---|
| 修正 (softmax 先验), T=1 | 36080 | 90.2 | 3.1625 | 0.3268 | 3.161 | 300 局: **0.5500** ±0.0099 (Elo +35 CI[21,48]) |
| 修正 + **先验温度 T=0.5** | 37564 | 93.9 | — | — | — | 300 局: **0.6300** ±0.0145 (Elo **+92 CI[72,114]**) |
| 修正 + 温度 T=0.25 | 36830 | 92.1 | — | — | — | 120 局: 0.583 (Elo +58 CI[−4,+121]) |
| 旧行为 (logits, `PRIOR_LEGACY=1`) | 33856 | 84.6 | 2.1881 | 0.1105 | 2.204 | 120 局: 0.562 (Elo +44 CI[−19,+106]) |

两臂直接比 (T=0.5 − T=1): 得分率差 **0.0800**, SE 0.0175, **z = 4.56** (显著) ⇒ 先验
锐化到 T=0.5 在这套预算下值约 +57 Elo; 而"旧行为"的锐化 (clamp+清零) 落在中间, 分不开
—— 即"锐化有用"成立, "clamp 那种锐化最好"不成立。

**后续三项 (同一轮, 都带 `--temp 1.0` 的采样口径, 因为 argmax 下大量对局走成和棋)**:
1. **PPO 臂首次棋力实测**: 与 AZ 臂**同一份自对弈数据** (36080 样本) 只换梯度目标
   ⇒ 对 `random` 0.600 (Elo +70 CI[−18,+159]), 对同数据 AZ 0.558 (LOS 0.819, 不显著),
   对 `ab:1` 0 胜 29 负 (−708 Elo)。结论: PPO 能用, 但不是解药; 弱仍是规模问题。
2. **"越训越弱"复测 (400 → 1200 局/臂, 各 +800 局)**: 两臂正面互打都是 **0.500**
   (11 胜 38 和 11 负), 对 random 的绝对读数 +0.03~+0.04 (不显著) ⇒ **未复现**。
   限定: 原 −191 Elo 的结论测于先验 bug 存在期间, 本身就待复核; 本次只覆盖 400→1200。
3. **评估分辨率**: 给 `intlchess_eval` 加 `--temp` (选点采样温度)。同种子 60 局对照:
   argmax 7 胜 53 和 0 负 (截断 53) → `--temp 1.0` **16 胜 44 和** (截断 44), 得分率
   0.558 → 0.633。分辨率不够的根因不是局数, 是"大量对局根本不产生胜负"。


三个必须一起写的读数:
1. **旧行为的"锐化"其实是有用的**: 开局实测根先验 —— 修正后 `max 0.064 / min 0.037`
   (均匀 = 0.05), 旧行为 `max 0.384 / min 0.000`。也就是说旧代码 (clamp(logit,0) 再归一)
   等价于"温度≈0.2 + 把一半走法硬清零", 那点意外的锐化在小网络+小样本下给了搜索方向。
   这是**正确性修好、棋力却可能变差**的典型场合 —— 所以把锐化做成显式参数
   `SearchOptions::priorTemperature` (p ← p^(1/T), 1 = 不锐化), 训练侧 `--prior-temp`、
   推理侧 `rl:...:priortemp=V`, 让"语义正确"与"锐化强度"分开调, 不必再靠 bug 提供。
2. **两个弱模型之间的 60 局配对不能当棋力读**: `T=1 vs 旧行为` 得到 −191 Elo
   (CI[−291,−91], LOS 0.000), 看起来很硬; 但按先后手拆开, 那个胜负**全部落在同一色的
   30 局里**(赢的一方全是执黑, 另一方执白全和三重重复)。随后 `T=0.5 vs 旧行为` 又给出
   镜像的 +191, 三条结果构成 A>B>C>A 的循环 —— 非传递, 说明这组数字由
   "谁能把摆子推成赢" 决定, 不是棋力。**可靠的口径只有一个: 对固定锚点**
   (`random` / `ab:N`), 同局数、同先后手。
3. **四个臂对 `ab:1` 都是 0:40**(对 `ab:2` 同样 0:30) —— 400 局预算训出来的模型棋力
   仍然远低于深度 1~2 的 alpha-beta, 这一条不受第 13 条修复影响, 是规模问题。



### 4.3 MoE 负载均衡损失(`--moe-aux`, 2026-12 从"空参数"变成真正接线)

旧状态: `intlchess_train --moe-aux V` **收下参数就丢掉**, 而 MoE 的门控在只受主损失训练时
会塌到少数专家上 (实测直方图 `[54,28,37,11]`, 最大/均匀 = **1.66**), 等价于把 MoE 退化成
"一个更大的 FFN", 白花参数。

接入的口径 (Switch Transformer): `L = E·Σ_i f_i·P_i`
- `f_i` = 路由到专家 i 的槽位占比 (`routeHistogram / (T·topK)`; T = 棋盘格 + CLS token = 65)
- `P_i` = 门概率的 token 平均
- 梯度: `dL/dz_tj = (E/T)·p_tj·(f_j − Σ_k p_tk f_k)` (f 视为常数), 只回传到 gate 的 w/b
- 实现: `INet::moeAuxLoss()/backwardMoeAux()/lastGateMeanProbs()`; `TrainConfig.moeAuxWeight`;
  `TrainStats.moeAuxLoss`; 训练结束打印`[moe] 路由直方图`.

读数 (同一次运行):

| 场景 | 结果 |
|---|---|
| 单元测试 (只用 aux 损失 SGD 200 步) | L **1.1418 → 1.0020**, 直方图 `[35,18,54,23] → [32,32,33,33]`, 最大/均匀 **1.662 → 1.015** |
| 训练冒烟 `--moe-aux 0.01` (4 局/16 sims/2 epoch/lr 1e-3) | 直方图不变 (`[54,28,37,11]`): 有效梯度比主损失小两个数量级, 这个批次量级下**看不出效果**(诚实结论) |
| 训练冒烟 `--moe-aux 1.0 --lr 0.05` (4 epoch) | 直方图 `[0,35,65,30]`、熵 3.23→1.15: 策略先被大 lr 压塌了, aux 项跟着变得没意义 |

⇒ `--moe-aux` 的**机制**由单元测试钉住(方向、量级、只落在 gate 参数上 —— 见下面第 10 条),
但"加多少、配合多大 lr / 多少步"要真实训练规模上另做 A/B; 文档里不承诺"开了就更好"。

写这一项时又抓到一个 bug (第 10 条, 见上表下方), 以及一条测试自身的教训: 扰动 gate 参数时
给所有行加同一个常数只等价于"给全部 logit 加同一个常数"(softmax 不变), 于是"扰动后 L 应变"
这条自检**假通过** —— 必须用破坏对称性的扰动 (±1.0 交替)。

### 4.4 SIMD (AVX2) 内核与规模读数(2026-12)

`rlcommon` 原先是纯标量实现。加了一条 AVX2 通道 (`src/nn/nn_simd.{h,cpp}`), 关键是
**把两条实现编进同一个二进制**、用 `RLCOMMON_NO_SIMD=1` 运行时切换 —— 于是"加速比"
可以一次运行量出来 (规则 3: 跨二进制的比值会被本机负载漂移污染 ±25%)。

| 量 | 标量 | AVX2 | 比值(同轮) |
|---|---|---|---|
| 点积 n=16 / 64 / 128 | 12 / 72 / 102 ns | 6 / 18 / 34 ns | 2.00x / 4.00x / 3.00x |
| 点积 n=1284 (MLP 第一层) | 1292.4 ns | 323.1 ns | **4.00x** |
| 点积 n=4096 | 4106.8 ns | 1026.7 ns | **4.00x** |
| MLP 训练 20 局 (空闲机器重测) | 39.10 s | 16.65 s | **2.35x** |
| Transformer 训练 4 局 (含 matMul) | 6.62 s | 4.78 s | **1.39x** |
| MoE 训练 4 局 (含 matMul) | 9.90 s | 6.65 s | **1.49x** |
| 一次网络前向 (每 1000 次, MLP) | 165 ms | 70 ms | **2.36x** |
| 搜索 (每模拟, MLP) | 0.19 ms | 0.09 ms | **2.11x** |

同一二进制、同一命令、只差一个环境变量 (`RLCOMMON_NO_SIMD`)。逐元素通道
(`scaleF`/`axpyF`, 用在 `Linear::backward` 与 `matMul` 的内层) **与标量逐位相同**;
点积顺序变了 (4 路 double 部分和), 所以"开/关 SIMD"的浮点末几位可能不同 ——
同一二进制同一设置下仍逐位可复现。Transformer/MoE 的收益小一些 (1.4~1.5x):
它们的瓶颈在注意力里的短点积与 strided 收缩, 那两处**仍是标量**。

规模 (真实跑出来的, 不是外推):
- 20 局 x 100 手 x 32 sims: **16.65 s** (AVX2) / 39.10 s (标量) ⇒ 0.83 s/局;
- 200 局: **261.8 s** (机器上有别的任务), 14150 样本;
- 1200 局: **2298 s** (1.92 s/局), 87514 样本, 平均 72.9 手,
  `policyLoss=2.0073 valueLoss=0.0876 entropy=2.016`;
- 3000 局: **3919 s** (1.31 s/局, 与 1200 局那次有并发任务, 单跑约 0.83 s/局),
  219514 样本, 平均 73.2 手, `policyLoss=1.9575 valueLoss=0.0743 entropy=1.957`;
- 锚点 (`intlchess_eval --pairs`, 44~120 手上限):

| 对局 | 结果 | 得分率 95% CI | Elo 差 95% CI | LOS |
|---|---|---|---|---|
| 1200 局模型 vs AB(depth=2) | 0胜0和16负 | 0.000 [0.000,0.194] | −607 [−607,−248] | 0.000 |
| **3000 局模型 vs 1200 局模型** | **0胜10和10负** | 0.250 [0.112,0.469] | **−191 [−360,−22]** | **0.005** |
| 3000 局模型 vs AB(depth=2) | 0胜0和20负 | 0.000 [0.000,0.161] | −645 [−645,−287] | 0.000 |

**结论 (诚实且不太好听)**: 在这个配置下 **局数从 1200 加到 3000 反而变弱了**
(Elo −191, 区间不含 0, LOS 0.005; 对 AB(2) 也从 −607 掉到 −645)。同时策略熵从
3.03 → 2.02 → 1.96 单调变尖。所以 10⁴ 局**没有继续跑**: 在"越训越弱"的曲线上再乘 3
只是把这 5.3 小时浪费得更彻底。要先查的候选 (按性价比):
① 3 epoch + lr 1e-3 对 22 万样本 = 过拟合到自己的 MCTS 访问分布;
② 价值目标只有终局 ±1 (无 TD/无折扣), 平均 73 手时信号极稀;
③ 没有对手池/温度探索退火, π 目标越训越尖 → 先验塌。
下一步应该先做 ①②③ 的小规模 A/B (每项 300 局 × 2 臂, 用 `--pairs` 判显著性),
再谈 10⁴。

写 AVX2 时抓到的 bug (第 11 条): 第一版循环按 8 个一轮却载入 `a+i` 与 `a+i+4`,
于是 `a[i+4..i+7]` 被算两遍、`a[i+8..i+11]` 重复计入下一轮 —— 点积结果与标量差
**5.8e-3**(不是末几位)。"两通道差 <= 1e-5" 这条断言就是为了抓它; 改法是每轮吃 16 个。

### 4.2 构建陷阱: 本机 ninja 记不到头文件依赖(已修)

`cl.exe` 的 `/showIncludes` 前缀是中文, CMake 探测时把 UTF-8 字节按 ANSI 读成了乱码
(`娉ㄦ剰: 鍖呭惈鏂囦欢:`), 于是生成的 `msvc_deps_prefix` 永远匹配不上编译器输出 ⇒
`ninja -t deps` 显示 **`#deps 0`** ⇒ **改 .h 不重编**, `cmake --build` 报 "no work to do",
旧二进制被当成新代码调试。本轮被它骗了三次(链接错误找不到定义 / `Sample` 布局不一致
导致 0xC0000005 / 测试其实早已编译不过却一直"通过")。

修法: 两个 `CMakeLists.txt` 在 `project()` 之后显式把前缀写成编译器真正输出的字节
(`set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")`)。修完 `#deps` 从 0 变成 9+,
动一个 `.h` 立刻触发重编。**这条要留在文档里**: 它不会报错, 只会让所有验证结果变成假的。

收敛读数(同一次运行, `test_rlcommon_search` 打印):

| 迭代数 | pile=7(必胜) bestValue | pile=8(必败) bestValue |
|---|---|---|
| 32 | +0.760 | -0.333 |
| 128 | +0.914 | -0.702 |
| 512 | +0.960 | -0.860 |
| 1024 | +0.968 | -0.897 |

---

## 5. 算力账

### 5.1 一次性(开发/编译)

| 项目 | 估算 |
|---|---|
| S1~S4(本轮, 神经内核搬家 + 环境接口 + 测试) | 1~2 天 |
| S5(训练循环环境无关化 + 两个 adapter) | 3~5 天 |
| S6(搜索骨架迁移) | 2~3 天 |
| S7(主工程接入 + 全量回归) | 3~5 天 |
| S8(等价性测试) | 3~5 天 |
| **合计** | **2~3 周**(1 人) |

编译: 抽成独立静态库后**编译时间下降**(不再每个目标重复编算法层; 主工程
`RL_CORE` 的注释里已经记过"glob 导致 6 套重复编译"那次教训)。

### 5.2 运行时(真正的大头, 共用代码不改变它)

- **训练算力与共不共用无关**: 每个游戏仍要各自自对弈。旧栈实测 SAC+AZ
  **2.3 s/手**, 800 sims 一局约 **192 s**; 10⁴ 局 ≈ 22 天单线程 CPU。
- **共用代码能省的是"修一个 bug 重训一遍"**: 表示层/动作空间/终局口径修一次两边生效,
  而不是中国象棋修完、国际象棋再修一遍。
- **接口罚金**: `IEnv::step/encodeState` 在 MCTS 热路径上每次模拟调用一次(实测
  ~8 ms/模拟, 接口开销应在 µs 级)。**红线: 环境不得在 `encodeState` 里深拷贝棋盘**;
  状态缓冲由调用方复用。
- **换后端带来的加速是正向的**: 若第二阶段把张量换成主工程 `rl/tensor.hpp` 的
  AVX2 实现, 训练侧预计快 2~5 倍(评审 `probe_*` 那批读数可直接复用)。

---

## 6. 已知风险

1. **动作空间不同构**(评审 C1): 128 槽哈希 vs 8100 双射。公共层**不能假设动作空间大小**,
   `actionDim` 必须来自配置。**2026-12 状态**: 公式与量化已落 (`src/rl/action_space.h`,
   开局 44 手 -> 8100 = 44 互异 / 128 槽位 = 38 互异、挤掉 6 手、最挤 3 手/槽), 但
   6 个 agent 的迁移**未做**; 迁移会废掉已存权重 (ACTION_DIM 变 -> load 拒绝)。
2. **状态不可分**(评审 C2): 象棋 90 维对"轮谁走/重复/半回合"零通道 (实测: 同一棋盘
   换先手, 90 维逐位差 **0**)。adapter (`src/xiangqi_env.h`) 已是 183 维版本 (差 574.43),
   老 agent 的迁移**未做** —— 通道公式已在 `src/rl/context_encode.h` 备好, 但改
   STATE_DIM 同样会废掉已存权重。
3. **"实现两份、行为不一致"**: 旧栈 PPO 有稠密 CE 与稀疏 clip 两套目标。公共层只能留
   一套语义, 另一套要么删、要么显式命名为不同算法——否则迁移后"训练效果变了"却找不到原因。
4. **数值后端混用**: 若两边同时用 SIMD 与标量后端, 同种子不可复现。公共层必须
   **每个进程只提供一个后端** (`RLCOMMON_NO_SIMD` 是显式的对照开关, 不是混用)。
5. **主工程 CMakeLists.txt 有 3490 行、一千多个目标**: S7 必须带全量 ctest 基线,
   并且改完立刻提交(规则 2)。

### 6.1 P1-1 / P1-2 迁移清单 (按 agent 逐个过)

| 步骤 | 内容 |
|---|---|
| 1 | `ACTION_DIM` 128 -> 8100: 网络输出维、回放池、自检面板、测试断言。**2026-12 更正**: 原文写"`test_dqnmcts` 里有 `ACTION_DIM == 128` 断言" —— 实测 grep 不到, `test_dqn_main.cpp:283` 只是**打印**该值, 所以这一步的测试改动比原估小; 真正会因形状变化失败的是权重载入与 golden 读数 |
| 2 | `stepToActionIdx` -> `xqact::indexOf`; 所有"按 idx 反查着法"改为 `xqact::stepOf(chess, idx)` |
| 3 | 权重文件不再兼容 (load 会因形状不符拒绝) -> 重新训练, 或在 `load` 里显式提示"旧格式"|
| 4 | `STATE_DIM` 90 -> 93: 调 `xqctx::writeContextChannels(out, 90, chess, repetition)`; 同上, 权重不兼容 |
| 5 | 每改一支 agent, 跑该支的 `test_*` + `test_match` + `test_seed_determinism`, 再打一次 `bench_anchor`/`bench_dqnmcts_vs_ab` 基线 |


---

## 7. 复现

```bat
:: 公共层独立构建 + 测试 (3 个套件: env / nn / search)
cmake -S rlcommon -B rlcommon\build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build rlcommon\build
ctest --test-dir rlcommon\build --output-on-failure

:: 单独看搜索语义(打印收敛表; 加 RLCOMMON_MCTS_DBG=1 还能看根的各分支 Q/访问数)
rlcommon\build\test_rlcommon_search.exe

:: 国际象棋(依赖公共层; 6 个套件, 含 intl_search_common = 共用层搜索 + adapter 对拍)
cmake -S intlchess -B intlchess\build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64
cmake --build intlchess\build
ctest --test-dir intlchess\build --output-on-failure

:: 走共用层训练器的一次冒烟 (AZ + MLP, 2 局 / 16 sims / 1 epoch)
intlchess\build\intlchess_train.exe --quick --backbone mlp
```

本轮实测读数(2026-12, 全部代码改动之后):
- `ctest --test-dir build-main` → **42/42 通过, 0 失败**。三次同口径读数:
  **3259.8 s @ `94c3811`** / **3148.1 s @ `bd115ed`** / **3327.5 s @ 当前 HEAD**。
  第三次那 55 min 里有并发的评估作业在跑 (规则 3: 跨轮绝对值只作参考, 不当性能结论);
  三次全绿才是要记的事实。
- `ctest rlcommon` **4/4**(`rlcommon_env` 14 / `rlcommon_nn` 37 / `rlcommon_search` **96**
  / `rlcommon_alg` **62**); `ctest intlchess` **6/6**(`intl_rules` 190 / `intl_nn` 322 /
  `intl_train` 169 / `intl_search_common` **706** / `intl_bench` 33 / `intl_gui_selftest`)。
  合计 **1629 条断言**。
- 动作空间别名 (同一局面 44 个合法着法): **8100 双射 44 个互异 (别名 0)**;
  **128 槽位哈希 38 个互异 (挤掉 6 手, 最挤 3 手/槽)**。
- 编码上下文: 同一棋盘只翻走子方 —— 老 90 维编码**逐位差 0**(零通道);
  adapter 183 维差 574.43, 三个上下文标量各自可观测。
- 和棋分桶 (`intlchess_eval` 新输出行): `ab:1` 互下 40 手 x6 → 全截断;
  300 手 x6 → **三次重复 6**、截断 0 (规则判和, 依赖 §4.1 第 5 条的 Zobrist 修复)。
- 规模/锚点与 MoE/GUI 读数见 §4.3 / §4.4 的表格。

> 如果改动过任何 `.h`, 先确认 `ninja -t deps CMakeFiles/<target>.dir/src/<file>.obj`
> 里有非零 `#deps`(见 §4.2), 否则你测的是旧二进制。

---

## 8. 未完成项台账 (2026-12)

**怎么用这张表**: 优先级 P0 = 卡着别的结论 / P1 = 有价值可延后 / P2 = 卫生收尾。
每条必须带**验收标准**——一句"能失败的判据"。没有判据的条目不许开工, 否则做完也不知道
算不算完(这一条是 §4.1 第 13 条用真实错误换来的: 当时"clipFrac≈0.98 = 更新过大"读起来
很合理, 其实是 bug)。

### 8.0 本轮已完成(别再重复做)

`NetEvaluator` logits→softmax 概率(§4.1 第 13 条) / 两条门禁(prior 是 softmax、PPO 首更新
`clipFrac==0`) / `RLCOMMON_PRIOR_LEGACY` 对照通道 / 先验温度 `priorTemperature`
(`--prior-temp`、`rl:...:priortemp=`) / 无网络 MCTS agent (`mcts:` spec) / GUI 选项表合一 /
`intlchess_eval --temp`(选点采样温度) / 四臂训练端 A/B + 400→1200 续训复测 / 全量 42 项基线
(42/42, 三次)。

### 8.1 训练与评估(P0)

| ID | 项 | 现状(证据) | 为什么还没做 | 代价 | 验收标准 |
|---|---|---|---|---|---|
| **U1** | 修好先验后重跑 **3000 局/臂** | 原"1200→3000 局 −191 Elo CI[−360,−22]"测于**先验 bug 存在期间**; 修好后 400→1200 两臂互打 **0.500**(11/38/11), 未复现 | 时间 | ~1.5 h/臂 | 3000 局模型 vs 1200 局模型 60 局配对(带 `--temp 1.0`), 报得分率 + Elo±CI + LOS; 若区间跨 0 就写"规模不改变棋力", 不许写"更弱" |
| **U2** | PPO 超参重标定 | ratio 现在才是真 ratio(ρ≡1 门禁); 目前只用 `epochs=2 lr=1e-3 batch=64`, 且 `policyLoss` 是占位读数 | 需先有 U1 的量级认知 | 半天 | 在**同一批样本**上扫 `epochs∈{1,2,4}` × `lr∈{3e-4,1e-3,3e-3}`, 报 `clipFrac` 落在 0.02~0.4 的组合 + 对 random 的得分率; 至少要有一格显著优于当前配方 |
| **U3** | MoE aux 的真实训练 A/B | 只在 `w=0.01 / 200 局` 下"看不出差别"(§4.3); 路由直方图确实变平但棋力没动 | 需要与 U1 同样量级 | 1 h | 同预算两臂(`--moe-aux 0` vs `0.01`), 60 局配对 + 报路由最大专家占比; 结论按区间写 |
| **U4** | 没有**验证集** | `policyLoss` 全是训练集读数(同一批自对弈样本), 所以"损失下降"不能当"变强" | 需设计口径 | 半天 | 定义 hold-out: 每代用**新一代自对弈**当验证集(不参与梯度), 打印 `valPolicyLoss/valValueLoss`; 至少证明"训练 loss 降而 val loss 不降"能被区分出来 |
| **U5** | GUI 人眼复核 | `intlchess_gui_selftest` 只钉了"点 e2 → e4 / 字形覆盖 / 像素占比 / agent 选项可构造"; **渲染好不好看、拖拽顺不顺手只有人能判断** | 需要人 | 10 min | 人打开 `intlchess_gui.exe` 走过: 选中高亮 / 拖拽 / 升变弹窗 / 悔棋后退 / 提示按钮; 在 issue 或提交里写一行"看过, 通过/问题清单" |

### 8.2 主工程迁移: P1-1 / P1-2 的**主体**(P1)

公式与量化已落 (`src/rl/action_space.h`、`src/rl/context_encode.h`), 但**生产代码一处都没用**:
`grep 'xqact::|xqctx::'` 只命中这两个头自己。逐支现状(行号为实测):

| agent | `ACTION_DIM` | `STATE_DIM` | 备注 |
|---|---|---|---|
| `dqnagent` | **128** (`dqnagent.h:38`) | **90** (`:35`) | 无上下文通道 |
| `dqnmcts_agent` | **128** (`dqnmcts_agent.h:35`) | **90** (`:34`) | 上面这四支的 `LEGACY_ACTION_DIM = 128` |
| `dqnmctsmoetbagent` | **128** (`:253`) | 90 / 对齐表示 1710 |  |
| `pgagent` | **128** (`pgagent.h:38`) | **90** (`:35`) |  |
| `sacaz` / `sacazmoemlp` / `sacazmoetb` / `sacazlegacy` | 已有 **8100** 对齐表示 (+ `LEGACY_ACTION_DIM=128`) | 1263 = 17×90+3 ✅ | **可作参考实现** |

| ID | 项 | 阻塞/理由 | 代价 | 验收标准 |
|---|---|---|---|---|
| **U6** | P1-1 主体: 4 支 agent 的 128 → 8100 | 改输出维 ⇒ **已存权重全部失效**(`load` 会因形状不符拒绝) | 1–2 天 | 每支: 该支 `test_*` 全绿 + `test_seed_determinism` 同种子逐位一致 + `bench_dqnmcts_vs_ab` 与 `bench_anchor` 重打基线; 并写清"旧权重不可用"的提示文案 |
| **U7** | P1-2 主体: 同上 4 支的 90 → 93 | 同上, 且所有 golden 读数要重算 | 1 天 | `xqctx::writeContextChannels` 被真调用(不是只在头里); 断言"同一棋盘换先手编码必须不同"(现在老编码差 0) |
| **U8** | §6.1 第 1 步的说明已更正(2026-12) | "`test_dqnmcts` 硬断言 `ACTION_DIM==128`" 是错的: 实测 grep 不到, `test_dqn_main.cpp:283` 只打印; 迁移的测试改动比原估小 | 已改 | — |
| **U9** | `XIANGQI_ENV` 接进 GUI / agent 工厂 | `src/xiangqi_env.*` 目前**只被 `test_xiangqi_env` 用**, 没有任何 GUI 或工厂入口 (S7 只完成 env-only) | 半天 | GUI 里能选到一个走 `rlcommon` 训练/推理的象棋 agent, 或至少 `--agent` 规格能构造它; 否则就把它标成"仅供测试/实验" |

### 8.3 共用层剩余(P1 / P2)

| ID | 项 | 现状 | 代价 | 验收标准 |
|---|---|---|---|---|
| **U10** | S7 后半: 主工程 PPO 内部算法换成 `rlcommon` | 现在只有 intlchess 侧走共用层; 主工程仍是自己的 `src/rl/ppo.h` | 2–3 天 | 同一份 `rlcommon::alg` 训练器能跑象棋 adapter, 且 `test_ppo_backbone`/`test_sacaz` 全绿 + 一次同轮 A/B |
| **U11** | S11: 无 TT / 无 killer 的 alpha-beta 对照 | 没做; 现在无法回答"搜索里哪部分真的有用" | 半天 | 三个臂(全量 / −TT / −killer)同轮互打, 报 Elo±CI |
| **U12** | S12: `IMDPEnv` 抽象 | 没做 | 1 天 | 至少有一个连续动作玩具环境跑通共用层训练器 |
| **U13** | P0-5: `advantagePolicy=true` 时 V-std 0.0023→0.0020 的下降 | 未解释 | 半天 | 找出机制或给出"已排除"的证据(逐层探针) |
| **U14** | P0-6: `SnapshotPpoOpponent` 去向 | `BudgetMcts` **已实现**(`src/ppo_train_opponents.cpp:39`); `SnapshotPpoOpponent` **同名类 grep 不到** | 15 min | 确认是改名/合并还是没做; 文档写清对应关系 |
| **U15** | P2: DQN 对手池 / SAC 最大熵温度 / AZ、EVAB 改进 | 全未动 | 数天 | 每项单独给"改了 → 哪格读数变了"的对照 |

### 8.4 性能与仓库卫生(P2)

| ID | 项 | 现状 | 代价 | 验收标准 |
|---|---|---|---|---|
| **U16** | GEMM 寄存器分块 | Transformer 训练只有 **1.59x**(20 局 12.54→7.90 s), MLP 2.35x; 分块内核未做 | 半天 | 同轮同形状的 `matMul` 比值 > 2.0, 且与标量通道差 <= 1e-5 |
| **U17** | `rr/` 未分类产物 | 10 个 13 MB 权重(`mlp_base_*`, `mlp_D4_*` …) + `rr_pairs_base_*.txt` 未跟踪、无来源说明 | 20 min | 要么移进 `weights/` 并写来源与用途, 要么删掉; `git status` 干净 |
| **U18** | 文档过期扫描 | 本轮已修: `intlchess_selfplay`(不存在的目标)、`clipFrac≈0.98` 的错归因、`test_dqnmcts` 的 128 断言; 仍需一次全量扫描 | 30 min | 把 README / docs 里所有"可执行命令"逐条跑一遍, 不能跑的删掉或改正 |
| **U19** | 基线的时间口径 | 三次 42/42 的墙钟 3259.8 / 3148.1 / 3327.5 s, 但第三次有并发作业, 不能作性能结论 | — | 需要一次"空机"基线才能谈性能; 在此之前只报"全绿" |

### 8.5 已经明确**不做**的(避免反复讨论)

| 项 | 理由 |
|---|---|
| SAC / DQN / DQN+MCTS / EVAB 在 `intlchess` 里重写 | 主工程已有, 且共用 `rlcommon` 内核; 重写等于第二套实现 (见 `intlchess/docs/agent_design.md` §0.1) |
| 把 `src/rl` 整体搬进 `rlcommon` | §1.0: 66 文件 1.3 万行里通用部分只有 ~3300 行, 且现在搬会造成三件麻烦 |
| 在 CPU 上跑 10⁴~10⁵ 局自对弈 | 单机数小时到数天; 先解决 U1/U2/U4 的口径, 再谈规模 |

