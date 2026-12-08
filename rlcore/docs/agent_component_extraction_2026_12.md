# chinesechess/src 各 agent 的公共组件抽取评估（2026-12）

> 规则 10 的产物：先测绘、再定落点、再分阶段验收、最后列待决策点。**本文只做评估，
> 代码没动**。数据全部来自本机实测命令（见各节「怎么量的」）。

---

## 0. 一句话结论

`chinesechess/src` 下 34 个 agent 相关文件共 **37 490 行**，其中 SAC-AZ 三兄弟
（`sacazagent.cpp` / `sacazmoemlpagent.cpp` / `sacazmoetbagent.cpp`）的**去重后有效行相似度
89–92%**，`sacazlegacyagent.cpp` 与它们的相似度 63–69%；同一个方法名（`maskedSoftmax`、
`getPUCT`、`visitDistribution`、`learnBatch`…）在 4–10 个文件里各实现一遍。

⇒ 抽出 **6 个真正通用**的组件（掩码 softmax、位掩码、稀疏状态、AZ 树、回放池、
SAC/AC 更新内核）后，chinesechess 侧预计可删掉 **≈ 4 500 行重复实现**，
变体（MLP / MoE-MLP / MoE-Tb）退化成"配置 + 少量派生"。

---

## 1. 现状测绘

### 1.1 规模（怎么量的：`Get-ChildItem` + 逐文件 `Measure-Object -Line`）

| 文件 | 行数 | 说明 |
|---|---|---|
| `ppomcts_agent.cpp` + `.h` | 5 014 + 1 819 | PPO + MCTS + MoE-Tb，最大单体 |
| `sacazmoetbagent.cpp` + `.h` | 3 167 + 1 465 | SAC-AZ + MoE-Tb |
| `sacazmoemlpagent.cpp` + `.h` | 2 603 + 1 250 | SAC-AZ + MoE-MLP |
| `sacazagent.cpp` + `.h` | 2 381 + 1 218 | SAC-AZ 基线 |
| `sacazlegacyagent.cpp` + `.h` | 1 938 + 808 | 旧表示（128 动作） |
| `dqnmctsmoetbagent.cpp` + `.h` | 2 513 + 624 | DQN + MCTS + MoE |
| `dqnabagent.cpp` + `.h` | 1 654 + 545 | DQN + 搜索样本 |
| `evagent.cpp` + `.h` | 1 591 + 410 | 进化/值迭代 |
| `dqnmcts_agent.cpp` / `dqnagent.cpp` | 1 114 / 862 | 基线 DQN |
| `pgagent.cpp` / `abagent.cpp` / `mcts.cpp` | 749 / 561 / 492 | 基线 |
| `agentrollout.hpp` / `bcagent.hpp` / `bcdqnagent.hpp` | 223 / 479 / 433 | 已是共享/半共享 |

合计 **34 个 agent 文件 / 37 490 行**。

### 1.2 重复度（怎么量的：全 `.cpp`（> 20 KB）逐行归一化后求「去重行集合」的
### Jaccard 比值，取 `|A∩B| / min(|A|,|B|)）

| 相似度 | 文件对 |
|---|---|
| **92.3%** | `sacazmoemlpagent.cpp` ↔ `sacazmoetbagent.cpp`（共有 1 423 行） |
| **90.4%** | `sacazagent.cpp` ↔ `sacazmoemlpagent.cpp`（1 312 行） |
| **89.4%** | `sacazagent.cpp` ↔ `sacazmoetbagent.cpp`（1 297 行） |
| 68.9% | `sacazlegacyagent.cpp` ↔ `sacazmoetbagent.cpp`（836 行） |
| 62.9% | `sacazagent.cpp` ↔ `sacazlegacyagent.cpp`（763 行） |
| 55.0% | `dqnagent.cpp` ↔ `dqnmcts_agent.cpp`（181 行） |
| 49.2% | `dqnagent.cpp` ↔ `pgagent.cpp`（162 行） |

⇒ SAC-AZ 三份是**同一份代码的三种变体**（差别只有 MoE 的几处开关与前向），
不是三个独立实现。

### 1.3 同名方法被重复实现几次（怎么量的：`Select-String '::name\s*\('`）

| 方法 | 实现处 | 备注 |
|---|---|---|
| `selectMove` | 10 | MCTS 主循环（含 PUCT 下降、根分布、温度取样） |
| `computeReward` / `getLegalActions` | 10 / 10 | **游戏相关**，不进 rlcore |
| `stepToActionIdx` | 9 | 游戏相关（走法 ↔ 动作索引） |
| `getPUCT` / `visitDistribution` | 6 / 6 | 树相关，**可抽** |
| `learnBatch` | 6 | 训练内核，**可抽** |
| `learnFromSearchStep` | 5 | 样本入池，**可抽** |
| `encodeSparse` / `denseToSparse` / `expandSparse` | 6 / 5 / 5 | 稀疏表示，**可抽**（去掉游戏常量后） |
| `maskedSoftmax` / `maskedSoftmaxBackward` / `maskToBits` / `bitsToMask` / `softValueFrom` / `qTargetValues` / `terminalValue` | 各 4 | 纯数值，**可抽** |
| `struct AZNode` | **6 份 × 32 行**（`ppomcts_agent.h` 是 71 行的不同变体） | 树节点，**可抽** |

### 1.4 已经存在的共享件（说明"扩展"优先于"新建"）

| 现有 | 内容 | 缺口 |
|---|---|---|
| `chinesechess/src/agentrollout.hpp`（223 行） | 探索/滚动的公共骨架（`pick` / `onTrans` / `OpponentPolicy` 回调） | 只是围棋类 agent 的滚动，不含树与训练 |
| `chinesechess/src/mixed_opponents.hpp` | 混合对手策略 | 未进 rlcore |
| `rlcore/src/search/mcts.{h,cpp}`（138 + 422 行） | 通用 MCTS：`Evaluator{prior,value}` 接口、PUCT、温度选点、`SearchResult{action,rootPrior,rootPolicy}` | **无树复用**（每次搜索重建），**无双 critic + 软价值**（SAC-AZ 需要） |
| `rlcore/src/alg/selfplay.{h,cpp}`（161 + 611 行） | `TrainerBase`：`playGame/trainBatch/run/evalAgainstRandom`，`Trainer{AlphaZero,PPO}` | 样本是 `vector<float>` 稠密形状，**没有稀疏表示与环形池** |

---

## 2. 候选组件清单（落点 + 接口草案）

> 铁律（规则 9 + architecture.md §3.6）：rlcore 侧**不许** include 游戏头、不许依赖 Qt、
> 不许硬编码动作维度 / 状态编码 / `CELLS`；数值算子一律是 `RL::linalg` 自由函数，
> 组件类只做编排。

### C1 · 掩码 softmax 与软价值 —— `linalg/masked.h`（纯函数）

来源：4 份 `maskedSoftmax` / `maskedSoftmaxBackward` / `softValueFrom`（各约 30–50 行）。

```cpp
namespace RL { namespace linalg {
/* pi = softmax(logits + (-INF)·(mask==0))，合法位之和 = 1；全 0 掩码 -> 均匀分布 */
void maskedSoftmaxTo(Tensor &pi, const Tensor &logits, const Tensor &mask);
/* 反向: dlogits = pi * (g - <pi,g>)  再乘掩码 (与掩码常量无关) */
void maskedSoftmaxBackwardTo(Tensor &dLogits, const Tensor &pi, const Tensor &g);
/* 软价值: alpha * log sum_a exp(Q_a/alpha)  只在合法位上求和 (log-sum-exp 稳定化) */
float softValueOf(const Tensor &q, const Tensor &mask, float alpha);
}}
```

验收：① 与 chess 现实现的标量版**逐位对拍**（float，同一输入）；② 全掩码为 0 的边界；
③ 有限差分闸门（既有 `test_rlcore_layers` 同一套 harness）。

### C2 · 动作掩码位图 —— `facilities/mask_bits.h`

来源：4 份 `maskToBits` / `bitsToMask`，以及 27 个文件里 `legalIdx` 的抽取循环。

```cpp
namespace RL { namespace facilities {
class MaskBits {                    /* 固定 256 位 (>= 128 与 8100 都放得下 4/128 个字) */
public:
    explicit MaskBits(int bits);    /* bits = 动作维度, 由游戏注入 */
    void fromMask(const float *mask);          /* 0/1 浮点 -> 位图 */
    void toMask(float *mask) const;
    bool test(int a) const;
    int  count() const;
    void indices(std::vector<int> &out) const; /* 合法动作索引 (清空后追加) */
};
}}
```

验收：与 chess 侧位图实现逐位相同（128 与 8100 两种位宽各测一遍）。

### C3 · 稀疏状态表示 —— `env/sparse_state.h`

来源：5–6 份 `encodeSparse` / `expandSparse` / `denseToSparse`（每份 20–60 行）。

```cpp
namespace RL { namespace env {
/* 稀疏格子表示: cells = plane * cellsPerPlane + cell (uint16) + 一份"上下文侧车" */
struct SparseState {
    std::vector<std::uint16_t> cells;
    std::vector<float> ctx;        /* 规则/阶段等非格子特征, 长度由游戏注入 */
    void toDense(Tensor &out) const;   /* 重建稠密张量 (plane, rows, cols) */
    void fromDense(const Tensor &src, float ctxThreshold /* 只收 >0 的格子 */);
};
}}
```

验收：`fromDense → toDense` 往返**逐位相同**（用 chess 真实状态做输入，取 1000 个局面）。

### C4 · AlphaZero 树（节点 + PUCT + 访问分布 + 树复用）—— `search/az_tree.h`

来源：6 份 `AZNode`（32 行×5 + 71 行×1）、6 份 `getPUCT`、6 份 `visitDistribution`、
10 份 `selectMove` 里的树部分。

```cpp
namespace RL { namespace search {
struct AzNode {                       /* 与游戏无关: 动作只是 int 索引 */
    int parent = -1; int parentAction = -1;
    int visitCount = 0; double totalValue = 0.0; double prior = 0.0;
    std::vector<int> childIDs;
    std::vector<int> untried;          /* 未展开动作索引 */
    std::vector<double> untriedPriors;
    int currentColor = 0; int legalCount = 0; bool isTerminal = false;
    double q() const { return visitCount > 0 ? totalValue / visitCount : 0.0; }
};

/* 树本体: 节点放 arena (deque 保证索引稳定), 支持"下一步复用子树" */
class AzTree {
public:
    int  root() const;
    int  addNode(int parentID, int action, double prior, int color, int legalCount);
    void backup(int nodeID, double value);          /* 沿 parent 累加 (符号由调用方给) */
    void visitDistribution(int rootID, std::vector<float> &piOut) const;
    void advanceRoot(int action);                   /* 树复用: 丢弃兄弟分支 */
    void clear();
    double puct(int childID, int parentVisits, double c) const;
};
}}
```

验收：① 与 chess 现有树在**同一组输入**上跑 N 次模拟，比较访问分布（逐项 |Δ| ≤ 1e-6）；
② 树复用路径：连走 5 步，节点数与访问数在两边一致。

### C5 · 回放池 —— `alg/replay.h`

来源：3 份 `struct Transition`（含 `pi[ACTION_DIM]`、双位掩码、`ctx` 侧车）+ `std::deque` 池。

```cpp
namespace RL { namespace alg {
struct ReplayTransition {                 /* 不写死动作维度 */
    env::SparseState state, nextState;
    std::vector<float> pi;                /* 策略目标 (空 = 无监督项) */
    facilities::MaskBits curMask, nextMask;
    int action = -1; int legalCount = 1;
    float reward = 0.0f; bool done = false; bool hasSearch = false;
};

class ReplayBuffer {
public:
    explicit ReplayBuffer(std::size_t capacity);
    void push(ReplayTransition &&t);
    std::size_t size() const; std::size_t capacity() const;
    const ReplayTransition &at(std::size_t i) const;
    void sampleUniform(int n, std::vector<const ReplayTransition *> &out, std::uint64_t seed);
    void clear();
};
}}
```

验收：环形覆盖语义（push 2×capacity 后 `size()==capacity` 且顺序正确）、抽样可复现
（同 seed 同序列）、容量边界（空池抽样返回 0 条 —— chess 现有 `learnBatch` 在池 < batch 时
故意返回 0，这个语义要保留）。

> **待决策点 D2**：chess 的 `Transition::pi` 是 `float pi[ACTION_DIM]`，`ALIGNED_REPR`
> 下 ACTION_DIM = 8100 ⇒ **32.4 KB/条**，1 万条池就是 324 MB。抽成 `std::vector<float>`
> 后语义不变但内存布局变了，要不要顺手改成"只存合法位的压缩分布"？（见 §4）

### C6 · SAC/AC 更新内核 —— `alg/sac_update.h`

来源：6 份 `learnBatch`（430 行量级）+ 5 份 `learnFromSearchStep` + 4 份 `qTargetValues`。

```cpp
namespace RL { namespace alg {
struct SacUpdateConfig {
    float alpha = 0.2f;        /* 熵系数 */
    float tau = 0.005f;        /* 目标网软更新 */
    float gradClip = 1.0f;
    int   epochs = 1;
};
/* 单条样本的软备份目标: y = r + gamma*(1-done)*(min(q1t,q2t) - alpha*log pi) */
float softTarget(const ReplayTransition &t, float gamma, float alpha,
                 const float *q1Next, const float *q2Next);
/* 双 Q 损失 (Huber) 与策略损失 (pi 目标交叉熵 / 掩码 softmax) */
LossPair sacLoss(...);
}}
```

验收：① 与 chess 现实现**逐位对拍**（同一 batch、同一参数快照，比较 loss 与梯度）；
② 有限差分闸门（数值梯度 vs 解析梯度，规则 4 格式）。

### C7 · 训练跑批骨架 —— 扩展 `alg/selfplay.h`

来源：6 份 `trainSelfPlay` / `warmupFromCurrent` / `exploreAndTrain` 的**编排部分**
（不是损失，也不是游戏规则）。

落点：给 `TrainerBase` 加三件东西：① `ReplayBuffer` 持有；② `OpponentPool`（现在 220 处
`opponent*` 命中散在 20 个文件）；③ `TrainStats` 增加 `poolSize / epochSamples /
externalTerminals` 计数（规则 7 要求计数而不是读代码推断）。

验收：`rlcore_env`/`rlcore_alg` 维持绿；新增一个"假环境 + 假网络"的最小跑批用例，
断言 `epochSamples == batchSize × epochs`（这正是 chess 侧 P4 诊断项）。

### C8 · 网络装配 —— `nn/net_builder.h`（**暂缓**）

来源：6 份 `makeTrunkLayers` / `buildNet` / `headLayer`（每份 40–90 行），含 trunk 模式
（MLP / Loop / Transformer）、MoE 头、共享骨干。

**暂缓理由**：它和 `RL::Net`（`rlcore/src/nn/nn_net.*`）当前形态强耦合，而 `nn/` 本身
还没按 architecture.md 的 `layers/` 子树重组；先抽 C1–C7，等 `nn/` 重组后再做 C8，
否则会把"装配"和"网络表示"两件事一起改（违反"一次一项"）。

---

## 3. 分阶段计划 + 每阶段验收

| 阶段 | 内容 | 产出 | 验收 |
|---|---|---|---|
| **P-A1** | C1 掩码 softmax/软价值 | `rlcore/src/linalg/masked.h` + `test_rlcore_masked` | 与 chess 标量版逐位对拍（≥ 3 组形状：128 / 8100 / 全掩码为 0）；FD 闸门最坏点打印 |
| **P-A2** | C2 位掩码 | `rlcore/src/facilities/mask_bits.h` + 用例 | 128 位与 8100 位两种位宽逐位相同；`indices()` 与 chess 的 `legalIdx` 抽取一致 |
| **P-A3** | C3 稀疏状态 | `rlcore/src/env/sparse_state.h` + 用例 | 1000 个真实局面 `fromDense→toDense` 逐位往返 |
| **P-B1** | C4 AZ 树 | `rlcore/src/search/az_tree.h` + `test_rlcore_aztree` | 与 chess `AZNode` 树在 200 次模拟下访问分布一致；树复用 5 步一致 |
| **P-C1** | C5 回放池 | `rlcore/src/alg/replay.h` + 用例 | 环形语义、同 seed 抽样可复现、空池返回 0 |
| **P-C2** | C6 SAC 更新内核 | `rlcore/src/alg/sac_update.h` + FD 闸门 | 与 chess 现实现逐位对拍 loss/梯度；FD 闸门 |
| **P-C3** | C7 跑批骨架扩展 | `alg/selfplay.*` 增量 + 最小跑批用例 | `epochSamples == batchSize×epochs`；ctest 全绿 |
| **P-D** | chess 侧接线（**每步单独提交**） | 3 个 SAC-AZ agent 改成持有 rlcore 组件 | 每改一个 agent：ctest 全绿 + 同一权重下对同一局面的选点与收益**逐位相同** |

每阶段完成后按规则 2 提交，message 带读数。

---

## 4. 风险与待决策点

| # | 风险/决策 | 说明 | 建议 |
|---|---|---|---|
| D1 | **先做哪一阶段** | P-A 系列是纯数值、零耦合、可逐位对拍；P-B/C 会动 chess 调用点 | 建议 P-A1/A2/A3 → P-B1 → P-C1/C2 → 最后才 P-D 接线 |
| D2 | `pi` 的内存口径 | 见 C5，`float pi[8100]` = 32.4 KB/条 | 先保持"逐位相同"的稠密 `vector<float>`；压缩表示另开一项，单独量内存 |
| D3 | `AZNode` 是否留兼容层 | 6 个 agent 的树字段还在被 GUI/诊断代码直接访问吗？ | 迁移时先加 `search::AzNode` 别名，不动调用点，稳定后再删本地结构 |
| D4 | MoE 耦合 | `sacazmoemlp/etb` 的差异集中在 `makeTrunkLayers`/`enableMlpGate`/`moeUsage` | C4/C5/C6 都**不碰** MoE；MoE 留在 chess，直到 C8 解耦 `nn/` |
| D5 | 是否重写现有 rlcore MCTS | `search/mcts.h` 已有通用 MCTS（但无树复用、无双 critic） | **不重写**：`az_tree.h` 作为"可复用树"与之并存，两者共用 `Evaluator` 概念 |
| D6 | 逐位对拍基准 | chess 侧现在 `util.hpp` 因 `RL::Tensor` 改名已知编译不过 | 对拍先做**纯函数级**（把 chess 的实现复制进测试用例作参考），不依赖 chess 构建 |

---

## 5. 工作量估计（按行）

| 组件 | 新增 rlcore 行数 | chess 侧可删行数 |
|---|---|---|
| C1 掩码 softmax/软价值 | ~150（含测试） | ~4 × 80 = 320 |
| C2 位掩码 | ~120 | ~4 × 30 = 120 |
| C3 稀疏状态 | ~180 | ~5 × 45 = 225 |
| C4 AZ 树 | ~350 | ~6 × 32 + 6 × 60 ≈ 550 |
| C5 回放池 | ~200 | ~3 × 120 = 360 |
| C6 SAC 更新内核 | ~400 | ~6 × 300 = 1 800 |
| C7 跑批骨架 | ~250 | ~6 × 120 = 720 |
| **合计** | **~1 650** | **~4 100** |

---

## 6. 进度（按阶段勾）

| 阶段 | 状态 | 读数 |
|---|---|---|
| **P-A1** C1 掩码 softmax | ✅ 2026-12 | `linalg/masked.h` + `test_rlcore_masked`：**30 项全绿**，闸门是"与 chess 现实现逐位相同"（`memcmp`）。N=128 / N=8100 / 稀疏掩码（每 7 留 1，logits ±30）四组前向逐位相同；反向逐位相同且非法位严格 0（合法位梯度和 −4.4e-08）；软价值 α=0.2 与 α=0 两种逐位相同；全 0 掩码返回 0 且输出全 0；错误路径（非连续 / numel 不等 / 出参与输入共用缓冲）全部抛 `std::invalid_argument`。 |
| **P-A2** C2 位掩码 | ✅ 2026-12 | `facilities/mask_bits.h` + `test_rlcore_maskbits`：**25 项全绿**。128 位与 chess 的 `maskToBits`/`bitsToMask` 逐位相同（words `memcmp` + 还原掩码 `memcmp` + 往返，count 77 = 直接扫描 77）；8100 位 → 127 个字、count 1234 = 直接扫描、`indices` 相同、往返逐位还原、末字有效位 36 且高位清零；跨字边界 bit 63/64/129；100 位全置时第 1 字 = `0000000fffffffff`（低 36 位全 1）；空掩码；错误路径 8 条。 |

### 6.1 顺带量到的一件事：`forward` 按值返回 Tensor 的成本

`probe_rlcore_layer_cost`（`rlcore/test/probe_layer_return_cost.cpp`，不进 ctest）把"按值返回"
拆成 `C 仅分配` / `D fill+GEMM` / `B 出参等价物` / `A 现状按值` 四列称重
（形状取自生产调用点：MCTS 叶子 batch=1、状态维 1265、隐藏 64、动作头 128/8100、
回放批 64；同一轮内测量，规则 3）：

| 形状 | C 仅分配 | A 按值 | A−B（按值净成本） | A/B |
|---|---|---|---|---|
| 1265→64 m=1 | 0.51 µs | 80.7 µs | 0.85 µs | 1.011 |
| 64→64 m=1 | 0.41 µs | 3.17 µs | 0.52 µs | 1.197 |
| 64→128 m=1 | 0.45 µs | 5.80 µs | 0.59 µs | 1.114 |
| 64→8100 m=1 | 5.02 µs | 347.0 µs | 11.2 µs | 1.033 |
| 64×1265→64 | 0.53 µs | 1 236 µs | ≈0 | 0.999 |
| 256×512×512 | 1.05 µs | 14 291 µs | ≈0 | 0.994 |

结论：**按值返回本身不贵**（C++17 NRVO / 保证拷贝消除；`RL::Tensor` 的拷贝也只是
`shared_ptr` 引用计数自增），净成本就是"每轮一次输出缓冲分配 + 释放"，
占宽层 < 1%、占大动作头 3.3%、只有 3 µs 量级的极小层才到 11–20%。
反向同理（比值 1.000–1.041）。

**真正的热路径浪费在别处**：同一探针的 E 列（`gemvAcc` 的专用 SIMD dot 路径）比
`Linear::forward` 快 **3.96–4.63×**。原因已核实：`matmulNtAcc` → `simdops::mm_ikjk` →
`mmShapeOk` 要求四个维度都 ≥ 内核步长（AVX2 float = 32），**batch=1 时必然不满足**，
于是掉进标量三重循环 `mulNtAccScalar`。MCTS 每个叶子评估都是 batch=1。

| 形状 | A 按值 | E 专用 GEMV | A/E |
|---|---|---|---|
| 1265→64 m=1 | 80.7 µs | 19.3 µs | 4.18× |
| 64→64 m=1 | 3.17 µs | 0.68 µs | 4.63× |
| 64→128 m=1 | 5.80 µs | 1.33 µs | 4.37× |
| 64→8100 m=1 | 347.0 µs | 87.6 µs | 3.96× |

⇒ 建议（待用户拍板，属数值口径改动）：给 `matmulNtAcc` 加 `M == 1` 的 `gemv_ikkj` 分派。
口径按 C3：NT 路径本来就与标量版**不是**逐位相同（走 SIMD dot 多累加器），
所以这个改动不破坏"逐位"承诺，但要用 `test_rlcore_linalg` 的容差闸门复跑一遍，
并打印最坏点（规则 4）。

**已落地（2026-12，用户拍板"两个都做"）**：`gemm.h` 现在 `M == 1` 时先试
`simdops::gemv_ikkj`，未命中再回落到 `mm_ikjk` / 标量。同一探针同一轮内复测：

| 形状 | 改前 A | 改后 A | 倍数 | 改后 A/E |
|---|---|---|---|---|
| 1265→64 m=1 | 80.7 µs | 19.98 µs | **4.04×** | 1.04 |
| 64→8100 m=1 | 347.0 µs | 93.0 µs | 3.73× | 1.10 |
| 64→128 m=1 | 5.81 µs | 1.91 µs | 3.03× | 1.45 |
| 64→64 m=1 | 3.17 µs | 1.18 µs | 2.68× | 1.71 |
| 64×1265→64 / 256×512×512 | — | — | 噪声内不变 | — |

A/E 从 3.96–4.63× 收敛到 1.04–1.71×，说明包装层已贴到裸内核。副作用：计算变快之后，
**极小层上"每轮一次输出缓冲分配"变成了可见份额**（64→64 m=1：A/B = 1.701，净成本
0.49 µs / 总 1.18 µs）—— 这时才轮到"缓冲复用"；落点仍是 `evaluate/` 的对象池，
而不是把 `forward` 改成出参（按值返回保住了"不会被下一次前向覆盖的快照"这个语义）。
