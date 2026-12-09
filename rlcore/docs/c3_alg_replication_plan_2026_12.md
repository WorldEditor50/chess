# C3 评估：把 `chinesechess/src/rl` 的 RL 算法复刻为 rlcore 的标准实现

> 规则 10 的四段（测绘 / 落点与契约 / 分阶段验收 / 风险与决策）。
> 用户口径（2026-12）：**先复刻 RL 算法的标准实现**（不是先把 chinesechess 逐行迁完）。

## 1. 现状测绘（实测行数）

`chinesechess/src/rl/` 下与"算法"直接相关的文件（行数为实测）：

| 算法 | 文件 | 行数 |
|---|---|---|
| **PPO** | `ppo.h` 1953 + `ppo.cpp` 2782 | **4735** |
| SAC (AlphaZero 变体) | `sac.h` 236 + `sac.cpp` 549 | 785 |
| DQN | `dqn.cpp` 321 + `dqn.h` | ~400 |
| ConvDQN | `convdqn.cpp` + `convdqn.h` | ~400 |
| PG 家族 | `dpg` 209 / `ddpg` 146 / `drpg` 143 / `mpg` 169 / `convpg` 153 | 820 |
| BC | `bc.h` 136 + `bc.cpp` | ~200 |
| BCQ | `bcq.cpp` 206 | 206 |
| QLSTM | `qlstm.cpp` 159 | 159 |
| 循环单元 | `mamba` 707 / `gru` 312 / `lstm` 614 / `ssm` 470 | 2103 |
| VAE | `vae.hpp` 142 | 142 |

算法**依赖的基础设施**（同一目录）：`ilayer.h` 251、`layer.h` 1037、`optimize.h` 165、
`activate.h` 205、`util` 687、`diag.h` 884（诊断读数）、`net.hpp` 819（权重 IO）、
`weightio.hpp` 252、`samplebank.hpp` 268、`expert.hpp` 254、`mixed_opponents.hpp` 223、
`seq_adapter.hpp` 211。
骨干（`seq_transformer` 2070、`concat` 1184、`attention` 1047、`sparse_moe` 982、
`token_moe` 925、`shared_trunk` 834、`conv_resnet` 573、`conv2d` 569、`transformer` 417）
**已经在 rlcore 的 `layers/` 里有对应类**（C1–C8 轮完成），不需要复刻，只需要"接上"。

当前状态约束：`chinesechess` **编译不过**（D1 分批进行中，`RL_CORE` 尚有 13 个文件 ~938 行错误），
所以"新实现 vs 旧实现"的直接对拍**暂时跑不了**；但可以像 `loss/` 那样把旧实现的
**数值口径抄进测试**当独立参考（`chinesechess/src/rl/diag.h` 已经这么用过）。

## 2. 落点与契约

### 2.1 目录（一个实现 = 一个类，规则 9）

```
rlcore/src/alg/
├── i_algorithm.h      # ★ 算法契约（下面列）
├── sample.h           # 交互样本（state/action/logp/value/reward/…），深拷贝语义
├── batch.h            # 从样本聚成批（含 mask/稀疏目标），无游戏依赖
├── bc.h               # 行为克隆（最小、先把管线打通）
├── dqn.h              # DQN（1-step TD + 目标网络）
├── double_dqn.h       # Double DQN（同族，单独类）
├── dpg.h              # DPG 基座
├── ddpg.h  drpg.h  mpg.h  convpg.h
├── sac.h              # SAC / AlphaZero 变体
├── ppo.h              # PPO（最大，最后做）
└── selfplay.h/.cpp    # 已有（自对弈循环），保留
```

### 2.2 `iAlgorithm` 契约

```cpp
namespace RL { namespace alg {
struct ActOut { int action = -1; float logp = 0.0f; float value = 0.0f; };   /* 决策出参 */
struct UpdateStats { float loss = 0, policyLoss = 0, valueLoss = 0, entropy = 0, gradNorm = 0; };

class iAlgorithm
{
public:
    virtual ~iAlgorithm() = default;
    virtual const char *name() const = 0;
    /* 决策：state (1,inDim)；legal 可为空表示全合法 */
    virtual ActOut act(const Tensor &state, const facilities::MaskBits *legal, Rng &rng) = 0;
    /* 训练一步：batch 已在内部缓冲；返回读数 */
    virtual UpdateStats update() = 0;
    /* 参数登记（优化器、存盘、诊断共用；顺序固定） */
    virtual std::vector<Tensor *> params() = 0;
    virtual std::vector<Tensor *> grads() = 0;
    virtual void zeroGrad() = 0;
    virtual int64_t paramCount() const = 0;
};
}}
```

硬约束：
- **不含任何游戏常量**：输入维、动作维、隐藏宽全部由构造参数注入（`LayerGraph` 的反例闸门同样适用于 `alg/`）；
- **数值全走** `RL::linalg` / `layers::iLayer` / `loss::iLoss` / `optim::iOptimizer` / `policies::`；
  算法类里**不许**出现裸三重循环或自己写的 softmax；
- **样本与缓冲一律深拷贝**（见 `docs/tensor_v1_to_v2_semantic_breaks_2026_12.md` 的第 1/3 条：
  否则"TD 目标写进前向输出""整条轨迹共用一块内存"这类静默错误会重现）；
- 诊断读数（熵/CE/KL/覆盖率）走独立的小结构，不进算法类的热路径。

## 3. 分阶段计划与验收

| 阶段 | 内容 | 验收（可复跑读数） |
|---|---|---|
| **A1** | `i_algorithm.h` + `sample.h` + `batch.h` + **`bc.h`** | ①BC 的 loss/梯度 = `loss::CrossEntropy` 的 FD 闸门（打印最坏点）；②固定 seed 的前向 golden；③`paramCount` 与手工装配逐项相等；④样本深拷贝闸门（改副本不影响原样本） |
| **A2** | `dqn.h` + `double_dqn.h` | ①1-step TD 目标与"抄进测试的标量参考"逐项比；②目标网络参数 `τ=1` 时与源网络逐位相同、`τ=0` 不变（Polyak 语义闸门）；③`ε-greedy` 在固定 seed 下的动作序列 golden；④FD 闸门（价值梯度） |
| **A3** | `dpg.h` + `ddpg.h`/`drpg.h`/`mpg.h`/`convpg.h` | ①确定性策略的 `dQ/da` 与差分闸门；②目标网络 + 软更新语义闸门；③各变体的差异点（噪声/双 critic/延迟更新）逐项断言 |
| **A4** | `sac.h` | ①双子 critic + 最小熵温度 α 的自动调节梯度 FD 闸门；②重参数化的 `logp` 与标量参考比；③策略熵读数的 golden |
| **A5** | `ppo.h` | ①clip 目标、GAE、价值损失、熵奖励**逐项**与标量参考比（旧 `ppo.h` 的口径抄进测试）；②ratio 在 `oldLogp==logp` 时必须严格为 1（数值闸门）；③梯度裁剪三模式的 `policies::` 标签路径；④与旧实现的对拍**等 chinesechess 能编后补**（记为 A5b） |

每阶段单独提交，标题带读数。跨阶段不变的门：`ctest` 全绿（当前 29 → 逐阶段增）、编码闸门 OK。

## 4. 风险与决策

| # | 风险/决策 | 处理 |
|---|---|---|
| R1 | **与旧实现的对拍要等 chinesechess 能编**（D1 还剩 attention/net/conv2d 等 13 文件） | 现阶段用"把旧口径抄进测试当独立标量参考"（`loss/` 已用此法，效果良好）；A5b 记为后续补对拍 |
| R2 | 旧实现 4735 行的 PPO 里有大量**棋类专用**逻辑（升变头、MoE aux、诊断） | 复刻时**只取算法本体**；棋类专用部分留在棋侧，通过注入的 backbone/头拿输入 |
| R3 | `samplebank.hpp`/`seq_adapter.hpp`/`mixed_opponents.hpp` 这类"训练器级"组件易被忽略 | A1 先把 `sample/batch` 做对，A2 起再把"对手混合""序列适配"作为独立可选组件逐步接 |
| R4 | 复刻会不会变成"又一套并行实现"（规则 9 的重复实现问题） | 目标就是让 rlcore 成为**唯一权威实现**；旧文件在 D1/C3 完成后删除（对应台账 C8：删 `nn/legacy`、后续删 `rl/` 下的旧算法文件）。本轮**不删**旧文件 |
| R5 | 循环单元（mamba/gru/lstm/ssm 2103 行）算不算"RL 算法" | 算**骨干/组件**，不属于本轮算法复刻；登记为 `layers/recurrent/` 的后续项（规则 9 目录树里本来就留了 `recurrent/`） |

## 5. 顺序与理由

`BC → DQN 家族 → PG 家族 → SAC → PPO`：
先做最小的 BC 打通"算法类 + loss/ + optim/ + LayerGraph"整条管线；DQN 家族只加目标网络与
bootstrapping；PG 家族加策略梯度与动作噪声；SAC 加双 critic 与温度；PPO 最大、
也最依赖前面几阶段打好的批/优势/裁剪基础设施。**PPO 放最后不是因为不重要，而是因为它会
复用 A1–A4 的全部积木**（评价：`ppo.cpp` 里一半代码在干"批处理 + 优势 + 诊断"，这些应该
在 A1/A2 就沉淀到 `batch.h`）。
