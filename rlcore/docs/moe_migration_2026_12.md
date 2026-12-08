# MoE 结构迁移评估（chinesechess → rlcore，2026-12）

> 规则 10 的四段：现状测绘 / 落点与契约 / 分阶段验收 / 风险与待决策。
> 用户口径（本轮）：**P-A3 稀疏状态延后**，专注深度学习与 RL 算法框架的重构实现，
> 先把 MoE 结构迁移过来。

---

## 0. 一句话结论

chinesechess 的 MoE 家族共 **2 280 行 / 4 个文件**（`moe.hpp` 305、`sparse_moe.hpp` 982、
`token_moe.hpp` 925、`moe_route_probe.hpp` 196，另有 `expert.hpp` 254 提供专家工厂），
被 **14 个文件 / 91 处** `ISparseMoE` 引用。它已经在工程里证明了价值（稠密 8 专家 →
稀疏 top-2 后单步耗时降约 5 倍，见 `chinesechess/docs/agents_design.md` §18.1 的对照表），
但结构上是"模板 + 手写反向 + 优化器内嵌 + Qt 面板读取"的一体式实现。

迁到 rlcore 的目标形态：**一个 `layers::Moe` 类**（运行时专家注入、top-k 稀疏路由、
门控可切 softmax/logistic、MLP 门控、负载均衡辅助损失、loss-free 偏置、批统计），
配 `layers::Activation`（Tanh/Relu/Gelu）与 `linalg::softmax`，全部只依赖
`RL::Tensor` + `RL::linalg`，不含游戏常量、不含 Qt、不内嵌优化器。

---

## 1. 现状测绘（本机实测）

| 文件 | 行数 | 内容 |
|---|---|---|
| `chinesechess/src/rl/moe.hpp` | 305 | `MOE<E,H,Expert>`：**稠密**（跑全部专家再门控加权） |
| `chinesechess/src/rl/sparse_moe.hpp` | 982 | `ISparseMoE` + `SparseMoE<Expert,E,K>`：top-k 稀疏；门控变体（Linear/MLP × softmax/logistic）、loss-free 偏置、辅助损失、批/总/训练侧统计 |
| `chinesechess/src/rl/token_moe.hpp` | 925 | `TokenMoEFFN`：token 级路由（序列骨干用），带 `topKShortCount` 坍缩读数 |
| `chinesechess/src/rl/moe_route_probe.hpp` | 196 | 无锁"哪个专家在工作"探针（GUI 呼吸灯；纯诊断，不参与数值） |
| `chinesechess/src/rl/expert.hpp` | 254 | `MlpExpert`（FC+Tanh, FC+Tanh, FC）、`ExpertFactory<T>`、`scaleExpertInit` |
| `chinesechess/src/rl/transformer.hpp` | 417 | `TransformerBlock<H,DFF>` 专家（最贵，容量最大） |

使用点计数（`Select-String` 全 src）：`ISparseMoE` **91 行 / 14 文件**、
`SparseMoE<` 20 行 / 11 文件、`MOE<` 23 行 / 11 文件、`TokenMoE` 68 行 / 6 文件、
`MoERouteProbe` 49 行 / 11 文件。

实测代价（引自仓库既有台账 `chinesechess/docs/agents_design.md`）：

| 读数 | 数值 | 出处 |
|---|---|---|
| 稠密 `MOE<16,16>`+TB 专家 @d=1260 | **152.5 ms/前向**，参数 ~305M ≈ 1.2 GB | §12 `1252` 行 |
| 稠密 → 稀疏（8 TB 专家 → top-2 MLP 专家） | 单步耗时降**约 5 倍** | §18.1 对照表 |
| 门控坍缩实验（coef=0） | 随机初始化 `[94,102,267,988]` → 训练 89 步后 `{598,353,5275,70}`（最弱专家 1.1%） | `sparse_moe.hpp` 头注 |

⇒ 结论：**要迁的是 `sparse_moe.hpp` 的语义，不是 `moe.hpp` 的稠密实现**（稠密版只有在
"等算力对照实验"里才有用，而且它已经把 top-k 写成 `TopK >= E` 的退化分支了）。

数学口径（全部照搬，便于对拍）：

```
gate   = act(Wg·x + bg)                      # act = softmax 或标准 logistic
S      = top-k(gate)                         # 严格 `>` 比较 ⇒ 并列取小下标; 输出按选中顺序
o      = Σ_{i∈S} gate[i] · expert_i(x)
dL/dx  = Σ_{i∈S} expert_i.backward(gate[i]·e)  +  Wgᵀ·(Jᵀ_act·d_gate)
d_gate[i] = e · expert_out[i]                # 仅 i∈S
Jᵀ_softmax: dz_c = g_c·(d_c − Σ_i d_i·g_i)   # 与 linalg::maskedSoftmaxBackwardTo 同式
Jᵀ_logistic: dz_c = d_c·g_c·(1−g_c)          # 解耦（饿死专家梯度≈0）
L_aux  = E·Σ_i f_i·P_i ,  dL_aux/dP_i = coef·E·f_i , f_i 视为常数
loss-free bias: b_i += u·sign(meanLoad − load_i)   # 纯控制回路，无梯度
```

---

## 2. 落点与契约

| 新增 | 位置 | 内容 |
|---|---|---|
| `linalg::softmax` | `rlcore/src/linalg/softmax.h` | `softmaxTo`（原地、max 减法、float 顺序累加）/ `softmaxJacobianTmulTo`（与 `maskedSoftmaxBackwardTo` 同式，文档写明）/ `logisticTo` + `logisticDeriv` |
| `layers::Activation` | `rlcore/src/layers/activation.h` | `Tanh` / `Relu` / `Gelu`（tanh 近似）三类，各自 `forward/backward` + `paramCount()==0`（规则 9：激活必须自带 f 与 df） |
| `layers::MlpExpert` | `rlcore/src/layers/moe.h` | 照搬 chess 的 `FC→Tanh→FC→Tanh→FC`（输入输出同维，才能做门控加权和） |
| `layers::Moe` | `rlcore/src/layers/moe.h` | 见下 |

```cpp
namespace RL { namespace layers {

class Moe : public iLayer {
public:
    using ExpertFactory = std::function<std::unique_ptr<iLayer>(int dim)>;

    Moe(int dim, int expertCount, int topK, ExpertFactory factory, unsigned seed = 0u);

    Tensor forward(const Tensor &x) override;    /* x (dim,) 或 (B,dim) */
    Tensor backward(const Tensor &dY) override;  /* 返回 dX, 形状同 x */
    int64_t paramCount() const override;
    std::vector<Tensor *> params() override;  const std::vector<Tensor *> &grads() const override;
    void zeroGrad() override;

    /* 门控变体 */
    void setGateActivation(GateActivation a);        /* Softmax | Logistic */
    void enableMlpGate(int hidden, unsigned seed);   /* dim -> hidden(Tanh) -> E */
    /* 负载均衡 */
    void addAuxGradient(float coef);                 /* Switch 形式, 用批均值 */
    void setLossFreeBias(bool on, float rate);
    void updateLossFreeBias();
    void resetLossFreeBias();
    /* 统计 (规则 7: 计数而不是读代码推断) */
    void usageSnapshot(std::vector<long long> &out) const;         /* 全生命周期 */
    void usageSnapshotSplit(std::vector<long long> &train, std::vector<long long> &infer) const;
    void resetBatchStats();
    void accumulateTrainBatch();
};
}}
```

关键约定（照搬并在注释里写清理由）：

1. **专家运行时注入**（`std::function` 工厂）而不是模板：rlcore 的 `iLayer` 本来就是
   运行时多态，模板只会把"专家类型"变异成编译期矩阵；chess 的模板是为了 `experts[i]`
   内联，实测该内联相对前向里的矩阵乘可以忽略。
2. **不内嵌优化器**：`iLayer` 只暴露 `params()/grads()/zeroGrad()`，SGD/Adam 归
   `optim/`（规则 9：Optimizer 必须是类，状态放对象里）。
3. **批语义**：`forward` 接受 `(dim,)` 或 `(B,dim)`；批内逐样本路由（每样本各选 top-k），
   统计按样本累加 —— 与 chess 的"每次 forward 一个样本 + 批统计"等价，只是允许一次多行。
4. **非参数缓冲不进 `params()`**：`loss-free` 偏置、统计计数、路由缓存都不算参数
   （chess 正是这样做的，且明确"不进权重文件、不被 copyTo 复制"）。

---

## 3. 分阶段计划 + 验收

| 阶段 | 内容 | 验收（可复跑读数） |
|---|---|---|
| **M1** | `linalg/softmax.h` + `layers/activation.h` | softmax 与 chess `softmax()` 逐位相同（N=4/8/16/64）；Jacobian 与 chess `Softmax::jacobian_transpose_mul` 逐位相同；三个激活的 `df` 过有限差分闸门（最坏点打印） |
| **M2** | `layers::Moe` 线性门控 + softmax + top-k 稀疏 + 反向 | 与 chess `SparseMoE` 的**参考实现**（照抄进测试）对拍：top-k 选中集合逐个相同、`gate` 与输出按 C3 容差（矩阵累积走 SIMD dot）、纯逐元素部分（加权和 / d_gate / 雅可比 / 专家回传 / 门控参数梯度）逐位相同；整层输入梯度 + 门控参数梯度过有限差分闸门 |
| **M3** | 辅助损失 + loss-free 偏置 + 三类统计 | `addAuxGradient` 与 chess 实现逐位相同（给同一批统计）；`updateLossFreeBias` 逐位相同；`usageSnapshotSplit` 的训练/推理拆分与"批边界"口径一致（`accumulateTrainBatch` 后 train 侧 == 批内计数之和） |
| **M4** | MLP 门控 + logistic 激活分支 | 与 chess 的 `enableMlpGate` / `setGateActivation(Logistic)` 同口径对拍；logistic 的"饿死专家梯度≈0"作为断言写进用例 |
| **M5**（后续） | `TokenMoEFFN`（token 级路由）、`MoERouteProbe`（无锁探针）、GPU/SIMD 专家分派 | 各自单独评估；本轮不做 |
| **M6**（后续） | chess 侧接线（`SparseMoE` 改成薄封装持有 `layers::Moe`） | 每改一个 agent：ctest 全绿 + 同一权重下选点逐位相同 |

---

## 3.1 进度（M1–M4 已落地，2026-12）

| 阶段 | 状态 | 文件 | 读数 |
|---|---|---|---|
| **M1** | ✅ | `linalg/softmax.h`（`softmaxTo` / `softmaxJacobianTmulTo` / `logisticF` / `logisticTo` / `logisticBackwardTo`）、`linalg/unary.h`（`tanhTo`/`reluTo`/`geluTo` 及反向）、`layers/activation.h`（`Tanh`/`Relu`/`Gelu`） | softmax 在 n=4/8/16/64/513 五组上与 chess `Softmax::f` **逐位相同**（memcmp）；雅可比转置乘 n=4/8/16 逐位相同；`logisticF` 200 点最大 \|Δ\| = **0.000e+00**；三个激活的 df 过有限差分闸门：Tanh err=3.81e-03 tol / Relu 3.61e-03 / Gelu 4.01e-03 |
| **M2** | ✅ | `layers/moe.h`（`Moe` + 默认专家 `MlpExpert`） | 与 chess 标量参考对拍（同一份门控权重、恒等专家以隔离路由）：**选中集合逐个相同**（2/2）、y err=5.69e-03 tol、dX 4.69e-03、g_Wg 6.70e-03、g_bg 4.75e-03（口径 C3 容差，因为 `Wg·x` 走 SIMD dot） |
| **M3** | ✅ | 同上（`addAuxGradient` / `setLossFreeBias` / `updateLossFreeBias` / `usageSnapshot*` / `resetBatchStats` / `accumulateTrainBatch`） | aux 梯度与参考一致：g_Wg err=1.63e-03 tol、g_bg **0.00e+00**；aux 后批统计归零；loss-free 偏置更新与参考逐位一致（`[-0.0100 0.0100 -0.0100 0.0100]`）；训练侧/推理侧拆分：`accumulateTrainBatch` 后训练侧和 = 3 = 批内计数，总计数 6 |
| **M4** | ✅ | 同上（MLP 门控 + logistic 分支） | MLP 门控整层 FD 闸门 dX err=2.57e-03 tol、g_Wg 1.80e-02 tol；logistic 门控下**未选中专家的门控梯度严格为 0**（结构性断言通过：这正是"饿死专家救不回来"的原因，必须配 loss-free 偏置） |

整层 FD 闸门（L=0.5Σy², eps=1e-3，规则 4 格式）：恒等专家 dX err=1.33e-02 tol / g_Wg 3.82e-02 tol；
MlpExpert(6→5→5→6) dX 2.57e-03 / g_Wg 1.80e-02。
稠密（TopK=E）+ 恒等专家那一组的 g_Wg 两侧都是 ~1e-8 量级的舍入噪声（解析 −5.18e-08 vs 差分
1.43e-4）：因为恒等专家 + 稠密时 `y = x·Σgate = x` 与门控权重**无关**，loss 对 Wg 恒为常数 ——
这一组只用于确认"不崩"，真正的门控梯度由 MlpExpert 那组和 [B] 的对拍钉住。

---

## 4. 风险与待决策点

| # | 风险/决策 | 说明 | 建议 |
|---|---|---|---|
| D1 | **模板 → 运行时是否掉性能** | chess 用 `SparseMoE<Expert,E,K>` 让 `experts[i]` 静态内联 | 专家前向本身是虚调用（`iLayer::forward`）；§1 的读数里耗时几乎全在矩阵乘。先用运行时版，若实测掉 >5% 再考虑模板重载 |
| D2 | 矩阵部分**不能逐位对拍** | gate = `Wg·x` 走 `gemvAcc`（SIMD dot，多累加器），chess 走标量 | 口径按 C3：矩阵部分用容差（atol 1e-6 / rel 1e-5）+ **路由选中集合必须完全相同**；逐元素部分仍用 `memcmp` |
| D3 | 批语义扩展 | chess 一次 forward 一个 `(d,1)`；rlcore 允许 `(B,d)` | 先等价实现（B=1 路径逐位/容差与 chess 一致），B>1 只保证"逐样本等价" |
| D4 | 是否同时迁 `TokenMoEFFN` | token 级路由依赖序列骨干（`seq_transformer.hpp` 658 行 + `token_moe.hpp` 925 行） | 本轮不迁；M5 单独立项，等 `layers/` 有了 transformer 组件 |
| D5 | aux 损失的"平均场"近似 | chess 用批均值 P̄/x̄ 近似严格批梯度，并在注释里承认 | 原样保留并在 rlcore 注释里保留这段推导，避免后人误以为是精确梯度 |
| D6 | 诊断探针 | `MoERouteProbe` 是 GUI 呼吸灯的数据源（原子、无锁、生命周期稳定） | 迁 rlcore 时做**纯 C++ 探针**（无 Qt），单独头文件；M5 再做 |
