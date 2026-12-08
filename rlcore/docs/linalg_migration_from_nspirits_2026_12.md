# N-spirits `basic/linalg.cpp` 迁移评估（2026-12，评估稿，未实施）

> 参考实现：`E:\home\code\N-spirits\basic\linalg.cpp`（1 167 行，`namespace LinAlg`，
> 纯标量循环、值语义 `Tensor`（2-D、`totalSize`/`val` 连续））。
> 目标：挑出对 **rlcore 的 RL 训练/推理**真有用、且值得进 `RL::linalg` 的部分。
> 原则：**借语义与测试用例，不借实现** —— 数值内核一律走 rlcore 已有的
> `simdops`（`dot`/`gemv*`/`mm_*`），否则等于用标量循环把性能换回去。

---

## 1. 它的函数面（实测清单）

| 组 | 成员 |
|---|---|
| 逐元素二元 | `add / sub / mul / div`（写出参）、`lerp`（标量混合，含原地版） |
| 逐元素一元 | `abs / sqrt / exp / sin / cos / tanh`（返回新张量） |
| 归约/度量 | `dot / product / cosine / normL1 / normL2 / normLp / normL8` |
| 统计 | `mean`（列均值）/ `variance`（列方差，除以 rows = 有偏）/ `cov` / `gaussian` |
| 矩阵小工具 | `eye / upTriangle / lowTriangle / trace / diag / diagInv / transpose` |
| 行/列操作 | `exchangeRow / exchangeCol / embeddingRow / embeddingCol` |
| 采样 | `bernoulli`（按 p 生成 0/1）、`gaussian1`（N(mu,sigma)） |
| 分解/求解 | `invert / inv / det / rank / eigen / QR::{solve,iterate,eigen} / LU::{solve,inv} / SVD::{solve,normalize,qrIteration} / Cholesky::solve / gaussSeidel / GaussianElimination::{solve,evaluate} / lineRegression / xTAx / USVT / PCA::{solve,project}` |
| 其它 | `Interplate::{lagrange,newton}`、`Kernel::{rbf,laplace,tanh,polynomial}` |

---

## 2. 分级：值得迁 / 可选 / 不迁

### P0 —— 真会用，建议迁（但要按我们的约定重写签名）

| 项 | 为什么有价值 | 迁移要点 |
|---|---|---|
| `lerp(x1,x2,α)` + 原地版 | **EMA / Polyak 目标网 / 软目标混合**（PPO 的 target、模型平均）都是它 | 保持"原地版优先"，另给 `lerpTo(out, x1, x2, α)`；N 维 + 任意 stride |
| 列 `mean` / `variance` | LayerNorm/RMSNorm 的前向刚需（batch 维在行、特征在列） | 明确是**有偏**（除以 rows，与其一致）；支持 stride 视图；N 维按指定轴 |
| `eye` / `upTriangle` / `lowTriangle` | 因果掩码（attention）、含/不含对角线的差别正好是 `upTriangle` vs `eye|upTriangle`；也是"已知答案"的测试矩阵 | `upTriangle` 是**严格**上三角（j > i，不含对角线），文档要写死 |
| `dot` / `cosine` / `normL1` / `normL2` | 诊断与闸门：EV/KL/校准、参数一致性（BC 保真度）、梯度范数 | 走 `simdops::dot`（多累加器口径）而不是它的标量循环；与旧读数的差异属 C3，不能当逐位基准 |
| `add/sub/mul/div` 出参版 | 残差连接、MoE 加权、损失组合 | **必须加广播 + 累加语义**（我们的约定是 `+=`，它的是覆盖），否则等于引入两套口径 |
| `exchangeRow/exchangeCol/embeddingRow/embeddingCol` | MoE 路由的 gather/scatter、采样目标构造、行洗牌（shuffle 增强） | 用我们的视图 + 索引实现（零拷贝/一次拷贝），不做通用 2-D 假设 |

### P1 —— 可选（有用但要额外设计）

| 项 | 说明 |
|---|---|
| `bernoulli` / `gaussian1` 采样 | dropout mask、探索噪声。**不要**照抄它的全局 `Random::engine`；rlcore 已有可复现 `Rng`（`nn_tensor`），采样必须挂在我们自己的 `Rng` 上，否则同种子可复现会被破坏 |
| `trace` / `diag` / `diagInv` | 参数诊断（Fisher/曲率近似）偶尔用；`diagInv` 是逐元素倒数，注意零元素保护 |

### P2 —— 不建议迁（不在训练路径，维护成本高）

`invert / inv / det / rank / eigen / QR / LU / SVD / Cholesky / gaussSeidel /
GaussianElimination / lineRegression / xTAx / USVT / PCA / Interplate / Kernel(rbf…)`

理由：
1. RL 训练/推理路径**不需要矩阵求逆与分解**（梯度训练不需要；我们也没有二阶优化器）。
2. 这些是数值上最易出错的一类代码（它自己的注释里就写着迭代次数与 eps 的经验值），
   迁进来要背一整套回归用例；而我们当前的验收口径是"逐位对拍/容差"，不覆盖它们。
3. 真要做"值不值得"这类分析，正确做法是**放探针**（`rlcore/test` 或 `chinesechess/test`
   的 probe），用 double 参考实现，不进 `RL::linalg` 的公共面。
4. `Kernel::{rbf,laplace,polynomial}` 与 `Interplate` 与本项目无关（N-spirits 的流体/核方法场景）。

---

## 3. 迁移时必须处理的口径差异（比函数本身更重要）

| 差异 | 影响 |
|---|---|
| **出参 vs 返回值** | 它多返回新张量（分配密集）；我们的 linalg 一律"累加到出参"（与 `simdops`/旧 `MM::` 一致）→ 迁过来是**重写签名**，不是复制 |
| **2-D 连续假设** | 它假设 `totalSize`/`val` 连续 2-D；我们是 N 维 + stride 视图 → 必须按 `shape()/stride()` 遍历（`reduce.h` 的 odometer 就是为此写的） |
| **标量 vs SIMD 累加** | 它 `dot` 是标量 k 升序；我们的 `simdops::dot` 多累加器 → 结果不逐位相同（C3）。**不要**拿它的输出当 golden |
| **有偏方差** | 它 `variance` 除以 rows（有偏）；我们生产 LayerNorm 也是有偏（`tensor.hpp` 注释确认）→ 语义一致，可沿用，但文档要写明 |
| **全局 RNG** | 它的采样用全局 `Random::engine`；我们要求同一个 `Rng` 可复现（AGENTS 规则 7 的教训） |

---

## 4. 建议的落地顺序（每步都能独立验收）

| 步 | 内容 | 验收 |
|---|---|---|
| L1 ✅ | `rlcore/src/linalg/elementwise.h`：`addTo/subTo/mulTo/divTo`（广播 + 累加）、`scaleTo`、`lerpTo/lerpInPlace`、`copyTo` | 已落地：`test_rlcore_ops` [1] 段（累加语义、`(1,3)×(2,3)` 广播、转置视图操作数、错误路径） |
| L2 ✅ | `rlcore/src/linalg/stats.h`：`columnMean/columnVariance`（有偏）、`dot/cosine/distL1/distL2`（`dot` 走 `simdops::dot`） | 已落地：`test_rlcore_ops` [2] 段 —— 90×64 列统计对 double 参考；**非连续列切片视图**（行跨距 128）与连续一致；dot/cosine 对 double 参考 |
| L3 ✅ | `rlcore/src/linalg/matops.h`：`eye/upTriangle/lowTriangle/trace/diag`、`exchangeRow/Col`、`selectRow`、`copyRowInto` | 已落地：`test_rlcore_ops` [3] 段 —— 1/0 模式逐项精确相等；**因果掩码 = `eye + lowTriangle`（j ≤ i）**，`upTriangle` 是未来位（j > i），已用断言写死 |
| L4 ✅ | 采样：`rlcore/src/linalg/sampling.h` 的 `bernoulliInto/gaussianInto`（Box–Muller，只用 uniform01）/`dropoutMaskInto`（inverted dropout）；rng 由调用方传入、模板化不依赖 `nn` | 已落地：`test_rlcore_sampling` **19 断言 0 失败**；闸门是**同种子逐位相同**（含"形状无关"：4096 与 64×64 同序列、交替调用顺序可复现）；读数 bernoulli p=0.30→0.3045，gaussian μ=2/σ=0.5→1.9987/0.5038 |

**L1–L4 合计读数**：`test_rlcore_ops` **434 断言 0 失败** + `test_rlcore_sampling` **19 断言 0 失败**；rlcore `ctest` **9/9**。

## 5. 不做

- 不迁分解/求解类（见 P2 的四条理由）。
- 不复制它的标量内核去替换 `simdops`。
- 不引入它的 `Tensor` 值语义（我们有 `RL::Tensor` 视图语义，T2 已定）。
