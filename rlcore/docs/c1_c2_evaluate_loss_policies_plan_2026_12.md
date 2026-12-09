# C1/C2 评估：`nn/` 装配 + `evaluate/` 执行计划 + `loss/`、`policies/` 类化

> 规则 10 要求的四段（现状测绘 / 落点与契约 / 分阶段验收 / 风险与决策）。
> 本文写于动手之前；执行后逐段回填读数。

## 1. 现状测绘（实测数字，2026-12）

`rlcore/src` 各目录规模：

| 目录 | 文件 | 行数 | 备注 |
|---|---|---|---|
| `backends/` | 24 | 12803 | GPU/SIMD（已验收） |
| `layers/` | 14 | 4061 | 新栈组件类（`iLayer`） |
| `nn/` | 8 | 2820 | **老棋 Net 的迁移物**，见下 |
| `data/` | 7 | 1566 | Tensor/Shape/Storage/codec |
| `linalg/` | 9 | 1256 | 数值算子 |
| `alg/` | 2 | 772 | 只有 `selfplay` |
| `optim/` | 5 | 588 | 八个优化器类（已验收） |
| `search/` | 2 | 560 | MCTS |
| `data_copy/` | 2 | 224 | DeviceBuffer |
| `facilities/` | 1 | 138 | MaskBits |
| `env/` | 1 | 86 | 环境接口 |
| **`loss/`** | **0** | **0** | **不存在** |
| **`policies/`** | **0** | **0** | **不存在** |
| **`evaluate/`** | **0** | **0** | **不存在** |

### 1.1 `nn/` 的真实内容（与规则 9 冲突的三处）

`nn/nn_net.h` 声明 `INet` / `NetOut{Tensor policy(4096 logits), float value, Tensor promo(4), float moeAuxLoss}`
/ `enum class Backbone{MLP, Transformer, MoE}` / 全局 `makeNet(cfg, rng)`，
`NetConfig` 里 **`stateDim=1280`、`actionDim=4096`、`boardSquares=64`、`usePromoHead`** 全是
中国象棋的常量。`nn/nn_layers.h` 又定义了一套 `struct Linear/LayerNorm/MultiHeadAttention/FeedForward`。

⇒ 三处违反规则 9：
1. **硬编码动作/棋盘维度**（规则 9 明令禁止 rlcore 层硬编码 `8100`/`4096` 这类常量）；
2. **一个实现两个类**：`nn::Linear` 与 `layers::Linear`、`nn::MultiHeadAttention` 与
   `layers::MultiHeadAttention` 并存（4061 vs 2820 行里有一半是重复实现）；
3. **装配与执行混在一起**：`nn_net.cpp`（1213 行）同时做建网、前向编排、promo 头、
   mask·softmax 采样、MoE aux、存盘 —— `evaluate/` 不存在，buffer 复用只能靠各函数内部临时分配。

### 1.2 `loss/` 的散落位置

| 实现 | 位置 | 行数/形态 |
|---|---|---|
| `maskedCrossEntropy` | `chinesechess/src/rl/bc.h:139` | 自由函数 |
| PPO 的 clip/价值/熵项 | `chinesechess/src/rl/ppo.h`（≈4.7k 行文件内联） | 内联表达式 |
| `CrossEntropy::df` 口径 | 被 `backends/gpu/backend.hpp` 引用（`e = −t/p`，喂 Softmax 雅可比转置后得 `p·Σt − t`） | 语义已固定但无类 |
| 标量参考实现 | `chinesechess/src/rl/diag.h:81/103/119` `entropy/crossEntropy/klDivergence` | 独立的 double 循环（**可当对拍基准**） |

⇒ loss 没有对象：算法类直接写表达式，无法单独对拍，也无法复用。

### 1.3 `policies/` 的替代品现状

变体目前靠**枚举 + switch**（`ActKind`、`GateActivation`、`GateStructure`、`GradClipMode`）
散在 `layers/`、`optim/`、`backends/` 里；规则 9 要求"变体走 `policies/` 的编译期策略标签，
禁止 `#ifdef` 或模式字符串在一条路径里堆分支"。现在没有 `#ifdef`，但有运行时 switch。

## 2. 落点与契约

### 2.1 `evaluate/`：执行计划（MetaNN 的 eval_plan 思路）

```cpp
namespace RL { namespace evaluate {
/* 一个"层图"的执行计划：只做**布局与缓冲复用**，不碰数值口径。
   与 layers::iLayer 解耦：计划只认 (id, 输入形状, 输出形状, 是否需要缓存)。 */
struct Slot { std::size_t bytes = 0; std::size_t ringIndex = 0; };   /* 复用的缓冲槽 */
class EvalPlan
{
public:
    struct Step { int layer = -1; std::vector<int> inputs; std::vector<int> outputs; };
    /* 按拓扑顺序登记一层；返回该层的输出句柄（后续层用它当输入）。 */
    int addLayer(int layerIndex, std::vector<int> inHandles, std::size_t outElems, bool keep);
    bool finalize();                 /* 算引用计数 → 分配槽 → 给出 peakBytes */
    std::size_t peakBytes() const;   /* 复用后的峰值 */
    std::size_t naiveBytes() const;  /* 不复用的峰值（对照） */
    std::size_t bufferCount() const; /* 实际分配次数 */
    const std::vector<Step> &steps() const;
};
}}
```

契约：
- **不拥有权重、不做数值**：数值仍由 `layers::iLayer` 提供；
- `keep=false` 的中间量在最后一个消费者之后**归还槽**（引用计数），因此 `peakBytes < naiveBytes`；
- 计划可复跑（同一 plan 多次 forward/backward，缓冲原地重用）→ 这正是 `evaluate/` 存在的理由。

### 2.2 `nn/`：装配（`LayerGraph` / `NetBuilder`）

```cpp
namespace RL { namespace nn {
/* 装配与执行分离：LayerGraph 只做"挂层 + 登记参数"，执行交给 evaluate::EvalPlan。 */
class LayerGraph
{
public:
    explicit LayerGraph(int64_t inputElems);
    int add(std::unique_ptr<layers::iLayer> layer, bool keepOutput = false);
    void connect(int from, int to);            /* 显式连边（默认串行） */
    const std::vector<layers::iLayer *> &layers() const;
    std::vector<Tensor *> params();            /* 按固定顺序摊平（供优化器/存盘） */
    int64_t paramCount() const;
    /* 拓扑顺序 + 形状推导，生成/复用一份 EvalPlan */
    bool build(EvalPlan &plan) const;
};
/* 骨干工厂：只做组装的语法糖，不硬编码动作维度（维度由调用方注入）。 */
std::unique_ptr<layers::iLayer> makeMlp(int64_t in, int64_t hidden, int64_t out, ActTag);
std::unique_ptr<layers::iLayer> makeTransformerStack(int64_t dim, int heads, int layers, ...);
}}
```
- **禁止**出现 `4096/1280/64/8100`：维度一律由参数注入（规则 9）。
- `nn/nn_net.*`、`nn/nn_layers.*` 标 `[[deprecated]]` 并移入 `nn/legacy/`（**待决策**，见 §4）。

### 2.3 `loss/`：类 + 值 + 梯度

```cpp
namespace RL { namespace loss {
class iLoss {                     /* 只管"标量值 + 对输入的梯度"，不管优化器 */
public:
    virtual const char *name() const = 0;
    virtual float value(const Tensor &pred, const Tensor &target,
                        const Tensor *mask = nullptr) const = 0;
    virtual Tensor grad(const Tensor &pred, const Tensor &target,
                        const Tensor *mask = nullptr) const = 0;   /* 与 pred 同形 */
    virtual ~iLoss() = default;
};
class CrossEntropy : public iLoss { ... };        /* 支持稀疏目标（Σt<1）与 mask */
class SoftmaxCrossEntropy : public iLoss { ... }; /* 内部做过 softmax 的复合版（df=−t/p） */
class Mse : public iLoss { ... };
class Huber : public iLoss { ... };               /* 价值头的稳健损失 */
class EntropyBonus : public iLoss { ... };        /* −β·H(p)，只给梯度 */
class KlDiv;                                      /* 与参考策略的 KL（PPO 里常用） */
}}
```
对拍口径：`value` 与 `diag.h::crossEntropy/entropy/klDivergence`（独立 double 标量实现）
逐项比；`grad` 逐项与中心差分 + 棋盘侧 `maskedCrossEntropy` 的解析梯度比。

### 2.4 `policies/`：编译期标签

```cpp
namespace RL { namespace policies {
struct Gelu { static constexpr const char *name() { return "gelu"; } template<class... A> static auto f(A&&... a) ... };
struct Relu { ... }; struct Tanh { ... }; struct Identity { ... };     /* 激活标签：f + df 都有 */
struct GateSoftmax { ... }; struct GateLogistic { ... };               /* MoE 门控标签 */
struct ReductionMean { ... }; struct ReductionSum { ... };             /* loss 归约标签 */
struct ClipPerTensor { ... }; struct ClipGlobal { ... }; struct ClipNone { ... }; /* 梯度裁剪标签 */
}}
```
契约：标签是**空类型 + static 函数**，`constexpr` 名字用于日志/存盘；`layers/`、`loss/`、`optim/`
以模板参数或 `using` 别名引用它们；保留现有 `ActKind`/`GradClipMode` 枚举作为**运行时**入口
（向后兼容），但新增代码只走标签。

## 3. 分阶段计划与验收

| 阶段 | 内容 | 验收（可复跑读数） |
|---|---|---|
| **S1** | `evaluate/EvalPlan`（引用计数 + 槽复用） | 新测试：①线性链 N=8 层，`peakBytes/naiveBytes` 比值打印；②FD 闸门（计划执行 vs 逐层直接执行，逐位/1e-6）；③同一 plan 跑 100 次，分配次数不增长 |
| **S2** | `nn::LayerGraph` + `makeMlp/makeTransformerStack` | ①`paramCount()` 与手工装配逐项相等；②前后向与手工逐层调用 1e-6 对拍；③**反例闸门**：`LayerGraph` 不含任何 4096/1280/64 常量（用源串搜索验证） |
| **S3** | `loss/`（CE、SoftmaxCE、MSE、Huber、熵、KL） | ①`value` 与 `diag.h` 的 double 标量参考逐项比（1e-6 相对）；②`grad` 与中心差分（打印最坏点）与 `maskedCrossEntropy` 解析梯度；③稀疏目标 Σt<1 的语义闸门（不是 `p−t`） |
| **S4** | `policies/` 标签 + `layers/` 接入 | ①每个标签的 `f/df` 与现有 `linalg` 实现对拍逐位；②`layers::FeedForward` 用标签实例化后与 `ActKind` 版本 1e-6 对拍；③日志里 `name()` 字符串稳定 |
| **S5** | 文档 + 台账回填 + 提交 | `architecture.md` §layers/§evaluate 更新；`backlog_2026_12.md` C1/C2 标 ✅；`ctest` 全绿；编码闸门 OK |

每阶段单独提交（中文标题写清"做了什么 + 量到什么读数"）。

## 4. 风险与待决策点

| # | 风险/决策 | 建议 |
|---|---|---|
| R1 | `nn::Linear/MHA` 与 `layers::Linear/MHA` 重复实现 | ✅ **已执行方案①**（用户拍板）：`nn_net.{h,cpp}`、`nn_layers.{h,cpp}` 已 `git mv` 到 `nn/legacy/`，类/入口均标 `[[deprecated("nn/legacy: 用 … 取代")]]`；`nn_tensor/nn_simd` **留在 `nn/`**（`optim/clamp.h` 要 `nn::Rng`、`test_rlcore_sampling` 也在用）。读数：构建 0 error、**C4996 警告数 0**（见下）、`ctest 29/29`、编码闸门 738 文件 OK |
| R2 | `nn_net.h` 里的 4096/1280/64 硬编码 | 随 R1 一起处置；新的 `LayerGraph` 不含任何游戏常量（S2 有反例闸门） |
| R3 | `loss/` 与 `ppo.h` 内联损失的重复 | 先做**类**与对拍，**不动** `ppo.h`（D/C3 迁移时再切换），避免同轮改两处 |
| R4 | `policies/` 与现有枚举并存会不会又变成"两套" | 枚举只留作运行时入口，新代码只走标签；`architecture.md` 写死这条 |
| R5 | `EvalPlan` 的槽对齐/复用策略 | 只做**按元素数**的保守复用（不做偏移打包），保证不同层形状可共存；读数达不到预期就如实记录，不硬凑 |

## 5. 与其它待办的接口

- `alg/`（C3，PPO 迁入）会直接用 `loss/` 的类与 `policies/` 的裁剪标签；
- `evaluate/` 是设备侧直通（A2：减少内核启动）在 CPU 侧的对偶形态 —— 主机侧先把"编排与缓冲"
  规划好，再谈把整条链搬到设备；
- B4（Encoder/SeqTransformer 设备版）可以用 `nn::LayerGraph` 描述结构、用 `DeviceTransformer`
  执行，两者不冲突。
