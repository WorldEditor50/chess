# B4 评估：设备侧 `TransformerEncoder` 的组装与对拍（规则 10 的样板）

> 结论先行：**可以照搬现有积木拼出来，不需要新内核**。落点是一个薄组装层
> `gpu::DeviceEncoder`（≈300 行，含注释），加一个对拍闸门 `test_rlcore_gpu_encoder`。
> 下面四段按 AGENTS.md 规则 10 的要求写：现状测绘（实测数字）→ 落点与契约 →
> 分阶段计划与验收 → 风险与待决策。

## 一、现状测绘（2026-12 实测）

| 对象 | 位置 | 行数 | 内容 |
|---|---|---|---|
| `layers::TransformerEncoder` | `rlcore/src/layers/transformer_encoder.h` | **308** | 位置嵌入（首次前向按 T 分配，`initUniform(±0.02)/√D`）+ `layers` 个 `layers::Transformer`（pre-LN 块）+ 可选 final `LayerNorm`（eps=1e-5） |
| `layers::Transformer`（块） | `rlcore/src/layers/transformer.h` | **234** | pre-LN 块：LN1→MHA→(+bias)→残差→LN2→FFN(GeLU)→(+bias)→残差 |
| `gpu::DeviceTransformer` | `rlcore/src/backends/gpu/transformer.{hpp,cpp}` | 110 + **459** | **单块**设备实现，逐头融合 attention（`k_attn_sm` 一次启动）+ 6 个 `GpuMatrix` + 7 个小向量；已有 `setParams/forwardTo/backwardTo/trainStepDevice/downloadWeights/downloadGrads` |
| 已具备的设备内核 | `backend.{hpp,cpp}` | — | `layernorm_forward_dev`/`layernorm_backward_dev`（A1 新加）、`add_bias_dev`、`vec_add`、`copy_cols_device`、`gelu_*`、`mm_*` |
| 现有对拍读数 | `test_rlcore_gputransformer` | **45 项 / 0 失败** | 单块前向/反向/参数梯度 vs CPU `layers::Transformer`，相对容差 1e-5；含 A1 的上传计数闸门 |

**缺口只有三处**（没有一处需要新内核）：

1. **位置嵌入**：设备侧没有；(T,D) 的逐元素加法已有 `vec_add`，位置缓冲就是一个
   `GpuAct`；
2. **N 层堆叠**：设备侧只有单块；堆叠就是 `std::vector<gpu::DeviceTransformer>`
   + ping-pong 两个 (T,D) 缓冲；
3. **final LayerNorm**：设备侧只有块内的 LN；收尾 LN 直接用 A1 的
   `layernorm_forward_dev`/`layernorm_backward_dev`，γ/β 常驻设备（脏标记同 A1）。

## 二、落点与契约

新文件 `rlcore/src/backends/gpu/encoder.{hpp,cpp}`：

```cpp
namespace RL { namespace gpu {

class DeviceEncoder
{
public:
    struct Spec
    {
        std::size_t dim = 0, heads = 0, ffnHidden = 0, seqLen = 0, layers = 0;
        float eps = 1e-5f;
        bool causal = false;
        bool usePos = true;
        bool finalNorm = true;
    };
    /* 每层的 13 个参数张量的主机指针（顺序与 layers::Transformer 的 params() 一致） */
    struct LayerParams { const float* ln1G; const float* ln1B; const float* wq; ... };
    struct HostParams { std::vector<LayerParams> layers; const float* posEmbed; ... };

    bool build(const Spec& spec);
    bool setParams(const HostParams& hp);          /* 上传一次，之后设备侧更新 */
    bool forwardTo(const GpuAct& x, GpuAct& out);  /* x/out 都是 (T,D) */
    bool backwardTo(const GpuAct& dOut, GpuAct& dX, bool accumulate = false);
    bool trainStepDevice(const GpuAct& x, const GpuAct& dOut, float lr, float rho, float eps,
                         float decay, bool clip);
    bool downloadPosGrad(float* dst) const;        /* dL/dpos = 栈出口的 dX（残差直通） */
    long long vectorSyncCount() const;
    const char* last_error() const;
};
```

契约（与 `layers::TransformerEncoder` 逐项对齐）：

* **前向**：`out = x + pos`（`usePos`）→ 逐层块前向 →（`finalNorm`）收尾 LN；
* **反向**：收尾 LN 反向 → 逐层块反向（倒序）→ 出口 `dX` 即 `dL/dpos`，
  同时就是 `dL/dx`（残差直通）；
* **口径**：块内 eps 与收尾 LN 的 eps 都用 `Spec.eps`（默认 1e-5，与 CPU 侧一致）；
* **纪律**：小向量（每层 γ/β/3 个 bias + 收尾 γ/β）常驻设备，只有 `setParams` 之后
  上传一次 —— 沿用 A1 的脏标记与 `vectorSyncCount()` 计数。

## 三、分阶段计划与每阶段验收

| 阶段 | 内容 | 验收读数 |
|---|---|---|
| **P1 前向** | pos 加法 + N 层堆叠 + 收尾 LN（`usePos`/`finalNorm` 可关） | `test_rlcore_gpu_encoder`：与 CPU `TransformerEncoder` 同权重前向，逐元素相对误差 ≤ **1e-5**；关掉 `usePos` 也必须过（证明位置那一项真的接上了，不是自证） |
| **P2 反向** | 倒序块反向 + 收尾 LN 反向 + pos 梯度出口 | dX vs CPU `backward` 相对 ≤ **1e-4**；**抽查两层**的 `gWq`/`gLn1G` 与 CPU 一致（1e-4）；`downloadPosGrad` = dX 的读数 |
| **P3 训练步 + A1 纪律** | `trainStepDevice`（各层 6 个矩阵 `rmsprop_update` + 小向量主机侧更新） | 连跑 2 步：`gpu::host_vector_upload_count()` 增量 **0**、`vectorSyncCount()` 增量受控；loss 单调下降的读数不强求（可复跑对拍优先） |

每阶段一次提交，提交信息带该阶段的读数（规则 2）。

## 四、风险与边界

1. **参数顺序**：CPU 侧 `TransformerEncoder::params()` 是"位置嵌入 + 每层 13 个 + 收尾 LN2 个"的扁平表。
   对拍脚本必须用**同一份扁平表**喂两边，否则会拿错张量（D2''④ 就是这一类）。P1 的第一件事
   是打印并核对参数个数/顺序（现有 `test_rlcore_gputransformer` 已有"参数个数/形状与
   `HostParams` 顺序一致"的断言，照抄即可）。
2. **不覆盖 TokenMoE 变体**：`TransformerEncoder` 支持"每层 FFN 换成 `TokenMoEFFN`"。
   该变体的设备侧积木（`DeviceTokenMoe`）已有，但把两者拼进编码器属于第二阶段
   （先做稠密 FFN，与 B5/B6 的边界一致）。
3. **不覆盖位置嵌入的梯度更新**：只暴露 `downloadPosGrad`（残差直通 ⇒ 等于 dX）；
   若将来要让位置嵌入参与优化，需要再加主机侧的 RMSProp 回路。
4. **待决策**：`layers::SeqTransformer` 的异构块（共享 π/v、KV 缓存等）是否也要设备版 ——
   本评估只覆盖稠密同构编码器，异构那部分单列。
