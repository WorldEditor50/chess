#ifndef RL_SHIM_TENSOR_HPP
#define RL_SHIM_TENSOR_HPP
/* ============================================================================
 *  tensor.hpp - 棋侧张量门面 (D1 迁移中, 2026-12)
 *
 *  rlcore 的统一张量是 `RL::Tensor`（rlcore/src/data/tensor.h：零拷贝视图 +
 *  Device 维度 + 引用计数共享的 Storage）。旧的 v1 值语义张量（tensor_v1.hpp，
 *  含 MM 内核与 codec）已按要求**弃用并删除** —— 它与新 `RL::Tensor` 同名同签名，
 *  两者共存会让 chess.exe 里出现两份 `RL::Tensor` 定义（ODR 冲突）。
 *
 *  ⇒ 本工程的 `rl/` 层正在从 v1 成员 API 迁到「`RL::Tensor` 的表示/布局成员 +
 *  `RL::linalg` 自由函数」这一套。规则 9 的**成员边界**决定了 v1 那些成员**不会**
 *  被加回 `RL::Tensor`（Tensor 只放表示与布局），所以迁移在**调用点**做：
 *
 *    v1 成员              →  新写法
 *    `.size()`            →  `.numel()`
 *    `.zero()`            →  `.fill(0.0f)`
 *    `.empty()`           →  `!x.valid()`
 *    `.begin()/.end()`    →  `.data()` + `.numel()` 的裸指针循环
 *    `.shape`（成员）      →  `.shape()`（返回 `const RL::Shape&`）
 *    `x(i, j)`            →  `x.at(i, j)`
 *    `x.max()/argmax()/mean()/norm2()/sum()`
 *                         →  `RL::linalg::maxValue/argmax/mean/norm2/sum`（自由函数）
 *    `a += b` 等 op=      →  `RL::simdops::add(a.data(), ...)`（与 v1 用的是同一组内核，
 *                             逐位不变）；`a /= s` → `simdops::div(p, p, s, n)`
 *
 *  ⚠ **两条语义断裂**（v1 → 新 Tensor，已在调用点逐处显式处理，见规则 2 的提交记录）：
 *    1. **构造**：v1 的 `Tensor(shape)` 是 `std::vector(n, T(0))`（零填充）；新
 *       `RL::Tensor::init()` 只分配不填充 ⇒ 新建张量必须写 `Tensor::zeros(shape)`。
 *    2. **拷贝**：v1 拷贝构造是深拷贝（值语义 `val(r.val)`）；新 `RL::Tensor` 拷贝只
 *       共享引用计数的 `Storage`（`clone()` 才深拷贝）⇒ `Tensor y = x;` 之后写 `y`
 *       会**静默改写** `x`，必须写 `Tensor y = x.clone();`（clone 的开销与 v1 的深拷贝
 *       相同，所以这是回到 v1 的原语义，不是新增成本）。
 *
 *  下面只放**严格只转发的糖**（规则 9 原文授权："想要 t.sum() 的手感就加薄 sugar 头
 *  （只转发，不进 Tensor 本体、不进 data/）"）—— 里面**没有任何数值逻辑**，一行算术
 *  都没有；构造/拷贝/op= 三类语义**不在**这里偷渡，必须在调用点写清楚。
 * ============================================================================ */
#include "data/tensor.h"
#include "data/tensor_io.h"   /* codec::encodeTensorLine / decodeTensorLine（v1 toString/fromString） */
#include "linalg/elementwise.h"

namespace RL {

/*
   对应 v1 `Tensor_::flatten()`：返回**独立的** (numel, 1) 二维列向量。

   为什么不是一行 `t.view(...)`：v1 的 flatten 是 `Tensor_ x(n,1); x.val = val;` ——
   **深拷贝**，调用方（`layers[i]->forward(out.flatten())`）拿到的是独立缓冲。新 API 里
   `view()` 是零拷贝别名，直接用会让"下一层就地改写输出"反写回上一层。所以这里显式
   `clone()`（rlcore 唯一的深拷贝点）再 `view()` —— 形状仍是 v1 那条 ((numel),1)：见 v1
   flatten 的注释，改成真 1 维会让 `posOf(j,k)` 读 `sizes[1]` 越界。
   转发目标：`RL::Tensor::clone()` + `RL::Tensor::view()`（纯布局，无算术）。
*/
inline Tensor flatten(const Tensor &t)
{
    Tensor c = t.clone();
    return c.view(Shape({static_cast<int>(c.numel()), 1}));
}

/*
   对应 v1 `Tensor_::copyValuesFrom(r)`：把 r 的值**覆盖写**进本张量（长度必须一致）。
   转发目标：`RL::linalg::copyTo`（rlcore/linalg/elementwise.h，逐元素覆盖写）。
   包装它的唯一理由：v1 的调用点写的是 `x.copyValuesFrom(y)` 的**成员**形式，而新 API
   里没有成员可言；语义与 linalg::copyTo 逐元素等价。
*/
inline void copyValuesFrom(Tensor &dst, const Tensor &src)
{
    linalg::copyTo(dst, src);
}

/*
   对应 v1 `Tensor_::toString()` / `Tensor_::fromString(s)`：权重文件的一行一元素。
   转发目标：rlcore 的 `codec::encodeTensorLine` / `codec::decodeTensorLine`
   （rlcore/data/tensor_io.h；与 `Net::load` 的预校验共用同一套解析）。

   为什么要这两个薄包装：v1 的调用点写的是 `file << w.toString()` 的成员形式，以及
   `x = Tensor::fromString(s)` 的静态形式；而新 API 里编码是自由函数、解码是**写出参**。
   包装一层能让上百个调用点保持原样（少改一处就少一次静默错的机会）。
*/
inline std::string tensorToString(const Tensor &t)
{
    return codec::encodeTensorLine(t);
}

inline Tensor tensorFromString(const std::string &s)
{
    Tensor t;
    codec::decodeTensorLine(s.data(), s.size(), t);
    return t;
}

/*
   对应 v1 `Tensor_::concat(dim, a, b, ...)`：沿某一维拼接若干张量。
   rlcore **没有**对应物（`linalg` 里没有 concat：它对"拼接"这件事没有统一口径，
   而且它的 Tensor 只有布局语义），所以这里按 v1 的实现逐条复刻：
     * 输出形状：`out[dim] = Σ parts[k].shape[dim]`，其余维取 `parts[0]` 的；
     * 逐元素按"多下标"落位（`indexs[dim] += offset`），因此 **dim=0 与 dim=末维都正确**
       —— v1 就是这么写的，别用 `copyTo` 拼（末维拼接不是连续块）。
   ⚠ 只在"所有 part 形状除 dim 外一致"时成立，否则越界（与 v1 同）；调用点都满足。
*/
inline Tensor concatTensor(int dim, const std::vector<Tensor> &parts)
{
    if (parts.empty()) { return Tensor(); }
    const Shape &s0 = parts[0].shape();
    std::vector<int> outShape((std::size_t)s0.rank(), 0);
    for (int d = 0; d < s0.rank(); ++d) { outShape[(std::size_t)d] = s0[d]; }
    outShape[(std::size_t)dim] = 0;
    for (const Tensor &p : parts) { outShape[(std::size_t)dim] += p.shape()[dim]; }
    Tensor out = Tensor::zeros(Shape(outShape));
    int offset = 0;
    for (const Tensor &p : parts) {
        const Shape &ps = p.shape();
        const int rank = ps.rank();
        std::vector<int> idx((std::size_t)rank, 0);
        const float *src = p.data();
        for (int64_t j = 0; j < p.numel(); ++j) {
            /* 把 flat 下标拆成多下标（行主序） */
            int64_t rest = j;
            for (int d = rank - 1; d >= 0; --d) {
                const int dd = ps[d];
                idx[(std::size_t)d] = (dd > 0) ? (int)(rest % dd) : 0;
                if (dd > 0) { rest /= dd; }
            }
            idx[(std::size_t)dim] += offset;
            /* 合成输出 flat 下标 */
            int64_t o = 0;
            for (int d = 0; d < rank; ++d) {
                o = o * (int64_t)outShape[(std::size_t)d] + (int64_t)idx[(std::size_t)d];
            }
            out[(std::size_t)o] = src[j];
            idx[(std::size_t)dim] -= offset;   /* 复原，下一轮继续拆 */
        }
        offset += ps[dim];
    }
    return out;
}

inline Tensor concatTensor(int dim, const Tensor &a, const Tensor &b)
{
    std::vector<Tensor> v;
    v.push_back(a);
    v.push_back(b);
    return concatTensor(dim, v);
}

/*
   对应 v1 `Tensor_::MM::kijk(z, x1, x2)`：`z(i,j) += Σ_r x1(r,i)·x2(j,r)`，
   即 `z += x1ᵀ · x2ᵀ`。**rlcore 的三个 gemm 里没有这一种转置组合**
   （matmulAcc = A·B、matmulNtAcc = A·Bᵀ、matmulTnAcc = Aᵀ·B），
   所以按 v1 的**通用标量序**（i 外层、j 中层、r 升序、累加）复刻一份。

   ⚠ 口径差异（记在案）：v1 在"x/x1/x2 都连续"时走 `simdops::mm_kijk`（4 累加器 +
   自定义求和顺序），末位可能与这里的顺序累加不同；本 helper 只在**测试/探针**里用到
   （`test_grad_main` / `probe_seq_cost` 等），它们的判据都是容差比对，不做逐位断言。
*/
inline void matmulKijkAcc(Tensor &z, const Tensor &x1, const Tensor &x2)
{
    const int64_t rows = z.shape()[0];   /* k */
    const int64_t cols = z.shape()[1];   /* c */
    const int64_t rdim = x1.shape()[0];  /* r */
    const float *x1d = x1.data();
    const float *x2d = x2.data();
    float *zd = z.data();
    const int64_t x1r = x1.shape()[1];   /* r 维步长（x1 是 (r, k) 连续） */
    const int64_t x2r = x2.shape()[1];   /* r 维步长（x2 是 (c, r) 连续） */
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            float acc = 0.0f;
            for (int64_t r = 0; r < rdim; ++r) {
                acc += x1d[r * x1r + i] * x2d[j * x2r + r];
            }
            zd[i * cols + j] += acc;
        }
    }
}

}  // namespace RL

#endif  // RL_SHIM_TENSOR_HPP
