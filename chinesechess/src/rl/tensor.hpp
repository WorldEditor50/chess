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

}  // namespace RL

#endif  // RL_SHIM_TENSOR_HPP
