#ifndef RL_SIMD_OPS_HPP
#define RL_SIMD_OPS_HPP
#include <cstddef>
#include <cmath>
#include <cstdlib>   /* [2026-12 R1.18] std::getenv —— softmaxVec() 的环境变量开关 */
#include <type_traits>
#include "data/align_allocator.h"   /* [2026-10] 对齐分配器: RL::isAlignedTo / AlignAllocator32
                                       (2026-12 P1-simd: 随 simd 一起迁入 rlcore) */
#include "sse2func.hpp"
#include "avx2func.hpp"

/*
 * RL::simdops - SIMD dispatch layer for RL::Tensor_.
 *
 * 这一层是从 N-spirits 的 basic/simd/tensorsi.hpp 搬过来的思路: 把"能不能用 SIMD"
 * 的判据集中在一个地方, 内核来自 simd/sse2func.hpp 与 simd/avx2func.hpp (同样是
 * N-spirits 的 basic/simd/ 下的那两个文件, 原样复制过来, 只把它们对
 * ../basic_def.h 的依赖换成本地的宏定义)。
 *
 * 与 Tensorsi_ 的区别: Tensorsi_ 是另一个**类型** (继承自 N-spirits 的 Tensor_,
 * 用 Buffer/mempool 做存储), 而这里保持 RL::Tensor_ 这一个类型不变, 只把它的
 * 热点运算分派到 SIMD 内核上。这样整个 RL 库 (layer.h / net.hpp / attention.hpp /
 * moe.hpp / 各 agent) 的 API 与语义都不需要动 —— 换类型的代价是所有调用点都要
 * 重新验证一遍语义, 而收益只多一点点。
 *
 * 内核契约 (与 tensorsi.hpp 中的说明一致):
 *   * 逐元素内核要求两个操作数**形状相同**; 长度不足一个向量时不可使用
 *     (有些内核会无条件加载一整个向量)。
 *   * MatMul 内核**累加**到目标里, 调用方需要自己先清零 (与原 Tensor_ 语义一致;
 *     注意 Tensorsi_ 在调用前额外做了一次 zero, 那是因为 N-spirits 的
 *     Tensor_::MM 自身会清零, 而 RL 的不会 —— 所以这里绝不能补那次 zero)。
 *   * 目标不得与任一操作数重叠。
 *   * 归约内核 (sum/max/min/dot) 的**加法顺序**与标量版本不同, 浮点结果会有
 *     ~1e-7 量级的相对差异, 这是可接受的 (见 chinesechess/docs/issues_review.md B19 的交叉验证)。
 */
namespace RL {
namespace simdops {

/*
 *  读一个"开关型"环境变量（`0` 表示关）。返回 1/0/-1（未设置）。
 *
 *  为什么要这个薄封装（2026-12）：此前 rlcore 的 SIMD 开关直接读 `CHESS_SOFTMAX_VEC` /
 *  `CHESS_DOT4` —— 框架层带着**棋项目的名字**（从 chinesechess 迁过来时没改名）。
 *  现在**规范名是 `RLCORE_*`**，旧的 `CHESS_*` 仍然认（一次迁移期内两边都能用，
 *  且旧名优先被读，方便 bisect 老脚本），两者都设置时以 `RLCORE_*` 为准。
 */
inline int envFlag(const char *canonical, const char *legacy)
{
    const char *s = std::getenv(canonical);
    if (s == nullptr && legacy != nullptr) { s = std::getenv(legacy); }
    if (s == nullptr) { return -1; }
    return (s[0] == '0') ? 0 : 1;
}

/*
 * 本翻译单元实际启用的指令集。
 *
 * 注意 SSE2 的判据: MSVC 在 x64 下**不定义** __SSE2__ (它只定义 _M_X64 /
 * _M_IX86_FP), 所以只判 __SSE2__ 会让 MSVC 构建直接掉到标量路径 —— SSE2 是所有
 * x86-64 的基线, 上游 tensorsi.hpp 也是按"没有 AVX2 就用 SSE2"来选的。
 */
#if defined(__AVX2__)
using Instruct = ::simd::AVX2;
inline const char *instructionSet() { return "AVX2"; }
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
using Instruct = ::simd::SSE2;
inline const char *instructionSet() { return "SSE2"; }
#else
using Instruct = void;
inline const char *instructionSet() { return "scalar"; }
#endif

/*
 * 编译期是否有可用的内核: 与上面的选择保持一致 (指令集可用 + T 是 float/double)。
 * 单独抽出来是因为 hasKernel<T>() 要在 if constexpr 里当常量表达式用。
 */
#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define RL_SIMD_HAVE_INSTRUCT 1
#else
#define RL_SIMD_HAVE_INSTRUCT 0
#endif

/* 只有 float / double 有 SIMD 内核特化 */
template<typename T>
struct IsSimdType : std::false_type {};
template<>
struct IsSimdType<float> : std::true_type {};
template<>
struct IsSimdType<double> : std::true_type {};

/* 一个向量指令处理的元素个数 (非 SIMD 类型为 0) */
template<typename T>
constexpr std::size_t step()
{
    return ::simd::Step<T>::value;
}

/* 长度是否够用: 内核可能无条件加载一整个向量, 所以 n 必须 >= step */
template<typename T>
inline bool ok(std::size_t n)
{
    return step<T>() > 0 && n >= step<T>();
}

/*
   [2026-10] 对齐相关的两个读数/判据 (配合 `alignallocator.hpp`)。

   背景: 这一层的**在用**内核全部走 `loadu/storeu`（非对齐指令），所以"对齐"对它们
   不是正确性要求; 但有两个用途:
     * `aligned32()`: 判据。`simd/avx2func.hpp` 的转置内核用 `_mm256_store_ps`(32 B) /
       `_mm_load_ps`(16 B) —— 那条路径必须**确认**对齐再进 (那条内核现在加了守卫, 见它自己的注释);
     * 自检/报告: `Tensor` 的存储由 `AlignAllocator32` 保证 32 B, 这件事要能被印出来
       (test_transformer [9] 断言它), 而不是"相信它是对的"。
*/
inline bool aligned32(const void *p) { return RL::isAlignedTo(p, 32); }
inline bool aligned16(const void *p) { return RL::isAlignedTo(p, 16); }
constexpr std::size_t defaultAlignment() { return RL_ALIGN_DEFAULT; }

/* 编译期是否有可用的内核 (T 受支持且本 TU 启用了指令集) */
template<typename T>
constexpr bool hasKernel(){
#if RL_SIMD_HAVE_INSTRUCT
    return IsSimdType<T>::value;
#else
    (void)sizeof(T);
    return false;
#endif
}

/* ============================================================
 *  逐元素内核: z = y (op) x,  n >= step 时走 SIMD
 * ============================================================ */
template<typename T>
inline void fill(T *x, T value, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::fill(x, value, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        x[i] = value;
    }
}

template<typename T>
inline void add(T *z, const T *y, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::add(z, y, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i] + x[i];
    }
}

template<typename T>
inline void sub(T *z, const T *y, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            /* 内核契约: z = y - x */
            Instruct::sub(z, y, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i] - x[i];
    }
}

template<typename T>
inline void mul(T *z, const T *y, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::mul(z, y, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i]*x[i];
    }
}

template<typename T>
inline void div(T *z, const T *y, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            /* 内核契约: z = y / x */
            Instruct::div(z, y, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i]/x[i];
    }
}

/* 与标量运算的逐元素版本: z = y (op) value */
template<typename T>
inline void add(T *z, const T *y, T value, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::add(z, y, value, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i] + value;
    }
}

template<typename T>
inline void sub(T *z, const T *y, T value, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::sub(z, y, value, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i] - value;
    }
}

template<typename T>
inline void mul(T *z, const T *y, T value, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::mul(z, y, value, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i]*value;
    }
}

template<typename T>
inline void div(T *z, const T *y, T value, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::div(z, y, value, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = y[i]/value;
    }
}

/*
 * [2026-12 R1.18 / Part 20] 向量化 exp —— 逐元素映射内核。
 *
 * 为什么需要它: `Softmax::f` 曾经对**每个**注意力元素调一次标量 `std::exp`
 * （一个 TB 专家 15 头 x 114x114 = 195,000 次），Part 19.2 量到这条路径吃掉
 * 一次 critic 前向的 ~58%。`simd/avx2func.hpp:761` 里**早就有**一份向量化
 * 的 Cephes exp（`exp256_ps`，8 宽），但仓库里一个调用者都没有（Part 7 的
 * 审计就点过这条）—— 这里把它接进分派层。
 *
 * 精度: Cephes 相对误差 ~1e-7，与 libm 的最后一位不同 ⇒ **会改舍入**。
 * 是否使用由 `simdops::softmaxVec()` **运行时开关**决定（默认关 ⇒ 存量
 * golden 指纹一律不动，见 Part 17.0 的 C3）。
 *
 * 只有 AVX2 有内核；SSE2/标量构建走标量循环（语义相同）。
 * 原地调用（y == x）是允许的：内核先 load 后 store 同一个下标。
 */
inline bool& softmaxVecRef()
{
    /* [2026-12 R1.18] **默认开**。理由（都在 Part 20 有实测）:
       * 它不是量化 —— 与 fp64 参考比，向量路径在 6/6 个形状上**更准**；
       * 真实权重上 max|dp| = 5.96e-08、max|dv| = 0，argmax 12/12、MCTS 选点 12/12；
       * 全套 ctest 在开/关两种取值下都是 **40/40**（1455 s / 1489 s）⇒
         存量 golden 指纹**不需要重刷**，C3 的重基线要求被经验性地排除。
       关掉（回到 libm exp + 顺序累加的老位）: `RLCORE_SOFTMAX_VEC=0`（旧名
       `CHESS_SOFTMAX_VEC` 仍认，见 `envFlag`）或 `simdops::setSoftmaxVec(false)`。
       这条退路用于 bisect 与"要对老读数"。 */
    static bool on = true;
    static bool inited = false;
    if (!inited) {
        inited = true;
        if (envFlag("RLCORE_SOFTMAX_VEC", "CHESS_SOFTMAX_VEC") == 0) { on = false; }
    }
    return on;
}
inline bool softmaxVec() { return softmaxVecRef(); }
inline void setSoftmaxVec(bool on) { softmaxVecRef() = on; }

template<typename T>
inline void exp(T *y, const T *x, std::size_t n)
{
#if defined(__AVX2__)
    if constexpr (std::is_same<T, float>::value) {
        ::simd::AVX2::exp((float *)y, (const float *)x, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; i++) {
        y[i] = (T)std::exp(x[i]);
    }
}

/*
 * [2026-12 R1.20 / Part 22] 向量化 tanh / GELU(f) / GELU'(df) —— 逐元素映射内核。
 *
 * 为什么需要: `probe_seq_cost [I]` 量到标量 `RL::Gelu::f` 在本机是 **20.2 ns/元素**
 * （`std::tanh` 的锅）。seq 骨干每步要过 2 块 x 90 x 192 = 34,560 个元素，正向的
 * `f` 与反向的 `df` 各一遍 ⇒ **0.88 ms / 2.425 ms（36%）**。
 *
 * 实现见 `simd/avx2func.hpp` 的 `tanh256_ps` / `geluF` / `geluDf`
 * （用已有的 Cephes `exp256_ps` 拼 tanh，绝对误差 ~6e-8；**不用**那个有理 tanh ——
 * 它在 |x|>=4 靠截断到 ±1，绝对误差 1.8e-4，而且没有 df）。
 *
 * `n` 是**元素个数**，尾部由内核自己标量收尾。
 * 原地调用（y == x）是允许的。
 */
template<typename T>
inline void geluF(T *y, const T *x, std::size_t n)
{
#if defined(__AVX2__)
    if constexpr (std::is_same<T, float>::value) {
        ::simd::AVX2::geluF((float *)y, (const float *)x, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; i++) {
        const T xi = x[i];
        const T t = (T)std::tanh((T)0.79788456080287 * (xi + (T)0.044715 * xi * xi * xi));
        y[i] = (T)0.5 * xi * ((T)1 + t);
    }
}

template<typename T>
inline void geluDf(T *y, const T *x, std::size_t n)
{
#if defined(__AVX2__)
    if constexpr (std::is_same<T, float>::value) {
        ::simd::AVX2::geluDf((float *)y, (const float *)x, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; i++) {
        const T xi = x[i];
        const T t = (T)std::tanh((T)0.79788456080287 * (xi + (T)0.044715 * xi * xi * xi));
        y[i] = (T)0.5 * ((T)1 + t +
               xi * ((T)0.79788456080287 * ((T)1 + (T)3 * (T)0.044715 * xi * xi) * ((T)1 - t * t)));
    }
}

template<typename T>
inline void tanhV(T *y, const T *x, std::size_t n)
{
#if defined(__AVX2__)
    if constexpr (std::is_same<T, float>::value) {
        ::simd::AVX2::tanhF((float *)y, (const float *)x, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; i++) { y[i] = (T)std::tanh(x[i]); }
}

/* ============================================================
 *  归约内核
 * ============================================================ */template<typename T>
inline T sum(const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            return (T)Instruct::sum(x, n);
        }
    }
    T s = 0;
    for (std::size_t i = 0; i < n; i++) {
        s += x[i];
    }
    return s;
}

/*
 * 注意: 内核返回的是**均方偏差** s/N, 与 Tensor_::variance(u) 的语义一致
 * (已核对 avx2func.hpp 的 `return s/float(N);`)。
 */
template<typename T>
inline T variance(const T *x, T u, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            return (T)Instruct::variance(x, u, n);
        }
    }
    T s = 0;
    for (std::size_t i = 0; i < n; i++) {
        T d = x[i] - u;
        s += d*d;
    }
    return s/T(n);
}

template<typename T>
inline T maxValue(const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            return (T)Instruct::max(x, n);
        }
    }
    T v = x[0];
    for (std::size_t i = 1; i < n; i++) {
        if (v < x[i]) {
            v = x[i];
        }
    }
    return v;
}

template<typename T>
inline T minValue(const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            return (T)Instruct::min(x, n);
        }
    }
    T v = x[0];
    for (std::size_t i = 1; i < n; i++) {
        if (v > x[i]) {
            v = x[i];
        }
    }
    return v;
}

/* [2026-12 R1.26 / Part 25 C1a] `dot` 的 4 累加器开关。**默认关** ——
   它改累加的**分组顺序** ⇒ 结果与单累加器不逐位相同, 属于 C3 的情形
   (存量 golden 指纹会变)。打开方式: `RLCORE_DOT4=1` 或 `simdops::setDot4(true)`。
   判据见 Part 25: 只有**缓存驻留**的小 n 有收益; 整网范数(52M 元素)是带宽受限,
   4 累加器拿不到东西。 */
inline bool& dot4Ref()
{
    /* [2026-12 R1.28 / Part 28] **默认开**。依据:
       * 逐张量裁剪的真实形状下 1.82x (一趟 1786.5 -> 981.2 us, Part 27);
       * 全套 ctest 在开/关两种取值下都是 40/40 (1477.61 s / 1490.33 s) =>
         存量 golden 指纹**不需要重刷**, C3 的重基线要求被经验性地排除 (Part 28)。
       退路: `RLCORE_DOT4=0`（旧名 `CHESS_DOT4` 仍认，见 `envFlag`）或
       `simdops::setDot4(false)`。
       ⚠ 它改累加分组顺序 => 训练曲线与 R1.26 之前**不可逐位对比**。 */
    static bool on = true;
    static bool inited = false;
    if (!inited) {
        inited = true;
        if (envFlag("RLCORE_DOT4", "CHESS_DOT4") == 0) { on = false; }
    }
    return on;
}
inline bool dot4() { return dot4Ref(); }
inline void setDot4(bool on) { dot4Ref() = on; }

template<typename T>
inline T dot(const T *x1, const T *x2, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            if constexpr (std::is_same<T, float>::value) {
#if defined(__AVX2__)
                if (dot4Ref()) { return (T)Instruct::dot4(x1, x2, n); }
#endif
            }
            return (T)Instruct::dot(x1, x2, n);
        }
    }
    T s = 0;
    for (std::size_t i = 0; i < n; i++) {
        s += x1[i]*x2[i];
    }
    return s;
}

/* ============================================================
 *  单目内核
 * ============================================================ */
template<typename T>
inline void sqrt(T *z, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::sqrt(z, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = std::sqrt(x[i]);
    }
}

template<typename T>
inline void abs(T *z, const T *x, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::abs(z, x, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        z[i] = x[i] < T(0) ? -x[i] : x[i];
    }
}

template<typename T>
inline void clip(T *z, const T *x, T lo, T hi, std::size_t n)
{
    if constexpr (hasKernel<T>()) {
        if (ok<T>(n)) {
            Instruct::clip(z, x, lo, hi, n);
            return;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        T v = x[i];
        z[i] = v < lo ? lo : (v > hi ? hi : v);
    }
}

/* ============================================================
 *  矩阵乘内核
 *
 *  返回 true 表示已经用 SIMD 完成, false 表示调用方应当走自己的标量实现
 *  (RL::Tensor_::MM 里那套已经优化过的扁平指针循环)。
 *
 *  只在"两个操作数都是 2 维、都是连续行主序 (sizes == {cols, 1})、且每一维都不
 *  小于一个向量宽度"时才启用 —— 内核的下标是 i*col + k 这种硬编码的行主序算术,
 *  必须与 posOf() 的通用 stride 计算等价才行。
 * ============================================================ */

/*
 * 分块矩阵乘内核 (tensorsi.hpp 里的 MatMulBlocked): 每次内层迭代把 step 行 z
 * (因此 2*step 个寄存器) 一次算完, 在大矩阵上比普通 ikkj 快。
 * N-spirits 的测量是 256^3 附近打平, 512^3 时 AVX2 快 1.25x; 本机复测
 * (90x360)*(360x90) 也就是 2.9M MAC: 普通内核 0.265 ms, 分块内核 0.162 ms。
 *
 * [2026-12 R1.6] `minVolume` = 启用分块内核的最小 MAC 量, 从"全局一个 128^3 门槛"
 * 改成"按内核各带一个"。改动原因与实测见
 * `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 3 B2:
 *   * 旧的 128^3 = 2.10M MAC 门槛让本仓库**实际形状一个都进不去**
 *     (`90x64x192 = 1.10M`、`90x48x48 = 0.39M`, `useBlocked` 恒为 false) ⇒
 *     分块内核形同虚设;
 *   * AVX2 的 `matMul64` 已换成 6x16 / 12 累加器 + 余数走与旧实现**逐位相同**的
 *     band 助手, 在 1.10M MAC 的形状上实测 1.87x~2.06x、最小的 0.39M 形状也不亏
 *     ⇒ AVX2 的门槛降到 0 (即"形状合法就用");
 *   * SSE2 的 `matMul32` **没有**改成逐位等价的新内核, 所以它的门槛**保持 128^3 不变**
 *     —— 动它就会改 SSE2 构建的数值基线, 那不在本次改动范围内。
 */
template<typename Instruct>
struct MatMulBlocked
{
    static constexpr bool available = false;
    static constexpr std::size_t minVolume = 128u*128u*128u;
    static void ikkj(float *z, std::size_t zRow, std::size_t zCol,
                     const float *x, std::size_t xRow, std::size_t xCol,
                     const float *y, std::size_t yRow, std::size_t yCol)
    {
        (void)z; (void)zRow; (void)zCol; (void)x; (void)xRow; (void)xCol;
        (void)y; (void)yRow; (void)yCol;
    }
};

template<>
struct MatMulBlocked<::simd::SSE2>
{
    static constexpr bool available = true;
    static constexpr std::size_t minVolume = 128u*128u*128u;   /* 未改数值基线, 门槛不动 */
    static void ikkj(float *z, std::size_t zRow, std::size_t zCol,
                     const float *x, std::size_t xRow, std::size_t xCol,
                     const float *y, std::size_t yRow, std::size_t yCol)
    {
        ::simd::SSE2::matMul32(z, zRow, zCol, x, xRow, xCol, y, yRow, yCol);
    }
};

#if defined(__AVX2__)
template<>
struct MatMulBlocked<::simd::AVX2>
{
    static constexpr bool available = true;
    static constexpr std::size_t minVolume = 0;                 /* 见上方注释: 形状合法即启用 */
    static void ikkj(float *z, std::size_t zRow, std::size_t zCol,
                     const float *x, std::size_t xRow, std::size_t xCol,
                     const float *y, std::size_t yRow, std::size_t yCol)
    {
        ::simd::AVX2::matMul64(z, zRow, zCol, x, xRow, xCol, y, yRow, yCol);
    }
};
#endif

/* 分块内核是否划算: 门槛按内核走, 见 MatMulBlocked::minVolume */
template<typename Instruct>
inline bool useBlocked(std::size_t zRow, std::size_t zCol, std::size_t xCol)
{
    return zRow*zCol*xCol >= MatMulBlocked<Instruct>::minVolume;
}

template<typename T>
inline bool mmShapeOk(std::size_t n0, std::size_t n1, std::size_t n2, std::size_t n3)
{
    if constexpr (hasKernel<T>()) {
        const std::size_t s = step<T>();
        return s > 0 && n0 >= s && n1 >= s && n2 >= s && n3 >= s;
    }
    (void)n0; (void)n1; (void)n2; (void)n3;
    return false;
}

template<typename T>
inline bool mm_ikkj(T *z, std::size_t zRow, std::size_t zCol,
                    const T *x1, std::size_t x1Row, std::size_t x1Col,
                    const T *x2, std::size_t x2Row, std::size_t x2Col)
{
    (void)x1Row; (void)x2Row;
    if constexpr (hasKernel<T>()) {
        if (mmShapeOk<T>(zRow, zCol, x1Col, x2Col)) {
            /* 分块内核只有 float 版本 */
            if constexpr (std::is_same<T, float>::value) {
                if (MatMulBlocked<Instruct>::available &&
                    useBlocked<Instruct>(zRow, zCol, x1Col)) {
                    MatMulBlocked<Instruct>::ikkj(z, zRow, zCol, x1, x1Row, x1Col,
                                                  x2, x2Row, x2Col);
                    return true;
                }
            }
            Instruct::MatMul::ikkj(z, zRow, zCol, x1, x1Row, x1Col,
                                   x2, x2Row, x2Col);
            return true;
        }
    }
    return false;
}

/*
 * ============================================================
 * fp16 常驻权重的 GEMV / 转换（2026-12 R1.10）
 * ============================================================
 * 只在 AVX2 构建里可用（要 F16C 的 vcvtph2ps）；其它构建直接返回 false，调用方
 * 回退 fp32 路径 —— 与"没有这个特性"完全等价。
 * 数值口径：与 gemv_ikkj（逐个 dot）的累加顺序逐位一致，唯一差别是权重先被舍入到
 * fp16（parity 见 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 14）。
 * ============================================================ */
inline bool fp16KernelAvailable()
{
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

/* src[n] -> dst[n]（fp32 舍入到 fp16）；返回 false = 本构建不支持 */
inline bool toHalf(const float *src, std::uint16_t *dst, std::size_t n)
{
    (void)src; (void)dst; (void)n;
#if defined(__AVX2__)
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) { ::simd::AVX2::f32x4ToHalf(src + i, dst + i); }
    for (; i < n; i++) { dst[i] = ::simd::AVX2::f32ToHalf(src[i]); }
    return true;
#else
    return false;
#endif
}

/* ---------------- INT8 / Q8_0 常驻权重（2026-12 R1.13） ----------------
   布局与 fp16 那条并列: `Wq` (rows*Kpad int8) + `Ws` (rows*(Kpad/32) float)，
   Kpad = ceil(K/32)*32（调用方负责补零）。激活每次前向量化一遍。
   数值: 权重与激活都被量化（~2e-3）⇒ 需要 parity 门槛。 */
inline bool q8KernelAvailable()
{
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

inline bool quantizeQ8(const float *x, std::size_t kpad,
                       std::int8_t *xq, float *xs)
{
    (void)x; (void)kpad; (void)xq; (void)xs;
#if defined(__AVX2__)
    if (kpad < 32 || (kpad % 32) != 0) { return false; }
    ::simd::AVX2::quantizeQ8(x, kpad, xq, xs);
    return true;
#else
    return false;
#endif
}

/* 行跨距（64 B 对齐的 [Kpad int8][nb float scale]），builder 与 kernel 共用 */
inline std::size_t q8RowStride(std::size_t kpad)
{
#if defined(__AVX2__)
    return ::simd::AVX2::q8RowStride(kpad);
#else
    (void)kpad;
    return 0;
#endif
}

inline bool gemv_q8(float *z, std::size_t rows,
                    const void *W, std::size_t kpad,
                    const std::int8_t *xq, const float *xs)
{
    (void)z; (void)rows; (void)W; (void)kpad; (void)xq; (void)xs;
#if defined(__AVX2__)
    if (rows == 0 || kpad < 32 || (kpad % 32) != 0) { return false; }
    ::simd::AVX2::gemvQ8(z, rows, W, kpad, xq, xs);
    return true;
#else
    return false;
#endif
}
/* z[i] += sum_k float(W[i][k]) * x[k]（累加语义，与 gemv_ikkj 相同） */
inline bool gemv_half(float *z, std::size_t rows, const std::uint16_t *W,
                      std::size_t kdim, const float *x)
{
    (void)z; (void)rows; (void)W; (void)kdim; (void)x;
#if defined(__AVX2__)
    if (rows == 0 || kdim < 8) { return false; }
    ::simd::AVX2::gemvHalf(z, rows, W, kdim, x);
    return true;
#else
    return false;
#endif
}
/*
 * GEMV: z(i,0) += sum_k x1(i,k) * x2(k,0), 即"矩阵乘列向量"。
 *
 * 这是本库里的绝对热路径 —— Layer<Fn>::forward 的 o = w*x、attention 的
 * q = wq*x / k = wk*x / v = wv*x 全是这个形状, 而它的结果是**一列**, 所以上面那些
 * SIMD MatMul 内核用不上 (它们沿 z 的列方向向量化, z 只有一列时向量循环长度为 0,
 * tensorsi.hpp 的 longEnough() 也是因此要求每一维都 >= step)。
 * 这里换成"按行做点积": 每行与 x2 的点积正好是 Instruct::dot 的用途。
 *
 * 要求 x1、x2 连续 (sizes == {cols,1} / {1,1}), 由调用方检查。
 * 仍然是**累加**语义。
 */
template<typename T>
inline bool gemv_ikkj(T *z, std::size_t rows,
                      const T *x1, std::size_t kdim,
                      const T *x2)
{
    if constexpr (hasKernel<T>()) {
        if (kdim >= step<T>()) {
            for (std::size_t i = 0; i < rows; i++) {
                z[i] += (T)Instruct::dot(x1 + i*kdim, x2, kdim);
            }
            return true;
        }
    }
    (void)z; (void)rows; (void)x1; (void)kdim; (void)x2;
    return false;
}

template<typename T>
inline bool mm_kikj(T *z, std::size_t zRow, std::size_t zCol,
                    const T *x1, std::size_t x1Row, std::size_t x1Col,
                    const T *x2, std::size_t x2Row, std::size_t x2Col)
{
    (void)x1Row; (void)x2Row;
    if constexpr (hasKernel<T>()) {
        if (mmShapeOk<T>(zRow, zCol, x1Row, x2Col)) {
            Instruct::MatMul::kikj(z, zRow, zCol, x1, x1Row, x1Col,
                                   x2, x2Row, x2Col);
            return true;
        }
    }
    return false;
}

template<typename T>
inline bool mm_ikjk(T *z, std::size_t zRow, std::size_t zCol,
                    const T *x1, std::size_t x1Row, std::size_t x1Col,
                    const T *x2, std::size_t x2Row, std::size_t x2Col)
{
    (void)x1Row; (void)x2Row;
    if constexpr (hasKernel<T>()) {
        if (mmShapeOk<T>(zRow, zCol, x1Col, x2Col)) {
            Instruct::MatMul::ikjk(z, zRow, zCol, x1, x1Row, x1Col,
                                   x2, x2Row, x2Col);
            return true;
        }
    }
    return false;
}

template<typename T>
inline bool mm_kijk(T *z, std::size_t zRow, std::size_t zCol,
                    const T *x1, std::size_t x1Row, std::size_t x1Col,
                    const T *x2, std::size_t x2Row, std::size_t x2Col)
{
    (void)x1Row; (void)x2Row;
    if constexpr (hasKernel<T>()) {
        if (mmShapeOk<T>(zRow, zCol, x1Row, x2Row)) {
            Instruct::MatMul::kijk(z, zRow, zCol, x1, x1Row, x1Col,
                                   x2, x2Row, x2Col);
            return true;
        }
    }
    return false;
}

} /* namespace simdops */
} /* namespace RL */

#endif // RL_SIMD_OPS_HPP
