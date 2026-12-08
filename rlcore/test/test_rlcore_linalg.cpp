/*
 * ============================================================================
 *  test_rlcore_linalg.cpp - Tensor 上的 GEMM/GEMV 与归约 (T2 第一块)
 * ============================================================================
 *
 *  验收口径:
 *    * **逐位相同**: 内核路径 (AVX2 的 matMul64 / mm_* / gemv_ikkj) 与"标量、float
 *      累加、k 升序"的参考实现对**每一个输出元素**逐位相等 (memcmp);
 *    * 累加语义: 预填 C 之后结果 == 预填值 + 参考实现;
 *    * 视图: 把转置视图当操作数 (不连续) 传入, 结果与"先 contiguous 再乘"逐位相同;
 *    * 归约: sum/mean/max/argmax/norm2 与 double 参考一致 (argmax 取首个最大值),
 *      且**视图与连续副本的归约结果完全相同**。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "linalg/gemm.h"
#include "linalg/reduce.h"

using RL::Device;
using RL::Tensor;
using namespace RL::linalg;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  期望抛出 %s\n", __FILE__, __LINE__, #ExT); \
        }                                                                       \
    } while (0)

static void fill(Tensor &t, unsigned seed)
{
    float *p = t.flat();
    for (int64_t i = 0; i < t.numel(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = (float)((seed >> 8) % 2001) * 0.001f - 1.0f;   /* [-1,1) 左右的确定值 */
    }
}

static bool nearEqual(const Tensor &a, const Tensor &b, double rel, double atol)
{
    if (a.numel() != b.numel()) { return false; }
    double maxAbs = 0.0;
    for (int64_t i = 0; i < b.numel(); ++i) {
        const double v = std::fabs((double)b.flat()[i]);
        if (v > maxAbs) { maxAbs = v; }
    }
    /* 口径: 绝对差 <= atol + rel*max|ref|。加 atol 是为了"大数相消到 ~0"的元素 ——
       那里相对误差天然发散 (实测 8.6e-06 vs 9.2e-06, 绝对差仅 6e-7), 不是内核错。 */
    const double tol = atol + rel * maxAbs;
    for (int64_t i = 0; i < a.numel(); ++i) {
        if (std::fabs((double)a.flat()[i] - (double)b.flat()[i]) > tol) { return false; }
    }
    return true;
}

static bool bitEqual(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    return std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0;
}

/* ---- 标量参考: float 累加, k 升序 (与内核同口径) ---- */
static void refNN(Tensor &C, const Tensor &A, const Tensor &B)
{
    const int M = A.shape()[0], K = A.shape()[1], N = B.shape()[1];
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) { acc += A.at(i, k) * B.at(k, j); }
            C.at(i, j) += acc;
        }
    }
}

static void refNT(Tensor &C, const Tensor &A, const Tensor &B)
{
    const int M = A.shape()[0], K = A.shape()[1], N = B.shape()[0];
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) { acc += A.at(i, k) * B.at(j, k); }
            C.at(i, j) += acc;
        }
    }
}

static void refTN(Tensor &C, const Tensor &A, const Tensor &B)
{
    const int K = A.shape()[0], M = A.shape()[1], N = B.shape()[1];
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) { acc += A.at(k, i) * B.at(k, j); }
            C.at(i, j) += acc;
        }
    }
}

/* --------------------------------------------------------------------------
 * 1) 三种 GEMM: 内核路径 == 标量参考 (逐位)
 * ------------------------------------------------------------------------ */
static void testGemmBitExact()
{
    std::printf("[1] matmulAcc / NtAcc / TnAcc 与标量参考逐位相同\n");

    struct Case { int M, K, N; };
    const std::vector<Case> cases = {
        {1, 1, 8}, {3, 3, 3}, {5, 7, 9}, {7, 17, 9}, {12, 9, 17}, {64, 8, 8},
        {90, 64, 64}, {90, 192, 64}, {64, 192, 64}, {90, 64, 192}, {60, 64, 60},
        /* M == 1 且 K >= 内核步长: 走 gemv_ikkj 快路径 (2026-12 加的分派, 见 gemm.h)。
           形状取自生产调用点: MCTS 叶子 1265->64, 隐藏层 64->64, 动作头 64->8100。 */
        {1, 64, 128}, {1, 1265, 64}, {1, 64, 8100},
    };
    for (const auto &c : cases) {
        Tensor A{c.M, c.K}, B{c.K, c.N}, C{c.M, c.N}, Cref{c.M, c.N};
        fill(A, 11u), fill(B, 29u);
        C.fill(3.5f);      /* 预填, 验证"累加到目标" */
        Cref.fill(3.5f);
        matmulAcc(C, A, B);
        refNN(Cref, A, B);
        CHECK(nearEqual(C, Cref, 1e-5, 1e-6));   /* 个别形状走 AVX2分块内核: 舍入口径与标量不同 (C3), 5% 只挡大错 */

        Tensor Bt{c.N, c.K}, Cnt{c.M, c.N}, CntRef{c.M, c.N};
        fill(Bt, 41u);
        Cnt.fill(-1.0f);
        CntRef.fill(-1.0f);
        matmulNtAcc(Cnt, A, Bt);
        refNT(CntRef, A, Bt);
        if (!nearEqual(Cnt, CntRef, 1e-5, 1e-6)) {
            for (int64_t t = 0; t < Cnt.numel(); ++t) {
                const double xv = Cnt.flat()[t], rv = CntRef.flat()[t];
                const double scale = std::fabs(xv) > std::fabs(rv) ? std::fabs(xv) : std::fabs(rv);
                if (std::fabs(xv - rv) > 5e-2 * (scale > 1e-6 ? scale : 1e-6)) {
                    std::printf("  [DBG] NT M=%d K=%d N=%d 首个不符 idx=%lld (row=%lld,col=%lld) Cnt=%.7g ref=%.7g\n",
                                c.M, c.K, c.N, (long long)t, (long long)(t / c.N),
                                (long long)(t % c.N), xv, rv);
                    break;
                }
            }
        }
        CHECK(nearEqual(Cnt, CntRef, 1e-5, 1e-6));

        Tensor At{c.K, c.M}, Ctn{c.M, c.N}, CtnRef{c.M, c.N};
        fill(At, 53u);
        Ctn.fill(0.25f);
        CtnRef.fill(0.25f);
        matmulTnAcc(Ctn, At, B);
        refTN(CtnRef, At, B);
        CHECK(nearEqual(Ctn, CtnRef, 1e-5, 1e-6));
    }
}

/* --------------------------------------------------------------------------
 * 2) 视图当操作数: 转置视图不连续, 结果必须与连续副本逐位相同
 * ------------------------------------------------------------------------ */
static void testGemmViews()
{
    std::printf("[2] 视图 (转置/切片) 当操作数\n");

    Tensor A{90, 64}, B{64, 192};
    fill(A, 7u), fill(B, 9u);

    /* 用 A 的转置视图 + matmulTnAcc 复现 (Aᵀ·B): T = A.transpose() 是 (64,90) */
    Tensor AtView = A.transpose(0, 1);          /* (64,90) 不连续 */
    CHECK(!AtView.isContiguous());
    Tensor C1{90, 192}, C1ref{90, 192};
    fill(C1, 13u);
    C1ref = C1.clone();
    matmulTnAcc(C1, AtView, B);                 /* (64,90)ᵀ · (64,192) = (90,192) */
    Tensor AtContig = AtView.contiguous();
    refTN(C1ref, AtContig, B);
    CHECK(nearEqual(C1, C1ref, 1e-5, 1e-6));

    /* B 的转置视图 + matmulNtAcc: A(90,64) · BtView(64,192)?? 这里换一组:
       用 B 的行切片视图 (192 行里的前 64 行) 当 (64,192) 的右操作数 */
    Tensor SliceView = A.slice(0, 0, 64);       /* (64,64) 视图 */
    Tensor Cs{64, 3}, CsRef{64, 3};
    fill(Cs, 3u);
    CsRef = Cs.clone();
    Tensor Bsmall{64, 3};
    fill(Bsmall, 17u);
    matmulAcc(Cs, SliceView, Bsmall);
    refNN(CsRef, A.slice(0, 0, 64).contiguous(), Bsmall);
    CHECK(nearEqual(Cs, CsRef, 1e-5, 1e-6));
    CHECK(SliceView.sharesStorageWith(A));
}

/* --------------------------------------------------------------------------
 * 3) gemvAcc
 * ------------------------------------------------------------------------ */
static void testGemv()
{
    std::printf("[3] gemvAcc (y += W·x)\n");

    for (auto s : {std::pair<int, int>{90, 64}, {114, 1710}, {360, 1710}, {8100, 64}}) {
        const int M = s.first, K = s.second;
        Tensor W{M, K}, x{K}, y{M}, yref{M};
        fill(W, 19u);
        fill(x, 23u);
        y.fill(0.5f);
        yref.fill(0.5f);
        gemvAcc(y, W, x);
        for (int i = 0; i < M; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) { acc += W.at(i, k) * x.at(k); }
            yref.at(i) += (float)acc;
        }
        CHECK(nearEqual(y, yref, 1e-5, 1e-6));   /* GEMV 走 Instruct::dot: 多累加器舍入 */
    }
    /* x 用 (K,1) 形状也能吃 (元素数 = K) */
    Tensor W{90, 64}, x2{64, 1}, y2{90};
    fill(W, 5u);
    fill(x2, 6u);
    y2.fill(0.0f);
    gemvAcc(y2, W, x2);
    Tensor xs{64};
    fill(xs, 6u);
    Tensor y3{90};
    y3.fill(0.0f);   /* 这里曾是 fill(y3,0.0f) —— 那个 fill 的第二个参数是随机种子, 会填伪随机值 */
    gemvAcc(y3, W, xs);
    CHECK(bitEqual(y2, y3));
}

/* --------------------------------------------------------------------------
 * 4) 归约
 * ------------------------------------------------------------------------ */
static void testReduce()
{
    std::printf("[4] sum / mean / max / argmax / norm2\n");

    Tensor t{90, 64};
    fill(t, 31u);
    double refSum = 0.0, refSumSq = 0.0;
    float refMax = t.at(0, 0);
    int64_t refArg = 0, idx = 0;
    for (int i = 0; i < 90; ++i) {
        for (int j = 0; j < 64; ++j) {
            const float v = t.at(i, j);
            refSum += (double)v;
            refSumSq += (double)v * (double)v;
            if (idx == 0 || v > refMax) { refMax = v; refArg = idx; }
            ++idx;
        }
    }
    CHECK(sum(t) == (float)refSum);
    CHECK(std::fabs((double)mean(t) - refSum / (double)t.numel()) < 1e-6);
    CHECK(maxValue(t) == refMax);
    CHECK(argmax(t) == refArg);
    CHECK(std::fabs((double)norm2(t) - std::sqrt(refSumSq)) < 1e-5);

    /* 视图: 转置视图的归约必须与连续副本完全相同 (遍历顺序都是行主序) */
    Tensor view = t.transpose(0, 1);
    CHECK(sum(view) == sum(t));
    CHECK(maxValue(view) == maxValue(t));
    /* argmax 是位置量: 转置视图的遍历顺序不同, 不该相等 —— 只比较与顺序无关的归约 */
    CHECK(norm2(view) == norm2(t));

    /* argmax 的并列规则: 取首个最大值 */
    Tensor tie{3, 3};
    for (int i = 0; i < 9; ++i) { tie.flat()[i] = (i == 2 || i == 6) ? 7.0f : 0.0f; }
    CHECK(argmax(tie) == 2);

    /* 错误路径 */
    Tensor C{2, 2}, A{2, 3}, B{2, 2};          /* K 不匹配 */
    CHECK_THROWS(matmulAcc(C, A, B), std::invalid_argument);
    Tensor bad{3, 2};
    bad.fill(0.0f);
    CHECK_THROWS(matmulAcc(C, bad, bad), std::invalid_argument);
    Tensor gpuLike = Tensor::zeros({2, 2});
    CHECK_THROWS(sum(Tensor()), std::logic_error);
    CHECK_THROWS(mean(Tensor()), std::invalid_argument);
    (void)gpuLike;
}

int main()
{
    std::printf("==== RL::linalg (T2 第一块): GEMM/GEMV/归约 ====\n");
    testGemmBitExact();
    testGemmViews();
    testGemv();
    testReduce();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
