#ifndef ATTENTION_HPP
#define ATTENTION_HPP
#include <memory>
#include <cstdint>
#include <fstream>
#include <cstring>
#include "tensor.hpp"
#include "data/tensor_io.h"   /* codec::encodeTensorLine/decodeTensorLine (v1 的 toString/fromString) */
#include "linalg/gemm.h"   /* matmulAcc / matmulNtAcc / matmulTnAcc (v1 的 Tensor::MM::*) */
#include "ilayer.h"
#include "activate.h"
#include "optimize.h"

namespace RL {

/*
 * =====================================================================
 * [2026-12] MHA **延迟权重梯度**开关（thread_local）
 * =====================================================================
 * 为什么需要它（读数见 `rlcore/docs/gemm_n1_fastpath_2026_12.md` §3.2c/§3.2e）：
 *   TB<15,360> 单样本反向 17.6 ms 里 **94% 在 MultiHeadAttention**；`probe_tb_segments`
 *   把它拆开看，最大的一块是**权重梯度**：`g.wq/wk/wv` 每头 3 张 (114×1710) + `g.wo`
 *   一张 (1710×1710)，形状都是 K=1 的外积 ⇒ 每样本对 ~46 MB 的梯度矩阵各写一遍
 *   （读改写 ⇒ 约 92 MB 有效访存）。而"每样本都写一遍"在数学上完全没必要 ——
 *   权重梯度本来就是**对样本求和**的。
 *
 *   打开本开关时：`MultiHeadAttention::backward` **不更新** g.w*，只把
 *   (dq,dk,dv)（每头）与 (x,e,a) 按样本攒进缓冲；一批学完后由
 *   `PPO::learnFromReplay` 调 `flushDeferredGrad()`，用 **K=样本数 的 GEMM**
 *   一次性累加 ⇒ 写放大从"每样本一次"变成"每批一次"（S=64 ⇒ 1/64 次），
 *   并且走 `mm_kikj` 分块内核（K=64 ≥ 32）。
 *
 * 口径边界（三条）：
 *   1. 累加顺序变了（逐样本外积 → 一次 GEMM）⇒ 与旧实现**非逐位**，同 C3，
 *      验收用容差闸门（`test_grad` / `test_ppo_backbone` / `test_ppomcts`）。
 *   2. **默认关**（`deferDWGrad()` 默认 false）⇒ 不打开时逐位相同。
 *   3. 只影响**训练**（推理不调用 backward）；权重格式与推理路径完全不变。
 * ===================================================================== */
inline bool &deferDWGrad()
{
    thread_local bool v = false;
    return v;
}

/*
 * =====================================================================
 * fp16 常驻权重的注意力辅助（2026-12 R1.11）
 * =====================================================================
 * 为什么需要它: Part 13 的 profile 显示一次前向占每模拟 ~85%（探针口径）/67%
 * （bench 口径），而那次前向是**纯带宽**。Part 15 把 iFcLayer 的权重做成了 fp16
 * 常驻（FFN 那 ~9.3%），实测前向只有 1.09x —— 因为一个 TB 专家 **90.4% 的参数在
 * 注意力**（wq/wk/wv 每头 3x114x1710、wo 1710x1710），而它们存在 ScaledDotProduct /
 * MultiHeadAttention 里的**裸 Tensor** 上，不走 iFcLayer::read，所以拿不到 fp16 副本。
 * 本文件补上这一块。
 *
 * 数值口径与 Part 14 的 parity 完全同一套（权重被舍入到 fp16；gemv_half 的累加顺序
 * 与 gemv_ikkj/dot 逐位一致）。开关: RL::Random::setFp16Resident(true) / env CHESS_FP16=1，
 * **默认关 => 与改动前逐位相同**。
 * ===================================================================== */
inline void buildHalfOf(const Tensor &w, std::vector<std::uint16_t> &wh)
{
    wh.clear();
    if (!Random::fp16Resident()) { return; }
    if (w.shape().rank() != 2) { return; }
    const std::size_t n = w.numel();
    if (n == 0) { return; }
    wh.resize(n);
    if (!simdops::toHalf(w.data(), wh.data(), n)) { wh.clear(); }
    return;
}

/* ---------------------------------------------------------------------
   同一块权重也可以做 INT8/Q8_0 常驻（2026-12 R1.13）。布局与 iFcLayer 一致:
   Wq (rows*Kpad int8) + Ws (rows*(Kpad/32) float)，Kpad = ceil(K/32)*32。
   --------------------------------------------------------------------- */
/* ---------------------------------------------------------------------
   同一块权重也可以做 INT8/Q8_0 常驻（2026-12 R1.13/R1.15）。行内布局与 iFcLayer 一致:
   每行 = [Kpad int8][nb float scale]，行跨距 64 B 对齐（llm.asm 的 per-row split）。
   --------------------------------------------------------------------- */
inline void buildQ8Of(const Tensor &w, std::vector<unsigned char> &buf,
                      std::size_t &kpadOut, std::size_t &strideOut)
{
    buf.clear(); kpadOut = 0; strideOut = 0;
    if (!Random::q8Resident()) { return; }
    if (!simdops::q8KernelAvailable()) { return; }
    if (w.shape().rank() != 2) { return; }
    const std::size_t rows = (std::size_t)w.shape()[0];
    const std::size_t k = (std::size_t)w.shape()[1];
    const std::size_t kpad = (k + 31) / 32 * 32;
    const std::size_t stride = simdops::q8RowStride(kpad);
    if (rows == 0 || kpad < 32 || stride == 0) { return; }
    std::vector<float> pad(kpad, 0.0f);
    std::vector<std::int8_t> tq(kpad, 0);
    std::vector<float> ts(kpad / 32, 0.0f);
    buf.assign(rows * stride, 0);
    for (std::size_t r = 0; r < rows; r++) {
        std::fill(pad.begin(), pad.end(), 0.0f);
        std::memcpy(pad.data(), w.data() + r * k, k * sizeof(float));
        if (!simdops::quantizeQ8(pad.data(), kpad, tq.data(), ts.data())) {
            buf.clear(); return;
        }
        unsigned char *dst = buf.data() + r * stride;
        std::memcpy(dst, tq.data(), kpad);
        std::memcpy(dst + kpad, ts.data(), (kpad / 32) * sizeof(float));
    }
    kpadOut = kpad;
    strideOut = stride;
    return;
}

/* z += W*x 的 Q8 版本；返回 false = 走不了 */
inline bool gemvQ8Acc(Tensor &z, const std::vector<unsigned char> &buf, std::size_t kpad,
                      const Tensor &x, int rows, int kdim,
                      std::vector<float> &pad, std::vector<std::int8_t> &tq,
                      std::vector<float> &ts)
{
    if (buf.empty() || kpad == 0) { return false; }
    if (x.shape().rank() != 2 || x.shape()[1] != 1 || x.stride()[0] != 1) { return false; }
    if ((std::size_t)x.shape()[0] != (std::size_t)kdim) { return false; }
    if (z.shape().rank() != 2 || z.shape()[1] != 1 || z.stride()[0] != 1) { return false; }
    if ((std::size_t)z.shape()[0] != (std::size_t)rows) { return false; }
    pad.assign(kpad, 0.0f);
    std::memcpy(pad.data(), x.data(), (std::size_t)kdim * sizeof(float));
    tq.assign(kpad, 0);
    ts.assign(kpad / 32, 0.0f);
    if (!simdops::quantizeQ8(pad.data(), kpad, tq.data(), ts.data())) { return false; }
    return simdops::gemv_q8(z.data(), (std::size_t)rows, buf.data(), kpad, tq.data(), ts.data());
}

/* z += W*x 的 fp16 版本（W 以 half 常驻）；返回 false = 这次走不了, 调用方回退 linalg::matmulAcc */
inline bool gemvHalfAcc(Tensor &z, const std::vector<std::uint16_t> &wh,
                        const Tensor &x, int rows, int kdim)
{
    if (wh.empty()) { return false; }
    if (kdim < 8) { return false; }
    if (x.shape().rank() != 2 || x.shape()[1] != 1 || x.stride()[0] != 1) { return false; }
    if ((std::size_t)x.shape()[0] != (std::size_t)kdim) { return false; }
    if (z.shape().rank() != 2 || z.shape()[1] != 1 || z.stride()[0] != 1) { return false; }
    if ((std::size_t)z.shape()[0] != (std::size_t)rows) { return false; }
    return simdops::gemv_half(z.data(), (std::size_t)rows, wh.data(),
                              (std::size_t)kdim, x.data());
}

class PositionalEncoder : public iLayer
{
public:
    int inputDim;
    int pos;
    Tensor pe;
public:
    PositionalEncoder(){}
    explicit PositionalEncoder(int inputDim_, bool withGrad_)
        :inputDim(inputDim_), pos(0)
    {
        /* pe must be allocated: it was previously written out of bounds. */
        pe = Tensor::zeros(Shape({inputDim, 1}));
        o = Tensor::zeros(Shape({inputDim, 1}));
        e = Tensor::zeros(Shape({inputDim, 1}));
    }

    Tensor& forward(const Tensor& x, bool inference=false) override
    {
        requireWired("PositionalEncoder");     /* 死代码守卫: 见 ilayer.h */
        float d = float(x.numel());
        for (std::size_t i = 0; i < x.numel(); i++) {
            if (i%2 == 0) {
                pe[i] = std::sin(float(pos)/std::pow(10000.0f, float(i)/d));
            } else {
                pe[i] = std::cos(float(pos)/std::pow(10000.0f, float(i - 1)/d));
            }
            o[i] = x[i] + pe[i];
        }
        pos++;
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /* o = x + pe with pe a constant, so dL/dx = dL/do = e */
        for (std::size_t i = 0; i < e.numel(); i++) {
            ei[i] += e[i];
        }
        e.fill(0.0f);
        o.fill(0.0f);
        return;
    }
    void SGD(float lr) override
    {

    }
    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {

    }
    void Adam(float lr, float alpha, float beta,
                      float alpha_, float beta_,
                      float decay, bool clipGrad) override
    {

    }
    void clamp(float c0, float cn) override
    {

    }
    void copyTo(iLayer* layer) override
    {

    }
    void softUpdateTo(iLayer* layer, float alpha) override
    {

    }
};


class ScaledDotProduct : public iLayer
{
public:
    class ScaledDotProductGrad
    {
    public:
        Tensor wq;
        Tensor wk;
        Tensor wv;
    public:
        ScaledDotProductGrad(){}
        void zero()
        {
            wq.fill(0.0f);
            wk.fill(0.0f);
            wv.fill(0.0f);
            return;
        }
    };
public:
    int inputDim;
    int outputDim;
    float d;
    Tensor wq;
    Tensor wk;
    Tensor wv;
    /* [2026-12 R1.11] fp16 常驻副本（默认关 => 这几位一直是空的） */
    std::vector<std::uint16_t> wqH;
    std::vector<std::uint16_t> wkH;
    std::vector<std::uint16_t> wvH;
    /* [2026-12 R1.13] INT8/Q8_0 常驻副本与激活量化暂存 */
    std::vector<unsigned char> wqQ, wkQ, wvQ;   /* 行内布局 [Kpad int8][nb float] */
    std::size_t wqQk = 0, wkQk = 0, wvQk = 0;
    std::size_t wqQstride = 0, wkQstride = 0, wvQstride = 0;
    std::vector<float> q8pad;
    std::vector<std::int8_t> q8xq;
    std::vector<float> q8xs;
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor z;
    ScaledDotProductGrad g;
    ScaledDotProductGrad gv;
    ScaledDotProductGrad gm;
    /*
       [2026-12] 延迟权重梯度：由 `MultiHeadAttention` 在 `deferDWGrad()` 打开时
       指向它自己的 (S×d_k) 缓冲里"本样本、本头"那一段；非空时 `backward` 只把
       dq/dk/dv 抄过去，**不**更新 g.w*（g.w* 留到 flush 时一次 GEMM 累加）。
    */
    float *dwDQ = nullptr;
    float *dwDK = nullptr;
    float *dwDV = nullptr;
public:
    ScaledDotProduct(){}

    explicit ScaledDotProduct(int inputDim_, int outputDim_, bool withGrad_)
        :inputDim(inputDim_),outputDim(outputDim_)
    {
        type = LAYER_SCALEDDOTPRODUCT;
        wq = Tensor::zeros(Shape({outputDim, inputDim}));
        wk = Tensor::zeros(Shape({outputDim, inputDim}));
        wv = Tensor::zeros(Shape({outputDim, inputDim}));
        Random::uniform(wq, -1, 1);
        Random::uniform(wk, -1, 1);
        Random::uniform(wv, -1, 1);
        q = Tensor::zeros(Shape({outputDim, 1}));
        k = Tensor::zeros(Shape({outputDim, 1}));
        v = Tensor::zeros(Shape({outputDim, 1}));
        o = Tensor::zeros(Shape({outputDim, 1}));
        e = Tensor::zeros(Shape({outputDim, 1}));
        z = Tensor::zeros(Shape({outputDim, outputDim}));
        if (withGrad_) {
            g.wq = Tensor::zeros(Shape({outputDim, inputDim}));
            g.wk = Tensor::zeros(Shape({outputDim, inputDim}));
            g.wv = Tensor::zeros(Shape({outputDim, inputDim}));
            gv.wq = Tensor::zeros(Shape({outputDim, inputDim}));
            gv.wk = Tensor::zeros(Shape({outputDim, inputDim}));
            gv.wv = Tensor::zeros(Shape({outputDim, inputDim}));
            gm.wq = Tensor::zeros(Shape({outputDim, inputDim}));
            gm.wk = Tensor::zeros(Shape({outputDim, inputDim}));
            gm.wv = Tensor::zeros(Shape({outputDim, inputDim}));
        }
        d = std::sqrt(outputDim);
    }

    static std::shared_ptr<ScaledDotProduct> _(int inputDim, int outputDim, bool withGrad)
    {
        return std::make_shared<ScaledDotProduct>(inputDim, outputDim, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        q.fill(0.0f);
        k.fill(0.0f);
        v.fill(0.0f);
        z.fill(0.0f);
        o.fill(0.0f);
        if (!gemvQ8Acc(q, wqQ, wqQk, x, outputDim, inputDim, q8pad, q8xq, q8xs) &&
            !gemvHalfAcc(q, wqH, x, outputDim, inputDim)) { linalg::matmulAcc(q, wq, x); }
        if (!gemvQ8Acc(k, wkQ, wkQk, x, outputDim, inputDim, q8pad, q8xq, q8xs) &&
            !gemvHalfAcc(k, wkH, x, outputDim, inputDim)) { linalg::matmulAcc(k, wk, x); }
        if (!gemvQ8Acc(v, wvQ, wvQk, x, outputDim, inputDim, q8pad, q8xq, q8xs) &&
            !gemvHalfAcc(v, wvH, x, outputDim, inputDim)) { linalg::matmulAcc(v, wv, x); }
        linalg::matmulNtAcc(z, q, k);
        simdops::div(z.data(), z.data(), d, (std::size_t)z.numel());   /* v1: z /= d */
        softmax(z);
        linalg::matmulAcc(o, z, v);
        return o;
    }

    /*
        Reference implementation: backward using explicit O(N⁴) softmax Jacobian matrix.

        Constructs the full N²×N² Jacobian J(i,j) = z[i]·(δ_ij - z[j]),
        then computes vec(dz) = J^T · vec(dz_hat) via kikj.

        This is mathematically correct but O(N⁴) time and O(N⁴) memory.
        Use backward() instead for O(N²) performance.
    */
    void backward_jacobian(Tensor &ei)
    {
        Tensor dv = Tensor::zeros(Shape({outputDim, 1}));
        linalg::matmulTnAcc(dv, z, e);

        Tensor dz_hat = Tensor::zeros(Shape({outputDim, outputDim}));
        linalg::matmulNtAcc(dz_hat, e, v);

        /* Explicit N²×N² Jacobian matrix construction (O(N⁴) memory + time) */
        Tensor J = Softmax::jacobian(z);           // N² × N² matrix!
        Tensor dz_hat_vec = dz_hat;
        dz_hat_vec = dz_hat_vec.reshape(Shape({outputDim*outputDim, 1}));
        Tensor dz_vec = Tensor::zeros(Shape({outputDim*outputDim, 1}));
        linalg::matmulTnAcc(dz_vec, J, dz_hat_vec);   // J^T · vec(dz_hat)
        dz_vec = dz_vec.reshape(Shape({outputDim, outputDim}));

        Tensor dq = Tensor::zeros(Shape({outputDim, 1}));
        linalg::matmulAcc(dq, dz_vec, k);
        simdops::div(dq.data(), dq.data(), d, (std::size_t)dq.numel());   /* v1: dq /= d */

        Tensor dk = Tensor::zeros(Shape({outputDim, 1}));
        Tensor dz_t = dz_vec.transpose(0, 1);
        linalg::matmulAcc(dk, dz_t, q);
        simdops::div(dk.data(), dk.data(), d, (std::size_t)dk.numel());   /* v1: dk /= d */

        linalg::matmulTnAcc(ei, wq, dq);
        linalg::matmulTnAcc(ei, wk, dk);
        linalg::matmulTnAcc(ei, wv, dv);
        return;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /*
            Correct backward through ScaledDotProduct:
            o = ẑ · v, ẑ = softmax(q·k^T / d)

            Given e = ∂L/∂o (N×1):
            1. ∂L/∂v = ẑ^T · e                          (N×1)
            2. ∂L/∂ẑ = e · v^T                          (N×N)
            3. vec(∂L/∂z) = J^T · vec(∂L/∂ẑ)           (O(N²) via jacobian_transpose_mul)
            4. ∂L/∂q = (∂L/∂z) · k / d                  (N×1)
            5. ∂L/∂k = (∂L/∂z)^T · q / d                (N×1)
            6. ∂L/∂x = Wq^T·∂L/∂q + Wk^T·∂L/∂k + Wv^T·∂L/∂v
            7. g.wq += ∂L/∂q · x^T, etc.
        */

        /* Step 1: ∂L/∂v = z^T · e  (kikj: result(i) = Σ_k z(k,i)·e(k)) */
        Tensor dv = Tensor::zeros(Shape({outputDim, 1}));
        linalg::matmulTnAcc(dv, z, e);

        /* Step 2: ∂L/∂ẑ = e · v^T  (ikjk: dz_hat(i,j) = e(i)·v(j)) */
        Tensor dz_hat = Tensor::zeros(Shape({outputDim, outputDim}));
        linalg::matmulNtAcc(dz_hat, e, v);

        /* Step 3: ∂L/∂z = J^T · ∂L/∂ẑ  (O(N²) softmax Jacobian-vector product) */
        Tensor dz = Tensor::zeros(Shape({outputDim, outputDim}));
        Softmax::jacobian_transpose_mul(z, dz_hat, dz);

        /* Step 4: ∂L/∂q = dz · k / d  */
        Tensor dq = Tensor::zeros(Shape({outputDim, 1}));
        linalg::matmulAcc(dq, dz, k);
        simdops::div(dq.data(), dq.data(), d, (std::size_t)dq.numel());   /* v1: dq /= d */

        /* ∂L/∂k = dz^T · q / d */
        Tensor dk = Tensor::zeros(Shape({outputDim, 1}));
        Tensor dz_t = dz.transpose(0, 1);
        linalg::matmulAcc(dk, dz_t, q);
        simdops::div(dk.data(), dk.data(), d, (std::size_t)dk.numel());   /* v1: dk /= d */

        /* Step 5: ∂L/∂x = Wq^T·dq + Wk^T·dk + Wv^T·dv
           NOTE: DO NOT zero ei here! May be called from multi-head attention
           which accumulates all heads' gradients. */
        linalg::matmulTnAcc(ei, wq, dq);
        linalg::matmulTnAcc(ei, wk, dk);
        linalg::matmulTnAcc(ei, wv, dv);

        /* Step 6: Parameter gradients */
        if (dwDQ != nullptr) {
            /*
               [2026-12] 延迟口径：只把 dq/dk/dv 抄给调用方的 (S×d_k) 缓冲，
               `g.wq/wk/wv` 的 `+= d·xᵀ` 留到 `MultiHeadAttention::flushDeferredGrad()`
               里用一次 K=S 的 GEMM 累加（写放大从每样本一次降到每批一次）。
            */
            const std::size_t n = (std::size_t)outputDim;
            if (dwDK != nullptr) { std::memcpy(dwDK, dk.data(), sizeof(float) * n); }
            if (dwDV != nullptr) { std::memcpy(dwDV, dv.data(), sizeof(float) * n); }
            std::memcpy(dwDQ, dq.data(), sizeof(float) * n);
        } else {
            linalg::matmulNtAcc(g.wq, dq, x);    // g.wq += dq · x^T
            linalg::matmulNtAcc(g.wk, dk, x);    // g.wk += dk · x^T
            linalg::matmulNtAcc(g.wv, dv, x);    // g.wv += dv · x^T
        }

        /* Clear cached state */
        q.fill(0.0f);
        k.fill(0.0f);
        v.fill(0.0f);
        z.fill(0.0f);
        o.fill(0.0f);
        e.fill(0.0f);
        return;
    }

    void SGD(float lr) override
    {
        Optimize::SGD(wq, g.wq, lr);
        Optimize::SGD(wk, g.wk, lr);
        Optimize::SGD(wv, g.wv, lr);
        g.zero();
        return;
    }

    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        Optimize::RMSProp(wq, gv.wq, g.wq, lr, rho, decay, clipGrad);
        Optimize::RMSProp(wk, gv.wk, g.wk, lr, rho, decay, clipGrad);
        Optimize::RMSProp(wv, gv.wv, g.wv, lr, rho, decay, clipGrad);
        g.zero();
        return;
    }

    /* 梯度范数² / 梯度缩放 (全局裁剪; 见 ilayer.h 的同名虚函数) */
    double gradNorm2() const override
    {
        return gradNorm2Of(g.wq) + gradNorm2Of(g.wk) + gradNorm2Of(g.wv);
    }
    void scaleGrad(float s) override
    {
        scaleTensorGrad(g.wq, s);
        scaleTensorGrad(g.wk, s);
        scaleTensorGrad(g.wv, s);
    }

     void Adam(float lr, float alpha, float beta,
               float alpha_, float beta_,
               float decay, bool clipGrad) override
    {
        Optimize::Adam(wq, gv.wq, gm.wq, g.wq,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        Optimize::Adam(wk, gv.wk, gm.wk, g.wk,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        Optimize::Adam(wv, gv.wv, gm.wv, g.wv,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        g.zero();
        return;
    }

     void clamp(float c0, float cn) override
     {
         Optimize::clamp(wq, c0, cn);
         Optimize::clamp(wk, c0, cn);
         Optimize::clamp(wv, c0, cn);
         return;
     }

     virtual void copyTo(iLayer* layer) override
     {
         ScaledDotProduct *pLayer = static_cast<ScaledDotProduct*>(layer);
         pLayer->wq = wq;
         pLayer->wk = wk;
         pLayer->wv = wv;
         return;
     }
     virtual void softUpdateTo(iLayer* layer, float alpha) override
     {
         ScaledDotProduct *pLayer = static_cast<ScaledDotProduct*>(layer);
         lerp(pLayer->wq, wq, alpha);
         lerp(pLayer->wk, wk, alpha);
         lerp(pLayer->wv, wv, alpha);
         return;
     }

     virtual void write(std::ostream &file) override
     {
         /* w */
         file<<codec::encodeTensorLine(wq)<<std::endl;
         file<<codec::encodeTensorLine(wk)<<std::endl;
         file<<codec::encodeTensorLine(wv)<<std::endl;
         return;
     }

     virtual void read(std::istream &file) override
     {
         /* w */
         std::string wqs;
         std::getline(file, wqs);
         codec::decodeTensorLine(wqs.c_str(), wqs.size(), wq);
         std::string wks;
         std::getline(file, wks);
         codec::decodeTensorLine(wks.c_str(), wks.size(), wk);
         std::string wvs;
         std::getline(file, wvs);
         codec::decodeTensorLine(wvs.c_str(), wvs.size(), wv);
         /* [2026-12 R1.11] fp16 常驻副本（开关默认关 => 空操作） */
         buildHalfOf(wq, wqH);
         buildHalfOf(wk, wkH);
         buildHalfOf(wv, wvH);
         buildQ8Of(wq, wqQ, wqQk, wqQstride);
         buildQ8Of(wk, wkQ, wkQk, wkQstride);
         buildQ8Of(wv, wvQ, wvQk, wvQstride);
         return;
     }
};

template<int N>
class Attention : public iLayer
{
public:
    class AttentionGrad
    {
    public:
        Tensor w1;
        Tensor w2;
        Tensor b;
    public:
        AttentionGrad(){}
        void zero()
        {
            w1.fill(0.0f);
            w2.fill(0.0f);
            b.fill(0.0f);
        }
    };
public:
    int inputDim;
    int unitDim;
    int outputDim;
    Tensor w1;
    Tensor w2;
    Tensor b;
    Tensor a;
    ScaledDotProduct dotProduct[N];
    AttentionGrad g;
    AttentionGrad v;
    AttentionGrad m;
public:
    Attention(){}
    explicit Attention(int inputDim_, int unitDim_, bool withGrad)
        :inputDim(inputDim_),unitDim(unitDim_)
    {
        type = LAYER_ATTENTION;
        outputDim = unitDim*N;
        w1 = Tensor::zeros(Shape({outputDim, outputDim}));
        w2 = Tensor::zeros(Shape({outputDim, inputDim}));
        b = Tensor::zeros(Shape({outputDim, 1}));
        Random::uniform(w1, -1, 1);
        Random::uniform(w2, -1, 1);
        Random::uniform(b, -1, 1);
        for (int i = 0; i < N; i++) {
            dotProduct[i] = ScaledDotProduct(inputDim, unitDim, withGrad);
        }
        a = Tensor::zeros(Shape({outputDim, 1}));
        o = Tensor::zeros(Shape({outputDim, 1}));
        e = Tensor::zeros(Shape({outputDim, 1}));
        if (withGrad) {
            g.w1 = Tensor::zeros(Shape({outputDim, outputDim}));
            v.w1 = Tensor::zeros(Shape({outputDim, outputDim}));
            m.w1 = Tensor::zeros(Shape({outputDim, outputDim}));
            g.w2 = Tensor::zeros(Shape({outputDim, inputDim}));
            v.w2 = Tensor::zeros(Shape({outputDim, inputDim}));
            m.w2 = Tensor::zeros(Shape({outputDim, inputDim}));
            g.b = Tensor::zeros(Shape({outputDim, 1}));
            v.b = Tensor::zeros(Shape({outputDim, 1}));
            m.b = Tensor::zeros(Shape({outputDim, 1}));
        }
    }
    static std::shared_ptr<Attention> _(int inputDim, int outputDim, bool withGrad)
    {
        return std::make_shared<Attention>(inputDim, outputDim, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        requireWired("Attention<N>");     /* 死代码守卫: 见 ilayer.h */
        for (int i = 0; i < N; i++) {
            Tensor &out = dotProduct[i].forward(x, inference);
            /* v1 的 `a.embedding({i*unitDim, 0}, out)` 是就地写入（embedding 返回可写视图）；
               v2 的 slice 返回新描述符 ⇒ 显式 copyTo（同 MHA::forward 的那个坑） */
            Tensor dstHead = a.slice(0, i * unitDim, i * unitDim + unitDim);
            linalg::copyTo(dstHead, out);
        }
        o.fill(0.0f);
        linalg::matmulAcc(o, w1, a);
        linalg::matmulAcc(o, w2, x);
        simdops::add(o.data(), o.data(), b.data(), (std::size_t)o.numel());   /* v1: o += b */
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = Tanh::f(o[i]);
        }
        return o;
    }

    void backward(const Tensor &x, Tensor &ei) override
    {
        /*
            Attention backward:
            o = tanh(z), z = w1·a + w2·x + b
            a = [head₁(x); head₂(x); ...; headₙ(x)]

            Given e = ∂L/∂o (N×1):
            ∂L/∂z = e ⊙ tanh'(o)             → dy
            ∂L/∂x = w2^T · dy                (residual path)
            ∂L/∂a = w1^T · dy                (attention path)
                  = [∂L/∂head₁; ...; ∂L/∂headₙ]
            Each ∂L/∂head_i backpropagates through ScaledDotProduct to ∂L/∂x
        */

        /* ∂L/∂z = e ⊙ tanh'(o) */
        Tensor dy = Tensor::zeros(Shape({outputDim, 1}));
        for (std::size_t i = 0; i < outputDim; i++) {
            dy[i] = Tanh::df(o[i])*e[i];
        }
        /* w2 residual path: ∂L/∂x += w2^T · dy  */
        linalg::matmulTnAcc(ei, w2, dy);

        /* w1 attention path through heads:
           ∂L/∂a = w1^T · dy
           then backprop through each head */
        Tensor da = Tensor::zeros(Shape({outputDim, 1}));
        linalg::matmulTnAcc(da, w1, dy);
        for (int i = 0; i < N; i++) {
            /*
                Broadcast the correct gradient to each ScaledDotProduct head.
                o = tanh(w1·a + w2·x + b), a = [head₁...headₙ]
                Given e = ∂L/∂o:
                head_i.e = ∂L/∂(head_i_output)
                = block_of(w1^T · (e ⊙ tanh'(o)), i*unitDim, unitDim)
            */
            /* v1 是 `da.block({i*unitDim, 0}, {unitDim, 1})`（返回可写视图，赋值即就地写入）；
               v2 的 slice 返回新描述符 ⇒ 显式 copyTo（同 MultiHeadAttention::forward 的坑） */
            dotProduct[i].e = da.slice(0, i * unitDim, i * unitDim + unitDim).clone();
            dotProduct[i].backward(x, ei);    /* accumulates ∂L/∂x_head into ei */
        }

        /*
            ∂L/∂z = e ⊙ tanh'(o)                  → dy
            g.w1 += dy · a^T
            g.w2 += dy · x^T
            g.b  += dy
            For each head: da_i = block_of(w1^T·dy), gradient(da_i)
        */
        linalg::matmulNtAcc(g.w1, dy, a);
        linalg::matmulNtAcc(g.w2, dy, x);
        simdops::add(g.b.data(), g.b.data(), dy.data(), (std::size_t)g.b.numel());   /* v1: g.b += dy */
        o.fill(0.0f);
        e.fill(0.0f);
        return;
    }

    void SGD(float learningRate) override
    {
        Optimize::SGD(w1, g.w1, learningRate);
        Optimize::SGD(w2, g.w2, learningRate);
        Optimize::SGD(b, g.b, learningRate);
        for (int i = 0; i < N; i++) {
            dotProduct[i].SGD(learningRate);
        }
        g.zero();
        return;
    }

    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        Optimize::RMSProp(w1, v.w1, g.w1, lr, rho, decay, clipGrad);
        Optimize::RMSProp(w2, v.w2, g.w2, lr, rho, decay, clipGrad);
        Optimize::RMSProp(b, v.b, g.b, lr, rho, decay, clipGrad);
        for (int i = 0; i < N; i++) {
            dotProduct[i].RMSProp(lr, rho, decay, clipGrad);
        }
        g.zero();
        return;
    }

    void Adam(float lr, float alpha, float beta,
              float alpha_, float beta_,
              float decay, bool clipGrad) override
    {
        Optimize::Adam(w1, v.w1, m.w1, g.w1,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        Optimize::Adam(w2, v.w2, m.w2, g.w2,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        Optimize::Adam(b, v.b, m.b, g.b,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        for (int i = 0; i < N; i++) {
            dotProduct[i].Adam(lr, alpha, beta,
                               alpha_, beta_,
                               decay, clipGrad);
        }
        g.zero();
        return;
    }

     void clamp(float c0, float cn) override
     {
         Optimize::clamp(w1, c0, cn);
         Optimize::clamp(w2, c0, cn);
         Optimize::clamp(b, c0, cn);
         for (int i = 0; i < N; i++) {
             dotProduct[i].clamp(c0, cn);
         }
         return;
     }

     void copyTo(iLayer* layer) override
     {
         Attention *pLayer = static_cast<Attention*>(layer);
         pLayer->w1 = w1;
         pLayer->w2 = w2;
         pLayer->b = b;
         for (int i = 0; i < N; i++) {
            dotProduct[i].copyTo(&pLayer->dotProduct[i]);
         }
         return;
     }

     void softUpdateTo(iLayer* layer, float alpha) override
     {
         Attention *pLayer = static_cast<Attention*>(layer);
         lerp(pLayer->w1, w1, alpha);
         lerp(pLayer->w2, w2, alpha);
         lerp(pLayer->b, b, alpha);
         for (int i = 0; i < N; i++) {
             dotProduct[i].softUpdateTo(&pLayer->dotProduct[i], alpha);
         }
         return;
     }

     virtual void write(std::ostream &file) override
     {
         /* w */
         file<<tensorToString(w1)<<std::endl;
         file<<tensorToString(w2)<<std::endl;
         /* b */
         file<<tensorToString(b)<<std::endl;
         for (int i = 0; i < N; i++) {
             dotProduct[i].write(file);
         }
         return;
     }

     virtual void read(std::istream &file) override
     {
         /* w */
         std::string w1s;
         std::getline(file, w1s);
         w1 = tensorFromString(w1s);
         std::string w2s;
         std::getline(file, w2s);
         w2 = tensorFromString(w2s);
         std::string bs;
         std::getline(file, bs);
         b = tensorFromString(bs);

         for (int i = 0; i < N; i++) {
             dotProduct[i].read(file);
         }
         return;
     }
};

/*
    Standard Multi-Head Attention (Transformer MHA)

    Architecture:
        For each head i (0..h-1) with head_dim = d_k = modelDim / numHeads:
            q_i = Wq_i · x   (d_k × 1)
            k_i = Wk_i · x   (d_k × 1)
            v_i = Wv_i · x   (d_k × 1)
            attn_i = softmax(q_i · k_i^T / √d_k)  (d_k × d_k)
            head_i = attn_i · v_i  (d_k × 1)

        all_heads = [head₀; head₁; ...; head_{h-1}]  (modelDim × 1)
        o = Wo · all_heads  (modelDim × 1)

    Key differences from Attention<N> class:
        - No tanh activation
        - No residual/W2 path
        - Standard output projection Wo
        - Cleaner multi-head gradient accumulation (broadcast + backward)

    Forward:
        output = Wo · concat(head₁(x), ..., headₕ(x))

    Backward (given e = ∂L/∂o, modelDim×1):
        1. ∂L/∂all_heads = Wo^T · e  (modelDim×1)
        2. For each head i: ∂L/∂head_i = block(∂L/∂all_heads, i·d_k, d_k)
        3. Each head_i.backward accumulates ∂L/∂x into ei

    Gradient:
        1. g.Wo += e · (all_heads)^T  (ikjk)
        2. Each head_i.gradient(x, y) computes its Wq/Wk/Wv gradients

    Integration with Net::backward:
        Uses LAYER_MHA type. The same broadcast + backward pattern works.

    ================================================================
      [2026-09 dev-sacmoetb] 第二个模板参数 HonorHeads: "头数必须整除 d_model" 这个
      隐式约束曾经把本工程的 TB 专家骨干**静默降级**了 5 倍
    ================================================================
      症状 (实测, 见 .r1build/tbprobe.cpp 与 test_sacaz [17]): SACAZAgent 的 TB 专家
      配置写的是 `MOE_TB_HEADS = 15`("d_model/15 = 84 维/头"), 而它真实的 d_model 是
      `STATE_DIM = 17*90 + 3 = 1263 = 3 x 421` (421 是素数)。`numHeads` 从 15 往下找
      第一个整除 1263 的数 —— 找到的是 **3**。于是:

        * 真实 head 数 = 3, d_k = 421, 注意力矩阵元素数 = 3*421² = 531,723
          (设计意图是 15*84² = 105,840, **多算 5 倍**);
        * 单个 TB 专家前向实测 **17.17 ms**, 而同一个类在 d_model=1260 (可整除) 上
          只要 **5.71 ms** —— 3.0 倍;
        * `heads[NumHeads]` 是**定长数组**, 15 个 head 全部被构造, 只有 3 个被用到 ——
          **80% 的 qkv 张量是死的** (每个专家分配 96 MB, 实际参与 19 MB; 算上
          withGrad 的 g/gv/gm 三份副本, 一个 5 网 TB agent 因此常驻 1.6 GB)。

      修法 (两件, 都不改变任何"能整除"情形的逐位行为):
        1. `heads` 从定长数组改成 `std::vector`, 只装**在用**的那些 head —— 死内存归零。
           **注意随机数流**: 构造循环仍然跑 `NumHeads` 次 (`ScaledDotProduct` 的构造
           里会抽 wq/wk/wv 的随机数), 只是没被用到的那些构造完就丢掉 —— 这样
           `Random` 的消耗次数与改动前**逐次相同**, 所有既有 golden / 权重不受影响。
        2. `HonorHeads = true` 时按**请求的** head 数切分: `d_k = d_model / NumHeads`
           (整除截断), 允许 `numHeads * d_k < d_model`, 尾部那几个坐标不进注意力拼接
           (它们在 `a` 里恒为 0, 但仍然通过残差与 Wo 参与前向/反向)。
           `HonorHeads = false` (默认) 保持老的"找最大整除因子"口径 —— 其余所有用户
           (PPO / DQN+AB / RL::SAC / SACAZLegacyAgent) 一位都不动。

      为什么不是"把 d_model 补到能整除": d_model 由状态编码定死 (1263), 而
      `TransformerBlock` 是 d_model -> d_model 的层, 不能改宽度; 补宽还会改动
      LayerNorm 的统计量。允许"头没铺满"是这里唯一不引入新层的修法。
*/
template<int NumHeads, bool HonorHeads = false>
class MultiHeadAttention : public iLayer
{
public:
    class MHAGrad
    {
    public:
        Tensor wo;
    public:
        MHAGrad(){}
        void zero() { wo.fill(0.0f); }
    };
public:
    int inputDim;
    int numHeads;      // heads actually used (<= NumHeads, divides d_model)
    int d_k;           // head dimension = d_model / numHeads
    int d_model;       // total model dimension — NEVER modified after construction
    Tensor wo;         // output projection (d_model × d_model)
    std::vector<std::uint16_t> woH;   // [2026-12 R1.11] fp16 常驻副本（默认关 => 空）
    std::vector<unsigned char> woQ;  // [2026-12 R1.13] INT8/Q8_0 常驻副本（行内布局）
    std::size_t woQk = 0;
    std::size_t woQstride = 0;
    std::vector<float> o8pad;
    std::vector<std::int8_t> o8xq;
    std::vector<float> o8xs;
    Tensor a;          // concatenated head outputs (d_model × 1)
    std::vector<ScaledDotProduct> heads;   // 只用到的那些 (见类头注释)
    MHAGrad g;
    MHAGrad v;
    MHAGrad m;
    /*
       =====================================================================
       [2026-12] **延迟权重梯度**缓冲（`deferDWGrad()` 打开时才用；默认空/不分配）
       =====================================================================
       布局一律"头优先"：第 i 头第 r 个样本在 `dwQ[i*dwCap*d_k + r*d_k]`。
       这样 flush 时每个头的 (S×d_k) 是**连续**的，可以直接喂给 `matmulTnAcc`
       （K=S ≥ 32 ⇒ 走 `mm_kikj` 分块内核）。
       x/e/a 是"(S × dim)"，dim 分别是 inputDim / d_model / d_model。
       =====================================================================
    */
    int dwRows = 0;                 /* 本批已攒的样本数 */
    int dwCap = 0;                  /* 容量（按样本数） */
    std::vector<float> dwQ, dwK, dwV;   /* numHeads × dwCap × d_k */
    std::vector<float> dwX;             /* dwCap × inputDim */
    std::vector<float> dwE, dwA;        /* dwCap × d_model */
public:
    MultiHeadAttention(){}
    explicit MultiHeadAttention(int inputDim_, int d_model_, bool withGrad)
        :inputDim(inputDim_), d_model(d_model_)
    {
        type = LAYER_MHA;
        /*
         * The head count must divide d_model — unless HonorHeads is set, in which
         * case the requested NumHeads is honoured and any leftover coordinates at
         * the end of the concatenation are simply left at zero.
         *
         * The previous code did the opposite: when d_model was not divisible it
         * ROUNDED d_model UP to d_k*NumHeads (e.g. d_model=2 with NumHeads=8
         * became d_model=8). Because the template parameter NumHeads is fixed,
         * that silently desynchronised every caller that sized its own buffers
         * with the d_model it had passed in — TransformerBlock<8> built with
         * d_model=2 kept 2-wide x_norm1/o/e while this layer returned 8-wide
         * tensors, and MHA::backward then read wo(k,i) and e(k,j) out of
         * bounds. d_model is now never changed, so the layer always honours the
         * contract "input d_model in, same d_model out".
         */
        if (d_model < 1) {
            d_model = 1;
        }
        if (HonorHeads) {
            /*
               按请求的 head 数切分。d_model < NumHeads 时退到"一个坐标一个 head"
               (d_k = 1), 免得出现 d_k = 0 的空 head。
            */
            numHeads = (NumHeads < d_model) ? NumHeads : d_model;
            if (numHeads < 1) {
                numHeads = 1;
            }
            d_k = d_model / numHeads;
            if (d_k < 1) {
                d_k = 1;
            }
        } else {
            numHeads = NumHeads;
            while (numHeads > 1 && (d_model % numHeads) != 0) {
                --numHeads;
            }
            if (numHeads < 1) {
                numHeads = 1;
            }
            d_k = d_model / numHeads;
            if (d_k < 1) {
                d_k = 1;
            }
        }

        wo = Tensor::zeros(Shape({d_model, d_model}));
        Random::uniform(wo, -1, 1);
        /*
           仍然构造 NumHeads 个 (而不是 numHeads 个): 每个 ScaledDotProduct 的构造
           会从 Random 抽 wq/wk/wv —— 少构造就等于把后面所有层的初始化随机数**前移**,
           那会改掉每一个既有 agent 的初始权重 (golden / 行为还原版都会跟着变)。
           所以这里"多造的丢掉", 只保留 numHeads 个真正参与前向的。
        */
        heads.clear();
        heads.resize((std::size_t)numHeads);
        for (int i = 0; i < NumHeads; i++) {
            ScaledDotProduct h(inputDim, d_k, withGrad);
            if (i < numHeads) {
                heads[(std::size_t)i] = h;
            }
        }
        a = Tensor::zeros(Shape({d_model, 1}));
        o = Tensor::zeros(Shape({d_model, 1}));
        e = Tensor::zeros(Shape({d_model, 1}));
        if (withGrad) {
            g.wo = Tensor::zeros(Shape({d_model, d_model}));
            v.wo = Tensor::zeros(Shape({d_model, d_model}));
            m.wo = Tensor::zeros(Shape({d_model, d_model}));
        }
    }

    static std::shared_ptr<MultiHeadAttention> _(int inputDim, int d_model, bool withGrad)
    {
        return std::make_shared<MultiHeadAttention>(inputDim, d_model, withGrad);
    }

    /* ---- 结构自检读数 (只读): 让"头被静默降级 / 死内存"当场可见 ---- */
    int headsUsed() const { return numHeads; }              /* 实际参与前向的 head 数 */
    int headDim() const { return d_k; }                     /* 每个 head 的 d_k */
    int headsAllocated() const { return (int)heads.size(); }/* 分配出来的 head 数 */
    int headsRequested() const { return NumHeads; }          /* 模板参数里请求的 head 数 */
    /* 注意力矩阵的元素总数 = numHeads * d_k^2 —— TB 专家的单价基本由它决定 */
    long long attentionElements() const
    {
        return (long long)numHeads * (long long)d_k * (long long)d_k;
    }
    /* 拼接缓冲里"没有 head 写"的尾部坐标数 (HonorHeads 且头没铺满时 > 0) */
    int uncoveredCoords() const { return d_model - numHeads * d_k; }

    /* iLayer 的通用自检读数 (见 ilayer.h) —— 让上层不必知道模板参数就能读出来 */
    int attnHeadsRequested() const override { return NumHeads; }
    int attnHeadsUsed() const override { return numHeads; }
    int attnHeadDim() const override { return d_k; }
    int attnHeadsAllocated() const override { return (int)heads.size(); }
    long long attnElements() const override { return attentionElements(); }

    /*
        参数量 (只读诊断): 输出投影 + 每个**在用** head 的 q/k/v 投影。

        只数 `numHeads` 而不是模板参数 `NumHeads`: 当 d_model 不能被 NumHeads 整除
        时构造循环建了 NumHeads 个 head 而计算只用到 numHeads 个 (多出来的那些
        常驻内存、永不训练、也不写进权重文件) —— 它们不是"参数", 只是内存占用。
    */
    long long paramCount() const override
    {
        long long t = (long long)wo.numel();
        for (std::size_t i = 0; i < heads.size(); i++) {
            t += (long long)heads[i].wq.numel()
               + (long long)heads[i].wk.numel()
               + (long long)heads[i].wv.numel();
        }
        return t;
    }

    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        /*
            Forward: o = Wo · concat(head₀(x), ..., head_{h-1}(x), 0...)
            Each head_i(x) = softmax(Wq_i·x · (Wk_i·x)^T / √d_k) · Wv_i·x  (d_k × 1)

            尾部清零: 只有 `numHeads*d_k < d_model` (HonorHeads 且头没铺满) 时才做 ——
            那几个坐标没有任何 head 会写, 不清零就会读到**上一次前向的残留值**。
            能整除时这一段整个跳过, 与改动前逐位相同。
        */
        if (numHeads * d_k != d_model) {
            for (int i = 0; i < d_model; i++) {
                a[i] = 0.0f;
            }
        }
        for (int i = 0; i < numHeads; i++) {
            const Tensor &head_out = heads[(std::size_t)i].forward(x, inference);
            /* v1 是 `a.block(i*d_k, d_k) = head_out;` —— block 返回可写视图, 赋值即就地写入。
               v2 的 slice 返回**新的 Tensor 描述符**(共享 Storage), 必须显式 copyTo:
               原来的 `Tensor dstHead = a.slice(...);` 只创建了一个没人用到的局部变量,
               各头输出**从未写进 `a`** —— 于是 o = Wo·a 与 x 无关 (前向死支)。 */
            Tensor dstHead = a.slice(0, i*d_k, i*d_k + d_k);
            linalg::copyTo(dstHead, head_out);
        }
        /* o = Wo · a */
        o.fill(0.0f);
        if (!gemvQ8Acc(o, woQ, woQk, a, d_model, d_model, o8pad, o8xq, o8xs) &&
            !gemvHalfAcc(o, woH, a, d_model, d_model)) { linalg::matmulAcc(o, wo, a); }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /*
            ∂L/∂all_heads = Wo^T · e
            For each head i:
                ∂L/∂head_i = block(Wo^T·e, i*d_k, d_k)
                head_i.backward(ei)  (accumulates ∂L/∂x_head_i into ei)
        */
        /* ∂L/∂all_heads = Wo^T · e */
        Tensor da = Tensor::zeros(Shape({d_model, 1}));
        linalg::matmulTnAcc(da, wo, e);
        /* NOTE: da is ∂L/∂all_heads, i.e. the gradient w.r.t. the CONCATENATED
           HEAD OUTPUTS — it is not ∂L/∂x. MHA has no residual path, so adding
           it to ei would double-count / corrupt the input gradient. The input
           gradient below comes solely from each head's backward(). */
        /* Backprop through each head into ei */
        const bool defer = deferDWGrad();
        if (defer) { dwBeginSample(x); }
        for (int i = 0; i < numHeads; i++) {
            /*
                Distribute the output gradient to each head for subsequent gradient()
                ∂L/∂head_i = block(Wo^T · e, i*d_k, d_k)
            */
            heads[(std::size_t)i].e = da.slice(0, i*d_k, i*d_k + d_k).clone();   /* v1: da.block(...) 是深拷贝 */
            if (defer) {
                /*
                   [2026-12] 延迟口径：给这个头指定"本样本、本头"的 (d_k) 槽位；
                   `ScaledDotProduct::backward` 看到非空就只抄 dq/dk/dv，不改 g.w*。
                */
                const std::size_t off = ((std::size_t)i * (std::size_t)dwCap +
                                         (std::size_t)(dwRows - 1)) * (std::size_t)d_k;
                heads[(std::size_t)i].dwDQ = dwQ.data() + off;
                heads[(std::size_t)i].dwDK = dwK.data() + off;
                heads[(std::size_t)i].dwDV = dwV.data() + off;
            } else {
                heads[(std::size_t)i].dwDQ = nullptr;
                heads[(std::size_t)i].dwDK = nullptr;
                heads[(std::size_t)i].dwDV = nullptr;
            }
            heads[(std::size_t)i].backward(x, ei);   /* accumulates ∂L/∂x_head into ei */
        }

        /*
            g.Wo += e · a^T
            For each head i: head_i.gradient(x, y)
        */
        if (!defer) {
            linalg::matmulNtAcc(g.wo, e, a);
        }

        o.fill(0.0f);
        e.fill(0.0f);
        return;
    }

    void SGD(float lr) override
    {
        Optimize::SGD(wo, g.wo, lr);
        for (int i = 0; i < numHeads; i++) {
            heads[i].SGD(lr);
        }
        g.zero();
        return;
    }

    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        Optimize::RMSProp(wo, v.wo, g.wo, lr, rho, decay, clipGrad);
        for (int i = 0; i < numHeads; i++) {
            heads[i].RMSProp(lr, rho, decay, clipGrad);
        }
        g.zero();
        return;
    }

    /* 梯度范数² / 梯度缩放 (全局裁剪; 见 ilayer.h 的同名虚函数) */
    double gradNorm2() const override
    {
        double s = gradNorm2Of(g.wo);
        for (int i = 0; i < numHeads; i++) {
            s += heads[(std::size_t)i].gradNorm2();
        }
        return s;
    }
    void scaleGrad(float s) override
    {
        scaleTensorGrad(g.wo, s);
        for (int i = 0; i < numHeads; i++) {
            heads[(std::size_t)i].scaleGrad(s);
        }
    }

    void Adam(float lr, float alpha, float beta,
              float alpha_, float beta_,
              float decay, bool clipGrad) override
    {
        Optimize::Adam(wo, v.wo, m.wo, g.wo,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        for (int i = 0; i < numHeads; i++) {
            heads[i].Adam(lr, alpha, beta,
                          alpha_, beta_,
                          decay, clipGrad);
        }
        g.zero();
        return;
    }

    void clamp(float c0, float cn) override
    {
        Optimize::clamp(wo, c0, cn);
        for (int i = 0; i < numHeads; i++) {
            heads[i].clamp(c0, cn);
        }
        return;
    }

    /* ================================================================
       [2026-12] 延迟权重梯度的两个入口（见文件顶 `deferDWGrad()` 的说明）
       ================================================================ */

    /* 本样本开始：扩容 + 记下 x / e / a，返回"本样本的行号" */
    void dwBeginSample(const Tensor &x)
    {
        dwEnsure(dwRows + 1);
        const int r = dwRows++;
        const std::size_t offX = (std::size_t)r * (std::size_t)inputDim;
        const std::size_t offM = (std::size_t)r * (std::size_t)d_model;
        std::memcpy(dwX.data() + offX, x.data(), sizeof(float) * (std::size_t)inputDim);
        std::memcpy(dwE.data() + offM, e.data(), sizeof(float) * (std::size_t)d_model);
        std::memcpy(dwA.data() + offM, a.data(), sizeof(float) * (std::size_t)d_model);
    }
    int dwCurRow() const { return dwRows - 1; }

    /* 把整批攒下的 dq/dk/dv/(x,e,a) 用 K=S 的 GEMM 一次累加进 g.*，然后清空 */
    void flushDeferredGrad() override
    {
        if (dwRows <= 0) { return; }
        const int S = dwRows;
        const int M = d_k;
        const int N = inputDim;
        Tensor xT = Tensor::zeros(Shape({S, N}));
        std::memcpy(xT.data(), dwX.data(), sizeof(float) * (std::size_t)S * (std::size_t)N);
        Tensor dT = Tensor::zeros(Shape({S, M}));
        for (int i = 0; i < numHeads; i++) {
            const std::size_t base = (std::size_t)i * (std::size_t)dwCap * (std::size_t)d_k;
            const std::size_t bytes = sizeof(float) * (std::size_t)S * (std::size_t)M;
            std::memcpy(dT.data(), dwQ.data() + base, bytes);
            linalg::matmulTnAcc(heads[(std::size_t)i].g.wq, dT, xT);   /* += dqᵀ·x */
            std::memcpy(dT.data(), dwK.data() + base, bytes);
            linalg::matmulTnAcc(heads[(std::size_t)i].g.wk, dT, xT);
            std::memcpy(dT.data(), dwV.data() + base, bytes);
            linalg::matmulTnAcc(heads[(std::size_t)i].g.wv, dT, xT);
        }
        Tensor eT = Tensor::zeros(Shape({S, d_model}));
        Tensor aT = Tensor::zeros(Shape({S, d_model}));
        std::memcpy(eT.data(), dwE.data(), sizeof(float) * (std::size_t)S * (std::size_t)d_model);
        std::memcpy(aT.data(), dwA.data(), sizeof(float) * (std::size_t)S * (std::size_t)d_model);
        linalg::matmulTnAcc(g.wo, eT, aT);                             /* += eᵀ·a */
        dwRows = 0;
    }

    void dwEnsure(int need)
    {
        if (need <= dwCap) { return; }
        int cap = (dwCap > 0) ? dwCap : 32;
        while (cap < need) { cap *= 2; }
        const std::size_t rowsOld = (std::size_t)dwRows;
        const std::size_t nQ = (std::size_t)numHeads * (std::size_t)cap * (std::size_t)d_k;
        std::vector<float> nq(nQ), nk(nQ), nv(nQ);
        for (int i = 0; i < numHeads; i++) {
            const std::size_t src = (std::size_t)i * (std::size_t)dwCap * (std::size_t)d_k;
            const std::size_t dst = (std::size_t)i * (std::size_t)cap * (std::size_t)d_k;
            if (rowsOld > 0) {
                const std::size_t bytes = sizeof(float) * rowsOld * (std::size_t)d_k;
                std::memcpy(nq.data() + dst, dwQ.data() + src, bytes);
                std::memcpy(nk.data() + dst, dwK.data() + src, bytes);
                std::memcpy(nv.data() + dst, dwV.data() + src, bytes);
            }
        }
        dwQ.swap(nq);
        dwK.swap(nk);
        dwV.swap(nv);
        dwX.resize((std::size_t)cap * (std::size_t)inputDim);
        dwE.resize((std::size_t)cap * (std::size_t)d_model);
        dwA.resize((std::size_t)cap * (std::size_t)d_model);
        dwCap = cap;
    }

    void copyTo(iLayer* layer) override
    {
        MultiHeadAttention *pLayer = static_cast<MultiHeadAttention*>(layer);
        pLayer->wo = wo;
        /*
            heads 现在是 vector: 目标层若因为 d_model/head 口径不同而个数不一样,
            `pLayer->heads[i]` 就是越界写。载入/复制失败宁可"什么都不做", 也不要
            写坏别人的内存 (iLayer 的 copyTo 契约本来就是"失败静默")。
        */
        if (pLayer->heads.size() != heads.size()) {
            return;
        }
        for (std::size_t i = 0; i < heads.size(); i++) {
            heads[i].copyTo(&pLayer->heads[i]);
        }
        return;
    }

    void softUpdateTo(iLayer* layer, float alpha) override
    {
        MultiHeadAttention *pLayer = static_cast<MultiHeadAttention*>(layer);
        lerp(pLayer->wo, wo, alpha);
        if (pLayer->heads.size() != heads.size()) {
            return;
        }
        for (std::size_t i = 0; i < heads.size(); i++) {
            heads[i].softUpdateTo(&pLayer->heads[i], alpha);
        }
        return;
    }

    void write(std::ostream &file) override
    {
        file << tensorToString(wo) << std::endl;
        for (std::size_t i = 0; i < heads.size(); i++) {
            heads[i].write(file);
        }
        return;
    }

    void read(std::istream &file) override
    {
        std::string wos;
        std::getline(file, wos);
        wo = tensorFromString(wos);
        buildHalfOf(wo, woH);          /* [2026-12 R1.11] 开关关时是空操作 */
        buildQ8Of(wo, woQ, woQk, woQstride); /* [2026-12 R1.13] Q8 常驻副本 */
        for (std::size_t i = 0; i < heads.size(); i++) {
            heads[i].read(file);
        }
        return;
    }
};

}
#endif // ATTENTION_HPP
