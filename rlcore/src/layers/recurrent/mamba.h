/*
 * ============================================================================
 *  rlcore/layers/recurrent/mamba.h - 选择性状态空间（S6）单元与序列层（C9 第二切片之二）
 * ============================================================================
 *
 *  口径照 `chinesechess/src/rl/mamba.{h,cpp}`（简化 Mamba：对角 A + 输入相关的 B、Δ）：
 *
 *      x_proj = W_in·x + b_in            （in != H 时启用；否则 x_proj = x）
 *      z_B    = W_B·x + b_B ,  B(x) = σ(z_B)
 *      z_Δ    = W_Δ·x + b_Δ ,  Δ(x) = softplus(z_Δ)
 *      A      = clamp(A_diag, 0, 1)
 *      Ā      = exp(−Δ ⊙ (1 − A))        （ZOH 离散化的稳定衰减，落在 (0,1]）
 *      B̄      = Δ ⊙ B(x)
 *      h_t    = Ā ⊙ h_{t-1} + B̄ ⊙ x_proj
 *      y_t    = tanh(C·h_t + b)
 *
 *  反向（逐时刻，`stepBackward` 的推导）:
 *      δy   = dY ⊙ tanh'(y)
 *      δh_t = Cᵀ·δy + δh_carry            （carry = (dL/dh_{t+1}) ⊙ Ā_{t+1}，见下）
 *      dĀ   = δh_t ⊙ h_{t-1} ,  dB̄ = δh_t ⊙ x_proj
 *      dA   = dĀ ⊙ Ā ⊙ Δ                 （∂Ā/∂A = Ā·Δ；A 被 clamp 时置 0）
 *      dΔ   = dĀ ⊙ (−Ā ⊙ (1−A)) + dB̄ ⊙ B
 *      dz_Δ = dΔ ⊙ σ(z_Δ)                 （softplus' 恰好是**标准** logistic）
 *      dB   = dB̄ ⊙ Δ ,  dz_B = dB ⊙ B(1−B)
 *      dx_proj = δh ⊙ B̄
 *      dX   = W_inᵀ·dx_proj + W_Bᵀ·dz_B + W_Δᵀ·dz_Δ
 *      carry_next = δh_t ⊙ Ā_t
 *
 *  与 `chinesechess/src/rl/mamba.cpp` 的**四处有意差异**（都对拍时会显出差别）:
 *    1. **门控用标准 logistic**：旧码用 `Sigmoid::f`（= `1/(1+e^{−1.702x})`，1.702 斜率
 *       的"硬 sigmoid"）。rlcore 的 `linalg::logisticF` 是标准形式（见 `linalg/softmax.h`
 *       头注释：1.702 那个是给 GELU 近似用的，拿来当门控会与文献不可比）。前向数值因此
 *       与旧实现不同；这是**口径选择**，不是笔误。
 *    2. **补全 dX**：旧码只算 `g_W_in`，`dL/dx` 从不计算（`kikj(g_C…)`/`g_W_*` 之后
 *       没有任何回传到 x 的项）⇒ 旧 Mamba 也只能当第一层。这里 dX 含三路：
 *       `W_inᵀ·dx_proj`（投影分支）、`W_Bᵀ·dz_B`、`W_Δᵀ·dz_Δ`（选择性参数直接吃 x）。
 *    3. **softplus 用数值稳定写法**（`x>0 ? x+log1p(e^{−x}) : log1p(e^{x})`）：旧码
 *       `log(1+exp(x))` 在 x≳88 时溢出成 inf。
 *    4. **初始化确定性**（seed 的 LCG，不用 `std::rand`）；分布口径保持旧实现的比例
 *       （A_diag 0.90–0.99、W_B/b_B ±0.1、W_Δ ±0.01、b_Δ 0.08–0.12、C ±1.0、b ±0.1）。
 *       C 的 ±1.0 是旧实现**故意**抬上去的（旧注释：C 取 ±0.1 时 C·h 被 b 淹没，
 *       实测"两种输入模式的输出差 0.01"，层等同无效）—— 这一点务必保留。
 *
 *  carry 的口径（与 legacy 一致、只在丢弃的那一步乘一次 Ā）：本类 `stepBackward`
 *  接收的 `dhCarryIn` **已经**乘过 Ā_{t+1}，返回的 `dhOut` 也乘好 Ā_t 交给 t−1。
 *  这样序列层里不需要再区分"哪一步该乘"，也就不会重复乘。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_RECURRENT_MAMBA_H
#define RLCORE_LAYERS_RECURRENT_MAMBA_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/gemm.h"
#include "linalg/softmax.h"   /* logisticF / logisticTo / logisticBackwardTo */
#include "linalg/unary.h"
#include "layers/layer.h"
#include "layers/recurrent/detail.h"
#include "model/param_initializer.h"

namespace RL {
namespace layers {

/* 数值稳定的 softplus 与它的导数（softplus' = 标准 logistic） */
inline float softplusStable(float x)
{
    if (x > 0.0f) { return x + std::log1p(std::exp(-x)); }
    return std::log1p(std::exp(x));
}

class MambaCell
{
public:
    /* auto: 仅当 in != hidden 时才建输入投影（与 legacy 一致） */
    MambaCell(int inDim, int hiddenDim, int outDim, unsigned seed = 0u)
        : MambaCell(inDim, hiddenDim, outDim, inDim != hiddenDim, seed)
    {
    }
    MambaCell(int inDim, int hiddenDim, int outDim, bool inputProj, unsigned seed = 0u)
        : m_in(inDim), m_H(hiddenDim), m_out(outDim), m_proj(inputProj),
          m_A(hiddenDim), m_WB(hiddenDim, inDim), m_bB(hiddenDim),
          m_WD(hiddenDim, inDim), m_bD(hiddenDim),
          m_C(outDim, hiddenDim), m_bias(outDim)
    {
        if (inDim <= 0 || hiddenDim <= 0 || outDim <= 0) {
            throw std::invalid_argument("RL::layers::MambaCell: 维度必须为正");
        }
        if (m_proj) {
            m_Win = Tensor{hiddenDim, inDim};
            m_bin = Tensor{hiddenDim};
        }
        initParams(seed);
    }

    const char *name() const { return "MambaCell"; }
    int inDim() const { return m_in; }
    int hiddenDim() const { return m_H; }
    int outDim() const { return m_out; }
    bool hasInputProj() const { return m_proj; }

    int64_t paramCount() const
    {
        int64_t n = m_A.numel() + m_WB.numel() + m_bB.numel() + m_WD.numel() + m_bD.numel() +
                    m_C.numel() + m_bias.numel();
        if (m_proj) { n += m_Win.numel() + m_bin.numel(); }
        return n;
    }

    std::vector<Tensor *> params() { return m_params; }
    const std::vector<Tensor *> &grads() const { return m_grads; }
    void zeroGrad()
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    void clearCache() { m_cache.clear(); }
    int64_t cachedSteps() const { return (int64_t)m_cache.size(); }

    /* x (B,in), hIn (B,H) → 返回 y (B,out)；hOut 收到 h_t */
    Tensor stepForward(const Tensor &x, const Tensor &hIn, Tensor &hOut)
    {
        detail::requireInput(x, 2, "MambaCell::stepForward(x)");
        detail::requireInput(hIn, 2, "MambaCell::stepForward(hIn)");
        const int B = (int)x.shape()[0];
        if ((int)x.shape()[1] != m_in || (int)hIn.shape()[0] != B ||
            (int)hIn.shape()[1] != m_H) {
            throw std::invalid_argument("RL::layers::MambaCell::stepForward: x/h 形状不符");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const Tensor hc = hIn.isContiguous() ? hIn : hIn.contiguous();

        /* x_proj */
        Tensor xProj;
        if (m_proj) {
            xProj = Tensor::zeros(Shape{B, m_H});
            linalg::matmulNtAcc(xProj, xc, m_Win);
            recurrent_detail::addRowBias(xProj, m_bin);
        } else {
            xProj = xc;   /* in == H：直接当隐向量用 */
        }

        /* B(x) = σ(W_B·x + b_B) ；Δ(x) = softplus(W_Δ·x + b_Δ) */
        Tensor zB = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(zB, xc, m_WB);
        recurrent_detail::addRowBias(zB, m_bB);
        Tensor Bsel = zB.clone();
        linalg::logisticTo(Bsel);

        Tensor zD = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(zD, xc, m_WD);
        recurrent_detail::addRowBias(zD, m_bD);
        Tensor delta = zD.clone();
        for (int64_t i = 0; i < delta.numel(); ++i) {
            delta.flat()[i] = softplusStable(delta.flat()[i]);
        }

        /* Ā = exp(−Δ ⊙ (1 − A)) ，B̄ = Δ ⊙ B ；h = Ā⊙h_prev + B̄⊙x_proj */
        const float *ap = m_A.data();
        const float *dp = delta.data();
        const float *bp = Bsel.data();
        float *xp = xProj.data();
        const float *hp = hc.data();
        Tensor Abar = Tensor::zeros(Shape{B, m_H});
        Tensor Bbar = Tensor::zeros(Shape{B, m_H});
        Tensor h = Tensor::zeros(Shape{B, m_H});
        float *ab = Abar.data();
        float *bb = Bbar.data();
        float *hptr = h.data();
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < m_H; ++j) {
                const int64_t k = (int64_t)i * m_H + j;
                const float aRaw = ap[j];
                const float a = (aRaw > 1.0f) ? 1.0f : ((aRaw < 0.0f) ? 0.0f : aRaw);
                const float d = dp[k];
                const float abar = std::exp(-d * (1.0f - a));
                const float bbar = d * bp[k];
                ab[k] = abar;
                bb[k] = bbar;
                hptr[k] = abar * hp[k] + bbar * xp[k];
            }
        }

        /* y = tanh(C·h + b) */
        Tensor y = Tensor::zeros(Shape{B, m_out});
        linalg::matmulNtAcc(y, h, m_C);
        recurrent_detail::addRowBias(y, m_bias);
        linalg::tanhTo(y);

        m_cache.push_back(Cache{xc, hc, xProj, Bsel, delta, Abar, Bbar, h, y, zB, zD});
        hOut = h.clone();
        return y;
    }

    /*
     *  dy = dL/dy_t (B,out)；dhCarryIn = (dL/dh_{t+1}) ⊙ Ā_{t+1}（最末时刻传零）
     *  → 返回 dX (B,in)；dhOut = (dL/dh_t) ⊙ Ā_t，交给 t−1。参数梯度**累加**。
     */
    Tensor stepBackward(int64_t t, const Tensor &dy, const Tensor &dhCarryIn, Tensor &dhOut)
    {
        if (t < 0 || t >= (int64_t)m_cache.size()) {
            throw std::logic_error("RL::layers::MambaCell::stepBackward: t 越界（先 forward）");
        }
        const Cache &c = m_cache[(std::size_t)t];
        const int B = (int)c.x.shape()[0];
        if (!dy.valid() || dy.rank() != 2 || dy.shape()[0] != B || dy.shape()[1] != (int)m_out) {
            throw std::invalid_argument("RL::layers::MambaCell::stepBackward: dy 必须是 (B,out)");
        }
        if (!dhCarryIn.valid() || dhCarryIn.rank() != 2 || dhCarryIn.shape()[0] != B ||
            dhCarryIn.shape()[1] != (int)m_H) {
            throw std::invalid_argument(
                "RL::layers::MambaCell::stepBackward: dhCarryIn 必须是 (B,H)");
        }
        const Tensor dyc = dy.isContiguous() ? dy : dy.contiguous();
        const Tensor carry = dhCarryIn.isContiguous() ? dhCarryIn : dhCarryIn.contiguous();

        /* δy = dy ⊙ tanh'(y) ; δh_t = Cᵀ·δy + carry */
        Tensor dY = Tensor::zeros(Shape{B, m_out});
        linalg::tanhBackwardTo(dY, c.y, dyc);
        Tensor dh = Tensor::zeros(Shape{B, m_H});
        linalg::matmulAcc(dh, dY, m_C);
        recurrent_detail::accumulateInto(dh, carry);

        /* dĀ = δh ⊙ h_{t-1} ; dB̄ = δh ⊙ x_proj ; dx_proj = δh ⊙ B̄ */
        Tensor dAbar = Tensor::zeros(Shape{B, m_H});
        Tensor dBbar = Tensor::zeros(Shape{B, m_H});
        Tensor dxProj = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(dAbar, dh, c.hPrev);
        recurrent_detail::mulInto(dBbar, dh, c.xProj);
        recurrent_detail::mulInto(dxProj, dh, c.Bbar);

        /* 逐元素：A_diag / Δ / z_Δ / z_B 的梯度 */
        float *gA = m_gA->data();
        float *gWD = m_gWD->data();
        float *gbD = m_gbD->data();
        float *gWB = m_gWB->data();
        float *gbB = m_gbB->data();
        Tensor dzD = Tensor::zeros(Shape{B, m_H});
        Tensor dzB = Tensor::zeros(Shape{B, m_H});
        const float *ap = m_A.data();
        const float *cd = c.delta.data();
        const float *cb = c.Bsel.data();
        const float *cab = c.Abar.data();
        const float *cxd = c.zD.data();
        const float *cxb = c.zB.data();
        const float *da = dAbar.data();
        const float *dbb = dBbar.data();
        const float *xb = c.x.data();
        float *dzDp = dzD.data();
        float *dzBp = dzB.data();
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < m_H; ++j) {
                const int64_t k = (int64_t)i * m_H + j;
                const float aRaw = ap[j];
                const bool inside = (aRaw > 0.0f && aRaw < 1.0f);
                const float a = inside ? aRaw : ((aRaw <= 0.0f) ? 0.0f : 1.0f);
                const float abar = cab[k];
                const float d = cd[k];
                /* dA_diag += dĀ ⊙ Ā ⊙ Δ （clamp 之外导数为 0） */
                if (inside) { gA[j] += da[k] * abar * d; }
                /* dΔ = dĀ·(−Ā(1−A)) + dB̄·B */
                const float dDelta = -da[k] * abar * (1.0f - a) + dbb[k] * cb[k];
                const float dzd = dDelta * linalg::logisticF(cxd[k]);
                dzDp[k] = dzd;
                /* dB = dB̄·Δ ; dz_B = dB ⊙ σ'(z_B) */
                const float dBs = dbb[k] * d;
                dzBp[k] = dBs * linalg::logisticDeriv(cb[k]);
                /* 参数梯度（W_Δ / W_B 的 x 侧） */
                for (int jj = 0; jj < m_in; ++jj) {
                    const float xv = xb[(int64_t)i * m_in + jj];
                    gWD[(int64_t)j * m_in + jj] += dzd * xv;
                    gWB[(int64_t)j * m_in + jj] += dzBp[k] * xv;
                }
            }
        }
        recurrent_detail::addColSum(*m_gbD, dzD);
        recurrent_detail::addColSum(*m_gbB, dzB);

        /* 输出投影的梯度 */
        linalg::matmulTnAcc(*m_gC, dY, c.h);
        recurrent_detail::addColSum(*m_gb, dY);

        /* dX = W_inᵀ·dx_proj（或直接 dx_proj）+ W_Bᵀ·dz_B + W_Δᵀ·dz_Δ */
        Tensor dX = Tensor::zeros(Shape{B, m_in});
        if (m_proj) {
            linalg::matmulTnAcc(*m_gWin, dxProj, c.x);    /* dW_in += dx_proj·xᵀ */
            recurrent_detail::addColSum(*m_gbin, dxProj);
            linalg::matmulAcc(dX, dxProj, m_Win);
        } else {
            /* in == H：x_proj 就是 x，dx_proj 直接进 dX */
            linalg::copyTo(dX, dxProj);
        }
        linalg::matmulAcc(dX, dzB, m_WB);
        linalg::matmulAcc(dX, dzD, m_WD);

        /* carry 交给 t−1：δh_t ⊙ Ā_t */
        Tensor dhOutT = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(dhOutT, dh, c.Abar);
        dhOut = dhOutT;
        return dX;
    }

    /* ---- 参数访问（测试/诊断/初始化用）----
       ⚠ Win()/bin() 只在 `hasInputProj()` 为真时可用：无投影时它们**未分配**（空张量），
       误用会拿到空 Tensor 并在下一次 `.fill()/.data()` 上抛异常 —— 这里显式挡一道，
       免得调用方拿到一个"看起来能用"的空张量。 */
    Tensor &A() { return m_A; }
    Tensor &WB() { return m_WB; }
    Tensor &bB() { return m_bB; }
    Tensor &WD() { return m_WD; }
    Tensor &bD() { return m_bD; }
    Tensor &C() { return m_C; }
    Tensor &bias() { return m_bias; }
    Tensor &Win()
    {
        requireProj("Win");
        return m_Win;
    }
    Tensor &bin()
    {
        requireProj("bin");
        return m_bin;
    }

private:
    void requireProj(const char *what) const
    {
        if (!m_proj) {
            throw std::logic_error(std::string("RL::layers::MambaCell::") + what +
                                   ": 本单元没有输入投影 (in == hidden)，该参数未分配");
        }
    }

    struct Cache
    {
        Tensor x, hPrev, xProj;
        Tensor Bsel, delta, Abar, Bbar;
        Tensor h, y, zB, zD;
    };

    void initParams(unsigned seed)
    {
        unsigned s = seed ? seed : 0x2545F495u;
        auto next = [&s]() {
            s = s * 1664525u + 1013904223u;
            return (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
        };
        auto uniform = [&next](Tensor &t, float lo, float hi) {
            float *p = t.data();
            for (int64_t i = 0; i < t.numel(); ++i) { p[i] = lo + (hi - lo) * next(); }
        };
        /* A_diag ∈ (0,1)：0.90–0.99（长记忆） */
        for (int64_t i = 0; i < m_A.numel(); ++i) { m_A.flat()[i] = 0.9f + 0.09f * next(); }
        uniform(m_WB, -0.1f, 0.1f);
        uniform(m_bB, -0.1f, 0.1f);
        uniform(m_WD, -0.01f, 0.01f);
        uniform(m_bD, 0.08f, 0.12f);      /* Δ 起始 ~0.1 */
        uniform(m_C, -1.0f, 1.0f);        /* 旧实现注释：C 太小会让状态淹没在 bias 里 */
        uniform(m_bias, -0.1f, 0.1f);
        if (m_proj) {
            uniform(m_Win, -1.0f, 1.0f);
            uniform(m_bin, -1.0f, 1.0f);
        }
        m_params.clear();
        m_gradStore.clear();
        m_grads.clear();
        if (m_proj) {
            m_params.push_back(&m_Win);
            m_params.push_back(&m_bin);
        }
        m_params.push_back(&m_A);
        m_params.push_back(&m_WB);
        m_params.push_back(&m_bB);
        m_params.push_back(&m_WD);
        m_params.push_back(&m_bD);
        m_params.push_back(&m_C);
        m_params.push_back(&m_bias);
        detail::bindGrads(m_params, m_gradStore, m_grads);
        std::size_t k = 0;
        if (m_proj) {
            m_gWin = m_grads[k++];
            m_gbin = m_grads[k++];
        }
        m_gA = m_grads[k++];
        m_gWB = m_grads[k++];
        m_gbB = m_grads[k++];
        m_gWD = m_grads[k++];
        m_gbD = m_grads[k++];
        m_gC = m_grads[k++];
        m_gb = m_grads[k++];
    }

    int m_in = 0, m_H = 0, m_out = 0;
    bool m_proj = false;

    Tensor m_A;                 /* (H,) 对角 */
    Tensor m_WB, m_bB;          /* (H,in), (H) */
    Tensor m_WD, m_bD;          /* (H,in), (H) */
    Tensor m_C, m_bias;         /* (out,H), (out) */
    Tensor m_Win, m_bin;        /* (H,in), (H) 仅在 m_proj 时有效 */

    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
    Tensor *m_gA = nullptr;
    Tensor *m_gWB = nullptr;
    Tensor *m_gbB = nullptr;
    Tensor *m_gWD = nullptr;
    Tensor *m_gbD = nullptr;
    Tensor *m_gC = nullptr;
    Tensor *m_gb = nullptr;
    Tensor *m_gWin = nullptr;
    Tensor *m_gbin = nullptr;

    std::vector<Cache> m_cache;
};

/* ==========================================================================
 *  Mamba - 序列层 (T,B,in) → (T,B,out)
 * ========================================================================== */
class Mamba : public iLayer
{
public:
    Mamba(int inDim, int hiddenDim, int outDim, unsigned seed = 0u)
        : m_cell(inDim, hiddenDim, outDim, seed)
    {
    }
    Mamba(int inDim, int hiddenDim, int outDim, bool inputProj, unsigned seed = 0u)
        : m_cell(inDim, hiddenDim, outDim, inputProj, seed)
    {
    }

    const char *name() const override { return "Mamba"; }
    int64_t paramCount() const override { return m_cell.paramCount(); }

    Tensor forward(const Tensor &x) override { return runForward(x, nullptr); }
    Tensor forwardFromState(const Tensor &x, const Tensor &h0) { return runForward(x, &h0); }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Mamba::backward: 先 forward"); }
        detail::requireInput(dY, 3, "Mamba::backward(dY)");
        const int T = (int)m_x.shape()[0];
        const int B = (int)m_x.shape()[1];
        const int O = m_cell.outDim();
        if (dY.shape()[0] != T || dY.shape()[1] != B || dY.shape()[2] != O) {
            throw std::invalid_argument("RL::layers::Mamba::backward: dY 必须是 (T,B,out)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX = Tensor::zeros(m_x.shape());
        Tensor carry = Tensor::zeros(Shape{B, m_cell.hiddenDim()});
        for (int t = T - 1; t >= 0; --t) {
            const Tensor dYt = dYc.slice(0, t, t + 1).view(Shape{B, O});
            const Tensor dXt = m_cell.stepBackward((int64_t)t, dYt, carry, carry);
            Tensor dst = dX.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            linalg::copyTo(dst, dXt);
        }
        return dX;
    }

    std::vector<Tensor *> params() override { return m_cell.params(); }
    const std::vector<Tensor *> &grads() const override { return m_cell.grads(); }
    void zeroGrad() override { m_cell.zeroGrad(); }

    const Tensor &lastState() const { return m_hLast; }
    MambaCell &cell() { return m_cell; }
    const MambaCell &cell() const { return m_cell; }

private:
    Tensor runForward(const Tensor &x, const Tensor *h0)
    {
        detail::requireInput(x, 3, "Mamba::forward");
        const int T = (int)x.shape()[0];
        const int B = (int)x.shape()[1];
        if ((int)x.shape()[2] != m_cell.inDim()) {
            throw std::invalid_argument("RL::layers::Mamba::forward: 输入列数 != inDim");
        }
        const int H = m_cell.hiddenDim();
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        m_x = xc;
        m_cell.clearCache();

        Tensor h = Tensor::zeros(Shape{B, H});
        if (h0 != nullptr) {
            detail::requireInput(*h0, 2, "Mamba::forwardFromState(h0)");
            if ((int)h0->shape()[0] != B || (int)h0->shape()[1] != H) {
                throw std::invalid_argument("RL::layers::Mamba::forwardFromState: h0 必须是 (B,H)");
            }
            h = h0->clone();
        }

        Tensor y = Tensor::zeros(Shape{T, B, m_cell.outDim()});
        for (int t = 0; t < T; ++t) {
            const Tensor xt = xc.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            Tensor hNext;
            const Tensor yt = m_cell.stepForward(xt, h, hNext);
            linalg::copyTo(y.slice(0, t, t + 1).view(Shape{B, m_cell.outDim()}), yt);
            h = hNext;
        }
        m_hLast = h;
        return y;
    }

    MambaCell m_cell;
    Tensor m_x, m_hLast;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_RECURRENT_MAMBA_H
