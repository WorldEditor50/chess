/*
 * ============================================================================
 *  rlcore/layers/recurrent/ssm.h - 线性状态空间单元与序列层（C9 第二切片之一）
 * ============================================================================
 *
 *  口径照 `chinesechess/src/rl/ssm.{h,cpp}`（离散线性 SSM，iLayer）：
 *
 *      h_t = A·h_{t-1} + B·x_t
 *      y_t = tanh(C·h_t + b)
 *
 *  A 是 **完整矩阵** (H,H)（不是对角），B 是 (H,in)，C 是 (out,H)，b 是 (out,)。
 *  与 `gru.h` / `lstm.h` 同一套结构：`SSMCell` 管单步、`SSM` 管整段 BPTT，
 *  序列布局 **(T,B,in) → (T,B,out)**，理由见 `gru.h` 文件头（Tensor 视图连续性）。
 *
 *  反向（本文件 stepBackward 的推导）:
 *      δy_t  = dY_t ⊙ tanh'(y_t)
 *      δh_t  = Cᵀ·δy_t + Aᵀ·δh_{t+1}
 *      dA   += Σ_t δh_t·h_{t-1}ᵀ ,  dB += Σ_t δh_t·x_tᵀ
 *      dC   += Σ_t δy_t·h_tᵀ     ,  db += Σ_t δy_t
 *      dX_t  = Bᵀ·δh_t                       ← **旧实现没有这一项**
 *
 *  与 `chinesechess/src/rl/ssm.cpp` 的**两处有意差异**（都不是笔误）:
 *    1. **补上 dX**：旧 `SSM::backwardAtTime` 只算参数梯度，`dL/dx` 从未计算
 *       （`ssm.cpp` 里没有任何 `B^T·δh`）⇒ 旧 SSM 只能当**第一层**用，无法堆叠。
 *       rlcore 这个版本给正确的 dX，于是它可以作为中间层。
 *    2. **初始化是确定性的**：旧码用 `std::rand()`（进程共享、不可复现）；这里用
 *       构造参数 seed 的 LCG。分布口径保持不变（对角 0.95–0.99、非对角 ±0.02、
 *       B/C ±0.1、b=0），否则长记忆的动力学会完全变样。
 *
 *  ⚠ 稳定性提示：A 的谱半径必须 < 1 才不发散；本类不替你投影，训练时请用
 *  `optim::clipGrads` 或派生类做谱归一（legacy 的做法是 `clamp(A,0,1)`，那对
 *  **完整矩阵**没有意义 —— 逐元素 clamp 不保证谱半径）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_RECURRENT_SSM_H
#define RLCORE_LAYERS_RECURRENT_SSM_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/gemm.h"
#include "linalg/unary.h"
#include "layers/layer.h"
#include "layers/recurrent/detail.h"
#include "model/param_initializer.h"

namespace RL {
namespace layers {

/* ==========================================================================
 *  SSMCell - 单步单元（显式状态进出；缓存在对象里供 BPTT）
 * ========================================================================== */
class SSMCell
{
public:
    SSMCell(int inDim, int hiddenDim, int outDim, unsigned seed = 0u)
        : m_in(inDim), m_H(hiddenDim), m_out(outDim),
          m_A(hiddenDim, hiddenDim), m_B(hiddenDim, inDim), m_C(outDim, hiddenDim),
          m_bias(outDim)
    {
        if (inDim <= 0 || hiddenDim <= 0 || outDim <= 0) {
            throw std::invalid_argument("RL::layers::SSMCell: 维度必须为正");
        }
        initParams(seed);
    }

    const char *name() const { return "SSMCell"; }
    int inDim() const { return m_in; }
    int hiddenDim() const { return m_H; }
    int outDim() const { return m_out; }

    int64_t paramCount() const
    {
        return m_A.numel() + m_B.numel() + m_C.numel() + m_bias.numel();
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
        detail::requireInput(x, 2, "SSMCell::stepForward(x)");
        detail::requireInput(hIn, 2, "SSMCell::stepForward(hIn)");
        const int B = (int)x.shape()[0];
        if ((int)x.shape()[1] != m_in) {
            throw std::invalid_argument("RL::layers::SSMCell::stepForward: x 列数 " +
                                        std::to_string((long long)x.shape()[1]) + " != inDim " +
                                        std::to_string(m_in));
        }
        if ((int)hIn.shape()[0] != B || (int)hIn.shape()[1] != m_H) {
            throw std::invalid_argument("RL::layers::SSMCell::stepForward: h 形状必须是 (B,H)");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const Tensor hc = hIn.isContiguous() ? hIn : hIn.contiguous();

        /* h_t = A·h_{t-1} + B·x_t （行主序批：h_row·Aᵀ 与 x_row·Bᵀ） */
        Tensor h = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(h, hc, m_A);
        linalg::matmulNtAcc(h, xc, m_B);

        /* y_t = tanh(C·h_t + b) */
        Tensor y = Tensor::zeros(Shape{B, m_out});
        linalg::matmulNtAcc(y, h, m_C);
        recurrent_detail::addRowBias(y, m_bias);
        linalg::tanhTo(y);

        m_cache.push_back(Cache{xc, hc, h, y});
        hOut = h.clone();
        return y;
    }

    /* dy = dL/dy_t (B,out)；dhNext = dL/dh_{t+1} (B,H) → 返回 dX (B,in)；
       dhOut = dL/dh_t（供 t-1 用）。参数梯度**累加**。 */
    Tensor stepBackward(int64_t t, const Tensor &dy, const Tensor &dhNext, Tensor &dhOut)
    {
        if (t < 0 || t >= (int64_t)m_cache.size()) {
            throw std::logic_error("RL::layers::SSMCell::stepBackward: t 越界（先 forward）");
        }
        const Cache &c = m_cache[(std::size_t)t];
        const int B = (int)c.x.shape()[0];
        if (!dy.valid() || dy.rank() != 2 || dy.shape()[0] != B || dy.shape()[1] != (int)m_out) {
            throw std::invalid_argument("RL::layers::SSMCell::stepBackward: dy 必须是 (B,out)");
        }
        if (!dhNext.valid() || dhNext.rank() != 2 || dhNext.shape()[0] != B ||
            dhNext.shape()[1] != (int)m_H) {
            throw std::invalid_argument("RL::layers::SSMCell::stepBackward: dhNext 必须是 (B,H)");
        }
        const Tensor dyc = dy.isContiguous() ? dy : dy.contiguous();

        /* δy = dy ⊙ tanh'(y) */
        Tensor dY = Tensor::zeros(Shape{B, m_out});
        linalg::tanhBackwardTo(dY, c.y, dyc);

        /* δh_t = Cᵀ·δy + Aᵀ·δh_{t+1} （行主序批：δy_row·C 与 δh_row·A） */
        Tensor dh = Tensor::zeros(Shape{B, m_H});
        linalg::matmulAcc(dh, dY, m_C);
        linalg::matmulAcc(dh, dhNext, m_A);

        /* 参数梯度 */
        linalg::matmulTnAcc(*m_gC, dY, c.h);          /* dC += δy·hᵀ  */
        linalg::matmulTnAcc(*m_gA, dh, c.hPrev);      /* dA += δh·h_prevᵀ */
        linalg::matmulTnAcc(*m_gB, dh, c.x);          /* dB += δh·xᵀ */
        recurrent_detail::addColSum(*m_gb, dY);

        /* dX = Bᵀ·δh （旧实现缺这一项） */
        Tensor dX = Tensor::zeros(Shape{B, m_in});
        linalg::matmulAcc(dX, dh, m_B);

        dhOut = dh.clone();
        return dX;
    }

    Tensor &A() { return m_A; }
    Tensor &B() { return m_B; }
    Tensor &C() { return m_C; }
    Tensor &bias() { return m_bias; }

private:
    struct Cache
    {
        Tensor x, hPrev, h, y;
    };

    void initParams(unsigned seed)
    {
        unsigned s = seed ? seed : 0x9E3779B9u;
        auto next = [&s]() {
            s = s * 1664525u + 1013904223u;
            return (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;   /* [0,1) */
        };
        /* A: 对角 0.95–0.99（稳定长记忆），非对角 ±0.02（与 legacy 同分布） */
        float *ap = m_A.data();
        for (int i = 0; i < m_H; ++i) {
            for (int j = 0; j < m_H; ++j) {
                ap[i * m_H + j] = (i == j) ? (0.95f + 0.04f * next())
                                           : (0.02f * (2.0f * next() - 1.0f));
            }
        }
        auto uniform = [&next](Tensor &t, float lo, float hi) {
            float *p = t.data();
            for (int64_t i = 0; i < t.numel(); ++i) { p[i] = lo + (hi - lo) * next(); }
        };
        uniform(m_B, -0.1f, 0.1f);
        uniform(m_C, -0.1f, 0.1f);
        m_bias.fill(0.0f);
        m_params.clear();
        m_gradStore.clear();
        m_grads.clear();
        m_params.push_back(&m_A);
        m_params.push_back(&m_B);
        m_params.push_back(&m_C);
        m_params.push_back(&m_bias);
        detail::bindGrads(m_params, m_gradStore, m_grads);
        m_gA = m_grads[0];
        m_gB = m_grads[1];
        m_gC = m_grads[2];
        m_gb = m_grads[3];
    }

    int m_in = 0, m_H = 0, m_out = 0;
    Tensor m_A, m_B, m_C, m_bias;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
    Tensor *m_gA = nullptr;
    Tensor *m_gB = nullptr;
    Tensor *m_gC = nullptr;
    Tensor *m_gb = nullptr;
    std::vector<Cache> m_cache;
};

/* ==========================================================================
 *  SSM - 序列层 (T,B,in) → (T,B,out)，一次 forward 内做完整 BPTT
 * ========================================================================== */
class SSM : public iLayer
{
public:
    SSM(int inDim, int hiddenDim, int outDim, unsigned seed = 0u)
        : m_cell(inDim, hiddenDim, outDim, seed)
    {
    }

    const char *name() const override { return "SSM"; }
    int64_t paramCount() const override { return m_cell.paramCount(); }

    Tensor forward(const Tensor &x) override { return runForward(x, nullptr); }
    Tensor forwardFromState(const Tensor &x, const Tensor &h0) { return runForward(x, &h0); }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::SSM::backward: 先 forward"); }
        detail::requireInput(dY, 3, "SSM::backward(dY)");
        const int T = (int)m_x.shape()[0];
        const int B = (int)m_x.shape()[1];
        const int O = m_cell.outDim();
        if (dY.shape()[0] != T || dY.shape()[1] != B || dY.shape()[2] != O) {
            throw std::invalid_argument("RL::layers::SSM::backward: dY 必须是 (T,B,out)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX = Tensor::zeros(m_x.shape());
        Tensor dhNext = Tensor::zeros(Shape{B, m_cell.hiddenDim()});
        for (int t = T - 1; t >= 0; --t) {
            const Tensor dYt = dYc.slice(0, t, t + 1).view(Shape{B, O});
            const Tensor dXt = m_cell.stepBackward((int64_t)t, dYt, dhNext, dhNext);
            Tensor dst = dX.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            linalg::copyTo(dst, dXt);
        }
        return dX;   /* 对初态 h0 的梯度不回传（边界条件，同 GRU/LSTM） */
    }

    std::vector<Tensor *> params() override { return m_cell.params(); }
    const std::vector<Tensor *> &grads() const override { return m_cell.grads(); }
    void zeroGrad() override { m_cell.zeroGrad(); }

    const Tensor &lastState() const { return m_hLast; }
    SSMCell &cell() { return m_cell; }
    const SSMCell &cell() const { return m_cell; }

private:
    Tensor runForward(const Tensor &x, const Tensor *h0)
    {
        detail::requireInput(x, 3, "SSM::forward");
        const int T = (int)x.shape()[0];
        const int B = (int)x.shape()[1];
        if ((int)x.shape()[2] != m_cell.inDim()) {
            throw std::invalid_argument("RL::layers::SSM::forward: 输入列数 != inDim");
        }
        const int H = m_cell.hiddenDim();
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        m_x = xc;
        m_cell.clearCache();

        Tensor h = Tensor::zeros(Shape{B, H});
        if (h0 != nullptr) {
            detail::requireInput(*h0, 2, "SSM::forwardFromState(h0)");
            if ((int)h0->shape()[0] != B || (int)h0->shape()[1] != H) {
                throw std::invalid_argument("RL::layers::SSM::forwardFromState: h0 必须是 (B,H)");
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

    SSMCell m_cell;
    Tensor m_x, m_hLast;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_RECURRENT_SSM_H
