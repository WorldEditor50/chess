/*
 * ============================================================================
 *  rlcore/layers/recurrent/lstm.h - LSTM 步进单元与序列层（C9 第一切片之二）
 * ============================================================================
 *
 *  与 `gru.h` 同一套结构（单元 + 序列层 + BPTT + (T,B,in) 布局理由见那边文件头），
 *  这里只写 LSTM 自己的数学。口径照 chinesechess `src/rl/lstm.h/.cpp`
 *  （门顺序 i/f/g/o，cell 状态显式）：
 *
 *      i_t = σ(x_t·Wiᵀ + h_{t-1}·Uiᵀ + bi)          输入门
 *      f_t = σ(x_t·Wfᵀ + h_{t-1}·Ufᵀ + bf)          遗忘门
 *      g_t = tanh(x_t·Wgᵀ + h_{t-1}·Ugᵀ + bg)       候选 cell
 *      o_t = σ(x_t·Woᵀ + h_{t-1}·Uoᵀ + bo)          输出门
 *      c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
 *      h_t = o_t ⊙ tanh(c_t)
 *
 *  反向（dh_t = dY_t + dh_{t+1}，dc 从未来时刻回传）:
 *      dc_t   = dc_{t+1} + dh_t ⊙ o ⊙ (1 − tanh(c)²)
 *      do     = dh_t ⊙ tanh(c) ⊙ o⊙(1−o)
 *      df     = dc_t ⊙ c_{t-1} ⊙ f⊙(1−f)
 *      di     = dc_t ⊙ g ⊙ i⊙(1−i)
 *      dg     = dc_t ⊙ i ⊙ (1 − g²)
 *      dc_{t-1} = dc_t ⊙ f
 *      dh_{t-1} = di·Uiᵀ + df·Ufᵀ + dg·Ugᵀ + do·Uoᵀ
 *      dX_t   = di·Wi + df·Wf + dg·Wg + do·Wo
 *      dW· += (门误差)ᵀ·x_t ,  dU· += (门误差)ᵀ·h_{t-1} ,  db· += 列和
 *
 *  与 v1 的三条有意差异同 `gru.h`（b 是一维 (H,)、Xavier 初始化、forward 从零状态
 *  开始 + `lastState()` 只读回报）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_RECURRENT_LSTM_H
#define RLCORE_LAYERS_RECURRENT_LSTM_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/gemm.h"
#include "linalg/softmax.h"
#include "linalg/unary.h"
#include "layers/layer.h"
#include "layers/recurrent/detail.h"   /* recurrent_detail: 逐元素碎活（*Into 是赋值语义） */

namespace RL {
namespace layers {

/* ==========================================================================
 *  LSTMCell - 单步单元（显式 (h,c) 状态进出；缓存在对象里供 BPTT）
 * ========================================================================== */
class LSTMCell
{
public:
    LSTMCell(int inDim, int hiddenDim, bool bias = true, unsigned seed = 0u)
        : m_in(inDim), m_H(hiddenDim), m_bias(bias),
          m_Wi(hiddenDim, inDim), m_Wf(hiddenDim, inDim), m_Wg(hiddenDim, inDim),
          m_Wo(hiddenDim, inDim),
          m_Ui(hiddenDim, hiddenDim), m_Uf(hiddenDim, hiddenDim), m_Ug(hiddenDim, hiddenDim),
          m_Uo(hiddenDim, hiddenDim),
          m_bi(hiddenDim), m_bf(hiddenDim), m_bg(hiddenDim), m_bo(hiddenDim)
    {
        if (inDim <= 0 || hiddenDim <= 0) {
            throw std::invalid_argument("RL::layers::LSTMCell: 维度必须为正");
        }
        const float sW = std::sqrt(6.0f / (float)(hiddenDim + inDim));
        const float sU = std::sqrt(6.0f / (float)(2 * hiddenDim));
        unsigned s = seed ? seed : 0x2545F491u;
        initUniform(m_Wi, sW, s);
        initUniform(m_Wf, sW, s ^ 0x9E3779B9u);
        initUniform(m_Wg, sW, s ^ 0x85EBCA6Bu);
        initUniform(m_Wo, sW, s ^ 0xC2B2AE35u);
        initUniform(m_Ui, sU, s ^ 0x27D4EB2Fu);
        initUniform(m_Uf, sU, s ^ 0x165667B1u);
        initUniform(m_Ug, sU, s ^ 0x9E3779B1u);
        initUniform(m_Uo, sU, s ^ 0x7F4A7C15u);
        /* 遗忘门偏置置 1（"默认记住"，Gers et al. 的口径；v1 是 0）。
           只是初始化，不影响梯度公式。 */
        m_bi.fill(0.0f);
        m_bf.fill(1.0f);
        m_bg.fill(0.0f);
        m_bo.fill(0.0f);
        rebuildParamLists();
    }

    const char *name() const { return "LSTMCell"; }
    int inDim() const { return m_in; }
    int hiddenDim() const { return m_H; }
    bool hasBias() const { return m_bias; }

    int64_t paramCount() const
    {
        return m_Wi.numel() + m_Wf.numel() + m_Wg.numel() + m_Wo.numel() +
               m_Ui.numel() + m_Uf.numel() + m_Ug.numel() + m_Uo.numel() +
               (m_bias ? 4 * (int64_t)m_H : 0);
    }

    std::vector<Tensor *> params() { return m_params; }
    const std::vector<Tensor *> &grads() const { return m_grads; }
    void zeroGrad()
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    void clearCache() { m_cache.clear(); }
    int64_t cachedSteps() const { return (int64_t)m_cache.size(); }

    /* x (B,in), hIn/cIn (B,H) → 返回 h_t；hOut/cOut 收到新状态 */
    Tensor stepForward(const Tensor &x, const Tensor &hIn, const Tensor &cIn, Tensor &hOut,
                       Tensor &cOut)
    {
        detail::requireInput(x, 2, "LSTMCell::stepForward(x)");
        detail::requireInput(hIn, 2, "LSTMCell::stepForward(hIn)");
        detail::requireInput(cIn, 2, "LSTMCell::stepForward(cIn)");
        const int B = (int)x.shape()[0];
        if ((int)x.shape()[1] != m_in) {
            throw std::invalid_argument("RL::layers::LSTMCell::stepForward: x 列数 " +
                                        std::to_string((long long)x.shape()[1]) + " != inDim " +
                                        std::to_string(m_in));
        }
        if ((int)hIn.shape()[0] != B || (int)hIn.shape()[1] != m_H || (int)cIn.shape()[0] != B ||
            (int)cIn.shape()[1] != m_H) {
            throw std::invalid_argument("RL::layers::LSTMCell::stepForward: h/c 必须是 (B,H) = (" +
                                        std::to_string(B) + "," + std::to_string(m_H) + ")");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const Tensor hc = hIn.isContiguous() ? hIn : hIn.contiguous();
        const Tensor cc = cIn.isContiguous() ? cIn : cIn.contiguous();

        Tensor i = gateLogistic(xc, hc, m_Wi, m_Ui, m_bi);
        Tensor f = gateLogistic(xc, hc, m_Wf, m_Uf, m_bf);
        Tensor g = gateTanh(xc, hc, m_Wg, m_Ug, m_bg);
        Tensor o = gateLogistic(xc, hc, m_Wo, m_Uo, m_bo);

        /* c_t = f⊙c_{t-1} + i⊙g */
        Tensor c = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(c, f, cc);
        linalg::mulTo(c, i, g);
        Tensor tc = c.clone();
        linalg::tanhTo(tc);
        /* h_t = o ⊙ tanh(c_t) */
        Tensor h = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(h, o, tc);

        m_cache.push_back(Cache{xc, hc, cc, i, f, g, o, c, tc});
        hOut = h.clone();
        cOut = c.clone();
        return h;
    }

    /* dh = dL/dh_t, dcIn = dL/dc_t（来自 t+1 的 dc_{t+1}，最末时刻传零）
       → 返回 dX；hGradOut/cGradOut 收到 dL/dh_{t-1}、dL/dc_{t-1}。参数梯度**累加**。 */
    Tensor stepBackward(int64_t t, const Tensor &dh, const Tensor &dcIn, Tensor &hGradOut,
                        Tensor &cGradOut)
    {
        if (t < 0 || t >= (int64_t)m_cache.size()) {
            throw std::logic_error(
                "RL::layers::LSTMCell::stepBackward: t 越界（先 forward 再 backward）");
        }
        const Cache &c = m_cache[(std::size_t)t];
        const int B = (int)c.x.shape()[0];
        if (!dh.valid() || dh.rank() != 2 || dh.shape()[0] != B || dh.shape()[1] != (int)m_H) {
            throw std::invalid_argument("RL::layers::LSTMCell::stepBackward: dh 必须是 (B,H)");
        }
        if (!dcIn.valid() || dcIn.rank() != 2 || dcIn.shape()[0] != B ||
            dcIn.shape()[1] != (int)m_H) {
            throw std::invalid_argument("RL::layers::LSTMCell::stepBackward: dcIn 必须是 (B,H)");
        }
        const Tensor dhc = dh.isContiguous() ? dh : dh.contiguous();
        const Tensor dcc = dcIn.isContiguous() ? dcIn : dcIn.contiguous();

        /* dc_t = dc_{t+1} + dh ⊙ o ⊙ (1 − tc²) */
        Tensor dc = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dc, dhc, c.o);
        linalg::tanhBackwardTo(dc, c.tc, dc);
        recurrent_detail::accumulateInto(dc, dcc);    /* dc += dcIn */

        /* do = dh ⊙ tc ⊙ o(1−o) */
        Tensor dO = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dO, dhc, c.tc);
        linalg::logisticBackwardTo(dO, c.o, dO);

        /* df = dc ⊙ c_{t-1} ⊙ f(1−f) ; di = dc ⊙ g ⊙ i(1−i) ; dg = dc ⊙ i ⊙ (1−g²) */
        Tensor dF = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dF, dc, c.cPrev);
        linalg::logisticBackwardTo(dF, c.f, dF);

        Tensor dI = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dI, dc, c.g);
        linalg::logisticBackwardTo(dI, c.i, dI);

        Tensor dG = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dG, dc, c.i);
        linalg::tanhBackwardTo(dG, c.g, dG);

        /* dc_{t-1} = dc ⊙ f */
        Tensor dcPrev = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dcPrev, dc, c.f);

        /* dh_{t-1} = di·Ui + df·Uf + dg·Ug + do·Uo
           （前向 pre = h·Uᵀ ⇒ 反向对 h 一侧乘 U 本身，不是 Uᵀ；同 gru.h 的手滑说明） */
        Tensor dhPrev = Tensor::zeros(Shape{B, m_H});
        linalg::matmulAcc(dhPrev, dI, m_Ui);
        linalg::matmulAcc(dhPrev, dF, m_Uf);
        linalg::matmulAcc(dhPrev, dG, m_Ug);
        linalg::matmulAcc(dhPrev, dO, m_Uo);

        /* dX = di·Wi + df·Wf + dg·Wg + do·Wo */
        Tensor dX = Tensor::zeros(Shape{B, m_in});
        linalg::matmulAcc(dX, dI, m_Wi);
        linalg::matmulAcc(dX, dF, m_Wf);
        linalg::matmulAcc(dX, dG, m_Wg);
        linalg::matmulAcc(dX, dO, m_Wo);

        /* 参数梯度（累加） */
        linalg::matmulTnAcc(*m_gWi, dI, c.x);
        linalg::matmulTnAcc(*m_gWf, dF, c.x);
        linalg::matmulTnAcc(*m_gWg, dG, c.x);
        linalg::matmulTnAcc(*m_gWo, dO, c.x);
        linalg::matmulTnAcc(*m_gUi, dI, c.hPrev);
        linalg::matmulTnAcc(*m_gUf, dF, c.hPrev);
        linalg::matmulTnAcc(*m_gUg, dG, c.hPrev);
        linalg::matmulTnAcc(*m_gUo, dO, c.hPrev);
        if (m_bias) {
            recurrent_detail::addColSum(*m_gbi, dI);
            recurrent_detail::addColSum(*m_gbf, dF);
            recurrent_detail::addColSum(*m_gbg, dG);
            recurrent_detail::addColSum(*m_gbo, dO);
        }

        hGradOut = dhPrev.clone();
        cGradOut = dcPrev.clone();
        return dX;
    }

    /* ---- 参数访问（测试/诊断/初始化用）---- */
    Tensor &Wi() { return m_Wi; }  Tensor &Wf() { return m_Wf; }
    Tensor &Wg() { return m_Wg; }  Tensor &Wo() { return m_Wo; }
    Tensor &Ui() { return m_Ui; }  Tensor &Uf() { return m_Uf; }
    Tensor &Ug() { return m_Ug; }  Tensor &Uo() { return m_Uo; }
    Tensor &bi() { return m_bi; }  Tensor &bf() { return m_bf; }
    Tensor &bg() { return m_bg; }  Tensor &bo() { return m_bo; }

private:
    struct Cache
    {
        Tensor x;      /* (B,in) */
        Tensor hPrev;  /* (B,H)  */
        Tensor cPrev;  /* (B,H)  */
        Tensor i, f, g, o;   /* 门输出 (B,H) */
        Tensor c, tc;        /* cell 与 tanh(cell) (B,H) */
    };

    Tensor gateLogistic(const Tensor &x, const Tensor &h, const Tensor &W, const Tensor &U,
                        const Tensor &b)
    {
        const int B = (int)x.shape()[0];
        Tensor pre = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(pre, x, W);
        linalg::matmulNtAcc(pre, h, U);
        if (m_bias) { recurrent_detail::addRowBias(pre, b); }
        linalg::logisticTo(pre);
        return pre;
    }
    Tensor gateTanh(const Tensor &x, const Tensor &h, const Tensor &W, const Tensor &U,
                    const Tensor &b)
    {
        const int B = (int)x.shape()[0];
        Tensor pre = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(pre, x, W);
        linalg::matmulNtAcc(pre, h, U);
        if (m_bias) { recurrent_detail::addRowBias(pre, b); }
        linalg::tanhTo(pre);
        return pre;
    }

    static void initUniform(Tensor &t, float scale, unsigned seed)
    {
        unsigned s = seed ? seed : 0x1234567u;
        float *p = t.data();
        for (int64_t i = 0; i < t.numel(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
            p[i] = (u * 2.0f - 1.0f) * scale;
        }
    }

    void rebuildParamLists()
    {
        m_params.clear();
        m_gradStore.clear();
        m_grads.clear();
        m_params.push_back(&m_Wi);
        m_params.push_back(&m_Wf);
        m_params.push_back(&m_Wg);
        m_params.push_back(&m_Wo);
        m_params.push_back(&m_Ui);
        m_params.push_back(&m_Uf);
        m_params.push_back(&m_Ug);
        m_params.push_back(&m_Uo);
        if (m_bias) {
            m_params.push_back(&m_bi);
            m_params.push_back(&m_bf);
            m_params.push_back(&m_bg);
            m_params.push_back(&m_bo);
        }
        detail::bindGrads(m_params, m_gradStore, m_grads);
        m_gWi = m_grads[0];
        m_gWf = m_grads[1];
        m_gWg = m_grads[2];
        m_gWo = m_grads[3];
        m_gUi = m_grads[4];
        m_gUf = m_grads[5];
        m_gUg = m_grads[6];
        m_gUo = m_grads[7];
        if (m_bias) {
            m_gbi = m_grads[8];
            m_gbf = m_grads[9];
            m_gbg = m_grads[10];
            m_gbo = m_grads[11];
        } else {
            m_gbi = m_gbf = m_gbg = m_gbo = nullptr;
        }
    }

    int m_in = 0;
    int m_H = 0;
    bool m_bias = true;

    Tensor m_Wi, m_Wf, m_Wg, m_Wo;   /* (H,in) */
    Tensor m_Ui, m_Uf, m_Ug, m_Uo;   /* (H,H)  */
    Tensor m_bi, m_bf, m_bg, m_bo;   /* (H,)   */

    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
    Tensor *m_gWi = nullptr;
    Tensor *m_gWf = nullptr;
    Tensor *m_gWg = nullptr;
    Tensor *m_gWo = nullptr;
    Tensor *m_gUi = nullptr;
    Tensor *m_gUf = nullptr;
    Tensor *m_gUg = nullptr;
    Tensor *m_gUo = nullptr;
    Tensor *m_gbi = nullptr;
    Tensor *m_gbf = nullptr;
    Tensor *m_gbg = nullptr;
    Tensor *m_gbo = nullptr;

    std::vector<Cache> m_cache;
};

/* ==========================================================================
 *  LSTM - 序列层 (T,B,in) → (T,B,H)，一次 forward 内做完整 BPTT
 * ========================================================================== */
class LSTM : public iLayer
{
public:
    LSTM(int inDim, int hiddenDim, bool bias = true, unsigned seed = 0u)
        : m_cell(inDim, hiddenDim, bias, seed)
    {
    }

    const char *name() const override { return "LSTM"; }
    int64_t paramCount() const override { return m_cell.paramCount(); }

    /* x (T,B,in) → y (T,B,H)；总是从零 (h,c) 开始 */
    Tensor forward(const Tensor &x) override { return runForward(x, nullptr, nullptr); }
    Tensor forwardFromState(const Tensor &x, const Tensor &h0, const Tensor &c0)
    {
        return runForward(x, &h0, &c0);
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::LSTM::backward: 先 forward"); }
        detail::requireInput(dY, 3, "LSTM::backward(dY)");
        const int T = (int)m_x.shape()[0];
        const int B = (int)m_x.shape()[1];
        const int H = m_cell.hiddenDim();
        if (dY.shape()[0] != T || dY.shape()[1] != B || dY.shape()[2] != H) {
            throw std::invalid_argument("RL::layers::LSTM::backward: dY 必须是 (T,B,H)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();

        Tensor dX = Tensor::zeros(m_x.shape());
        Tensor dhNext = Tensor::zeros(Shape{B, H});
        Tensor dcNext = Tensor::zeros(Shape{B, H});
        for (int t = T - 1; t >= 0; --t) {
            const Tensor dYt = dYc.slice(0, t, t + 1).view(Shape{B, H});
            Tensor dhTot = Tensor::zeros(Shape{B, H});
            linalg::addTo(dhTot, dYt, dhNext);
            const Tensor dXt = m_cell.stepBackward((int64_t)t, dhTot, dcNext, dhNext, dcNext);
            Tensor dst = dX.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            linalg::copyTo(dst, dXt);
        }
        return dX;   /* 对初态 (h0,c0) 的梯度不回传（边界条件，同 GRU） */
    }

    std::vector<Tensor *> params() override { return m_cell.params(); }
    const std::vector<Tensor *> &grads() const override { return m_cell.grads(); }
    void zeroGrad() override { m_cell.zeroGrad(); }

    const Tensor &lastState() const { return m_hLast; }      /* 终态 h (B,H) */
    const Tensor &lastCellState() const { return m_cLast; }  /* 终态 c (B,H) */
    LSTMCell &cell() { return m_cell; }
    const LSTMCell &cell() const { return m_cell; }

private:
    Tensor runForward(const Tensor &x, const Tensor *h0, const Tensor *c0)
    {
        detail::requireInput(x, 3, "LSTM::forward");
        const int T = (int)x.shape()[0];
        const int B = (int)x.shape()[1];
        if ((int)x.shape()[2] != m_cell.inDim()) {
            throw std::invalid_argument("RL::layers::LSTM::forward: 输入列数 " +
                                        std::to_string((long long)x.shape()[2]) + " != inDim " +
                                        std::to_string(m_cell.inDim()));
        }
        const int H = m_cell.hiddenDim();
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        m_x = xc;
        m_cell.clearCache();

        Tensor h = Tensor::zeros(Shape{B, H});
        Tensor c = Tensor::zeros(Shape{B, H});
        if (h0 != nullptr) {
            detail::requireInput(*h0, 2, "LSTM::forwardFromState(h0)");
            if ((int)h0->shape()[0] != B || (int)h0->shape()[1] != H) {
                throw std::invalid_argument("RL::layers::LSTM::forwardFromState: h0 必须是 (B,H)");
            }
            h = h0->clone();
        }
        if (c0 != nullptr) {
            detail::requireInput(*c0, 2, "LSTM::forwardFromState(c0)");
            if ((int)c0->shape()[0] != B || (int)c0->shape()[1] != H) {
                throw std::invalid_argument("RL::layers::LSTM::forwardFromState: c0 必须是 (B,H)");
            }
            c = c0->clone();
        }

        Tensor y = Tensor::zeros(Shape{T, B, H});
        for (int t = 0; t < T; ++t) {
            const Tensor xt = xc.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            Tensor hNext, cNext;
            m_cell.stepForward(xt, h, c, hNext, cNext);
            Tensor yt = y.slice(0, t, t + 1).view(Shape{B, H});
            linalg::copyTo(yt, hNext);
            h = hNext;
            c = cNext;
        }
        m_hLast = h;
        m_cLast = c;
        return y;
    }

    LSTMCell m_cell;
    Tensor m_x, m_hLast, m_cLast;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_RECURRENT_LSTM_H
