/*
 * ============================================================================
 *  rlcore/layers/recurrent/gru.h - GRU 步进单元与序列层（C9 第一切片）
 * ============================================================================
 *
 *  规则 9 的目录树里早就留了 `layers/recurrent/`（GRU / LSTM / Mamba / SSM 步进单元），
 *  本次先补最标准的两个：**GRU**（本文件）与 **LSTM**（`lstm.h`）。Mamba/SSM 是
 *  选择性状态空间（要 conv1d + 离散化），留作后续切片，不在本文件里假装支持。
 *
 *  为什么循环单元属于 rlcore 而不是"游戏自己的算法"（用户 2026-12 口径：
 *  RL 算法留在各游戏，因为它深度绑定场景）：循环单元是**骨干/组件**，不含任何
 *  场景语义，两个游戏（象棋的 loop/seq transformer、国际象棋）都要用；`C3` 评估
 *  文档 §4 R5 也是这么定的。
 *
 *  数学（Cho et al. 2014，与 chinesechess `src/rl/gru.h/.cpp` 同口径）:
 *      r_t = σ(x_t·Wrᵀ + h_{t-1}·Urᵀ + br)                 重置门
 *      z_t = σ(x_t·Wzᵀ + h_{t-1}·Uzᵀ + bz)                 更新门
 *      n_t = tanh(x_t·Wnᵀ + (r_t ⊙ h_{t-1})·Unᵀ + bn)      候选状态
 *      h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t-1}
 *  反向（本文件 stepBackward 的推导，BPTT 逐时刻串起来）:
 *      dh_t = dY_t + dh_{t+1}
 *      dz   = dh_t ⊙ (h_{t-1} − n_t) ⊙ z⊙(1−z)
 *      dn   = dh_t ⊙ (1 − z_t) ⊙ (1 − n_t²)
 *      dr   = (dn·Unᵀ) ⊙ h_{t-1} ⊙ r⊙(1−r)
 *      dh_{t-1} = dh_t ⊙ z + (dn·Unᵀ) ⊙ r + dr·Urᵀ + dz·Uzᵀ
 *      dW· += (门控误差)ᵀ·x_t ,  dU· += (门控误差)ᵀ·(对应隐状态) ,  db· += 列和
 *      dX_t = dr·Wr + dz·Wz + dn·Wn
 *
 *  ★ 形状约定与**为什么是 (T,B,in) 而不是 (B,T,in)**:
 *      序列层:  x (T,B,in) → y (T,B,H)；单步: x_t (B,in)、h (B,H)。
 *      rlcore 的 `Tensor::slice()` 保留原步长，而 `view()` 要求源**逐项等于行主序连续
 *      步长**（`data/shape.h` 的 `isContiguousFor`）—— 对 (B,T,in) 沿 T 切片得到
 *      (B,1,in) 但步长是 (T·in, in, 1)，**不连续** ⇒ 拿不到零拷贝的 (B,in)；
 *      而对 (T,B,in) 沿 T 切片得到 (1,B,in)、步长 (B·in, in, 1) 恰是连续步长。
 *      所以序列维放**第一位**：每步都是零拷贝连续视图。要接 (B,T,D) 的 Transformer/
 *      Linear，在调用点 `view({T*B, H})` 或 `transpose` 显式做（这是布局，不是语义）。
 *
 *  三条与 `chinesechess/src/rl/gru.*` 的**有意差异**（免得对拍时误判）:
 *    1. **参数形状**：v1 存 W (H,in)、U (H,H)、B (H,1)（列向量）；这里 b 是 (H,)
 *       一维（与 `layers::Linear` 的 b 同形），W/U 保持 (H,in)/(H,H) 不变。
 *    2. **初始化**：v1 是所有参数 `uniformRand(-1,1)`；这里用 Xavier-uniform
 *       （σ/tanh 门控在 ±1 的均匀初始化下大面积饱和，梯度几乎为 0）。
 *    3. **状态语义**：`forward(x)` **总是从零状态开始**（纯函数，可被有限差分
 *       反复调用而不串味）；要继续上一段的状态用 `forwardFromState(x, h0)`。
 *       v1 的 `h` 是成员且被 forward 就地推进 —— 那种隐式状态是"同一层连调两次
 *       结果不同"的经典陷阱，这里改成显式入参 + `lastState()` 只读回报。
 *
 *  性能口径：每步 3 次 NT-GEMM（x 侧）+ 2 次 NT-GEMM（h 侧）+ 逐元素。
 *  B=1 时 NT 路径会落到 `gemv_ikkj` 快路径（见 `linalg/gemm.h` 的 M==1 分支）。
 *  本层**没做**"3 个门融合成一次 GEMM"的优化（v1 也没做）；融合会把三组 W/U
 *  拼成 (3H,in)/(3H,H)，属于后端优化项，等接线有真实调用点再量（规则 5b）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_RECURRENT_GRU_H
#define RLCORE_LAYERS_RECURRENT_GRU_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/gemm.h"
#include "linalg/softmax.h"   /* logisticF / logisticTo / logisticBackwardTo */
#include "linalg/unary.h"     /* tanhTo / tanhBackwardTo */
#include "layers/layer.h"
#include "layers/recurrent/detail.h"   /* recurrent_detail: 逐元素碎活（*Into 是赋值语义） */

namespace RL {
namespace layers {

/* ==========================================================================
 *  GRUCell - 单步单元（显式状态进出；缓存在对象里供 BPTT）
 * ========================================================================== */
class GRUCell
{
public:
    GRUCell(int inDim, int hiddenDim, bool bias = true, unsigned seed = 0u)
        : m_in(inDim), m_H(hiddenDim), m_bias(bias),
          m_Wr(hiddenDim, inDim), m_Wz(hiddenDim, inDim), m_Wn(hiddenDim, inDim),
          m_Ur(hiddenDim, hiddenDim), m_Uz(hiddenDim, hiddenDim), m_Un(hiddenDim, hiddenDim),
          m_br(hiddenDim), m_bz(hiddenDim), m_bn(hiddenDim)
    {
        if (inDim <= 0 || hiddenDim <= 0) {
            throw std::invalid_argument("RL::layers::GRUCell: 维度必须为正");
        }
        /* Xavier-uniform: W (H,in) 尺度 sqrt(6/(H+in))；U (H,H) 尺度 sqrt(6/(2H)) */
        const float sW = std::sqrt(6.0f / (float)(hiddenDim + inDim));
        const float sU = std::sqrt(6.0f / (float)(2 * hiddenDim));
        unsigned s = seed ? seed : 0x6C078965u;
        initUniform(m_Wr, sW, s);
        initUniform(m_Wz, sW, s ^ 0x9E3779B9u);
        initUniform(m_Wn, sW, s ^ 0x85EBCA6Bu);
        initUniform(m_Ur, sU, s ^ 0xC2B2AE35u);
        initUniform(m_Uz, sU, s ^ 0x27D4EB2Fu);
        initUniform(m_Un, sU, s ^ 0x165667B1u);
        m_br.fill(0.0f);
        m_bz.fill(0.0f);
        m_bn.fill(0.0f);
        rebuildParamLists();
    }

    const char *name() const { return "GRUCell"; }
    int inDim() const { return m_in; }
    int hiddenDim() const { return m_H; }
    bool hasBias() const { return m_bias; }

    int64_t paramCount() const
    {
        return m_Wr.numel() + m_Wz.numel() + m_Wn.numel() + m_Ur.numel() + m_Uz.numel() +
               m_Un.numel() + (m_bias ? 3 * (int64_t)m_H : 0);
    }

    std::vector<Tensor *> params() { return m_params; }
    const std::vector<Tensor *> &grads() const { return m_grads; }
    void zeroGrad()
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    /* ---- 缓存（BPTT 用；序列层每轮开头清一次）---- */
    void clearCache() { m_cache.clear(); }
    int64_t cachedSteps() const { return (int64_t)m_cache.size(); }

    /*
     *  单步前向: x (B,in), stateIn (B,H) → 返回 h_t (B,H)；stateOut 收到同一值。
     *  每次调用往缓存里**追加**一条（供 stepBackward 按 t 取）。
     */
    Tensor stepForward(const Tensor &x, const Tensor &stateIn, Tensor &stateOut)
    {
        detail::requireInput(x, 2, "GRUCell::stepForward(x)");
        detail::requireInput(stateIn, 2, "GRUCell::stepForward(stateIn)");
        const int B = (int)x.shape()[0];
        if ((int)x.shape()[1] != m_in) {
            throw std::invalid_argument("RL::layers::GRUCell::stepForward: x 列数 " +
                                        std::to_string((long long)x.shape()[1]) + " != inDim " +
                                        std::to_string(m_in));
        }
        if ((int)stateIn.shape()[0] != B || (int)stateIn.shape()[1] != m_H) {
            throw std::invalid_argument("RL::layers::GRUCell::stepForward: 状态形状必须是 (B,H) = (" +
                                        std::to_string(B) + "," + std::to_string(m_H) + ")");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const Tensor hc = stateIn.isContiguous() ? stateIn : stateIn.contiguous();

        Tensor preR = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(preR, xc, m_Wr);                       /* x·Wrᵀ */
        linalg::matmulNtAcc(preR, hc, m_Ur);                       /* + h·Urᵀ */
        if (m_bias) { recurrent_detail::addRowBias(preR, m_br); }
        Tensor r = preR.clone();
        linalg::logisticTo(r);

        Tensor preZ = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(preZ, xc, m_Wz);
        linalg::matmulNtAcc(preZ, hc, m_Uz);
        if (m_bias) { recurrent_detail::addRowBias(preZ, m_bz); }
        Tensor z = preZ.clone();
        linalg::logisticTo(z);

        Tensor rh = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(rh, r, hc);                                  /* r ⊙ h_{t-1} */

        Tensor preN = Tensor::zeros(Shape{B, m_H});
        linalg::matmulNtAcc(preN, xc, m_Wn);
        linalg::matmulNtAcc(preN, rh, m_Un);
        if (m_bias) { recurrent_detail::addRowBias(preN, m_bn); }
        Tensor n = preN.clone();
        linalg::tanhTo(n);

        /* h_t = (1 − z)⊙n + z⊙h_{t-1}
           （(1−z)⊙n 必须**赋值**进 hNext，用 linalg::mulTo 会多出一项 (1−z)） */
        Tensor omz = Tensor::zeros(Shape{B, m_H});
        Tensor ones = recurrent_detail::filled(B, m_H, 1.0f);
        recurrent_detail::subInto(omz, ones, z);                    /* omz = 1 − z */
        Tensor hNext = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(hNext, omz, n);                   /* hNext = (1−z)⊙n */
        linalg::mulTo(hNext, z, hc);                                /* += z⊙h_{t-1} */

        m_cache.push_back(Cache{xc, hc, r, z, n, rh});
        stateOut = hNext.clone();
        return hNext;
    }

    /*
     *  单步反向: dh = dL/dh_t (B,H) → 返回 dX (B,in)；dStateOut = dL/dh_{t-1}。
     *  参数梯度**累加**（iLayer 口径：一次训练步内先 zeroGrad）。
     *  t 必须是本次 clearCache() 之后第 t 次 forward 的下标。
     */
    Tensor stepBackward(int64_t t, const Tensor &dh, Tensor &dStateOut)
    {
        if (t < 0 || t >= (int64_t)m_cache.size()) {
            throw std::logic_error("RL::layers::GRUCell::stepBackward: t 越界（先 forward 再 backward）");
        }
        if (!dh.valid() || dh.rank() != 2 || dh.shape()[1] != (int)m_H) {
            throw std::invalid_argument("RL::layers::GRUCell::stepBackward: dh 必须是 (B,H)");
        }
        const Cache &c = m_cache[(std::size_t)t];
        const int B = (int)c.x.shape()[0];
        if ((int)dh.shape()[0] != B) {
            throw std::invalid_argument("RL::layers::GRUCell::stepBackward: dh 的行数与 x 不符");
        }
        const Tensor dhc = dh.isContiguous() ? dh : dh.contiguous();

        /* dz = dh ⊙ (h_{t-1} − n) ⊙ z(1−z) */
        Tensor hMinusN = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::subInto(hMinusN, c.hPrev, c.n);
        Tensor dhz = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(dhz, dhc, hMinusN);
        Tensor dz = Tensor::zeros(Shape{B, m_H});
        linalg::logisticBackwardTo(dz, c.z, dhz);      /* 覆盖写: dhz ⊙ z(1−z) */

        /* dn = dh ⊙ (1 − z) ⊙ (1 − n²) */
        Tensor omz = Tensor::zeros(Shape{B, m_H});
        Tensor ones = recurrent_detail::filled(B, m_H, 1.0f);
        recurrent_detail::subInto(omz, ones, c.z);
        Tensor dhn = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(dhn, dhc, omz);
        Tensor dn = Tensor::zeros(Shape{B, m_H});
        linalg::tanhBackwardTo(dn, c.n, dhn);          /* 覆盖写: dhn ⊙ (1−n²) */

        /* d(r⊙h_{t-1}) = dn·Un （**不是** Unᵀ：前向是 pre = rh·Unᵀ，所以
           ∂pre/∂rh = Un，反向对 rh 一侧要乘 Un 本身。H=1 时两者相同 —— 这个手滑
           在 H=1 的探针里是绿的，只有 H>1 才露头，见 docs 的"踩坑"记录） */
        Tensor dRh = Tensor::zeros(Shape{B, m_H});
        linalg::matmulAcc(dRh, dn, m_Un);
        Tensor drh = Tensor::zeros(Shape{B, m_H});
        recurrent_detail::mulInto(drh, dRh, c.hPrev);
        Tensor dr = Tensor::zeros(Shape{B, m_H});
        linalg::logisticBackwardTo(dr, c.r, drh);      /* 覆盖写: drh ⊙ r(1−r) */

        /* dh_{t-1} = dh⊙z + (dn·Un)⊙r + dr·Ur + dz·Uz */
        Tensor dhPrev = Tensor::zeros(Shape{B, m_H});
        linalg::mulTo(dhPrev, dhc, c.z);
        linalg::mulTo(dhPrev, dRh, c.r);
        linalg::matmulAcc(dhPrev, dr, m_Ur);
        linalg::matmulAcc(dhPrev, dz, m_Uz);

        /* dX = dr·Wr + dz·Wz + dn·Wn */
        Tensor dX = Tensor::zeros(Shape{B, m_in});
        linalg::matmulAcc(dX, dr, m_Wr);
        linalg::matmulAcc(dX, dz, m_Wz);
        linalg::matmulAcc(dX, dn, m_Wn);

        /* 参数梯度（累加）: dW += 门控误差ᵀ·x ; dU += 门控误差ᵀ·h */
        linalg::matmulTnAcc(*m_gWr, dr, c.x);
        linalg::matmulTnAcc(*m_gWz, dz, c.x);
        linalg::matmulTnAcc(*m_gWn, dn, c.x);
        linalg::matmulTnAcc(*m_gUr, dr, c.hPrev);
        linalg::matmulTnAcc(*m_gUz, dz, c.hPrev);
        linalg::matmulTnAcc(*m_gUn, dn, c.rh);
        if (m_bias) {
            recurrent_detail::addColSum(*m_gbr, dr);
            recurrent_detail::addColSum(*m_gbz, dz);
            recurrent_detail::addColSum(*m_gbn, dn);
        }

        dStateOut = dhPrev.clone();
        return dX;
    }

    /* ---- 参数访问（测试/诊断/初始化用）---- */
    Tensor &Wr() { return m_Wr; }  Tensor &Wz() { return m_Wz; }  Tensor &Wn() { return m_Wn; }
    Tensor &Ur() { return m_Ur; }  Tensor &Uz() { return m_Uz; }  Tensor &Un() { return m_Un; }
    Tensor &br() { return m_br; }  Tensor &bz() { return m_bz; }  Tensor &bn() { return m_bn; }

private:
    struct Cache
    {
        Tensor x;      /* (B,in) */
        Tensor hPrev;  /* (B,H)  */
        Tensor r, z;   /* 门控输出 (B,H) */
        Tensor n;      /* tanh 输出 (B,H) */
        Tensor rh;     /* r ⊙ h_{t-1} (B,H) */
    };

    static void initUniform(Tensor &t, float scale, unsigned seed)
    {
        unsigned s = seed ? seed : 0x1234567u;
        float *p = t.data();
        for (int64_t i = 0; i < t.numel(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;   /* [0,1) */
            p[i] = (u * 2.0f - 1.0f) * scale;
        }
    }

    void rebuildParamLists()
    {
        m_params.clear();
        m_gradStore.clear();
        m_grads.clear();
        m_params.push_back(&m_Wr);
        m_params.push_back(&m_Wz);
        m_params.push_back(&m_Wn);
        m_params.push_back(&m_Ur);
        m_params.push_back(&m_Uz);
        m_params.push_back(&m_Un);
        if (m_bias) {
            m_params.push_back(&m_br);
            m_params.push_back(&m_bz);
            m_params.push_back(&m_bn);
        }
        detail::bindGrads(m_params, m_gradStore, m_grads);
        m_gWr = m_grads[0];
        m_gWz = m_grads[1];
        m_gWn = m_grads[2];
        m_gUr = m_grads[3];
        m_gUz = m_grads[4];
        m_gUn = m_grads[5];
        if (m_bias) {
            m_gbr = m_grads[6];
            m_gbz = m_grads[7];
            m_gbn = m_grads[8];
        } else {
            m_gbr = m_gbz = m_gbn = nullptr;
        }
    }

    int m_in = 0;
    int m_H = 0;
    bool m_bias = true;

    Tensor m_Wr, m_Wz, m_Wn;   /* (H,in) */
    Tensor m_Ur, m_Uz, m_Un;   /* (H,H)  */
    Tensor m_br, m_bz, m_bn;   /* (H,)   */

    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
    Tensor *m_gWr = nullptr;
    Tensor *m_gWz = nullptr;
    Tensor *m_gWn = nullptr;
    Tensor *m_gUr = nullptr;
    Tensor *m_gUz = nullptr;
    Tensor *m_gUn = nullptr;
    Tensor *m_gbr = nullptr;
    Tensor *m_gbz = nullptr;
    Tensor *m_gbn = nullptr;

    std::vector<Cache> m_cache;
};

/* ==========================================================================
 *  GRU - 序列层 (T,B,in) → (T,B,H)，一次 forward 内做完整 BPTT
 * ========================================================================== */
class GRU : public iLayer
{
public:
    GRU(int inDim, int hiddenDim, bool bias = true, unsigned seed = 0u)
        : m_cell(inDim, hiddenDim, bias, seed)
    {
    }

    const char *name() const override { return "GRU"; }
    int64_t paramCount() const override { return m_cell.paramCount(); }

    /* x (T,B,in) → y (T,B,H)；**总是从零状态开始**（纯函数，便于有限差分） */
    Tensor forward(const Tensor &x) override { return runForward(x, nullptr); }

    /* 同上，但从给定初态 h0 (B,H) 开始（跨段连续推理/训练） */
    Tensor forwardFromState(const Tensor &x, const Tensor &h0) { return runForward(x, &h0); }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::GRU::backward: 先 forward"); }
        detail::requireInput(dY, 3, "GRU::backward(dY)");
        const int T = (int)m_x.shape()[0];
        const int B = (int)m_x.shape()[1];
        const int H = m_cell.hiddenDim();
        if (dY.shape()[0] != T || dY.shape()[1] != B || dY.shape()[2] != H) {
            throw std::invalid_argument("RL::layers::GRU::backward: dY 必须是 (T,B,H)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();

        Tensor dX = Tensor::zeros(m_x.shape());
        Tensor dhNext = Tensor::zeros(Shape{B, H});
        for (int t = T - 1; t >= 0; --t) {
            const Tensor dYt = dYc.slice(0, t, t + 1).view(Shape{B, H});
            Tensor dhTot = Tensor::zeros(Shape{B, H});
            linalg::addTo(dhTot, dYt, dhNext);
            const Tensor dXt = m_cell.stepBackward((int64_t)t, dhTot, dhNext);
            Tensor dst = dX.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            linalg::copyTo(dst, dXt);
        }
        /* 对初态 h0 的梯度**不回传**（状态是边界条件，与 v1 同口径；训练时按段截断 BPTT） */
        return dX;
    }

    std::vector<Tensor *> params() override { return m_cell.params(); }
    const std::vector<Tensor *> &grads() const override { return m_cell.grads(); }
    void zeroGrad() override { m_cell.zeroGrad(); }

    /* 最近一次 forward 的终态 (B,H)；没跑过则是空张量 */
    const Tensor &lastState() const { return m_hLast; }
    GRUCell &cell() { return m_cell; }
    const GRUCell &cell() const { return m_cell; }

private:
    Tensor runForward(const Tensor &x, const Tensor *h0)
    {
        detail::requireInput(x, 3, "GRU::forward");
        const int T = (int)x.shape()[0];
        const int B = (int)x.shape()[1];
        if ((int)x.shape()[2] != m_cell.inDim()) {
            throw std::invalid_argument("RL::layers::GRU::forward: 输入列数 " +
                                        std::to_string((long long)x.shape()[2]) + " != inDim " +
                                        std::to_string(m_cell.inDim()));
        }
        const int H = m_cell.hiddenDim();
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        m_x = xc;
        m_cell.clearCache();

        Tensor h = Tensor::zeros(Shape{B, H});
        if (h0 != nullptr) {
            detail::requireInput(*h0, 2, "GRU::forwardFromState(h0)");
            if ((int)h0->shape()[0] != B || (int)h0->shape()[1] != H) {
                throw std::invalid_argument("RL::layers::GRU::forwardFromState: h0 必须是 (B,H)");
            }
            h = (*h0).clone();
        }

        Tensor y = Tensor::zeros(Shape{T, B, H});
        for (int t = 0; t < T; ++t) {
            const Tensor xt = xc.slice(0, t, t + 1).view(Shape{B, m_cell.inDim()});
            Tensor hNext;
            m_cell.stepForward(xt, h, hNext);
            Tensor yt = y.slice(0, t, t + 1).view(Shape{B, H});
            linalg::copyTo(yt, hNext);
            h = hNext;
        }
        m_hLast = h;
        return y;
    }

    GRUCell m_cell;
    Tensor m_x;      /* 最近一次 forward 的输入 (T,B,in)，backward 用 */
    Tensor m_hLast;  /* 终态 */
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_RECURRENT_GRU_H
