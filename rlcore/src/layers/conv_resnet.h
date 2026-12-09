/*
 * ============================================================================
 *  rlcore/layers/conv_resnet.h - 卷积残差骨干 (ConvResNet) [C5]
 * ============================================================================
 *
 *  迁移自 chinesechess/src/rl/conv_resnet.hpp 的 `ConvResNetExpert`（573 行），
 *  保留它的**结构决策**，去掉游戏常量与手写优化器：
 *
 *      状态向量 (stateDim = inC · rows · cols, 平面优先)
 *        │  reshape -> (1, inC, rows, cols)   + 坐标/区域平面（零参数，见下）
 *        ▼
 *      conv1 : Conv2d(inCh -> chans, 3x3, pad=1) + Tanh
 *      × blocks : out = in + Tanh(Conv2d(in -> chans, 3x3, pad=1))   ← 残差
 *      head  : Conv2d(chans -> inC, 1x1)  线性  → 展平回状态向量
 *
 *  为什么这样设计（原文档 §4 的四条结论，都是被实测逼出来的）:
 *   1. **不做归一化**: 仓库的 LayerNorm 是对整张量求一个标量均值/方差（把空间信息抹平），
 *      BatchNorm 又不能用（"一条样本一次更新" + 推理/训练共用同一批层对象 ⇒ running
 *      stats 会被推理污染）。改用"残差支路初始化接近恒等"：权重按 1/√fan_in 缩放，
 *      于是每个残差块初始注入是小量 ⇒ 深度不是从随机破坏开始的。
 *   2. **残差是必需的**: 本仓库 RMSProp 做逐张量单位范数裁剪 ⇒ 深浅层拿到相同步长；
 *      在这种"恒步长"regime 里恒等路是唯一能保证"至少不比浅层差"的起点。另外
 *      top-1 MoE 的 `Σ gate_i·expert_i`（Σgate=1）放进残差流时，未选中专家贡献**恰为 0**。
 *   3. **1x1 输出投影 + 展平**，而不是 `Linear(chans*CELLS -> stateDim)`: 后者 4.9 M 参数/专家，
 *      前者只要 chans·inC（chess 口径 608 个），且保留"每格输出只由那一格决定"的结构。
 *   4. **卷积走 im2col + GEMM**（`layers::Conv2d` 的默认快路径），不用朴素三重循环。
 *
 *  与 chess 版本的**三处有意偏差**（都写在这里，免得对拍时误判）:
 *   a. 坐标平面只留**通用**的两个（行 ramp / 列 ramp）。chess 的另两个是象棋规则专属
 *      （河界、九宫），按规则 9 不能进 rlcore ⇒ 通过 `extraPlanes` 回调由游戏侧注入。
 *      因此 chess 口径的 23 通道要"挂 hook"才能复现，默认是 inC+2。
 *   b. `dIn % (rows*cols) != 0` 时**抛异常**而不是 chess 的 abort —— rlcore 的纪律是
 *      "构造参数错就响亮失败"，用异常让调用方能降级/报错。
 *   c. 优化器/权重序列化不在这里：参数与梯度走 `params()/grads()`，写盘走
 *      `data/tensor_io.h` 的 codec。
 *  写序（与原文档一致，将来对齐权重文件时用）: conv1.w, conv1.b, [每块 w,b]…, head.w, head.b。
 *
 *  输入: (stateDim,) 或 (1,stateDim)；输出同形。也可以是 (N, stateDim) 批量 —— 内部按
 *  (N, inC, rows, cols) 处理（批量走同一条路径，不需要第二份实现）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_CONV_RESNET_H
#define RLCORE_LAYERS_CONV_RESNET_H

#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/conv.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

/*
 *  通用坐标平面: 行 ramp 与列 ramp（都归一化到 [0,1]）。
 *  它们补上卷积**结构上缺**的绝对坐标（纯卷积是平移等变的，很多规则不是）。
 *  规则专属的平面（象棋的河界/九宫）由 `extraPlanes` 回调注入。
 */
inline void makeCoordPlanes(int rows, int cols, std::vector<float> &out)
{
    out.assign((std::size_t)2 * rows * cols, 0.0f);
    const float invRows = (rows > 1) ? 1.0f / (float)(rows - 1) : 0.0f;
    const float invCols = (cols > 1) ? 1.0f / (float)(cols - 1) : 0.0f;
    const std::size_t N = (std::size_t)rows * (std::size_t)cols;
    for (int x = 0; x < rows; ++x) {
        for (int y = 0; y < cols; ++y) {
            const std::size_t cell = (std::size_t)x * cols + y;
            out[0 * N + cell] = (float)x * invRows;
            out[1 * N + cell] = (float)y * invCols;
        }
    }
}

/* 游戏侧注入额外平面的回调: 往 out 追加若干 (rows*cols) 长的平面 */
using ExtraPlaneFn = std::function<void(int rows, int cols, std::vector<float> &out)>;

class ConvResNet : public iLayer
{
public:
    ConvResNet(int stateDim, int rows, int cols, int chans, int blocks,
               bool useCoordPlanes = true, ExtraPlaneFn extraPlanes = nullptr,
               unsigned seed = 0u)
        : m_stateDim(stateDim), m_rows(rows), m_cols(cols),
          m_chans(chans > 0 ? chans : 32), m_blocks(blocks >= 0 ? blocks : 4),
          m_useCoord(useCoordPlanes), m_extra(std::move(extraPlanes))
    {
        if (stateDim <= 0) { throw std::invalid_argument("RL::layers::ConvResNet: stateDim 必须为正"); }
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("RL::layers::ConvResNet: rows/cols 必须为正");
        }
        const int cells = rows * cols;
        if (stateDim % cells != 0) {
            throw std::invalid_argument("RL::layers::ConvResNet: stateDim(" +
                                        std::to_string(stateDim) + ") 不能被 rows*cols(" +
                                        std::to_string(cells) + ") 整除 —— 状态必须是"
                                        "平面优先的棋盘图像 (cell = x*cols + y)");
        }
        m_inC = stateDim / cells;
        if (m_useCoord) { makeCoordPlanes(rows, cols, m_coord); }
        if (m_extra) {
            m_extraBuf.clear();
            m_extra(m_rows, m_cols, m_extraBuf);
            const std::size_t plane = (std::size_t)cells;
            if (m_extraBuf.size() % plane != 0) {
                throw std::invalid_argument("RL::layers::ConvResNet: extraPlanes 追加的数据量"
                                            " 不是 rows*cols 的整数倍");
            }
            m_extraCount = (int)(m_extraBuf.size() / plane);
        }
        m_inCh = m_inC + (int)(m_coord.size() / (std::size_t)cells) + m_extraCount;

        const unsigned s0 = seed ? seed : 0x5EED1234u;
        m_conv1.reset(new Conv2d(m_inCh, m_chans, 3, 3, true, s0, 1, 1));   /* 3x3 pad=1 */
        m_act1.reset(new Tanh());
        m_blocksOwned.clear();
        m_blocksOwned.reserve((std::size_t)m_blocks);
        for (int b = 0; b < m_blocks; ++b) {
            m_blocksOwned.emplace_back(new Conv2d(m_chans, m_chans, 3, 3, true,
                                                  s0 + 7919u * (unsigned)(b + 1), 1, 1));
            m_blocksAct.emplace_back(new Tanh());
        }
        m_head.reset(new Conv2d(m_chans, m_inC, 1, 1, true, s0 + 104729u, 1, 0));  /* 1x1 */

        buildParamLists();
    }

    const char *name() const override { return "ConvResNet"; }

    /* ---------------- 形状 / 读数 ---------------- */
    int stateDim() const { return m_stateDim; }
    int inputChannels() const { return m_inC; }
    int convInputChannels() const { return m_inCh; }
    int channelCount() const { return m_chans; }
    int blockCount() const { return m_blocks; }
    int rows() const { return m_rows; }
    int cols() const { return m_cols; }
    bool coordPlanesInUse() const { return m_useCoord; }
    int extraPlaneCount() const { return m_extraCount; }

    int64_t paramCount() const override
    {
        int64_t t = m_conv1->paramCount() + m_head->paramCount();
        for (const auto &b : m_blocksOwned) { t += b->paramCount(); }
        return t;
    }
    /* 一次前向的 MAC（与 SeqTransformer 的 9.67 M 同一口径） */
    int64_t forwardMac() const
    {
        const int64_t cells = (int64_t)m_rows * m_cols;
        int64_t mac = (int64_t)m_chans * m_inCh * 9 * cells;
        mac += (int64_t)m_blocks * m_chans * m_chans * 9 * cells;
        mac += (int64_t)m_inC * m_chans * cells;
        return mac;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        m_conv1->zeroGrad();
        for (auto &b : m_blocksOwned) { b->zeroGrad(); }
        m_head->zeroGrad();
    }

    Conv2d &conv1() { return *m_conv1; }
    Conv2d &head() { return *m_head; }
    Conv2d &block(int i) { return *m_blocksOwned[(std::size_t)i]; }
    /* 坐标/额外平面（诊断用） */
    const std::vector<float> &coordPlanes() const { return m_coord; }
    const std::vector<float> &extraPlanes() const { return m_extraBuf; }

    /* ---------------- 前向 ---------------- */
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "ConvResNet::forward");
        if (x.rank() < 1 || x.rank() > 2) {
            throw std::invalid_argument("RL::layers::ConvResNet::forward: 输入必须是 (stateDim,)"
                                        " 或 (N,stateDim)");
        }
        const bool was1d = (x.rank() == 1);
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        if ((int)xc.numel() % m_stateDim != 0) {
            throw std::invalid_argument("RL::layers::ConvResNet::forward: 元素数 " +
                                        std::to_string((long long)xc.numel()) +
                                        " 不是 stateDim(" + std::to_string(m_stateDim) + ") 的整数倍");
        }
        const int N = (int)(xc.numel() / (int64_t)m_stateDim);
        const int cells = m_rows * m_cols;
        m_N = N;

        /* 1) 状态 -> 图像 (N, inCh, rows, cols)，追加坐标/额外平面 */
        m_img = Tensor{N, m_inCh, m_rows, m_cols};
        {
            const float *sp = xc.data();
            float *ip = m_img.data();
            const std::size_t planeIn = (std::size_t)cells;
            for (int n = 0; n < N; ++n) {
                for (int c = 0; c < m_inC; ++c) {
                    const float *src = sp + ((std::size_t)n * m_inC + c) * planeIn;
                    float *dst = ip + ((std::size_t)n * m_inCh + c) * planeIn;
                    for (std::size_t t = 0; t < planeIn; ++t) { dst[t] = src[t]; }
                }
                std::size_t base = (std::size_t)n * m_inCh + m_inC;
                const std::size_t nc = m_coord.size();
                for (std::size_t t = 0; t < nc; ++t) { ip[base * planeIn + t] = m_coord[t]; }
                const std::size_t ne = m_extraBuf.size();
                for (std::size_t t = 0; t < ne; ++t) {
                    ip[(base + (nc / planeIn)) * planeIn + t] = m_extraBuf[t];
                }
            }
        }

        /* 2) conv1 + Tanh */
        m_a1 = m_act1->forward(m_conv1->forward(m_img));
        /* 3) 残差块: out = in + Tanh(conv(in)) */
        Tensor cur = m_a1;
        m_blockPre.clear();
        m_blockIn.clear();
        for (std::size_t b = 0; b < m_blocksOwned.size(); ++b) {
            const Tensor pre = m_blocksOwned[b]->forward(cur);
            /* ⚠ 每个块必须有**自己的** Tanh 对象: 激活层把 pre/out 缓存在自己身上,
               一个对象被多个块共用 ⇒ 反向时只有最后一个块的缓存是对的 (静默错)。 */
            const Tensor t = m_blocksAct[b]->forward(pre);
            Tensor out = cur.clone();
            const float *tp = t.data();
            float *op = out.data();
            for (int64_t i = 0; i < out.numel(); ++i) { op[i] += tp[i]; }
            m_blockPre.push_back(pre);
            m_blockIn.push_back(cur);
            cur = out;
        }
        m_lastAct = cur;
        /* 4) head (1x1 线性) -> 状态向量 */
        const Tensor h = m_head->forward(cur);
        Tensor out{m_stateDim * N};
        {
            const float *hp = h.data();
            float *op = out.data();
            for (std::size_t t = 0; t < (std::size_t)h.numel(); ++t) { op[t] = hp[t]; }
        }
        m_act1Out = m_a1;
        return was1d ? out.view(Shape{m_stateDim}) : out.view(Shape{N, m_stateDim});
    }

    /* ---------------- 反向 ---------------- */
    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "ConvResNet::backward");
        if (!m_img.valid()) { throw std::logic_error("RL::layers::ConvResNet::backward: 先 forward"); }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        if ((int)dyc.numel() != m_N * m_stateDim) {
            throw std::invalid_argument("RL::layers::ConvResNet::backward: dY 元素数不符");
        }
        const int N = m_N;
        const Tensor dyImg = dyc.view(Shape{N, m_inC, m_rows, m_cols});

        /* 1) head 反向 -> 最后一层 block 的输出梯度 */
        Tensor dCur = m_head->backward(dyImg);

        /* 2) 残差块 (从后往前): dIn = dOut + convᵀ(Tanh'(pre)⊙dOut) */
        for (int b = (int)m_blocksOwned.size() - 1; b >= 0; --b) {
            /* 用**该块自己的** Tanh 缓存（forward 时它缓存的就是这个块的 pre/out） */
            const Tensor dT = m_blocksAct[(std::size_t)b]->backward(dCur);
            const Tensor dFromConv = m_blocksOwned[(std::size_t)b]->backward(dT);
            Tensor dNext = dCur.clone();
            const float *dp = dFromConv.data();
            float *op = dNext.data();
            for (int64_t i = 0; i < dNext.numel(); ++i) { op[i] += dp[i]; }
            dCur = dNext;
        }

        /* 3) conv1 + Tanh */
        const Tensor dT1 = m_act1->backward(dCur);
        const Tensor dImg = m_conv1->backward(dT1);

        /* 4) 图像 -> 状态：只回传前 inC 个平面（坐标平面没有上游梯度）*/
        Tensor dState{m_stateDim * N};
        {
            const float *dp = dImg.data();
            float *op = dState.data();
            const std::size_t plane = (std::size_t)(m_rows * m_cols);
            for (int n = 0; n < N; ++n) {
                for (int c = 0; c < m_inC; ++c) {
                    const float *src = dp + ((std::size_t)n * m_inCh + c) * plane;
                    float *dst = op + ((std::size_t)n * m_inC + c) * plane;
                    for (std::size_t t = 0; t < plane; ++t) { dst[t] = src[t]; }
                }
            }
        }
        return (dY.rank() == 1) ? dState.view(Shape{m_stateDim})
                                : dState.view(Shape{N, m_stateDim});
    }

private:
    void buildParamLists()
    {
        m_params.clear();
        m_grads.clear();
        auto take = [this](iLayer &l) {
            for (Tensor *p : l.params()) { m_params.push_back(p); }
            for (Tensor *g : l.grads()) { m_grads.push_back(g); }
        };
        take(*m_conv1);
        for (auto &b : m_blocksOwned) { take(*b); }
        take(*m_head);
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::ConvResNet: 参数表与梯度表长度不一致");
        }
    }

    int m_stateDim = 0;
    int m_rows = 0, m_cols = 0;
    int m_inC = 0, m_inCh = 0, m_chans = 0, m_blocks = 0;
    bool m_useCoord = true;
    int m_extraCount = 0;
    int m_N = 0;

    ExtraPlaneFn m_extra;
    std::vector<float> m_coord, m_extraBuf;

    std::unique_ptr<Conv2d> m_conv1;
    std::unique_ptr<Tanh> m_act1;
    std::vector<std::unique_ptr<Conv2d>> m_blocksOwned;
    std::vector<std::unique_ptr<Tanh>> m_blocksAct;
    std::vector<Tensor> m_blockPre, m_blockIn;
    std::unique_ptr<Conv2d> m_head;

    Tensor m_img, m_a1, m_act1Out, m_lastAct;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_CONV_RESNET_H
