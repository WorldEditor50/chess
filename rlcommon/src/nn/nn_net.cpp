/*
 * nn_net.cpp - 三种骨干 (MLP / SeqTransformer / MoE) 与公共工具
 *
 * 参数顺序约定(整套手写反向的"宪法"):
 *    forward() 里把所有参数(按 嵌入 -> 每层(块内顺序) -> 最终 norm -> 头)用
 *    appendTo 追加; backward() 里**用同样的顺序**把梯度追加进 grad 向量。
 *    这个"同一份顺序出现在两处"是唯一需要人肉保证的东西, 所以 test_intl_nn 用
 *    数值梯度逐参数对照 (对不上就立刻红)。
 */
#include "nn_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nn_layers.h"

namespace rlcommon { namespace nn {

std::string backboneName(Backbone b)
{
    switch (b) {
    case Backbone::MLP: return "mlp";
    case Backbone::Transformer: return "transformer";
    case Backbone::MoE: return "moe";
    }
    return "?";
}

namespace {

/* =========================================================================
 *  MoE FFN (top-k 路由的专家层)
 * =========================================================================
 *  路由权重在前向时确定(top-k), 反向把它当**常数**(不往 gate 传梯度)。
 *  这是一个刻意的简化: top-k 是一个分段常数函数, 其"梯度"只在切换点非零,
 *  实际训练里几乎处处为 0; 只把梯度给专家, 门控靠"专家的输出把概率拉上去"
 *  间接学习。代价是 gate 学得慢, 收益是反向代码短且不会因为切换点抖动而炸。
 */
struct MoEFFN
{
    std::vector<FeedForward> experts;
    Linear gate;
    int dim = 0;
    int expertsN = 1;
    int topK = 1;

    /* 前向缓存 (反向必须用前向时的路由与专家输出: 参数可能在两步之间被改) */
    Tensor lastInput;                          /* (seq, dim) */
    std::vector<std::vector<int>> lastSel;     /* 每 token 选中的专家 */
    std::vector<std::vector<float>> lastWeight;
    Tensor lastFx;                             /* (seq*expertsN, dim): 每 token 每专家的输出 */
    mutable std::vector<int> routeHistogram;
    /* 每个 token 的门概率 (seq, expertsN): 负载均衡损失的 P_i 与它的梯度都要用 */
    Tensor lastGateProb;
    /* P_i 的 token 平均 (缓存, 免得每次重算) */
    mutable std::vector<float> gateMeanProbs;

    void init(int dim_, int hidden_, int expertsN_, int topK_, Rng &rng)
    {
        dim = dim_;
        expertsN = expertsN_;
        topK = std::max(1, std::min(topK_, expertsN_));
        experts.resize((size_t)expertsN);
        for (auto &e : experts) {
            e.init(dim, hidden_, rng);
        }
        gate.init(dim, expertsN, rng);
        routeHistogram.assign((size_t)expertsN, 0);
    }

    size_t paramCount() const
    {
        size_t n = gate.paramCount();
        for (const auto &e : experts) {
            n += e.paramCount();
        }
        return n;
    }

    void appendTo(std::vector<float> &dst) const
    {
        for (const auto &e : experts) {
            e.appendTo(dst);
        }
        gate.appendTo(dst);
    }

    void readFrom(const float *&src)
    {
        for (auto &e : experts) {
            e.readFrom(src);
        }
        gate.readFrom(src);
    }

    /* 前向: 每个 token 做 top-k 路由, 专家输出按 (token, expert) 全量缓存 */
    Tensor forward(const Tensor &x)
    {
        const size_t seq = x.rows();
        lastInput = x;
        lastFx = Tensor(seq * (size_t)expertsN, (size_t)dim);
        lastSel.assign(seq, {});
        lastWeight.assign(seq, {});
        lastGateProb = Tensor(seq, (size_t)expertsN);
        std::fill(routeHistogram.begin(), routeHistogram.end(), 0);

        /* 逐 token, 逐专家: 先把所有专家输出算出来 (seq*expertsN 次小前向;
         * 小网下这是最省事的写法, 也保证反向不依赖路由顺序) */
        for (size_t t = 0; t < seq; t++) {
            Tensor xr((size_t)dim);
            std::copy(x.data() + t * x.cols(), x.data() + t * x.cols() + dim, xr.data());
            for (int e = 0; e < expertsN; e++) {
                const Tensor fx = experts[(size_t)e].forward(xr);
                std::copy(fx.data(), fx.data() + dim,
                          lastFx.data() + (t * (size_t)expertsN + (size_t)e) * (size_t)dim);
            }
            const Tensor gp = softmax(gate.forward(xr));
            for (int e = 0; e < expertsN; e++) {
                lastGateProb.at(t, (size_t)e) = gp[(size_t)e];
            }
            std::vector<int> idx((size_t)expertsN);
            for (int e = 0; e < expertsN; e++) {
                idx[(size_t)e] = e;
            }
            std::stable_sort(idx.begin(), idx.end(), [&gp](int a, int b) {
                return gp[(size_t)a] > gp[(size_t)b];
            });
            float wsum = 0.0f;
            for (int k = 0; k < topK; k++) {
                wsum += gp[(size_t)idx[(size_t)k]];
            }
            for (int k = 0; k < topK; k++) {
                const int e = idx[(size_t)k];
                const float w = wsum > 0.0f ? gp[(size_t)e] / wsum : 1.0f / (float)topK;
                lastSel[t].push_back(e);
                lastWeight[t].push_back(w);
                routeHistogram[(size_t)e]++;
            }
        }

        Tensor out(seq, (size_t)dim);
        for (size_t t = 0; t < seq; t++) {
            float *oo = out.data() + t * dim;
            for (int k = 0; k < (int)lastSel[t].size(); k++) {
                const int e = lastSel[t][(size_t)k];
                const float w = lastWeight[t][(size_t)k];
                const float *fx =
                    lastFx.data() + (t * (size_t)expertsN + (size_t)e) * (size_t)dim;
                for (int c = 0; c < dim; c++) {
                    oo[c] += w * fx[c];
                }
            }
        }
        return out;
    }

    /* ---- 负载均衡辅助损失 (Switch Transformer) ----
     *   L = E · Σ_i f_i · P_i
     * f_i = 槽位占比 (routeHistogram / (seq*topK)), P_i = 门概率的 token 平均。
     * 完全均匀时 L = 1; 全塌到一个专家时 L → E。所以它既是损失也是**读数**。 */
    float loadBalanceLoss() const
    {
        const size_t seq = lastGateProb.rows();
        if (seq == 0 || lastGateProb.cols() != (size_t)expertsN) {
            return 0.0f;
        }
        const double slots = (double)(seq * (size_t)topK);
        std::vector<double> f((size_t)expertsN, 0.0), p((size_t)expertsN, 0.0);
        for (int e = 0; e < expertsN; e++) {
            f[(size_t)e] = (double)routeHistogram[(size_t)e] / slots;
        }
        for (size_t t = 0; t < seq; t++) {
            for (int e = 0; e < expertsN; e++) {
                p[(size_t)e] += (double)lastGateProb.at(t, (size_t)e);
            }
        }
        double total = 0.0;
        for (int e = 0; e < expertsN; e++) {
            p[(size_t)e] /= (double)seq;
            total += f[(size_t)e] * p[(size_t)e];
        }
        return (float)((double)expertsN * total);
    }

    /* P_i 的独立读数 (调试/测试用) */
    std::vector<float> meanGateProbs() const
    {
        std::vector<float> out((size_t)expertsN, 0.0f);
        const size_t seq = lastGateProb.rows();
        if (seq == 0) {
            return out;
        }
        for (int e = 0; e < expertsN; e++) {
            double acc = 0.0;
            for (size_t t = 0; t < seq; t++) {
                acc += (double)lastGateProb.at(t, (size_t)e);
            }
            out[(size_t)e] = (float)(acc / (double)seq);
        }
        return out;
    }

    /* dL/dθ_gate (θ = gate 的权重/偏置):
     *   dL/dP_i   = E·f_i
     *   dL/dp_ti  = E·f_i / T
     *   p = softmax(z)  =>  dL/dz_tj = p_tj·(E·f_j/T − (E/T)Σ_k p_tk f_k)
     *                              = (E/T)·p_tj·(f_j − Σ_k p_tk f_k)
     * f_i 是路由的离散函数, 反向时当常数 (与 Switch Transformer 一致)。 */
    void loadBalanceGrad(Tensor &gateW, Tensor &gateB) const
    {
        gateW = Tensor((size_t)gate.outDim, (size_t)gate.inDim);
        gateB = Tensor((size_t)gate.outDim);
        const size_t seq = lastGateProb.rows();
        if (seq == 0 || lastGateProb.cols() != (size_t)expertsN) {
            return;
        }
        const double slots = (double)(seq * (size_t)topK);
        const double E = (double)expertsN;
        const double T = (double)seq;
        std::vector<double> f((size_t)expertsN, 0.0);
        for (int e = 0; e < expertsN; e++) {
            f[(size_t)e] = (double)routeHistogram[(size_t)e] / slots;
        }
        for (size_t t = 0; t < seq; t++) {
            double dot = 0.0;
            for (int e = 0; e < expertsN; e++) {
                dot += (double)lastGateProb.at(t, (size_t)e) * f[(size_t)e];
            }
            const double scale = E / T;
            const float *x = lastInput.data() + t * (size_t)dim;
            for (int o = 0; o < expertsN; o++) {
                const double p = (double)lastGateProb.at(t, (size_t)o);
                const double dz = scale * p * (f[(size_t)o] - dot);
                gateB[(size_t)o] += (float)dz;
                float *row = gateW.data() + (size_t)o * (size_t)dim;
                for (int i = 0; i < dim; i++) {
                    row[i] += (float)dz * x[i];
                }
            }
        }
    }

    /* 反向: 按"全部专家"的顺序输出参数梯度 (appendGradTo 依赖这个顺序) */
    Tensor backward(const Tensor &dy, std::vector<Tensor> &expertParamGrads,
                    Tensor &gateW, Tensor &gateB) const
    {
        /* 注意: lastInput 是 (dim) 的 1D 张量, 它的 rows() 是 0 —— 序列长度要
         * 从 lastFx 反推 (lastFx 的行数 = seq * expertsN)。 */
        const size_t seq = lastFx.rows() / (size_t)expertsN;
        if (getenv("INTL_MOE_DBG")) { std::printf("[moe.bwd] seq=%zu fxrows=%zu", seq, (size_t)lastFx.rows()); std::fflush(stdout); }
        const size_t cols = (size_t)dim;
        Tensor dx(seq, cols);

        expertParamGrads.clear();
        for (int e = 0; e < expertsN; e++) {
            for (int p = 0; p < 4; p++) {
                expertParamGrads.push_back(Tensor());
            }
        }

        for (size_t t = 0; t < seq; t++) {
            Tensor dyr((size_t)dim);
            std::copy(dy.data() + t * dy.cols(), dy.data() + t * dy.cols() + dim,
                      dyr.data());
            Tensor xr(1, (size_t)dim);
            std::copy(lastInput.data() + t * dim, lastInput.data() + t * dim + dim,
                      xr.data());
            for (int k = 0; k < (int)lastSel[t].size(); k++) {
                const int e = lastSel[t][(size_t)k];
                const float w = lastWeight[t][(size_t)k];
                const Tensor wdy = scale(dyr, w);
                std::vector<Tensor> params;
                if (getenv("INTL_MOE_DBG")) { std::printf(" exp %d", e); std::fflush(stdout); }
                const Tensor gx = experts[(size_t)e].backward(xr, wdy, params);
                if (getenv("INTL_MOE_DBG")) { std::printf(" params=%zu gx=%zu", params.size(), (size_t)gx.count()); std::fflush(stdout); }
                for (int p = 0; p < 4; p++) {
                    Tensor &acc = expertParamGrads[(size_t)e * 4 + (size_t)p];
                    if (acc.count() != params[(size_t)p].count()) {
                        /* 用 count() 重建形状: 1D 张量的 rows()/cols() 组合会把列数丢掉
                         * (rows()==0 时 Tensor(0, cols) 什么都不分配) */
                        acc = Tensor(params[(size_t)p].count());
                    }
                    acc.addScaled(params[(size_t)p], 1.0f);
                }
                float *dxr = dx.data() + t * cols;
                for (int c = 0; c < dim; c++) {
                    dxr[c] += gx[(size_t)c];
                }
            }
        }
        /* 没被用到的专家: 梯度是零, 但形状必须与参数一致 */
        for (int e = 0; e < expertsN; e++) {
            if (expertParamGrads[(size_t)e * 4].count() != 0) {
                continue;
            }
            const FeedForward &ex = experts[(size_t)e];
            expertParamGrads[(size_t)e * 4 + 0] = Tensor((size_t)ex.fc1.outDim, (size_t)ex.fc1.inDim);
            expertParamGrads[(size_t)e * 4 + 1] = Tensor((size_t)ex.fc1.outDim);
            expertParamGrads[(size_t)e * 4 + 2] = Tensor((size_t)ex.fc2.outDim, (size_t)ex.fc2.inDim);
            expertParamGrads[(size_t)e * 4 + 3] = Tensor((size_t)ex.fc2.outDim);
        }
        /* gate 的梯度: top-k 是分段常数, 这里不往 gate 传梯度 (见 intlchess/docs/agent_design.md) */
        /* --- gate 的梯度 ---
         * out = Σ_k w_k·fx_k, w_k = gp[e_k]/Σgp。严格来说 w 依赖 gate 的 logits:
         *   dw_k/dgp[e_k] = 1/Σ - gp[e_k]/Σ^2,  dw_k/dgp[e_j] = -gp[e_k]/Σ^2
         * 这里把 gp 视为 softmax(gate(x)) 的输入做链式 (top-k 的"选哪些"当作常数)。
         * 省掉这一步的后果是 gate 永远不会学 —— 而 gate 正是 MoE 唯一的路由旋钮。 */
        gateW = Tensor((size_t)expertsN, (size_t)dim);
        gateB = Tensor((size_t)expertsN);
        std::vector<float> gp(expertsN), dgp(expertsN);
        for (size_t t = 0; t < seq; t++) {
            /* 取 gate 在本 token 上的 softmax 概率 (确定性重算) */
            Tensor xr((size_t)dim);
            std::copy(lastInput.data() + t * dim, lastInput.data() + t * dim + dim,
                      xr.data());
            const Tensor gAll = softmax(gate.forward(xr));
            float sumW = 0.0f;
            for (int e = 0; e < expertsN; e++) {
                gp[(size_t)e] = gAll[(size_t)e];
            }
            for (int k = 0; k < (int)lastSel[t].size(); k++) {
                sumW += gp[(size_t)lastSel[t][(size_t)k]];
            }
            if (sumW <= 0.0f) {
                continue;
            }
            /* 对每个专家 e: dL/dgp[e] = Σ_k (dL/dw_k)·(dw_k/dgp[e]) */
            for (int e = 0; e < expertsN; e++) {
                float acc = 0.0f;
                for (int k = 0; k < (int)lastSel[t].size(); k++) {
                    const int ek = lastSel[t][(size_t)k];
                    const float w = lastWeight[t][(size_t)k];
                    const float *fx =
                        lastFx.data() + (t * (size_t)expertsN + (size_t)ek) * (size_t)dim;
                    float dot = 0.0f;
                    /* dL/dw_k = <dy_t, fx_k> ; 用 w 的表达式把 gp 的依赖展开 */
                    for (int c = 0; c < dim; c++) {
                        dot += dy.at(t, (size_t)c) * fx[c];
                    }
                    if (ek == e) {
                        acc += dot * (1.0f / sumW - w / sumW);
                    } else {
                        acc += dot * (-w / sumW);
                    }
                }
                dgp[(size_t)e] = acc;
            }
            /* softmax 反向: dz = gp * (dgp - Σ gp·dgp) */
            float dotSum = 0.0f;
            for (int e = 0; e < expertsN; e++) {
                dotSum += gp[(size_t)e] * dgp[(size_t)e];
            }
            Tensor dz((size_t)expertsN);
            for (int e = 0; e < expertsN; e++) {
                dz[(size_t)e] = gp[(size_t)e] * (dgp[(size_t)e] - dotSum);
            }
            /* gate 的反向累积 (W, b) 与对 x 的贡献 */
            Tensor gwx((size_t)expertsN, (size_t)dim), gbx((size_t)expertsN);
            const Tensor gateDx = gate.backward(xr, dz, gwx, gbx);
            if (gateW.count() != gwx.count()) {
                gateW = gwx;
                gateB = gbx;
            } else {
                gateW.addScaled(gwx, 1.0f);
                gateB.addScaled(gbx, 1.0f);
            }
            float *dxr = dx.data() + t * dim;
            for (int c = 0; c < dim; c++) {
                dxr[c] += gateDx[(size_t)c];
            }
        }
        return dx;
    }
};
/* =========================================================================
 *  Transformer 层:  pre-norm 残差
 *     x -> LN1 -> MHA -> +x -> LN2 -> FFN -> +x
 * ========================================================================= */
struct TransformerBlock
{
    LayerNorm norm1, norm2;
    MultiHeadAttention attn;
    FeedForward ffn;

    Tensor xIn, ln1, attnOut, xMid, ln2, ffnOut;

    void init(const NetConfig &cfg, Rng &rng)
    {
        norm1.init(cfg.dim, rng);
        attn.init(cfg.dim, cfg.heads, rng);
        norm2.init(cfg.dim, rng);
        ffn.init(cfg.dim, cfg.ffnHidden, rng);
    }

    Tensor forward(const Tensor &x)
    {
        xIn = x;
        ln1 = norm1.forward(x);
        attnOut = attn.forward(ln1);
        xMid = add(x, attnOut);
        ln2 = norm2.forward(xMid);
        ffnOut = ffn.forward(ln2);
        return add(xMid, ffnOut);
    }

    Tensor backward(const Tensor &dy, std::vector<Tensor> &outParams) const
    {
        std::vector<Tensor> ffnG;
        const Tensor dLn2 = ffn.backward(ln2, dy, ffnG);
        Tensor dNorm2W((size_t)norm2.dim), dNorm2B((size_t)norm2.dim);
        const Tensor dMidIn = norm2.backward(xMid, dLn2, dNorm2W, dNorm2B);
        Tensor dMid = dy;
        dMid.addScaled(dMidIn, 1.0f);

        std::vector<Tensor> attnG;
        const Tensor dLn1 = attn.backward(ln1, dMid, attnG);
        Tensor dNorm1W((size_t)norm1.dim), dNorm1B((size_t)norm1.dim);
        const Tensor dX = norm1.backward(xIn, dLn1, dNorm1W, dNorm1B);
        Tensor dx = dMid;
        dx.addScaled(dX, 1.0f);

        outParams.clear();
        outParams.push_back(dNorm1W);
        outParams.push_back(dNorm1B);
        for (const Tensor &t : attnG) {
            outParams.push_back(t);
        }
        outParams.push_back(dNorm2W);
        outParams.push_back(dNorm2B);
        for (const Tensor &t : ffnG) {
            outParams.push_back(t);
        }
        return dx;
    }

    size_t paramCount() const
    {
        return norm1.paramCount() + attn.paramCount() + norm2.paramCount() +
               ffn.paramCount();
    }
    void appendTo(std::vector<float> &dst) const
    {
        norm1.appendTo(dst);
        attn.appendTo(dst);
        norm2.appendTo(dst);
        ffn.appendTo(dst);
    }
    void appendGradTo(std::vector<float> &dst, const std::vector<Tensor> &p) const
    {
        LayerNorm::appendGradTo(dst, p[0], p[1]);
        MultiHeadAttention::appendGradTo(dst, { p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9] });
        LayerNorm::appendGradTo(dst, p[10], p[11]);
        FeedForward::appendGradTo(dst, { p[12], p[13], p[14], p[15] });
    }
    void readFrom(const float *&src)
    {
        norm1.readFrom(src);
        attn.readFrom(src);
        norm2.readFrom(src);
        ffn.readFrom(src);
    }
};

/* MoE 版 Transformer 层 */
struct MoEBlock
{
    LayerNorm norm1, norm2;
    MultiHeadAttention attn;
    MoEFFN ffn;

    Tensor xIn, ln1, attnOut, xMid, ln2, ffnOut;

    void init(const NetConfig &cfg, Rng &rng)
    {
        norm1.init(cfg.dim, rng);
        attn.init(cfg.dim, cfg.heads, rng);
        norm2.init(cfg.dim, rng);
        ffn.init(cfg.dim, cfg.ffnHidden, cfg.experts, cfg.topK, rng);
    }

    Tensor forward(const Tensor &x)
    {
        xIn = x;
        ln1 = norm1.forward(x);
        attnOut = attn.forward(ln1);
        xMid = add(x, attnOut);
        ln2 = norm2.forward(xMid);
        ffnOut = ffn.forward(ln2);
        return add(xMid, ffnOut);
    }

    Tensor backward(const Tensor &dy, std::vector<Tensor> &outParams) const
    {
        if (getenv("INTL_MOE_DBG")) { std::printf("[moe.blk] bwd start dy rows=%zu", dy.rows()); std::fflush(stdout); }
        std::vector<Tensor> expertG;
        Tensor gateW, gateB;
        const Tensor dLn2 = ffn.backward(dy, expertG, gateW, gateB);
        Tensor dNorm2W((size_t)norm2.dim), dNorm2B((size_t)norm2.dim);
        const Tensor dMidIn = norm2.backward(xMid, dLn2, dNorm2W, dNorm2B);
        Tensor dMid = dy;
        dMid.addScaled(dMidIn, 1.0f);

        std::vector<Tensor> attnG;
        const Tensor dLn1 = attn.backward(ln1, dMid, attnG);
        Tensor dNorm1W((size_t)norm1.dim), dNorm1B((size_t)norm1.dim);
        const Tensor dX = norm1.backward(xIn, dLn1, dNorm1W, dNorm1B);
        Tensor dx = dMid;
        dx.addScaled(dX, 1.0f);

        outParams.clear();
        outParams.push_back(dNorm1W);
        outParams.push_back(dNorm1B);
        for (const Tensor &t : attnG) {
            outParams.push_back(t);
        }
        outParams.push_back(dNorm2W);
        outParams.push_back(dNorm2B);
        for (const Tensor &t : expertG) {
            outParams.push_back(t);
        }
        outParams.push_back(gateW);
        outParams.push_back(gateB);
        return dx;
    }

    size_t paramCount() const
    {
        return norm1.paramCount() + attn.paramCount() + norm2.paramCount() +
               ffn.paramCount();
    }
    void appendTo(std::vector<float> &dst) const
    {
        norm1.appendTo(dst);
        attn.appendTo(dst);
        norm2.appendTo(dst);
        ffn.appendTo(dst);
    }
    void appendGradTo(std::vector<float> &dst, const std::vector<Tensor> &p) const
    {
        LayerNorm::appendGradTo(dst, p[0], p[1]);
        MultiHeadAttention::appendGradTo(dst, { p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9] });
        LayerNorm::appendGradTo(dst, p[10], p[11]);
        /* 每个专家 4 个梯度 (w1,b1,w2,b2), 之后是 gate。形如 p.size() == 12 + 4*N + 2 */
        for (int e = 0; e < ffn.expertsN; e++) {
            const size_t base = 12 + (size_t)e * 4;
            const FeedForward &ex = ffn.experts[(size_t)e];
            Tensor gw1, gb1, gw2, gb2;
            const bool have = (base + 3 < p.size()) && p[base].count() != 0;
            if (have) {
                gw1 = p[base];
                gb1 = p[base + 1];
                gw2 = p[base + 2];
                gb2 = p[base + 3];
            } else {
                gw1 = Tensor((size_t)ex.fc1.outDim, (size_t)ex.fc1.inDim);
                gb1 = Tensor((size_t)ex.fc1.outDim);
                gw2 = Tensor((size_t)ex.fc2.outDim, (size_t)ex.fc2.inDim);
                gb2 = Tensor((size_t)ex.fc2.outDim);
            }
            FeedForward::appendGradTo(dst, { gw1, gb1, gw2, gb2 });
        }
        const size_t gateBase = 12 + (size_t)ffn.expertsN * 4;
        if (gateBase + 1 < p.size() && p[gateBase].count() != 0) {
            Linear::appendGradTo(dst, p[gateBase], p[gateBase + 1]);
        } else {
            Linear::appendGradTo(dst, Tensor((size_t)ffn.expertsN, (size_t)ffn.dim),
                                 Tensor((size_t)ffn.expertsN));
        }
    }
    void readFrom(const float *&src)
    {
        norm1.readFrom(src);
        attn.readFrom(src);
        norm2.readFrom(src);
        ffn.readFrom(src);
    }
};

} // namespace

/* GELU 的导数: Phi(z) + z*phi(z)。MLP 用 GELU 而不是 ReLU: ReLU 在 0 处不可导,
 * 数值梯度(中心差分)在恰好跨过拐点的参数上会给出约一半的真值, 梯度检验会变成随机红绿。 */
static inline float geluDeriv(float z)
{
    const float phi = 0.5f * (1.0f + std::erf(z * 0.70710678f));
    const float pdf = 0.3989422804014327f * std::exp(-0.5f * z * z);
    return phi + z * pdf;
}

/* =========================================================================
 *  MLP 骨干
 * ========================================================================= */
class MLPNet : public INet
{
public:
    MLPNet(const NetConfig &cfg, Rng &rng) : m_cfg(cfg)
    {
        const int in = cfg.stateDim + cfg.auxDim;
        m_l1.init(in, cfg.hidden, rng);
        m_l2.init(cfg.hidden, cfg.hidden, rng);
        m_policy.init(cfg.hidden, cfg.actionDim, rng, 0.1f);
        m_value.init(cfg.hidden, 1, rng);
        if (cfg.usePromoHead) {
            m_promo.init(cfg.hidden, 4, rng);
        }
        m_params.clear();
        m_l1.appendTo(m_params);
        m_l2.appendTo(m_params);
        m_policy.appendTo(m_params);
        m_value.appendTo(m_params);
        if (cfg.usePromoHead) {
            m_promo.appendTo(m_params);
        }
        m_grad.assign(m_params.size(), 0.0f);
    }

    NetOut forward(const float *feat, const float *aux) override
    {
        /* 训练循环: backward -> 优化器改扁平参数 -> 下一次 forward。
         * 所以这里先确认层里的张量与扁平参数一致(非脏时是空操作)。 */
        if (m_dirty) {
            syncLayersFromFlat();
        }
        m_in = Tensor((size_t)(m_cfg.stateDim + m_cfg.auxDim));
        std::copy(feat, feat + m_cfg.stateDim, m_in.data());
        if (m_cfg.auxDim > 0 && aux != nullptr) {
            std::copy(aux, aux + m_cfg.auxDim, m_in.data() + m_cfg.stateDim);
        }

        m_h1Pre = m_l1.forward(m_in);
        m_h1 = m_h1Pre;
        for (size_t i = 0; i < m_h1.count(); i++) {
            m_h1.data()[i] = gelu(m_h1.data()[i]);
        }
        m_h2Pre = m_l2.forward(m_h1);
        m_h2 = m_h2Pre;
        for (size_t i = 0; i < m_h2.count(); i++) {
            m_h2.data()[i] = gelu(m_h2.data()[i]);
        }
        NetOut out;
        out.policy = m_policy.forward(m_h2);
        m_valueRaw = m_value.forward(m_h2);
        out.value = std::tanh(m_valueRaw[0]);
        if (m_cfg.usePromoHead) {
            out.promo = m_promo.forward(m_h2);
        }
        return out;
    }

    void backward(const float *dlogits, float dvalue, const float *dpromo) override
    {
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] start"); std::fflush(stdout); }
        Tensor dPolicy((size_t)m_cfg.actionDim);
        std::copy(dlogits, dlogits + m_cfg.actionDim, dPolicy.data());

        Tensor dValue((size_t)1);
        dValue[0] = dvalue * (1.0f - std::tanh(m_valueRaw[0]) * std::tanh(m_valueRaw[0]));

        Tensor dWp((size_t)m_cfg.actionDim, (size_t)m_cfg.hidden);
        Tensor dBp((size_t)m_cfg.actionDim);
        const Tensor dH2p = m_policy.backward(m_h2, dPolicy, dWp, dBp);

        Tensor dWv((size_t)1, (size_t)m_cfg.hidden);
        Tensor dBv((size_t)1);
        const Tensor dH2v = m_value.backward(m_h2, dValue, dWv, dBv);

        Tensor dH2 = dH2p;
        dH2.addScaled(dH2v, 1.0f);

        /* 促销头 Pr4: dpromo == nullptr 表示"本步该头不参与损失"。但扁平梯度
         * **永远**要按参数布局给出 Pr4 的全零梯度 —— 否则少追加 4*(hidden+1)
         * 个元素, g.size() != m_grad.size() 会抛异常。通用训练器 (rlcommon)
         * 只优化 P/V, 走的正是这条 dpromo == nullptr 的路。 */
        Tensor dWpr, dBpr;
        if (m_cfg.usePromoHead) {
            dWpr = Tensor((size_t)m_promo.outDim, (size_t)m_promo.inDim);
            dBpr = Tensor((size_t)m_promo.outDim);
            if (dpromo != nullptr) {
                Tensor dPromo((size_t)m_promo.outDim);
                std::copy(dpromo, dpromo + m_promo.outDim, dPromo.data());
                const Tensor dH2pr = m_promo.backward(m_h2, dPromo, dWpr, dBpr);
                dH2.addScaled(dH2pr, 1.0f);
            }
        }

        Tensor dH2Pre = dH2;
        for (size_t i = 0; i < dH2Pre.count(); i++) {
            dH2Pre.data()[i] *= geluDeriv(m_h2Pre.data()[i]);
        }
        Tensor dW2((size_t)m_cfg.hidden, (size_t)m_cfg.hidden), dB2((size_t)m_cfg.hidden);
        const Tensor dH1 = m_l2.backward(m_h1, dH2Pre, dW2, dB2);
        Tensor dH1Pre = dH1;
        for (size_t i = 0; i < dH1Pre.count(); i++) {
            dH1Pre.data()[i] *= geluDeriv(m_h1Pre.data()[i]);
        }
        Tensor dW1((size_t)m_cfg.hidden, (size_t)(m_cfg.stateDim + m_cfg.auxDim));
        Tensor dB1((size_t)m_cfg.hidden);
        m_l1.backward(m_in, dH1Pre, dW1, dB1);

        /* 梯度顺序 = forward 里 appendTo 的顺序 */
        std::vector<float> g;
        g.reserve(m_params.size());
        Linear::appendGradTo(g, dW1, dB1);
        Linear::appendGradTo(g, dW2, dB2);
        Linear::appendGradTo(g, dWp, dBp);
        Linear::appendGradTo(g, dWv, dBv);
        if (m_cfg.usePromoHead) {
            Linear::appendGradTo(g, dWpr, dBpr);
        }
        if (g.size() != m_grad.size()) {
            throw std::runtime_error("MLPNet::backward 梯度长度不一致");
        }
        /* 累加而不是覆盖: 一个 batch 里每个样本各调一次 backward, 优化器只在
         * 整批结束时走一步。覆盖语义下"批"等于"最后一条样本" (旧实现就是这样,
         * 白丢了 63/64 的梯度)。清零交给 zeroGrad()。 */
        for (size_t i = 0; i < g.size(); i++) {
            m_grad[i] += g[i];
        }
        m_dirty = true;
    }

    float *parameters() override { return m_params.data(); }
    float *parametersMutable() const override { return const_cast<std::vector<float> &>(m_params).data(); }
    const float *parameters() const override { return m_params.data(); }
    /* load() 之后把扁平参数拆回各层 (见 INet::syncLayersFromFlat) */
    void syncLayersFromFlat() override
    {
        const float *src = m_params.data();
        m_l1.readFrom(src);
        m_l2.readFrom(src);
        m_policy.readFrom(src);
        m_value.readFrom(src);
        if (m_cfg.usePromoHead) {
            m_promo.readFrom(src);
        }
        /* 这里**不清梯度**: forward() 在 dirty 时会调本函数, 而批内多样本的
         * 梯度是累加的 —— 顺手清零等于每个样本 forward 一次就把前面样本的
         * 梯度抹掉。清零只由 zeroGrad() 负责。 */
        m_dirty = false;
    }
    float *grad() override { return m_grad.data(); }
    size_t paramCount() const override { return m_params.size(); }
    void zeroGrad() override { std::fill(m_grad.begin(), m_grad.end(), 0.0f); }
    Backbone backbone() const override { return Backbone::MLP; }
    const NetConfig &config() const override { return m_cfg; }
    std::string describe() const override
    {
        std::ostringstream oss;
        oss << "MLP(" << m_cfg.stateDim + m_cfg.auxDim << "-" << m_cfg.hidden << "-"
            << m_cfg.hidden << " | P" << m_cfg.actionDim << " V1"
            << (m_cfg.usePromoHead ? " Pr4" : "") << ") params=" << paramCount();
        return oss.str();
    }

private:
    NetConfig m_cfg;
    Linear m_l1, m_l2, m_policy, m_value, m_promo;
    std::vector<float> m_params, m_grad;
    bool m_dirty = false;
    Tensor m_in, m_h1Pre, m_h1, m_h2Pre, m_h2, m_valueRaw;
};

/* =========================================================================
 *  Sequence Transformer 骨干
 * =========================================================================
 *  64 个方格当 token, 每个 token 的输入是"该格 13 个棋子/过路兵平面" +
 *  可学习的位置嵌入 (1280 平面的全局量不进 token, 进 CLS token 的初始化)。
 *  CLS 的输出 -> 策略头/价值头。
 */
template <bool kMoE>
class TransformerNet : public INet
{
public:
    TransformerNet(const NetConfig &cfg, Rng &rng) : m_cfg(cfg)
    {
        m_embTok = Tensor((size_t)m_cfg.dim, (size_t)kTokFeat);
        initXavier(m_embTok, kTokFeat, m_cfg.dim, rng);
        m_posEmb = Tensor((size_t)m_cfg.boardSquares, (size_t)m_cfg.dim);
        initNormal(m_posEmb, 0.02f, rng);
        /* CLS token: 从 aux 标量投影 (dim x auxDim) */
        m_embCls = Tensor((size_t)m_cfg.dim, (size_t)m_cfg.auxDim);
        initXavier(m_embCls, m_cfg.auxDim, m_cfg.dim, rng);

        m_blocks.resize((size_t)std::max(1, m_cfg.layers));
        for (auto &b : m_blocks) {
            if (kMoE) {
                MoEBlock *mb = new MoEBlock();
                mb->init(m_cfg, rng);
                b.moe = mb;
            } else {
                TransformerBlock *tb = new TransformerBlock();
                tb->init(m_cfg, rng);
                b.tf = tb;
            }
        }
        m_finalNorm.init(m_cfg.dim, rng);
        m_policy.init(m_cfg.dim, m_cfg.actionDim, rng, 0.1f);
        m_value.init(m_cfg.dim, 1, rng);
        if (m_cfg.usePromoHead) {
            m_promo.init(m_cfg.dim, 4, rng);
        }
        rebuildParams();
    }

    ~TransformerNet() override
    {
        for (auto &b : m_blocks) {
            delete b.tf;
            delete b.moe;
        }
    }

    NetOut forward(const float *feat, const float *aux) override
    {
        /* 把 feat (1280) 按 "token x plane" 拆开: feat[p*64 + cell]
         * 反向要用同一份值算 d(embTok), 所以顺手留一份。 */
        Tensor tok((size_t)m_cfg.boardSquares, (size_t)kTokFeat);
        for (int cell = 0; cell < m_cfg.boardSquares; cell++) {
            for (int p = 0; p < kTokFeat; p++) {
                tok.at((size_t)cell, (size_t)p) = feat[(size_t)p * m_cfg.boardSquares + (size_t)cell];
            }
        }
        m_lastTokFeat = tok;
        /* aux == nullptr 是**合法输入**: 共用层的约定是"辅助特征可以缺省, 缺省即全 0"
         * (通用的 NetEvaluator 就是这么调的)。这里原来无条件 std::copy(aux, aux+n),
         * 于是 Transformer/MoE 骨干在 nullptr 上直接访问越界 —— MLP 分支当时补了
         * 判空, 这两个分支漏了, 结果是"transformer 训练一跑就 0xC0000005"。
         * 现在三个分支口径一致: 先建全 0 的 aux 张量, 非空才覆盖。 */
        Tensor auxT((size_t)m_cfg.auxDim);
        if (aux != nullptr && m_cfg.auxDim > 0) {
            std::copy(aux, aux + m_cfg.auxDim, auxT.data());
        }
        m_lastAux.assign(auxT.data(), auxT.data() + auxT.count());
        /* token 嵌入 + 位置 */
        Tensor t = matMul(tok, transpose(m_embTok));   /* (64, dim) */
        t = add(t, m_posEmb);
        /* CLS token: aux 投影 -> (1, dim) */
        Tensor cls = matVec(m_embCls, auxT);           /* (dim) */
        Tensor x((size_t)m_cfg.boardSquares + 1, (size_t)m_cfg.dim);
        for (size_t r = 0; r < t.rows(); r++) {
            std::copy(t.data() + r * t.cols(), t.data() + (r + 1) * t.cols(),
                      x.data() + r * x.cols());
        }
        std::copy(cls.data(), cls.data() + m_cfg.dim, x.data() + t.rows() * x.cols());

        m_x = x;
        for (size_t bi = 0; bi < m_blocks.size(); bi++) {
            if (getenv("INTL_MOE_DBG")) { std::printf("[tf] block %zu start", bi); std::fflush(stdout); }
            x = kMoE ? m_blocks[bi].moe->forward(x) : m_blocks[bi].tf->forward(x);
            if (getenv("INTL_MOE_DBG")) { std::printf(" done rows=%zu", x.rows()); std::fflush(stdout); }
        }
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf] blocks done\n"); std::fflush(stdout); }
        m_preFinal = x;
        const Tensor xf = m_finalNorm.forward(x);   /* (65, dim) */

        /* pool: CLS 行 */
        Tensor pooled((size_t)m_cfg.dim);
        const size_t clsRow = (size_t)m_cfg.boardSquares;
        std::copy(xf.data() + clsRow * xf.cols(), xf.data() + clsRow * xf.cols() + m_cfg.dim,
                  pooled.data());

        NetOut out;
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf] pooled rows=%zu cols=%zu\n", pooled.rows(), pooled.cols()); std::fflush(stdout); }
        out.policy = m_policy.forward(pooled);
        m_valueRaw = m_value.forward(pooled);
        out.value = std::tanh(m_valueRaw[0]);
        if (m_cfg.usePromoHead) {
            out.promo = m_promo.forward(pooled);
        }
        m_pooled = pooled;
        return out;
    }

    void backward(const float *dlogits, float dvalue, const float *dpromo) override
    {
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] start"); std::fflush(stdout); }
        Tensor dPolicy((size_t)m_cfg.actionDim);
        std::copy(dlogits, dlogits + m_cfg.actionDim, dPolicy.data());
        Tensor dValue((size_t)1);
        dValue[0] = dvalue * (1.0f - std::tanh(m_valueRaw[0]) * std::tanh(m_valueRaw[0]));

        Tensor dWp((size_t)m_cfg.actionDim, (size_t)m_cfg.dim), dBp((size_t)m_cfg.actionDim);
        const Tensor dPoolP = m_policy.backward(m_pooled, dPolicy, dWp, dBp);
        Tensor dWv((size_t)1, (size_t)m_cfg.dim), dBv((size_t)1);
        const Tensor dPoolV = m_value.backward(m_pooled, dValue, dWv, dBv);
        Tensor dPool = dPoolP;
        dPool.addScaled(dPoolV, 1.0f);

        Tensor dWpr, dBpr;
        if (m_cfg.usePromoHead) {
            dWpr = Tensor((size_t)m_promo.outDim, (size_t)m_promo.inDim);
            dBpr = Tensor((size_t)m_promo.outDim);
            if (dpromo != nullptr) {
                Tensor dPromo((size_t)m_promo.outDim);
                std::copy(dpromo, dpromo + m_promo.outDim, dPromo.data());
                const Tensor dPoolPr = m_promo.backward(m_pooled, dPromo, dWpr, dBpr);
                dPool.addScaled(dPoolPr, 1.0f);
            }
        }

        /* 把 dPool 放回 (65, dim) 的 CLS 行 */
        const size_t seq = (size_t)m_cfg.boardSquares + 1;
        Tensor dXf(seq, (size_t)m_cfg.dim);
        const size_t clsRow = (size_t)m_cfg.boardSquares;
        std::copy(dPool.data(), dPool.data() + m_cfg.dim, dXf.data() + clsRow * dXf.cols());

        /* 最终 norm */
        Tensor dNormW((size_t)m_cfg.dim), dNormB((size_t)m_cfg.dim);
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] finalNorm in rows=%zu", m_preFinal.rows()); std::fflush(stdout); }
        Tensor dX = m_finalNorm.backward(m_preFinal, dXf, dNormW, dNormB);
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] finalNorm out rows=%zu cols=%zu", dX.rows(), dX.cols()); std::fflush(stdout); }

        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] blocks=%zu before loop", m_blocks.size()); std::fflush(stdout); }
        /* 逐层反向 (顺序: 最后一层 -> 第一层), 每层参数梯度按层序存 */
        if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] dX rows=%zu cols=%zu\n", dX.rows(), dX.cols()); std::fflush(stdout); }
        std::vector<std::vector<Tensor>> blockGrads(m_blocks.size());
        for (int i = (int)m_blocks.size() - 1; i >= 0; i--) {
            if (getenv("INTL_MOE_DBG")) { std::printf("[tf.bwd] block %d call", i); std::fflush(stdout); }
            dX = kMoE ? m_blocks[(size_t)i].moe->backward(dX, blockGrads[(size_t)i])
                      : m_blocks[(size_t)i].tf->backward(dX, blockGrads[(size_t)i]);
            if (getenv("INTL_MOE_DBG")) { std::printf(" ret rows=%zu", dX.rows()); std::fflush(stdout); }
        }

        /* 嵌入的梯度: d(t) = dX 的前 64 行; d(cls) = 最后一行 */
        Tensor dT((size_t)m_cfg.boardSquares, (size_t)m_cfg.dim);
        std::copy(dX.data(), dX.data() + (size_t)m_cfg.boardSquares * dX.cols(), dT.data());
        Tensor dCls((size_t)m_cfg.dim);
        std::copy(dX.data() + clsRow * dX.cols(), dX.data() + clsRow * dX.cols() + m_cfg.dim,
                  dCls.data());

        /* 重建输入 token (前向的) 以算 d(embTok)/d(pos) */
        Tensor dEmbTok((size_t)m_cfg.dim, (size_t)kTokFeat);
        for (size_t r = 0; r < dT.rows(); r++) {
            for (int c = 0; c < m_cfg.dim; c++) {
                const float g = dT.at(r, (size_t)c);
                if (g == 0.0f) {
                    continue;
                }
                for (int p = 0; p < kTokFeat; p++) {
                    dEmbTok.at((size_t)c, (size_t)p) +=
                        g * m_lastTokFeat.at(r, (size_t)p);
                }
            }
        }
        Tensor dPos = dT;
        Tensor dEmbCls((size_t)m_cfg.dim, (size_t)m_cfg.auxDim);
        for (int c = 0; c < m_cfg.dim; c++) {
            for (int a = 0; a < m_cfg.auxDim; a++) {
                dEmbCls.at((size_t)c, (size_t)a) += dCls[(size_t)c] * m_lastAux[(size_t)a];
            }
        }

        /* 组装扁平梯度 (顺序 = forward 的 appendTo 顺序: tok, pos, cls, 块..., norm, P, V, Pr) */
        std::vector<float> g;
        g.reserve(m_params.size());
        g.insert(g.end(), dEmbTok.data(), dEmbTok.data() + dEmbTok.count());
        g.insert(g.end(), dPos.data(), dPos.data() + dPos.count());
        g.insert(g.end(), dEmbCls.data(), dEmbCls.data() + dEmbCls.count());
        for (size_t i = 0; i < m_blocks.size(); i++) {
            const std::vector<Tensor> &bg = blockGrads[i];
            if (kMoE) {
                m_blocks[i].moe->appendGradTo(g, bg);
            } else {
                m_blocks[i].tf->appendGradTo(g, bg);
            }
        }
        LayerNorm::appendGradTo(g, dNormW, dNormB);
        Linear::appendGradTo(g, dWp, dBp);
        Linear::appendGradTo(g, dWv, dBv);
        if (m_cfg.usePromoHead) {
            Linear::appendGradTo(g, dWpr, dBpr);
        }
        if (g.size() != m_grad.size()) {
            throw std::runtime_error("TransformerNet::backward 梯度长度不一致 (" +
                                     std::to_string(g.size()) + " vs " +
                                     std::to_string(m_grad.size()) + ")");
        }
        /* 累加 (见 MLPNet::backward 的注释): 批内多样本梯度必须叠加 */
        for (size_t i = 0; i < g.size(); i++) {
            m_grad[i] += g[i];
        }
        m_dirty = true;
    }

    float *parameters() override { return m_params.data(); }
    float *parametersMutable() const override { return const_cast<std::vector<float> &>(m_params).data(); }
    const float *parameters() const override { return m_params.data(); }
    void syncLayersFromFlat() override
    {
        const float *src = m_params.data();
        std::memcpy(m_embTok.data(), src, sizeof(float) * m_embTok.count());
        src += m_embTok.count();
        std::memcpy(m_posEmb.data(), src, sizeof(float) * m_posEmb.count());
        src += m_posEmb.count();
        std::memcpy(m_embCls.data(), src, sizeof(float) * m_embCls.count());
        src += m_embCls.count();
        for (auto &b : m_blocks) {
            if (kMoE) {
                b.moe->readFrom(src);
            } else {
                b.tf->readFrom(src);
            }
        }
        m_finalNorm.readFrom(src);
        m_policy.readFrom(src);
        m_value.readFrom(src);
        if (m_cfg.usePromoHead) {
            m_promo.readFrom(src);
        }
        /* 不清梯度 (原因见 MLPNet::syncLayersFromFlat) */
        m_dirty = false;
    }
    float *grad() override { return m_grad.data(); }
    size_t paramCount() const override { return m_params.size(); }
    void zeroGrad() override { std::fill(m_grad.begin(), m_grad.end(), 0.0f); }
    Backbone backbone() const override { return kMoE ? Backbone::MoE : Backbone::Transformer; }
    const NetConfig &config() const override { return m_cfg; }
    std::vector<int> lastRoutingHistogram() const override
    {
        if (!kMoE || m_blocks.empty()) {
            return {};
        }
        return m_blocks[0].moe->ffn.routeHistogram;
    }
    /* MoE 负载均衡: 各层求和 (每层一个 MoE FFN, 每层都要推平) */
    float moeAuxLoss() const override
    {
        if (!kMoE) {
            return 0.0f;
        }
        float total = 0.0f;
        for (const auto &b : m_blocks) {
            if (b.moe) {
                total += b.moe->ffn.loadBalanceLoss();
            }
        }
        return total;
    }
    std::vector<float> lastGateMeanProbs() const override
    {
        if (!kMoE || m_blocks.empty()) {
            return {};
        }
        return m_blocks[0].moe->ffn.meanGateProbs();
    }
    /* 把 dL/dθ_moe 累加进扁平梯度。必须按参数布局走: 只有 gate 的权重/偏置非零,
     * 其余全零 —— 因为 m_params 的顺序是 [embTok, pos, cls, 各块..., norm, P, V, Pr],
     * 每块内部又是 [专家0..N, gate] (见 MoEFFN::appendTo)。 */
    void backwardMoeAux(float weight) override
    {
        if (!kMoE || weight == 0.0f || m_grad.size() != m_params.size()) {
            return;
        }
        size_t off = m_embTok.count() + m_posEmb.count() + m_embCls.count();
        for (auto &b : m_blocks) {
            if (b.moe) {
                MoEFFN &moe = b.moe->ffn;
                /* 一定要用**块**的 paramCount (norm1+attn+norm2+ffn) 来定位:
                 * ffn 是块的最后一段, 所以 gate 的绝对偏移 = 块起点 + (块参数数 − gate 参数数)。
                 * 第一版误用了 ffn.paramCount(), 于是梯度落到了专家权重的尾巴上
                 * (实测区间 [3472..3539] 而不是 [4624..4691]) —— 训练时"损失不变、
                 * 路由不变", 表面完全看不出来。test_rlcommon_alg 的"只扰动梯度非零位置"
                 * 那条自检就是专门抓这个的。 */
                const size_t blockParams = b.moe->paramCount();
                const size_t gateParams = moe.gate.paramCount();
                const size_t gateOff = off + (blockParams - gateParams);
                Tensor dW, dB;
                moe.loadBalanceGrad(dW, dB);
                size_t k = gateOff;
                for (size_t i = 0; i < dW.count() && k < m_grad.size(); i++, k++) {
                    m_grad[k] += weight * dW.data()[i];
                }
                for (size_t i = 0; i < dB.count() && k < m_grad.size(); i++, k++) {
                    m_grad[k] += weight * dB.data()[i];
                }
                off += blockParams;
            } else if (b.tf) {
                off += b.tf->paramCount();
            }
        }
    }
    std::string describe() const override
    {
        std::ostringstream oss;
        oss << (kMoE ? "MoE" : "Transformer") << "(d=" << m_cfg.dim << ", L="
            << m_cfg.layers << ", h=" << m_cfg.heads;
        if (kMoE) {
            oss << ", experts=" << m_cfg.experts << "/top" << m_cfg.topK;
        }
        oss << " | P" << m_cfg.actionDim << " V1) params=" << paramCount();
        return oss.str();
    }

private:
    static constexpr int kTokFeat = 13;   /* 12 棋子 + 过路兵 */

    void rebuildParams()
    {
        m_params.clear();
        /* 嵌入三个张量: 直接按 data 追加 (它们不是"层", 没有 appendTo) */
        m_params.insert(m_params.end(), m_embTok.data(), m_embTok.data() + m_embTok.count());
        m_params.insert(m_params.end(), m_posEmb.data(), m_posEmb.data() + m_posEmb.count());
        m_params.insert(m_params.end(), m_embCls.data(), m_embCls.data() + m_embCls.count());
        for (auto &b : m_blocks) {
            if (kMoE) {
                b.moe->appendTo(m_params);
            } else {
                b.tf->appendTo(m_params);
            }
        }
        m_finalNorm.appendTo(m_params);
        m_policy.appendTo(m_params);
        m_value.appendTo(m_params);
        if (m_cfg.usePromoHead) {
            m_promo.appendTo(m_params);
        }
        m_grad.assign(m_params.size(), 0.0f);
    }

    NetConfig m_cfg;
    struct BlockSlot
    {
        TransformerBlock *tf = nullptr;
        MoEBlock *moe = nullptr;
    };
    std::vector<BlockSlot> m_blocks;
    Tensor m_embTok, m_posEmb, m_embCls;
    LayerNorm m_finalNorm;
    Linear m_policy, m_value, m_promo;
    std::vector<float> m_params, m_grad;
    bool m_dirty = false;

    Tensor m_x, m_preFinal, m_pooled, m_valueRaw;
    Tensor m_lastTokFeat;
    std::vector<float> m_lastAux;
};

/* =========================================================================
 *  工厂 / 持久化 / 工具
 * ========================================================================= */

std::unique_ptr<INet> makeNet(const NetConfig &cfg, Rng &rng)
{
    switch (cfg.backbone) {
    case Backbone::MLP:
        return std::unique_ptr<INet>(new MLPNet(cfg, rng));
    case Backbone::Transformer:
        return std::unique_ptr<INet>(new TransformerNet<false>(cfg, rng));
    case Backbone::MoE:
        return std::unique_ptr<INet>(new TransformerNet<true>(cfg, rng));
    }
    return nullptr;
}

bool maskedSoftmax(const Tensor &logits, const std::vector<float> &mask,
                   std::vector<float> &out)
{
    const size_t n = std::min(logits.count(), mask.size());
    out.assign(n, 0.0f);
    float best = -1e30f;
    bool any = false;
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f) {
            any = true;
            best = std::max(best, logits[i]);
        }
    }
    if (!any) {
        return false;
    }
    double denom = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f) {
            out[i] = std::exp(logits[i] - best);
            denom += out[i];
        }
    }
    const float inv = (float)(1.0 / denom);
    for (size_t i = 0; i < n; i++) {
        out[i] *= inv;
    }
    return true;
}

int maskedSample(const Tensor &logits, const std::vector<float> &mask, Rng &rng)
{
    std::vector<float> probs;
    if (!maskedSoftmax(logits, mask, probs)) {
        return -1;
    }
    return rng.sampleFrom(probs.data(), (int)probs.size());
}

int maskedArgmax(const Tensor &logits, const std::vector<float> &mask)
{
    int best = -1;
    float bestV = -1e30f;
    const size_t n = std::min(logits.count(), mask.size());
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f && logits[i] > bestV) {
            bestV = logits[i];
            best = (int)i;
        }
    }
    return best;
}

/* =========================================================================
 *  持久化
 * ========================================================================= */

static const char kMagic[4] = { 'I', 'C', 'N', 'N' };
static const uint32_t kVersion = 1;

bool INet::save(const std::string &path) const
{
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    const NetConfig &c = config();
    f.write(kMagic, 4);
    uint32_t ver = kVersion;
    f.write((const char *)&ver, 4);
    int32_t backboneId = (int32_t)backbone();
    f.write((const char *)&backboneId, 4);
    /* 配置 (固定字段, 不依赖结构体布局) */
    int32_t fields[10] = { c.stateDim, c.auxDim, c.actionDim, c.hidden, c.dim,
                           c.layers, c.heads, c.ffnHidden, c.experts, c.topK };
    f.write((const char *)fields, sizeof(fields));
    uint8_t usePromo = c.usePromoHead ? 1 : 0;
    f.write((const char *)&usePromo, 1);
    uint64_t n = (uint64_t)paramCount();
    f.write((const char *)&n, 8);
    f.write((const char *)parameters(), (std::streamsize)(sizeof(float) * n));
    return f.good();
}

bool INet::load(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, kMagic, 4) != 0) {
        return false;
    }
    uint32_t ver = 0;
    f.read((char *)&ver, 4);
    if (ver != kVersion) {
        return false;
    }
    int32_t backboneId = -1;
    f.read((char *)&backboneId, 4);
    if (backboneId != (int32_t)backbone()) {
        return false;
    }
    int32_t fields[10] = { 0 };
    f.read((char *)fields, sizeof(fields));
    const NetConfig &c = config();
    const int32_t expect[10] = { c.stateDim, c.auxDim, c.actionDim, c.hidden, c.dim,
                                 c.layers, c.heads, c.ffnHidden, c.experts, c.topK };
    for (int i = 0; i < 10; i++) {
        if (fields[i] != expect[i]) {
            return false;
        }
    }
    uint8_t usePromo = 0;
    f.read((char *)&usePromo, 1);
    if ((usePromo != 0) != c.usePromoHead) {
        return false;
    }
    uint64_t n = 0;
    f.read((char *)&n, 8);
    if (n != (uint64_t)paramCount()) {
        return false;
    }
    f.read((char *)const_cast<INet *>(this)->parametersMutable(), (std::streamsize)(sizeof(float) * n));
    /* 关键: 把扁平参数拆回各层。forward() 读的是层里的张量, 不是这块缓冲区 ——
     * 漏了这一步, load() 会"返回 true 但前向还是旧权重", 且没有任何报错。 */
    const_cast<INet *>(this)->syncLayersFromFlat();
    /* load() 不碰梯度缓冲区, 但换过权重后旧梯度没有意义: 显式清零 */
    const_cast<INet *>(this)->zeroGrad();
    return f.good();
}

} } // namespace rlcommon
