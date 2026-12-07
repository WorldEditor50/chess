/*
 * nn_layers.cpp - 网络层 (Linear / LayerNorm / 多头注意力 / FFN) 的前向与解析反向
 *
 * 本文件的核心约定 (整套手写反向都建立在它上面):
 *   * 每一层的 backward() **既返回对输入的梯度 dx, 又把本层参数的梯度装进
 *     outParams** (顺序与 forward 无关; 由调用方在 assembleGrad() 里按
 *     forward 的 appendTo 顺序拼成扁平梯度向量)。
 *   * 一次性集中拼装 (而不是让每层自己往全局向量里塞), 是为了让
 *     "appendTo 的顺序" 与 "梯度顺序" 只在一处对齐 —— 对不齐就是训练静默发散,
 *     不是崩溃。test_intl_nn 用数值梯度逐参数对照来钉住这一点。
 */
#include "nn_layers.h"

#include "nn_simd.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rlcommon { namespace nn {

/* =========================================================================
 *  Linear
 * ========================================================================= */

void Linear::init(int inDim_, int outDim_, Rng &rng, float gain)
{
    inDim = inDim_;
    outDim = outDim_;
    w = Tensor((size_t)outDim, (size_t)inDim);
    b = Tensor((size_t)outDim);
    initXavier(w, inDim, outDim, rng);
    if (gain != 1.0f) {
        initNormal(w, 0.02f, rng);
    }
    if (gain != 1.0f) {
        w.scale(gain);
    }
    initZero(b);
}

Tensor Linear::forward(const Tensor &x) const
{
    Tensor y = matVec(w, x);   /* (out,in) x (in) -> (out) */
    const float *bd = b.data();
    float *yd = y.data();
    for (int i = 0; i < outDim; i++) {
        yd[i] += bd[i];
    }
    return y;
}

Tensor Linear::backward(const Tensor &x, const Tensor &dy,
                        Tensor &dW, Tensor &dB) const
{
    dW = Tensor((size_t)outDim, (size_t)inDim);
    dB = Tensor((size_t)outDim);
    for (int o = 0; o < outDim; o++) {
        const float g = dy[(size_t)o];
        dB[(size_t)o] = g;
        if (g == 0.0f) {
            continue;
        }
        /* dW 行 = g·x : 逐元素, 走 SIMD 与走标量**逐位相同** (没有求和顺序变化) */
        scaleF(dW.data() + (size_t)o * (size_t)inDim, x.data(), g, (size_t)inDim);
    }
    Tensor dx((size_t)inDim);
    float *dxd = dx.data();
    for (int o = 0; o < outDim; o++) {
        const float g = dy[(size_t)o];
        if (g == 0.0f) {
            continue;
        }
        /* dx += g·w 行 : 同上, 逐元素, 与标量逐位一致 */
        axpyF(dxd, w.data() + (size_t)o * (size_t)inDim, g, (size_t)inDim);
    }
    return dx;
}

size_t Linear::paramCount() const
{
    return (size_t)outDim * (size_t)inDim + (size_t)outDim;
}

void Linear::appendTo(std::vector<float> &dst) const
{
    dst.insert(dst.end(), w.data(), w.data() + w.count());
    dst.insert(dst.end(), b.data(), b.data() + b.count());
}

void Linear::appendGradTo(std::vector<float> &dst, const Tensor &dW, const Tensor &dB)
{
    dst.insert(dst.end(), dW.data(), dW.data() + dW.count());
    dst.insert(dst.end(), dB.data(), dB.data() + dB.count());
}

void Linear::readFrom(const float *&src)
{
    std::memcpy(w.data(), src, sizeof(float) * w.count());
    src += w.count();
    std::memcpy(b.data(), src, sizeof(float) * b.count());
    src += b.count();
}

/* =========================================================================
 *  LayerNorm
 * ========================================================================= */

void LayerNorm::init(int dim_, Rng &rng)
{
    (void)rng;
    dim = dim_;
    gamma = Tensor((size_t)dim);
    beta = Tensor((size_t)dim);
    initConst(gamma, 1.0f);
    initZero(beta);
}

/* 逐行归一化: 返回 y = (x-mu)*inv * gamma + beta */
Tensor LayerNorm::forward(const Tensor &x) const
{
    const size_t rows = std::max<size_t>(1, x.rows());
    const size_t cols = x.cols();
    Tensor y(rows, cols);
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x.data() + r * cols;
        float *yr = y.data() + r * cols;
        double mu = 0.0;
        for (size_t c = 0; c < cols; c++) {
            mu += xr[c];
        }
        mu /= (double)cols;
        double var = 0.0;
        for (size_t c = 0; c < cols; c++) {
            const double v = (double)xr[c] - mu;
            var += v * v;
        }
        var /= (double)cols;
        const float inv = (float)(1.0 / std::sqrt(var + 1e-5));
        for (size_t c = 0; c < cols; c++) {
            const float normed = ((float)((double)xr[c] - mu)) * inv;
            yr[c] = normed * gamma[(size_t)c] + beta[(size_t)c];
        }
    }
    return y;
}

Tensor LayerNorm::backward(const Tensor &x, const Tensor &dy,
                           Tensor &dGamma, Tensor &dBeta) const
{
    const size_t rows = std::max<size_t>(1, x.rows());
    const size_t cols = x.cols();
    dGamma = Tensor(cols);
    dBeta = Tensor(cols);
    Tensor dx(rows, cols);
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x.data() + r * cols;
        const float *dyr = dy.data() + r * cols;
        float *dxr = dx.data() + r * cols;
        double mu = 0.0;
        for (size_t c = 0; c < cols; c++) {
            mu += xr[c];
        }
        mu /= (double)cols;
        double var = 0.0;
        for (size_t c = 0; c < cols; c++) {
            const double v = (double)xr[c] - mu;
            var += v * v;
        }
        var /= (double)cols;
        const float inv = (float)(1.0 / std::sqrt(var + 1e-5));

        /* 第一遍: dgamma / dbeta / dxhat */
        std::vector<float> dxhat(cols);
        float meanDx = 0.0f;
        float meanDxN = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            const float normed = ((float)((double)xr[c] - mu)) * inv;
            dGamma[(size_t)c] += dyr[c] * normed;
            dBeta[(size_t)c] += dyr[c];
            const float v = dyr[c] * gamma[(size_t)c];
            dxhat[c] = v;
            meanDx += v;
            meanDxN += v * normed;
        }
        meanDx /= (float)cols;
        meanDxN /= (float)cols;
        /* 第二遍: dx */
        for (size_t c = 0; c < cols; c++) {
            const float normed = ((float)((double)xr[c] - mu)) * inv;
            dxr[c] = inv * (dxhat[c] - meanDx - normed * meanDxN);
        }
    }
    return dx;
}

void LayerNorm::appendTo(std::vector<float> &dst) const
{
    dst.insert(dst.end(), gamma.data(), gamma.data() + gamma.count());
    dst.insert(dst.end(), beta.data(), beta.data() + beta.count());
}

void LayerNorm::appendGradTo(std::vector<float> &dst, const Tensor &dGamma,
                             const Tensor &dBeta)
{
    dst.insert(dst.end(), dGamma.data(), dGamma.data() + dGamma.count());
    dst.insert(dst.end(), dBeta.data(), dBeta.data() + dBeta.count());
}

void LayerNorm::readFrom(const float *&src)
{
    std::memcpy(gamma.data(), src, sizeof(float) * gamma.count());
    src += gamma.count();
    std::memcpy(beta.data(), src, sizeof(float) * beta.count());
    src += beta.count();
}

/* =========================================================================
 *  多头自注意力
 * ========================================================================= */

void MultiHeadAttention::init(int dim_, int heads_, Rng &rng)
{
    dim = dim_;
    heads = heads_;
    headDim = dim_ / heads_;
    if (headDim * heads != dim) {
        throw std::invalid_argument("MultiHeadAttention: dim 必须能被 heads 整除");
    }
    q.init(dim, dim, rng);
    k.init(dim, dim, rng);
    v.init(dim, dim, rng);
    o.init(dim, dim, rng);
}

/* 把 (seq,dim) 张量的每一行跑一次 Linear; 返回 (seq,dim) */
Tensor linearRows(const Linear &lin, const Tensor &x)
{
    /* 1D 张量的 rows() 是 0: 这里按 1 行处理 (Linear 天然逐行作用) */
    const size_t seq = std::max<size_t>(1, x.rows());
    Tensor out(seq, (size_t)lin.outDim);
    /*
     *  2026-12: batched GEMM (o 在外, t 在内)。
     *
     *  原来的写法是"逐行" —— 每个 t 调一次 `lin.forward(xr)`, 也就是**每一行都
     *  把整个 W 重新流一遍**(65 行 = 65 遍 W)。现在的顺序让权重行 W_o 在 L1 里被
     *  seq 次复用, x 行流式读:
     *      for o: for t: out[t][o] = dotF(x_t, W_o, inDim) + b_o
     *  点积仍是 nn_simd 的 dotF (double 累加), 累加顺序没变, 所以结果与旧写法
     *  **逐位相同** —— 顺便省掉了 xr 的整行拷贝。
     */
    const float *xd = x.data();
    const size_t xCols = (x.cols() > 0) ? x.cols() : (size_t)lin.inDim;
    const size_t inDim = (size_t)lin.inDim;
    for (int o = 0; o < lin.outDim; o++) {
        const float *wrow = lin.w.data() + (size_t)o * inDim;
        const float bias = lin.b[(size_t)o];
        for (size_t t = 0; t < seq; t++) {
            out.at(t, (size_t)o) = dotF(xd + t * xCols, wrow, inDim) + bias;
        }
    }
    return out;
}

/* 行级 softmax (原地) */
void softmaxRows(Tensor &t)
{
    const size_t rows = t.rows();
    const size_t cols = t.cols();
    for (size_t r = 0; r < rows; r++) {
        float *row = t.data() + r * cols;
        float m = -FLT_MAX;
        for (size_t c = 0; c < cols; c++) {
            m = std::max(m, row[c]);
        }
        double denom = 0.0;
        for (size_t c = 0; c < cols; c++) {
            row[c] = std::exp(row[c] - m);
            denom += row[c];
        }
        const float inv = (float)(1.0 / denom);
        for (size_t c = 0; c < cols; c++) {
            row[c] *= inv;
        }
    }
}

Tensor MultiHeadAttention::forward(const Tensor &x) const
{
    const size_t seq = x.rows();
    const Tensor qo = linearRows(q, x);
    const Tensor ko = linearRows(k, x);
    const Tensor vo = linearRows(v, x);

    Tensor attnOut(seq, (size_t)dim);
    const float scale = 1.0f / std::sqrt((float)headDim);
    for (int h = 0; h < heads; h++) {
        const size_t off = (size_t)h * (size_t)headDim;
        /* scores (seq, seq): 每一对 (a,bb) 是长度 headDim 的**连续**点积
         * -> 走 float 累加通道 (这里原本就是 float 累加, 保持同一口径)。 */
        Tensor scores(seq, seq);
        for (size_t a = 0; a < seq; a++) {
            const float *qa = qo.data() + a * qo.cols() + off;
            for (size_t bb = 0; bb < seq; bb++) {
                const float *kb = ko.data() + bb * ko.cols() + off;
                scores.at(a, bb) = dotFf(qa, kb, (size_t)headDim) * scale;
            }
        }
        softmaxRows(scores);
        /* out[a][d] = Σ_j scores[a][j] · vo[j][off+d]:
         * 内层对 j 求和时 vo 的步长是 dim (strided), 直接算没法向量化。
         * 先把本头切出来的 vo (seq, headDim) 转置成 (headDim, seq), 于是每一对
         * (a,d) 又变成两段**连续**向量的点积, 内层变成 length=seq 的点积。 */
        std::vector<float> voT((size_t)headDim * seq);
        for (size_t j = 0; j < seq; j++) {
            const float *src = vo.data() + j * vo.cols() + off;
            for (int d = 0; d < headDim; d++) {
                voT[(size_t)d * seq + j] = src[(size_t)d];
            }
        }
        for (size_t a = 0; a < seq; a++) {
            const float *srow = scores.data() + a * seq;
            for (int d = 0; d < headDim; d++) {
                attnOut.at(a, off + (size_t)d) =
                    dotFf(srow, voT.data() + (size_t)d * seq, seq);
            }
        }
    }
    return linearRows(o, attnOut);
}

Tensor MultiHeadAttention::backward(const Tensor &x, const Tensor &dy,
                                    std::vector<Tensor> &outParams) const
{
    const size_t seq = x.rows();
    const float scale = 1.0f / std::sqrt((float)headDim);

    /* --- 重算前向中间量 (反向必须用与前向一致的值) --- */
    const Tensor qo = linearRows(q, x);
    const Tensor ko = linearRows(k, x);
    const Tensor vo = linearRows(v, x);
    std::vector<Tensor> probs((size_t)heads);
    Tensor attnOut(seq, (size_t)dim);
    for (int h = 0; h < heads; h++) {
        const size_t off = (size_t)h * (size_t)headDim;
        Tensor scores(seq, seq);
        for (size_t a = 0; a < seq; a++) {
            for (size_t bb = 0; bb < seq; bb++) {
                float acc = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    acc += qo.at(a, off + (size_t)d) * ko.at(bb, off + (size_t)d);
                }
                scores.at(a, bb) = acc * scale;
            }
        }
        softmaxRows(scores);
        probs[(size_t)h] = scores;
        for (size_t a = 0; a < seq; a++) {
            for (int d = 0; d < headDim; d++) {
                float acc = 0.0f;
                for (size_t j = 0; j < seq; j++) {
                    acc += scores.at(a, j) * vo.at(j, off + (size_t)d);
                }
                attnOut.at(a, off + (size_t)d) = acc;
            }
        }
    }

    /* --- o: dAttn = o.backward(attnOut, dy) --- */
    Tensor dAttn(seq, (size_t)dim);
    Tensor doW((size_t)dim, (size_t)dim), doB((size_t)dim);
    for (size_t t = 0; t < seq; t++) {
        Tensor ar((size_t)dim);
        std::copy(attnOut.data() + t * attnOut.cols(),
                  attnOut.data() + t * attnOut.cols() + dim, ar.data());
        Tensor dyr((size_t)dim);
        std::copy(dy.data() + t * dy.cols(), dy.data() + t * dy.cols() + dim, dyr.data());
        const Tensor gx = o.backward(ar, dyr, doW, doB);
        std::copy(gx.data(), gx.data() + dim, dAttn.data() + t * dAttn.cols());
    }

    /* --- 每个 head: dv, dq, dk --- */
    Tensor dv(seq, (size_t)dim), dq(seq, (size_t)dim), dk(seq, (size_t)dim);
    std::vector<float> ds(seq);
    std::vector<float> dscore(seq);
    for (int h = 0; h < heads; h++) {
        const size_t off = (size_t)h * (size_t)headDim;
        const Tensor &pr = probs[(size_t)h];
        for (int d = 0; d < headDim; d++) {
            /* dv_j = Σ_t p[t][j] * dAttn[t,d] */
            for (size_t j = 0; j < seq; j++) {
                float acc = 0.0f;
                for (size_t t = 0; t < seq; t++) {
                    acc += pr.at(t, j) * dAttn.at(t, off + (size_t)d);
                }
                dv.at(j, off + (size_t)d) = acc;
            }
            /* 对每个 t: ds_j = dAttn[t,d]*v_j[d]; dscore_j = p_j*(ds_j - Σ p·ds) */
            for (size_t t = 0; t < seq; t++) {
                float dot = 0.0f;
                for (size_t j = 0; j < seq; j++) {
                    ds[j] = dAttn.at(t, off + (size_t)d) * vo.at(j, off + (size_t)d);
                    dot += pr.at(t, j) * ds[j];
                }
                const float g = -dot;
                for (size_t j = 0; j < seq; j++) {
                    dscore[j] = pr.at(t, j) * (ds[j] + g) * scale;
                }
                for (size_t j = 0; j < seq; j++) {
                    dq.at(t, off + (size_t)d) += dscore[j] * ko.at(j, off + (size_t)d);
                    dk.at(j, off + (size_t)d) += dscore[j] * qo.at(t, off + (size_t)d);
                }
            }
        }
    }

    /* --- 三个投影的 backward, 并按 forward 顺序装参数梯度 --- */
    Tensor dWq((size_t)dim, (size_t)dim), dBq((size_t)dim);
    Tensor dWk((size_t)dim, (size_t)dim), dBk((size_t)dim);
    Tensor dWv((size_t)dim, (size_t)dim), dBv((size_t)dim);
    Tensor dx(seq, (size_t)dim);
    for (size_t t = 0; t < seq; t++) {
        Tensor xr((size_t)dim);
        std::copy(x.data() + t * x.cols(), x.data() + t * x.cols() + dim, xr.data());
        Tensor gr((size_t)dim);
        std::copy(dq.data() + t * dq.cols(), dq.data() + t * dq.cols() + dim, gr.data());
        const Tensor g1 = q.backward(xr, gr, dWq, dBq);
        std::copy(dk.data() + t * dk.cols(), dk.data() + t * dk.cols() + dim, gr.data());
        const Tensor g2 = k.backward(xr, gr, dWk, dBk);
        std::copy(dv.data() + t * dv.cols(), dv.data() + t * dv.cols() + dim, gr.data());
        const Tensor g3 = v.backward(xr, gr, dWv, dBv);
        float *dxr = dx.data() + t * dx.cols();
        for (int c = 0; c < dim; c++) {
            dxr[c] = g1[(size_t)c] + g2[(size_t)c] + g3[(size_t)c];
        }
    }

    outParams.clear();
    outParams.push_back(dWq);
    outParams.push_back(dBq);
    outParams.push_back(dWk);
    outParams.push_back(dBk);
    outParams.push_back(dWv);
    outParams.push_back(dBv);
    outParams.push_back(doW);
    outParams.push_back(doB);
    return dx;
}

size_t MultiHeadAttention::paramCount() const
{
    return q.paramCount() + k.paramCount() + v.paramCount() + o.paramCount();
}

void MultiHeadAttention::appendTo(std::vector<float> &dst) const
{
    q.appendTo(dst);
    k.appendTo(dst);
    v.appendTo(dst);
    o.appendTo(dst);
}

void MultiHeadAttention::appendGradTo(std::vector<float> &dst,
                                      const std::vector<Tensor> &outParams)
{
    if (outParams.size() != 8) {
        throw std::invalid_argument("MultiHeadAttention::appendGradTo: 参数数量不对");
    }
    Linear::appendGradTo(dst, outParams[0], outParams[1]);   /* q */
    Linear::appendGradTo(dst, outParams[2], outParams[3]);   /* k */
    Linear::appendGradTo(dst, outParams[4], outParams[5]);   /* v */
    Linear::appendGradTo(dst, outParams[6], outParams[7]);   /* o */
}

void MultiHeadAttention::readFrom(const float *&src)
{
    q.readFrom(src);
    k.readFrom(src);
    v.readFrom(src);
    o.readFrom(src);
}

/* =========================================================================
 *  前馈 (Linear -> GELU -> Linear)
 * ========================================================================= */

void FeedForward::init(int dim_, int hidden_, Rng &rng)
{
    fc1.init(dim_, hidden_, rng);
    fc2.init(hidden_, dim_, rng);
}

Tensor FeedForward::forward(const Tensor &x) const
{
    Tensor h = linearRows(fc1, x);
    for (size_t i = 0; i < h.count(); i++) {
        h.data()[i] = gelu(h.data()[i]);
    }
    return linearRows(fc2, h);
}

/* GELU 的导数: Φ(z) + z·φ(z) */
static inline float geluDeriv(float z)
{
    const float phi = 0.5f * (1.0f + std::erf(z * 0.70710678f));
    const float pdf = 0.3989422804014327f * std::exp(-0.5f * z * z);
    return phi + z * pdf;
}

Tensor FeedForward::backward(const Tensor &x, const Tensor &dy,
                             std::vector<Tensor> &outParams) const
{
    const size_t n = x.rows();
    Tensor hPre = linearRows(fc1, x);
    Tensor h = hPre;
    for (size_t i = 0; i < h.count(); i++) {
        h.data()[i] = gelu(h.data()[i]);
    }

    Tensor dW1((size_t)fc1.outDim, (size_t)fc1.inDim), dB1((size_t)fc1.outDim);
    Tensor dW2((size_t)fc2.outDim, (size_t)fc2.inDim), dB2((size_t)fc2.outDim);
    Tensor dx(n, (size_t)fc1.inDim);

    for (size_t t = 0; t < n; t++) {
        Tensor xr((size_t)fc1.inDim);
        std::copy(x.data() + t * x.cols(), x.data() + t * x.cols() + fc1.inDim, xr.data());
        Tensor hr((size_t)fc1.outDim);
        std::copy(h.data() + t * h.cols(), h.data() + t * h.cols() + fc1.outDim, hr.data());
        Tensor dyr((size_t)fc2.outDim);
        std::copy(dy.data() + t * dy.cols(), dy.data() + t * dy.cols() + fc2.outDim,
                  dyr.data());
        const Tensor dh = fc2.backward(hr, dyr, dW2, dB2);
        Tensor dPre((size_t)fc1.outDim);
        for (int c = 0; c < fc1.outDim; c++) {
            const float z = hPre.at(t, (size_t)c);
            dPre[(size_t)c] = dh[(size_t)c] * geluDeriv(z);
        }
        const Tensor g1 = fc1.backward(xr, dPre, dW1, dB1);
        std::copy(g1.data(), g1.data() + fc1.inDim, dx.data() + t * dx.cols());
    }

    outParams.clear();
    outParams.push_back(dW1);
    outParams.push_back(dB1);
    outParams.push_back(dW2);
    outParams.push_back(dB2);
    return dx;
}

size_t FeedForward::paramCount() const
{
    return fc1.paramCount() + fc2.paramCount();
}

void FeedForward::appendTo(std::vector<float> &dst) const
{
    fc1.appendTo(dst);
    fc2.appendTo(dst);
}

void FeedForward::appendGradTo(std::vector<float> &dst,
                               const std::vector<Tensor> &outParams)
{
    if (outParams.size() != 4) {
        throw std::invalid_argument("FeedForward::appendGradTo: 参数数量不对");
    }
    Linear::appendGradTo(dst, outParams[0], outParams[1]);
    Linear::appendGradTo(dst, outParams[2], outParams[3]);
}

void FeedForward::readFrom(const float *&src)
{
    fc1.readFrom(src);
    fc2.readFrom(src);
}

} } // namespace rlcommon
