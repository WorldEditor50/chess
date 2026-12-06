#ifndef INTL_NN_LAYERS_H
#define INTL_NN_LAYERS_H

/*
 * ============================================================================
 *  nn_layers.h - 基础层 (Linear / LayerNorm / 多头注意力 / FeedForward)
 * ============================================================================
 *
 *  每一层的契约:
 *    forward(x)                      -> y
 *    backward(x, dy, outParams)      -> dx, 同时把**本层参数梯度**按
 *                                       "forward 时的形状"装进 outParams
 *    appendTo(dst)                   参数按固定顺序追加
 *    appendGradTo(dst, outParams)    梯度按**与 appendTo 相同的顺序**追加
 *
 *  形状:
 *    Linear         x:(in) -> y:(out);        W:(out,in), b:(out)
 *    LayerNorm      x:(rows,dim) 按行归一;
 *    MHA            x:(seq,dim) -> (seq,dim); 8 组参数 (qW,qB,kW,kB,vW,vB,oW,oB)
 *    FeedForward    x:(seq,dim) -> (seq,dim); 4 组参数 (w1,b1,w2,b2)
 */

#include <vector>

#include "nn_tensor.h"

namespace intl {
namespace nn {

struct Linear
{
    Tensor w;   /* (out, in) */
    Tensor b;   /* (out) */
    int inDim = 0;
    int outDim = 0;

    void init(int inDim_, int outDim_, Rng &rng, float gain = 1.0f);
    Tensor forward(const Tensor &x) const;
    Tensor backward(const Tensor &x, const Tensor &dy,
                    Tensor &dW, Tensor &dB) const;
    size_t paramCount() const;
    void appendTo(std::vector<float> &dst) const;
    static void appendGradTo(std::vector<float> &dst, const Tensor &dW, const Tensor &dB);
    void readFrom(const float *&src);
};

struct LayerNorm
{
    Tensor gamma;
    Tensor beta;
    int dim = 0;

    void init(int dim_, Rng &rng);
    Tensor forward(const Tensor &x) const;
    Tensor backward(const Tensor &x, const Tensor &dy,
                    Tensor &dGamma, Tensor &dBeta) const;
    size_t paramCount() const { return (size_t)dim * 2; }
    void appendTo(std::vector<float> &dst) const;
    static void appendGradTo(std::vector<float> &dst, const Tensor &dGamma,
                             const Tensor &dBeta);
    void readFrom(const float *&src);
};

struct MultiHeadAttention
{
    int dim = 0;
    int heads = 0;
    int headDim = 0;
    Linear q, k, v, o;

    void init(int dim_, int heads_, Rng &rng);
    Tensor forward(const Tensor &x) const;
    /* outParams: 8 个 (qW,qB,kW,kB,vW,vB,oW,oB) */
    Tensor backward(const Tensor &x, const Tensor &dy,
                    std::vector<Tensor> &outParams) const;
    size_t paramCount() const;
    void appendTo(std::vector<float> &dst) const;
    static void appendGradTo(std::vector<float> &dst,
                             const std::vector<Tensor> &outParams);
    void readFrom(const float *&src);
};

struct FeedForward
{
    Linear fc1, fc2;

    void init(int dim_, int hidden_, Rng &rng);
    Tensor forward(const Tensor &x) const;
    /* outParams: 4 个 (w1,b1,w2,b2) */
    Tensor backward(const Tensor &x, const Tensor &dy,
                    std::vector<Tensor> &outParams) const;
    size_t paramCount() const;
    void appendTo(std::vector<float> &dst) const;
    static void appendGradTo(std::vector<float> &dst,
                             const std::vector<Tensor> &outParams);
    void readFrom(const float *&src);
};

/* 把 (rows,dim) 张量的每一行分别过一遍 Linear; (seq,dim) -> (seq,outDim) */
Tensor linearRows(const Linear &lin, const Tensor &x);

/* 行级 softmax (原地) */
void softmaxRows(Tensor &t);

} // namespace nn
} // namespace intl

#endif // INTL_NN_LAYERS_H
