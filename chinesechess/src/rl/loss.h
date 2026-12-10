#ifndef LOSS_H
#define LOSS_H
#include <iostream>
#include "tensor.hpp"

namespace RL {

/* loss type */
namespace Loss {

struct MSE {
    inline static Tensor f(const Tensor& yo, const Tensor& yt)
    {
        Tensor loss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
            float d = yo[i] - yt[i];
            loss[i] = d*d;
        }
        return loss;
    }

    inline static Tensor df(const Tensor& yo, const Tensor& yt)
    {
        Tensor dLoss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
             dLoss[i] = 2*(yo[i] - yt[i]);
        }
        return dLoss;
    }
};

struct CrossEntropy {
    inline static Tensor f(const Tensor& yo, const Tensor& yt)
    {
        Tensor loss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
            loss[i] = -yt[i]*std::log(yo[i]);
        }
        return loss;
    }

    inline static Tensor df(const Tensor& yo, const Tensor& yt)
    {
        Tensor dLoss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
             dLoss[i] = -yt[i]/(yo[i]);
        }
        return dLoss;
    }

};

struct BCE {
    inline static Tensor f(const Tensor& yo, const Tensor& yt)
    {
        Tensor loss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
            loss[i] = -(yt[i]*std::log(yo[i]) + (1 - yt[i])*std::log(1 - yo[i]));
        }
        return loss;
    }
    inline static Tensor df(const Tensor& yo, const Tensor& yt)
    {
        Tensor dLoss = Tensor::zeros(Shape({(int)yo.numel(), 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < yo.numel(); i++) {
             /*
               BCELoss = −[t·log y + (1−t)·log(1−y)]
               ∂L/∂y   = −t/y + (1−t)/(1−y)      ← 第二项是**加号**

               [2026-12 修正] 原来这里写的是 `- (1 - yt)/(1 - yo)`，第二项符号反了，
               即实际算的是 −[t/y + (1−t)/(1−y)] —— t=0 的坐标梯度整体反号
               （实测 t=0, y=0.12：解析 −1.1364、差分 +1.1364，相对误差 2.000e+00）。
               该函数当时**没有任何调用点**（全仓 grep `BCE` 只命中自身定义），所以
               没有历史训练被污染；修正后由 rlcore 的 `rlcore_gamegrad` 闸门看住
               （ε=1e-6 中心差分，判据 1e-5）。
             */
             dLoss[i] = -yt[i]/(yo[i]) + (1 - yt[i])/(1 - yo[i]);
        }
        return dLoss;
    }
};

} //Loss
} //RL
#endif // LOSS_H
