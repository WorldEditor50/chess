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
             dLoss[i] = -yt[i]/(yo[i]) - (1 - yt[i])/(1 - yo[i]);
        }
        return dLoss;
    }
};

} //Loss
} //RL
#endif // LOSS_H
