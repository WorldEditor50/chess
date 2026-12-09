#ifndef PARAMETER_HPP
#define PARAMETER_HPP
#include "tensor.hpp"
#include "optimize.h"

namespace RL {

class GradValue
{
public:
    Tensor val;
    Tensor g;
    Tensor v;
public:
    GradValue(){}
    explicit GradValue(int rows, int cols)
        /* v1 的 `Tensor(rows, cols)` 是**零填充**；新 `RL::Tensor` 的 init 只分配不填充，
           所以这里必须走 Tensor::zeros（否则 val/g/v 是未初始化内存，优化器第一步就发散）。 */
        :val(Tensor::zeros(Shape({rows, cols}))),
         g(Tensor::zeros(Shape({rows, cols}))),
         v(Tensor::zeros(Shape({rows, cols}))){}
    /* v1 的拷贝构造是**深拷贝**（值语义）；新 Tensor 的拷贝只共享 Storage ⇒ 显式 clone() */
    GradValue(const GradValue &r):val(r.val.clone()),g(r.g.clone()),v(r.v.clone()){}
    inline float operator[](int index) const {return val[index];}
    inline float& operator[](int index) {return val[index];}
    void RMSProp(float lr, float rho, float decay)
    {
        Optimize::RMSProp(val, v, g, lr, rho, decay, true);
        g.fill(0.0f);   /* v1: g.zero() */
        return;
    }
    void clamp(float c0, float ci, float cn)
    {
        for (std::size_t i = 0; i < val.numel(); i++) {
            val[i] = val[i] < c0 ? ci : val[i];
            val[i] = val[i] > cn ? ci : val[i];
        }
        return;
    }
};


}
#endif // PARAMETER_HPP
