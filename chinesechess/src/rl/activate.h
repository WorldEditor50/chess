#ifndef ACTIVATE_H
#define ACTIVATE_H
#include <cmath>
#include "tensor.hpp"
/* [2026-12 D1] simd 内核/v1 的 op= 实现现在在 rlcore：`simdops::` = 逐元素就地内核；
   `linalg::` = 归约自由函数（v1 的 Tensor::max/mean/argmax 等成员）。 */
#include "simd_ops.hpp"
#include "linalg/reduce.h"

namespace RL {

struct Sigmoid {
    inline static float f(float x) {return 1.0/(1 + std::exp(-1.702*x));}
    inline static float df(float y) {return 1.702*y*(1 - y);}
};

struct Tanh {
    inline static float f(float x) {return std::tanh(x);}
    inline static float df(float y) {return 1 - y*y;}
};
struct Softplus {
    inline static float f(float x) {return std::log(1 + std::exp(x));}
    inline static float df(float y) {return 1 - std::exp(-y);}
};
struct Relu {
    inline static float f(float x) {return x > 0 ? x : 0;}
    inline static float df(float y) {return y > 0 ? 1 : 0;}
};

struct LeakyRelu {
    inline static float f(float x) {return x > 0 ? x : 0.01*x;}
    inline static float df(float y) {return y > 0 ? 1 : 0.01;}
};

struct Selu {
    /* Actual SELU: lambda * (x if x>0 else alpha*(exp(x)-1)).
       The old implementation was a plain clamp to [-1,1] (hard-tanh), which is
       a different function entirely. */
    static constexpr float seluAlpha = 1.6732632423543772f;
    static constexpr float seluLambda = 1.0507009873554805f;
    inline static float f(float x)
    {
        return seluLambda*(x > 0 ? x : seluAlpha*(std::exp(x) - 1));
    }
    inline static float df(float y)
    {
        /* y is the SELU OUTPUT. x>0  => dy/dx = lambda
           x<=0 => y = lambda*alpha*(e^x - 1), so dy/dx = y + lambda*alpha. */
        return y > 0 ? seluLambda : (y + seluLambda*seluAlpha);
    }
};

struct Linear {
    inline static float f(float x) {return x;}
    inline static float df(float) {return 1;}
};

struct Mish {
    inline static float f(float x) {return x*std::tanh(std::log(1 + std::exp(x)));}
    inline static float df(float x)
    {
        float y0 = std::exp(x);
        float y1 = std::tanh(std::log(1 + y0));
        float y2 = x*(1 - y1*y1)*y0/(1 + y0);
        return y1 + y2;
    }
};

struct XTanh {
    inline static float f(float x) {return std::tanh(x*std::log(1 + std::exp(x)));}
    inline static float df(float x, float y)
    {
        float y0 = std::exp(x);
        float y1 = std::log(1 + y0);
        float y2 = (1 - y*y)*(y1 + x*y0/(1 + y0));
        return y2;
    }
};

struct Swish {
    static constexpr float beta = 1.702;
    inline static float f(float x) {return x/(1 + std::exp(-beta*x));}
    inline static float df(float x)
    {
        float s = 1.0/(1 + std::exp(-beta*x));
        return s + beta*x*s*(1 - s);
    }
};

struct Gelu {
    static constexpr float c1 = 0.79788456080287;/* sqrt(2/pi) */
    static constexpr float c2 = 0.044715;
    inline static float f(float x)
    {
        return 0.5*x*(1 + std::tanh(c1*(x + c2*x*x*x)));
    }
    inline static float df(float x)
    {
        float t = std::tanh(c1*(x + c2*x*x*x));
        return 0.5*(1 + t + x*(c1*(1 + 3*c2*x*x)*(1 - t*t)));
    }
};

struct Softmax {
    /*
        [2026-12 R1.18 / Part 20] 两条路径：

        * `f()`       —— 原实现，标量 `std::exp`（默认，逐位不变）；
        * `fVec()`    —— 原地单趟：就地减最大值 → 向量化 exp → 求 sum → 就地除；
        * `f()` 在 `simdops::softmaxVec()` 打开时转调 `fVec()`。

        两条路径的差别只有 exp 的末位（Cephes vs libm）与 sum 的加法顺序
        （8 路部分和 vs 顺序累加）⇒ **会改舍入**，所以默认关。
        开关: 环境变量 `CHESS_SOFTMAX_VEC=1` 或 `simdops::setSoftmaxVec(true)`。
    */
    inline static Tensor fVec(const Tensor &x)
    {
        /* ⚠ v1 这里是**深拷贝**（值语义）；新 Tensor 的拷贝只共享 Storage，
           下面的就地改写会反写输入 x ⇒ 必须显式 clone()（开销与 v1 相同）。 */
        Tensor y = x.clone();
        const std::size_t n = y.numel();
        if (n == 0) { return y; }
        float *p = y.data();
        const float maxValue = linalg::maxValue(x);
        simdops::sub(p, p, maxValue, n);         /* 原地 */
        simdops::exp(p, p, n);                   /* 向量化 Cephes exp */
        const float s = simdops::sum(p, n);
        simdops::div(p, p, s, n);                /* 原地 */
        return y;
    }
    inline static Tensor f(const Tensor &x)
    {
        if (simdops::softmaxVec()) { return fVec(x); }
        /* ⚠ v1 这里是**深拷贝**（值语义）；新 Tensor 的拷贝只共享 Storage，
           下面的就地改写会反写输入 x ⇒ 必须显式 clone()（开销与 v1 相同）。 */
        Tensor y = x.clone();
        float s = 0;
        float maxValue = linalg::maxValue(x);
        simdops::sub(y.data(), y.data(), maxValue, (std::size_t)y.numel());  /* v1: y -= maxValue */
        for (std::size_t i = 0; i < y.numel(); i++) {
            y[i] = std::exp(y[i]);
            s += y[i];
        }
        simdops::div(y.data(), y.data(), s, (std::size_t)y.numel());         /* v1: y /= s */
        return y;
    }
    inline static Tensor jacobian(const Tensor &y)
    {
        Tensor J = Tensor::zeros(Shape({(int)y.numel(), (int)y.numel()}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < y.numel(); i++) {
            for (std::size_t j = 0; j < y.numel(); j++) {
                if (i == j) {
                    J.at(i, j) = y[i]*(1 - y[j]);
                } else {
                    J.at(i, j) = -y[i]*y[j];
                }
            }
        }
        return J;
    }

    /*
        O(N) softmax Jacobian-vector product: compute v_out = J^T · v_in
        WITHOUT constructing the O(N²) Jacobian matrix.

        For softmax output y = σ(x) (tensor of arbitrary shape):
            J[i,j] = y[i]·(δ_ij - y[j])  (symmetric: J = J^T, treats y as flat)

        Therefore:
            (J^T · v)[i] = y[i] · (v[i] - Σ_k y[k]·v[k])

        Time: O(N), Memory: O(1)
        vs constructing J explicitly: O(N²) time, O(N²) memory

        This works for any tensor shape — y and v are treated as flat vectors.
        When y is a 2D matrix (as in ScaledDotProduct's N×N attention matrix z),
        all N² elements are treated uniformly (matching the flat softmax behavior
        used in RL::softmax() and Softmax::f()).

        Parameters:
            y:  softmax output (any shape, treated as flat in the Jacobian)
            v:  gradient w.r.t. y (same shape as y)
            out: result = J^T · v (same shape as y), can alias v
    */
    inline static void jacobian_transpose_mul(const Tensor &y, const Tensor &v, Tensor &out)
    {
        /* dot = Σ_k y[k] · v[k]  (single scalar over all elements) */
        float dot = 0;
        for (std::size_t k = 0; k < y.numel(); k++) {
            dot += y[k] * v[k];
        }
        /* out[i] = y[i] · (v[i] - dot) */
        for (std::size_t i = 0; i < y.numel(); i++) {
            out[i] = y[i] * (v[i] - dot);
        }
        return;
    }
};

struct Zeta {
    inline static Tensor f(Tensor &x, float &gamma)
    {
        /*
            u = 1/n∑x
            sigma = 1/n ∑(x - u)*(x - u)
        */
        float u = linalg::mean(x);
        float sigma = simdops::variance(x.data(), u, (std::size_t)x.numel());   /* v1: x.variance(u) */
        gamma = 1.0/std::sqrt(sigma);
        Tensor x_ = Tensor::zeros(x.shape());   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < x.numel(); i++) {
            x_[i] = (x[i] - u)*gamma;
        }
        return x_;
    }

    inline static Tensor jacobian(Tensor &x)
    {
        Tensor J = Tensor::zeros(Shape({(int)x.numel(), (int)x.numel()}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < x.numel(); i++) {
            for (std::size_t j = 0; j < x.numel(); j++) {
                if (i == j) {

                } else {

                }
            }
        }
        return J;
    }
};

}
#endif // ACTIVATE_H
