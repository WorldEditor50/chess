#ifndef INTL_TENSOR_H
#define INTL_TENSOR_H

/*
 * ============================================================================
 *  intl_tensor.h - 极小的稠密张量 (CPU, float32)
 * ============================================================================
 *
 *  为什么自己写而不是接主工程的 src/rl/tensor.hpp:
 *  那套张量是给"中国象棋 90 格 + SIMD/GPU + MoE"准备的, 依赖树很深; 本模块
 *  的目标是**可移植、可读、可测**: 一个 .cpp 就装下, 任何 C++17 编译器能编。
 *  性能不是本模块的第一目标(设计文档 §7 已写明), 但布局与访存顺序按"行主序、
 *  连续"来做, 未来的 SIMD/GPU 只需要换实现, 不用改上层。
 *
 *  设计约束(都是为了让"形状错误"尽早炸掉, 而不是静默算错):
 *    * 张量**只做 1D 和 2D**, 2D 恒为 (rows, cols) 行主序;
 *    * 每个运算都检查形状, 不匹配抛 std::invalid_argument(测试里会断言);
 *    * 所有函数都有 const 版本, 不做隐式就地修改 —— 只有 `addScaled` 一类
 *      名字里带 "add"/"copy" 的才会改左值。
 */

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace intl {
namespace nn {

class Tensor
{
public:
    Tensor() = default;
    explicit Tensor(size_t n) : m_rows(0), m_cols(n), m_data(n, 0.0f) {}
    Tensor(size_t rows, size_t cols)
        : m_rows(rows), m_cols(cols), m_data(rows * cols, 0.0f) {}

    size_t rows() const { return m_rows; }
    size_t cols() const { return m_cols; }
    size_t size() const { return m_data.size(); }
    bool empty() const { return m_data.empty(); }
    /* 1D 张量的元素个数 == cols; 2D 张量的元素个数 == rows*cols */
    size_t count() const { return m_data.size(); }

    float *data() { return m_data.data(); }
    const float *data() const { return m_data.data(); }
    std::vector<float> &vec() { return m_data; }
    const std::vector<float> &vec() const { return m_data; }

    float &operator[](size_t i) { return m_data[i]; }
    float operator[](size_t i) const { return m_data[i]; }
    /* 2D 取元素 (r,c) */
    float &at(size_t r, size_t c)
    {
        return m_data[r * m_cols + c];
    }
    float at(size_t r, size_t c) const
    {
        return m_data[r * m_cols + c];
    }

    void fill(float v);
    void zero() { fill(0.0f); }
    /* 原地：this += other * scale */
    void addScaled(const Tensor &other, float scale);
    /* 原地：this *= v */
    void scale(float v);

    /* 打印前 n 个元素 (调试/测试日志用) */
    std::string summary(int n = 6) const;

private:
    size_t m_rows = 0;
    size_t m_cols = 0;
    std::vector<float> m_data;
};

/* ---------------------------------------------------------------------------
 *  形状检查
 * ------------------------------------------------------------------------- */
inline void requireSameShape(const Tensor &a, const Tensor &b, const char *where)
{
    if (a.count() != b.count()) {
        throw std::invalid_argument(std::string("形状不匹配 @ ") + where +
                                    ": " + std::to_string(a.count()) + " vs " +
                                    std::to_string(b.count()));
    }
}

/* ---------------------------------------------------------------------------
 *  逐元素运算 (返回新张量; 同形状)
 * ------------------------------------------------------------------------- */
Tensor add(const Tensor &a, const Tensor &b);
Tensor sub(const Tensor &a, const Tensor &b);
Tensor mul(const Tensor &a, const Tensor &b);      /* Hadamard */
Tensor scale(const Tensor &a, float v);
Tensor apply(const Tensor &a, float (*fn)(float)); /* elementwise 任意函数 */
float dot(const Tensor &a, const Tensor &b);       /* 内积 */
float sum(const Tensor &a);
float maxIn(const Tensor &a);
float mean(const Tensor &a);
/* 平方和 (数值稳定版: 先 max 归一) */
float rms(const Tensor &a);

/* 逐元素函数 (供 apply 用) */
float sigmoid(float x);
float tanhFast(float x);      /* 用 std::tanh, 名字保留"fast"以便以后换近似 */
float relu(float x);
float reluDeriv(float x);
float gelu(float x);
float softmaxMax(const Tensor &a);

/* ---------------------------------------------------------------------------
 *  矩阵乘: (m,k) x (k,n) -> (m,n)
 *  以及把 (n) 当列向量: matvec (m,k) x (k) -> (m)
 * ------------------------------------------------------------------------- */
Tensor matMul(const Tensor &a, const Tensor &b);
Tensor matVec(const Tensor &a, const Tensor &v);   /* a: (m,k), v: (k) -> (m) */
Tensor vecMat(const Tensor &v, const Tensor &a);   /* v: (n), a: (m,n) -> (m) = vᵀA */
Tensor transpose(const Tensor &a);                 /* (m,n) -> (n,m) */

/* 加偏置 (原地): t += b (广播到每行) */
void addBiasInPlace(Tensor &t, const Tensor &bias);
/* 加行向量 (原地): t[r,c] += row[c] */
void addRowInPlace(Tensor &t, const Tensor &row);

/* ---------------------------------------------------------------------------
 *  激活 / 归一化的整段版本
 * ------------------------------------------------------------------------- */
/* 原地 softmax(沿 1D 张量 / 2D 的最后维) */
void softmaxInPlace(Tensor &t);
Tensor softmax(const Tensor &t);

/* 原地 layer norm (2D: 按行归一; 1D: 整体归一) */
void layerNormInPlace(Tensor &t, const Tensor &gamma, const Tensor &beta,
                      float eps = 1e-5f);

/* 原地 RMS norm (2D 按行) */
void rmsNormInPlace(Tensor &t, const Tensor &gamma, float eps = 1e-5f);

/* 原地加位置编码 (2D: pos[r,c] += table[r,c]) */
void addInPlace(Tensor &t, const Tensor &other);

/* 对 2D 张量按行做 softmax 之后与另一个 (rows,cols) 做"按行加权和" */
Tensor rowWeightedSum(const Tensor &weights, const Tensor &values);  /* (rows,cols)x(rows,cols)->(rows,cols) */

/* 堆叠: (rows,cols) 按列拼接 */
Tensor concatCols(const Tensor &a, const Tensor &b);
/* 截取列区间 */
Tensor sliceCols(const Tensor &a, size_t from, size_t to);

/* 广播: (cols) -> (rows,cols) */
Tensor broadcastRow(const Tensor &row, size_t rows);

/* ---------------------------------------------------------------------------
 *  随机源: 可复现 (固定种子)
 *  与棋盘无关 —— 训练/评估的随机性全部走这里, 方便"同种子两次跑逐位一致"。
 * ------------------------------------------------------------------------- */
class Rng
{
public:
    explicit Rng(uint64_t seed = 0x5EEDC0DEull) : m_state(seed ? seed : 1) {}
    uint64_t next();                    /* splitmix64 */
    float uniform01();                  /* [0,1) */
    float uniform(float lo, float hi);
    /* 正态 (Box-Muller, 缓存第二个值) */
    float normal();
    /* 0..n-1 均匀整数 */
    int randInt(int n);
    /* 依概率采样 (概率不要求和为 1, 内部会归一) */
    int sampleFrom(const float *probs, int n);
    /* 原地加高斯噪声 (std 标准差) */
    void addNoise(Tensor &t, float stdDev);

    uint64_t state() const { return m_state; }
    void setState(uint64_t s) { m_state = s ? s : 1; }

private:
    uint64_t m_state;
    bool m_hasSpare = false;
    float m_spare = 0.0f;
};

/* 参数初始化: Xavier-uniform (fanIn/fanOut) / 常量 */
void initXavier(Tensor &t, int fanIn, int fanOut, Rng &rng);
void initNormal(Tensor &t, float stdDev, Rng &rng);
void initZero(Tensor &t);
void initConst(Tensor &t, float v);

} // namespace nn
} // namespace intl

#endif // INTL_TENSOR_H
