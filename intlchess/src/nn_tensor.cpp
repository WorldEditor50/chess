/*
 * nn_tensor.cpp - 稠密张量实现 (CPU float32)
 */
#include "nn_tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace intl {
namespace nn {

/* =========================================================================
 *  Tensor
 * ========================================================================= */

void Tensor::fill(float v)
{
    std::fill(m_data.begin(), m_data.end(), v);
}

void Tensor::addScaled(const Tensor &other, float scale)
{
    requireSameShape(*this, other, "Tensor::addScaled");
    const size_t n = m_data.size();
    const float *o = other.data();
    float *d = m_data.data();
    for (size_t i = 0; i < n; i++) {
        d[i] += o[i] * scale;
    }
}

void Tensor::scale(float v)
{
    for (float &x : m_data) {
        x *= v;
    }
}

std::string Tensor::summary(int n) const
{
    std::ostringstream oss;
    oss << "Tensor(" << m_rows << "x" << m_cols << ", n=" << m_data.size() << ") [";
    const int k = std::min<int>(n, (int)m_data.size());
    for (int i = 0; i < k; i++) {
        if (i) {
            oss << ", ";
        }
        oss << m_data[(size_t)i];
    }
    if ((int)m_data.size() > k) {
        oss << ", ...";
    }
    oss << "]";
    return oss.str();
}

/* =========================================================================
 *  逐元素
 * ========================================================================= */

Tensor add(const Tensor &a, const Tensor &b)
{
    requireSameShape(a, b, "add");
    Tensor r = a;
    r.addScaled(b, 1.0f);
    return r;
}

Tensor sub(const Tensor &a, const Tensor &b)
{
    requireSameShape(a, b, "sub");
    Tensor r = a;
    r.addScaled(b, -1.0f);
    return r;
}

Tensor mul(const Tensor &a, const Tensor &b)
{
    requireSameShape(a, b, "mul");
    Tensor out = a;
    const float *bd = b.data();
    float *od = out.data();
    for (size_t i = 0; i < out.count(); i++) {
        od[i] *= bd[i];
    }
    return out;
}

Tensor scale(const Tensor &a, float v)
{
    Tensor out = a;
    out.scale(v);
    return out;
}

Tensor apply(const Tensor &a, float (*fn)(float))
{
    Tensor out = a;
    float *d = out.data();
    for (size_t i = 0; i < out.count(); i++) {
        d[i] = fn(d[i]);
    }
    return out;
}

float dot(const Tensor &a, const Tensor &b)
{
    requireSameShape(a, b, "dot");
    double acc = 0.0;
    const float *ad = a.data();
    const float *bd = b.data();
    const size_t n = a.count();
    for (size_t i = 0; i < n; i++) {
        acc += (double)ad[i] * (double)bd[i];
    }
    return (float)acc;
}

float sum(const Tensor &a)
{
    double acc = 0.0;
    for (size_t i = 0; i < a.count(); i++) {
        acc += a[i];
    }
    return (float)acc;
}

float maxIn(const Tensor &a)
{
    if (a.count() == 0) {
        return -std::numeric_limits<float>::infinity();
    }
    float m = a[0];
    for (size_t i = 1; i < a.count(); i++) {
        m = std::max(m, a[i]);
    }
    return m;
}

float mean(const Tensor &a)
{
    return a.count() == 0 ? 0.0f : sum(a) / (float)a.count();
}

float rms(const Tensor &a)
{
    if (a.count() == 0) {
        return 0.0f;
    }
    /* 先减 max 再平方和: 避免大数值时溢出 (虽然本模块的数值范围很小, 但这是习惯) */
    const float m = maxIn(a);
    double acc = 0.0;
    for (size_t i = 0; i < a.count(); i++) {
        const double v = (double)a[i] - (double)m;
        acc += v * v;
    }
    return (float)std::sqrt(acc / (double)a.count());
}

float sigmoid(float x)
{
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float tanhFast(float x)
{
    return std::tanh(x);
}

float relu(float x)
{
    return x > 0.0f ? x : 0.0f;
}

float reluDeriv(float x)
{
    return x > 0.0f ? 1.0f : 0.0f;
}

float gelu(float x)
{
    /* 精确版 (erf), 本模块的规模下不需要近似 */
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678f));
}

float softmaxMax(const Tensor &a)
{
    return maxIn(a);
}

/* =========================================================================
 *  矩阵乘
 * ========================================================================= */

Tensor matMul(const Tensor &a, const Tensor &b)
{
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("matMul: a.cols != b.rows (" +
                                    std::to_string(a.cols()) + " vs " +
                                    std::to_string(b.rows()) + ")");
    }
    const size_t m = a.rows();
    const size_t k = a.cols();
    const size_t n = b.cols();
    Tensor out(m, n);
    const float *ad = a.data();
    const float *bd = b.data();
    float *od = out.data();
    /* i-k-j 循环: 对 b 的每一行做"乘一个标量加到 out 的整行", 访存连续 */
    for (size_t i = 0; i < m; i++) {
        float *orow = od + i * n;
        for (size_t p = 0; p < k; p++) {
            const float av = ad[i * k + p];
            if (av == 0.0f) {
                continue;
            }
            const float *brow = bd + p * n;
            for (size_t j = 0; j < n; j++) {
                orow[j] += av * brow[j];
            }
        }
    }
    return out;
}

Tensor matVec(const Tensor &a, const Tensor &v)
{
    if (a.cols() != v.count()) {
        throw std::invalid_argument("matVec: 形状不匹配");
    }
    const size_t m = a.rows();
    const size_t k = a.cols();
    Tensor out(m);
    const float *ad = a.data();
    const float *vd = v.data();
    float *od = out.data();
    for (size_t i = 0; i < m; i++) {
        double acc = 0.0;
        const float *row = ad + i * k;
        for (size_t p = 0; p < k; p++) {
            acc += (double)row[p] * (double)vd[p];
        }
        od[i] = (float)acc;
    }
    return out;
}

Tensor vecMat(const Tensor &v, const Tensor &a)
{
    if (v.count() != a.rows()) {
        throw std::invalid_argument("vecMat: 形状不匹配");
    }
    Tensor out(a.cols());
    out.zero();
    float *od = out.data();
    for (size_t i = 0; i < a.rows(); i++) {
        const float vi = v[i];
        if (vi == 0.0f) {
            continue;
        }
        const float *row = a.data() + i * a.cols();
        for (size_t j = 0; j < a.cols(); j++) {
            od[j] += vi * row[j];
        }
    }
    return out;
}

Tensor transpose(const Tensor &a)
{
    Tensor out(a.cols(), a.rows());
    for (size_t r = 0; r < a.rows(); r++) {
        for (size_t c = 0; c < a.cols(); c++) {
            out.at(c, r) = a.at(r, c);
        }
    }
    return out;
}

void addBiasInPlace(Tensor &t, const Tensor &bias)
{
    if (bias.count() != t.cols()) {
        throw std::invalid_argument("addBiasInPlace: 偏置长度不匹配");
    }
    const size_t rows = t.rows() > 0 ? t.rows() : 1;
    const size_t cols = t.cols();
    const float *bd = bias.data();
    float *d = t.data();
    for (size_t r = 0; r < rows; r++) {
        float *row = d + r * cols;
        for (size_t c = 0; c < cols; c++) {
            row[c] += bd[c];
        }
    }
}

void addRowInPlace(Tensor &t, const Tensor &row)
{
    addBiasInPlace(t, row);
}

/* =========================================================================
 *  激活 / 归一化
 * ========================================================================= */

void softmaxInPlace(Tensor &t)
{
    const float m = maxIn(t);
    double denom = 0.0;
    float *d = t.data();
    const size_t n = t.count();
    for (size_t i = 0; i < n; i++) {
        d[i] = std::exp(d[i] - m);
        denom += d[i];
    }
    if (denom <= 0.0) {
        denom = 1.0;
    }
    const float inv = (float)(1.0 / denom);
    for (size_t i = 0; i < n; i++) {
        d[i] *= inv;
    }
}

Tensor softmax(const Tensor &t)
{
    Tensor out = t;
    softmaxInPlace(out);
    return out;
}

void layerNormInPlace(Tensor &t, const Tensor &gamma, const Tensor &beta, float eps)
{
    const size_t rows = t.rows() > 0 ? t.rows() : 1;
    const size_t cols = t.cols();
    if (gamma.count() != cols || beta.count() != cols) {
        throw std::invalid_argument("layerNormInPlace: gamma/beta 长度不匹配");
    }
    float *d = t.data();
    for (size_t r = 0; r < rows; r++) {
        float *row = d + r * cols;
        double mu = 0.0;
        for (size_t c = 0; c < cols; c++) {
            mu += row[c];
        }
        mu /= (double)cols;
        double var = 0.0;
        for (size_t c = 0; c < cols; c++) {
            const double v = row[c] - mu;
            var += v * v;
        }
        var /= (double)cols;
        const float invStd = (float)(1.0 / std::sqrt(var + (double)eps));
        for (size_t c = 0; c < cols; c++) {
            row[c] = ((float)((double)row[c] - mu)) * invStd * gamma[c] + beta[c];
        }
    }
}

void rmsNormInPlace(Tensor &t, const Tensor &gamma, float eps)
{
    const size_t rows = t.rows() > 0 ? t.rows() : 1;
    const size_t cols = t.cols();
    if (gamma.count() != cols) {
        throw std::invalid_argument("rmsNormInPlace: gamma 长度不匹配");
    }
    float *d = t.data();
    for (size_t r = 0; r < rows; r++) {
        float *row = d + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) {
            acc += (double)row[c] * row[c];
        }
        const float inv = (float)(1.0 / std::sqrt(acc / (double)cols + (double)eps));
        for (size_t c = 0; c < cols; c++) {
            row[c] = row[c] * inv * gamma[c];
        }
    }
}

void addInPlace(Tensor &t, const Tensor &other)
{
    t.addScaled(other, 1.0f);
}

Tensor rowWeightedSum(const Tensor &weights, const Tensor &values)
{
    requireSameShape(weights, values, "rowWeightedSum");
    Tensor out = weights;
    float *od = out.data();
    const float *wd = weights.data();
    const float *vd = values.data();
    for (size_t i = 0; i < out.count(); i++) {
        od[i] = wd[i] * vd[i];
    }
    return out;
}

Tensor concatCols(const Tensor &a, const Tensor &b)
{
    if (a.rows() != b.rows()) {
        throw std::invalid_argument("concatCols: 行数不同");
    }
    Tensor out(a.rows(), a.cols() + b.cols());
    for (size_t r = 0; r < a.rows(); r++) {
        std::copy(a.data() + r * a.cols(), a.data() + (r + 1) * a.cols(),
                  out.data() + r * out.cols());
        std::copy(b.data() + r * b.cols(), b.data() + (r + 1) * b.cols(),
                  out.data() + r * out.cols() + a.cols());
    }
    return out;
}

Tensor sliceCols(const Tensor &a, size_t from, size_t to)
{
    if (to < from || to > a.cols()) {
        throw std::invalid_argument("sliceCols: 区间非法");
    }
    Tensor out(a.rows(), to - from);
    for (size_t r = 0; r < a.rows(); r++) {
        std::copy(a.data() + r * a.cols() + from, a.data() + r * a.cols() + to,
                  out.data() + r * out.cols());
    }
    return out;
}

Tensor broadcastRow(const Tensor &row, size_t rows)
{
    Tensor out(rows, row.count());
    for (size_t r = 0; r < rows; r++) {
        std::copy(row.data(), row.data() + row.count(), out.data() + r * out.cols());
    }
    return out;
}

/* =========================================================================
 *  Rng
 * ========================================================================= */

uint64_t Rng::next()
{
    m_state += 0x9E3779B97F4A7C15ull;
    uint64_t z = m_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float Rng::uniform01()
{
    /* 取高 24 位 -> [0,1) */
    return (float)((next() >> 40) * (1.0 / 16777216.0));
}

float Rng::uniform(float lo, float hi)
{
    return lo + (hi - lo) * uniform01();
}

float Rng::normal()
{
    if (m_hasSpare) {
        m_hasSpare = false;
        return m_spare;
    }
    /* Box-Muller: 两个均匀 -> 两个正态, 存一个备用 */
    float u1 = uniform01();
    float u2 = uniform01();
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    const float r = std::sqrt(-2.0f * std::log(u1));
    const float theta = 6.28318530718f * u2;
    m_spare = r * std::sin(theta);
    m_hasSpare = true;
    return r * std::cos(theta);
}

int Rng::randInt(int n)
{
    if (n <= 1) {
        return 0;
    }
    return (int)(next() % (uint64_t)n);
}

int Rng::sampleFrom(const float *probs, int n)
{
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 0.0f) {
            total += probs[i];
        }
    }
    if (total <= 0.0) {
        return randInt(n);
    }
    const double u = (double)uniform01() * total;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] <= 0.0f) {
            continue;
        }
        acc += probs[i];
        if (u < acc) {
            return i;
        }
    }
    return n - 1;
}

void Rng::addNoise(Tensor &t, float stdDev)
{
    float *d = t.data();
    for (size_t i = 0; i < t.count(); i++) {
        d[i] += stdDev * normal();
    }
}

/* =========================================================================
 *  参数初始化
 * ========================================================================= */

void initXavier(Tensor &t, int fanIn, int fanOut, Rng &rng)
{
    const float limit = std::sqrt(6.0f / (float)std::max(1, fanIn + fanOut));
    float *d = t.data();
    for (size_t i = 0; i < t.count(); i++) {
        d[i] = rng.uniform(-limit, limit);
    }
}

void initNormal(Tensor &t, float stdDev, Rng &rng)
{
    float *d = t.data();
    for (size_t i = 0; i < t.count(); i++) {
        d[i] = rng.normal() * stdDev;
    }
}

void initZero(Tensor &t)
{
    t.zero();
}

void initConst(Tensor &t, float v)
{
    t.fill(v);
}

} // namespace nn
} // namespace intl
