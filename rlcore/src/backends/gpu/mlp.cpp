
#include "mlp.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace rlcore {
namespace gpu {

struct DeviceMLP::State
{
    struct Layer
    {
        LayerSpec spec;
        GpuMatrix w;                 /* 权重：设备驻留（行补齐） */
        std::vector<float> b;        /* 偏置：主机侧（很小；算子要逐列广播） */
        std::vector<float> gb;       /* 偏置梯度：主机侧累加 */
        std::vector<float> vb;       /* 偏置 RMSProp 的二阶矩 */
        GpuAct pre;                  /* pre = W·x + b（Gelu 的反向要它） */
        GpuAct act;                  /* f(pre) */
    };
    std::size_t batch = 0;
    std::vector<Layer> layers;
    GpuAct xin;                      /* 输入副本（反向要用） */
    GpuAct dpre;                     /* 当前层的 f'(·)⊙dOut */
    GpuAct dact;                     /* 中间层的 dX（传给上一层） */
    bool vbSeeded = false;           /* 偏置的 v 是否已用 v0 播种（与权重同一条规矩） */
    std::string error;

    std::size_t inDim() const { return layers.empty() ? 0 : layers.front().spec.in; }
    std::size_t outDim() const { return layers.empty() ? 0 : layers.back().spec.out; }
};

DeviceMLP::DeviceMLP() = default;
DeviceMLP::~DeviceMLP() = default;
DeviceMLP::DeviceMLP(DeviceMLP&& other) noexcept : m_state(std::move(other.m_state)) {}
DeviceMLP& DeviceMLP::operator=(DeviceMLP&& other) noexcept
{
    m_state = std::move(other.m_state);
    return *this;
}

bool DeviceMLP::build(const std::vector<LayerSpec>& spec, std::size_t batch)
{
    if (spec.empty() || batch == 0) { return false; }
    for (std::size_t i = 0; i < spec.size(); i++) {
        if (spec[i].in == 0 || spec[i].out == 0) { return false; }
        if (i > 0 && spec[i].in != spec[i - 1].out) { return false; }
    }
    auto st = std::make_unique<State>();
    st->batch = batch;
    st->layers.resize(spec.size());
    if (!st->xin.resize(batch, spec.front().in)) { return false; }
    for (std::size_t i = 0; i < spec.size(); i++) {
        State::Layer &L = st->layers[i];
        L.spec = spec[i];
        std::vector<float> wz(L.spec.out * L.spec.in, 0.0f);
        if (!L.w.set(wz.data(), L.spec.out, L.spec.in)) { return false; }
        if (!L.pre.resize(batch, L.spec.out) || !L.act.resize(batch, L.spec.out)) { return false; }
        L.b.assign(L.spec.out, 0.0f);
        L.gb.assign(L.spec.out, 0.0f);
        L.vb.assign(L.spec.out, 0.0f);
    }
    std::size_t maxCols = 0;
    for (const State::Layer &L : st->layers) { maxCols = L.spec.out > maxCols ? L.spec.out : maxCols; }
    if (!st->dpre.resize(batch, maxCols) || !st->dact.resize(batch, maxCols)) { return false; }
    m_state = std::move(st);
    return true;
}

bool DeviceMLP::setWeights(std::size_t i, const float* w, const float* b)
{
    if (m_state == nullptr || i >= m_state->layers.size() || w == nullptr) { return false; }
    State::Layer &L = m_state->layers[i];
    if (!L.w.set(w, L.spec.out, L.spec.in)) { return false; }
    if (L.spec.bias && b != nullptr) {
        for (std::size_t k = 0; k < L.b.size(); k++) { L.b[k] = b[k]; }
    }
    return true;
}

bool DeviceMLP::forward(const GpuAct& x, GpuAct& y)
{
    State *s = m_state.get();
    if (s == nullptr || !x.valid()) { return false; }
    if (x.rows() != s->batch || x.cols() != s->inDim()) { return false; }
    /* xin = x（反向要用；不依赖调用方缓冲的生命周期） */
    if (!s->xin.valid() || s->xin.rows() != s->batch || s->xin.cols() != s->inDim()) {
        if (!s->xin.resize(s->batch, s->inDim())) { return false; }
    }
    if (!s->xin.zero() || !vec_add(x, s->xin)) { return false; }

    const GpuAct *cur = &s->xin;
    for (std::size_t i = 0; i < s->layers.size(); i++) {
        State::Layer &L = s->layers[i];
        if (!L.pre.zero() || !L.w.gemm_batch_acc(*cur, L.pre)) {
            s->error = "GEMM(W·x) 失败";
            return false;
        }
        if (L.spec.bias && !add_bias(L.pre, L.b.data())) {
            s->error = "bias 广播失败";
            return false;
        }
        switch (L.spec.act) {
        case Act::Linear:
            if (!L.act.zero() || !vec_add(L.pre, L.act)) { return false; }
            break;
        case Act::Tanh:
            if (!tanh_device(L.pre, L.act)) { return false; }
            break;
        case Act::Gelu:
            if (!gelu_forward(L.pre, L.act)) { return false; }
            break;
        case Act::Softmax:
            if (!softmax_rows_act(L.pre, L.act)) { return false; }
            break;
        default:
            s->error = "未知激活";
            return false;
        }
        cur = &L.act;
    }
    const State::Layer &last = s->layers.back();
    if (!y.valid() || y.rows() != s->batch || y.cols() != last.spec.out) {
        if (!y.resize(s->batch, last.spec.out)) { return false; }
    }
    return y.zero() && vec_add(last.act, y);
}

bool DeviceMLP::backward(const GpuAct& dOut, GpuAct& dX, bool accumulate)
{
    State *s = m_state.get();
    if (s == nullptr || !dOut.valid() || !dX.valid()) { return false; }
    if (dOut.rows() != s->batch || dOut.cols() != s->outDim()) { return false; }
    if (dX.rows() != s->batch || dX.cols() != s->inDim()) { return false; }

    const GpuAct *dCur = &dOut;
    for (std::size_t i = s->layers.size(); i-- > 0;) {
        State::Layer &L = s->layers[i];
        const GpuAct &inp = (i == 0) ? s->xin : s->layers[i - 1].act;
        if (!s->dpre.valid() || s->dpre.rows() != s->batch || s->dpre.cols() != L.spec.out) {
            if (!s->dpre.resize(s->batch, L.spec.out)) { return false; }
        }
        /* dPre = f'(·) ⊙ dOut。口径与生产层逐项一致：
           Gelu 是**特化类**（df 对 pre-activation），Tanh 走通用模板（df 对输出），
           Softmax 是特化类（`Softmax::jacobian_transpose_mul`，整行归一化）。 */
        switch (L.spec.act) {
        case Act::Linear:
            if (!s->dpre.zero() || !vec_add(*dCur, s->dpre)) { return false; }
            break;
        case Act::Tanh:
            if (!tanh_grad_device(L.act, *dCur, s->dpre)) { return false; }
            break;
        case Act::Gelu:
            if (!gelu_backward(L.pre, *dCur, s->dpre)) { return false; }
            break;
        case Act::Softmax:
            if (!softmax_rows_bwd_act(L.act, *dCur, s->dpre)) { return false; }
            break;
        default:
            s->error = "未知激活";
            return false;
        }
        /* gW 留设备（供 update），gB 回主机累加（只有 out 个数） */
        if (!L.w.gemm_batch_t_acc(s->dpre, inp, accumulate)) {
            s->error = "gW 失败";
            return false;
        }
        if (L.spec.bias) {
            std::vector<float> gbTmp(L.spec.out, 0.0f);
            if (!L.w.col_sum(s->dpre, gbTmp.data())) { return false; }
            for (std::size_t k = 0; k < L.gb.size(); k++) { L.gb[k] += gbTmp[k]; }
        }
        if (i == 0) {
            /* 第一层的 dX 直接累加进调用方缓冲（与 `MM::kikj` 的累加语义一致） */
            if (!L.w.gemm_batch_x_acc(s->dpre, dX)) {
                s->error = "dX 失败";
                return false;
            }
            break;
        }
        if (!s->dact.valid() || s->dact.rows() != s->batch || s->dact.cols() != L.spec.in) {
            if (!s->dact.resize(s->batch, L.spec.in)) { return false; }
        }
        if (!s->dact.zero()) { return false; }
        if (!L.w.gemm_batch_x_acc(s->dpre, s->dact)) {
            s->error = "dX 失败";
            return false;
        }
        dCur = &s->dact;
    }
    return true;
}

bool DeviceMLP::update(float lr, float rho, float eps, float v0, float decay, bool clip)
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    for (State::Layer &L : s->layers) {
        if (!L.w.rmsprop_update(lr, rho, eps, v0, decay, clip)) {
            s->error = "RMSProp(w) 失败";
            return false;
        }
        if (!L.spec.bias) { continue; }
        /* 偏置：主机侧同式更新。⚠ 这一小段仍在主机（每个 out 个标量），如实标注 ——
           要彻底设备化得给"向量"再做一套 rmsprop 核，等真成为瓶颈时再说。
           v 的播种与权重一致：冷启动(v=0)时首步更新是 lr·sign(g)/√(1-ρ)，与播种后不可比。 */
        if (!s->vbSeeded && v0 != 0.0f) {
            for (State::Layer &L2 : s->layers) {
                for (std::size_t k = 0; k < L2.vb.size(); k++) { L2.vb[k] = v0; }
            }
            s->vbSeeded = true;
        }
        /* 偏置向量也在主机：口径与张量一致（逐张量裁剪 + 权重衰减）。 */
        float scale = 1.0f;
        if (clip) {
            double n2 = 0.0;
            for (float x : L.gb) { n2 += (double)x * x; }
            scale = 1.0f / ((float)std::sqrt(n2) + 1e-8f);
        }
        for (std::size_t k = 0; k < L.b.size(); k++) {
            const float g = L.gb[k] * scale;
            L.vb[k] = rho * L.vb[k] + (1.0f - rho) * g * g;
            L.b[k] = (1.0f - decay) * L.b[k] - lr * g / (std::sqrt(L.vb[k]) + eps);
            L.gb[k] = 0.0f;
        }
    }
    return true;
}

bool DeviceMLP::readWeights(std::size_t i, float* w, float* b) const
{
    if (m_state == nullptr || i >= m_state->layers.size() || w == nullptr) { return false; }
    State::Layer &L = const_cast<State::Layer&>(m_state->layers[i]);
    if (!L.w.read_weights(w)) { return false; }
    if (b != nullptr) {
        for (std::size_t k = 0; k < L.b.size(); k++) { b[k] = L.b[k]; }
    }
    return true;
}

bool DeviceMLP::readGrads(std::size_t i, float* gw, float* gb) const
{
    if (m_state == nullptr || i >= m_state->layers.size() || gw == nullptr) { return false; }
    State::Layer &L = const_cast<State::Layer&>(m_state->layers[i]);
    if (!L.w.read_grad(gw)) { return false; }
    if (gb != nullptr) {
        for (std::size_t k = 0; k < L.gb.size(); k++) { gb[k] = L.gb[k]; }
    }
    return true;
}

bool DeviceMLP::zeroTensorGrads()
{
    if (m_state == nullptr) { return false; }
    for (State::Layer &L : m_state->layers) {
        if (!L.w.zero_grad()) { return false; }
    }
    return true;
}

bool DeviceMLP::zeroGrads()
{
    if (m_state == nullptr) { return false; }
    for (State::Layer &L : m_state->layers) { std::fill(L.gb.begin(), L.gb.end(), 0.0f); }
    return true;
}

std::size_t DeviceMLP::size() const { return m_state ? m_state->layers.size() : 0; }
std::size_t DeviceMLP::inDim() const { return m_state ? m_state->inDim() : 0; }
std::size_t DeviceMLP::outDim() const { return m_state ? m_state->outDim() : 0; }
std::size_t DeviceMLP::batch() const { return m_state ? m_state->batch : 0; }

const GpuAct& DeviceMLP::activation(std::size_t i) const
{
    static const GpuAct kEmpty;
    return (m_state && i < m_state->layers.size()) ? m_state->layers[i].act : kEmpty;
}

const GpuAct& DeviceMLP::preActivation(std::size_t i) const
{
    static const GpuAct kEmpty;
    return (m_state && i < m_state->layers.size()) ? m_state->layers[i].pre : kEmpty;
}

const char* DeviceMLP::last_error() const { return m_state ? m_state->error.c_str() : "DeviceMLP 未建链"; }

}  // namespace gpu
}  // namespace rlcore
