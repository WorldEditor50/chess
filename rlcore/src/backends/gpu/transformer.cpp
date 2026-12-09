#include "transformer.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

struct DeviceTransformer::Impl
{
    Spec spec;
    std::size_t dim = 0, heads = 0, ffn = 0, seq = 0, dk = 0;
    float eps = 1e-5f;
    float scale = 1.0f;   /* 1/√d_k */
    bool causal = true;
    bool built = false;
    std::string err;

    /* 前向缓冲 */
    GpuAct x, h1, q, k, v, qh, kh, vh, sh, ph, aoh, ao, o1, y1, h2, fpre, f, f2, out;
    GpuAct mu1, sig1, mu2, sig2;   /* LN 的逐行统计量（反向用） */
    /* 反向缓冲 */
    GpuAct dOut, dy1Ln, dy1, df, dfpre, dh1, dh2, dao, dAoh, dp, dsh, dqh, dkh, dvh;
    GpuAct dq, dk_b, dv, dx;
    GpuAct gg1, gb1, gg2, gb2;     /* LN 的 γ/β 梯度累加 */
    GpuAct scratchOut, scratchDx;  /* trainStepDevice 的设备侧出参（不回主机） */

    /* 权重（设备常驻） */
    GpuMatrix wq, wk, wv, wo, wup, wdown;
    /* 主机侧极小向量（γ/β/bias） */
    std::vector<float> ln1g, ln1b, ln2g, ln2b, bo, bup, bdown;
    std::vector<float> g_ln1g, g_ln1b, g_ln2g, g_ln2b, g_bo, g_bup, g_bdown;
    std::vector<float> wbuf, gbuf;   /* 权重/梯度回读的临时区 */

    bool fail(const char *what)
    {
        if (err.empty()) { err = what; }
        return false;
    }
};

namespace
{
#define REQ(expr)                       \
    do {                                \
        if (!(expr)) {                  \
            return s.fail(#expr);       \
        }                               \
    } while (0)
}  // namespace

DeviceTransformer::DeviceTransformer() : m_impl(new Impl()) {}
DeviceTransformer::~DeviceTransformer() = default;
DeviceTransformer::DeviceTransformer(DeviceTransformer &&other) noexcept = default;
DeviceTransformer &DeviceTransformer::operator=(DeviceTransformer &&other) noexcept = default;

bool DeviceTransformer::available() const { return probe().available; }
bool DeviceTransformer::built() const { return m_impl && m_impl->built; }
const char *DeviceTransformer::last_error() const
{
    return (m_impl && !m_impl->err.empty()) ? m_impl->err.c_str() : "";
}

std::size_t DeviceTransformer::paramCount() const
{
    Impl &s = *m_impl;
    if (!s.built) { return 0; }
    const std::size_t D = s.dim, F = s.ffn;
    /* LN1γ+β + Wq+Wk+Wv+Wo + o.b + up.W+up.b + down.W+down.b + LN2γ+β */
    return 2 * D + 4 * D * D + D + (F * D + F) + (D * F + D) + 2 * D;
}

bool DeviceTransformer::build(const Spec &spec)
{
    Impl &s = *m_impl;
    s.spec = spec;
    s.err.clear();
    s.built = false;
    if (!probe().available) { return s.fail("GPU 不可用（probe().available == false）"); }
    if (spec.dim == 0 || spec.heads == 0 || spec.ffnHidden == 0 || spec.seqLen == 0) {
        return s.fail("Spec 的 dim/heads/ffnHidden/seqLen 都必须 > 0");
    }
    if (spec.dim % spec.heads != 0) { return s.fail("dim % heads != 0"); }
    const std::size_t D = spec.dim, T = spec.seqLen, F = spec.ffnHidden, H = spec.heads;
    const std::size_t DK = D / H;
    s.dim = D; s.heads = H; s.ffn = F; s.seq = T; s.dk = DK;
    s.eps = spec.eps;
    s.causal = spec.causal;
    s.scale = 1.0f / std::sqrt((float)DK);

    /* 分配：失败会作为 false 返回，不会留下半构造对象。 */
    const bool okAlloc =
        s.x.resize(T, D) && s.h1.resize(T, D) && s.q.resize(T, D) && s.k.resize(T, D) &&
        s.v.resize(T, D) && s.qh.resize(T, DK) && s.kh.resize(T, DK) && s.vh.resize(T, DK) &&
        s.sh.resize(T, T) && s.ph.resize(T, T) && s.aoh.resize(T, DK) &&
        s.ao.resize(T, D) && s.o1.resize(T, D) && s.y1.resize(T, D) && s.h2.resize(T, D) &&
        s.fpre.resize(T, F) && s.f.resize(T, F) && s.f2.resize(T, D) && s.out.resize(T, D) &&
        s.mu1.resize(T, 1) && s.sig1.resize(T, 1) && s.mu2.resize(T, 1) && s.sig2.resize(T, 1) &&
        s.dOut.resize(T, D) && s.dy1Ln.resize(T, D) && s.dy1.resize(T, D) && s.df.resize(T, F) &&
        s.dfpre.resize(T, F) && s.dh1.resize(T, D) && s.dh2.resize(T, D) &&
        s.dao.resize(T, D) && s.dAoh.resize(T, DK) && s.dp.resize(T, T) &&
        s.dsh.resize(T, T) && s.dqh.resize(T, DK) && s.dkh.resize(T, DK) && s.dvh.resize(T, DK) &&
        s.dq.resize(T, D) && s.dk_b.resize(T, D) && s.dv.resize(T, D) && s.dx.resize(T, D) &&
        s.gg1.resize(1, D) && s.gb1.resize(1, D) && s.gg2.resize(1, D) && s.gb2.resize(1, D) &&
        s.scratchOut.resize(T, D) && s.scratchDx.resize(T, D);
    if (!okAlloc) { return s.fail("设备缓冲分配失败"); }

    s.ln1g.assign(D, 0.0f); s.ln1b.assign(D, 0.0f);
    s.ln2g.assign(D, 0.0f); s.ln2b.assign(D, 0.0f);
    s.bo.assign(D, 0.0f); s.bup.assign(F, 0.0f); s.bdown.assign(D, 0.0f);
    s.g_ln1g.assign(D, 0.0f); s.g_ln1b.assign(D, 0.0f);
    s.g_ln2g.assign(D, 0.0f); s.g_ln2b.assign(D, 0.0f);
    s.g_bo.assign(D, 0.0f); s.g_bup.assign(F, 0.0f); s.g_bdown.assign(D, 0.0f);
    s.built = true;
    return true;
}

bool DeviceTransformer::setParams(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("setParams 之前要先 build"); }
    const std::size_t D = s.dim, F = s.ffn;
    /* 极小向量：拷到主机缓存（内核里逐列广播用） */
    auto put = [](std::vector<float> &dst, const float *src) {
        if (src != nullptr) { dst.assign(src, src + dst.size()); }
    };
    put(s.ln1g, p.ln1Gamma); put(s.ln1b, p.ln1Beta);
    put(s.ln2g, p.ln2Gamma); put(s.ln2b, p.ln2Beta);
    put(s.bo, p.bo); put(s.bup, p.bUp); put(s.bdown, p.bDown);

    /* 权重的归一化替身：nullptr 视为"该权重不更新"（保持上一次的值） */
    const float *wq = p.wq, *wk = p.wk, *wv = p.wv, *wo = p.wo;
    const float *wup = p.wUp, *wdown = p.wDown;
    if (wq == nullptr || wk == nullptr || wv == nullptr || wo == nullptr || wup == nullptr ||
        wdown == nullptr) {
        return s.fail("setParams：六个权重矩阵都必须给");
    }
    if (!s.wq.set(wq, D, D)) { return s.fail("Wq set 失败"); }
    if (!s.wk.set(wk, D, D)) { return s.fail("Wk set 失败"); }
    if (!s.wv.set(wv, D, D)) { return s.fail("Wv set 失败"); }
    if (!s.wo.set(wo, D, D)) { return s.fail("Wo set 失败"); }
    if (!s.wup.set(wup, F, D)) { return s.fail("up.W set 失败"); }
    if (!s.wdown.set(wdown, D, F)) { return s.fail("down.W set 失败"); }
    return true;
}

bool DeviceTransformer::forward(const float *xHost, float *outHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forward 之前要先 build"); }
    if (xHost == nullptr || outHost == nullptr) { return s.fail("forward 的空指针参数"); }
    REQ(s.x.upload(xHost));
    REQ(forwardCore());
    REQ(s.out.download(outHost));
    return true;
}

bool DeviceTransformer::forwardTo(const GpuAct &xDev, GpuAct &outDev)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forwardTo 之前要先 build"); }
    if (!xDev.valid() || !outDev.valid() || xDev.rows() != s.seq || xDev.cols() != s.dim ||
        outDev.rows() != s.seq || outDev.cols() != s.dim) {
        return s.fail("forwardTo：x/out 必须是 (T,D) 的 GpuAct");
    }
    REQ(copy_cols_device(xDev, s.x, 0, 0, s.dim));
    REQ(forwardCore());
    REQ(copy_cols_device(s.out, outDev, 0, 0, s.dim));
    return true;
}

bool DeviceTransformer::forwardCore()
{
    Impl &s = *m_impl;
    const std::size_t H = s.heads, DK = s.dk, D = s.dim;

    /* --- LN1 → q/k/v --- */
    REQ(s.h1.zero());
    REQ(layernorm_forward(s.x, s.ln1g.data(), s.ln1b.data(), s.h1, s.mu1, s.sig1, s.eps));
    REQ(s.q.zero()); REQ(s.wq.gemm_batch_acc(s.h1, s.q));
    REQ(s.k.zero()); REQ(s.wk.gemm_batch_acc(s.h1, s.k));
    REQ(s.v.zero()); REQ(s.wv.gemm_batch_acc(s.h1, s.v));

    /* --- 逐头 attention（token 级：scores 是 T×T） --- */
    for (std::size_t h = 0; h < H; ++h) {
        const std::size_t off = h * DK;
        REQ(copy_cols_device(s.q, s.qh, off, 0, DK));
        REQ(copy_cols_device(s.k, s.kh, off, 0, DK));
        REQ(copy_cols_device(s.v, s.vh, off, 0, DK));
        REQ(s.sh.zero());
        REQ(mm_nt_device(s.qh, s.kh, s.sh, s.scale));
        if (s.causal) { REQ(mask_causal_device(s.sh)); }
        REQ(softmax_rows_act(s.sh, s.ph));
        REQ(s.aoh.zero());
        REQ(mm_nn_device(s.ph, s.vh, s.aoh, 1.0f));
        REQ(copy_cols_device(s.aoh, s.ao, 0, off, DK));
    }
    REQ(s.o1.zero());
    REQ(s.wo.gemm_batch_acc(s.ao, s.o1));
    if (!s.bo.empty()) { REQ(add_bias(s.o1, s.bo.data())); }

    /* --- 残差 1：y1 = x + o1 --- */
    REQ(copy_cols_device(s.x, s.y1, 0, 0, D));
    REQ(vec_add(s.o1, s.y1));

    /* --- LN2 → FFN(GeLU) --- */
    REQ(s.h2.zero());
    REQ(layernorm_forward(s.y1, s.ln2g.data(), s.ln2b.data(), s.h2, s.mu2, s.sig2, s.eps));
    REQ(s.fpre.zero());
    REQ(s.wup.gemm_batch_acc(s.h2, s.fpre));
    if (!s.bup.empty()) { REQ(add_bias(s.fpre, s.bup.data())); }
    REQ(s.f.zero());
    REQ(gelu_forward(s.fpre, s.f));
    REQ(s.f2.zero());
    REQ(s.wdown.gemm_batch_acc(s.f, s.f2));
    if (!s.bdown.empty()) { REQ(add_bias(s.f2, s.bdown.data())); }

    /* --- 残差 2：out = y1 + f2 = x + o1 + f2 --- */
    REQ(copy_cols_device(s.x, s.out, 0, 0, D));
    REQ(vec_add(s.o1, s.out));
    REQ(vec_add(s.f2, s.out));
    return true;
}

bool DeviceTransformer::backward(const float *dOutHost, float *dXHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backward 之前要先 build"); }
    if (dOutHost == nullptr) { return s.fail("backward 的空指针参数"); }
    REQ(s.dOut.upload(dOutHost));
    REQ(backwardCore());
    if (dXHost != nullptr) { REQ(s.dx.download(dXHost)); }
    return true;
}

bool DeviceTransformer::backwardTo(const GpuAct &dOutDev, GpuAct &dXDev)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backwardTo 之前要先 build"); }
    if (!dOutDev.valid() || dOutDev.rows() != s.seq || dOutDev.cols() != s.dim) {
        return s.fail("backwardTo：dOut 必须是 (T,D) 的 GpuAct");
    }
    REQ(copy_cols_device(dOutDev, s.dOut, 0, 0, s.dim));
    REQ(backwardCore());
    if (dXDev.valid()) { REQ(copy_cols_device(s.dx, dXDev, 0, 0, s.dim)); }
    return true;
}

bool DeviceTransformer::backwardCore()
{
    Impl &s = *m_impl;
    const std::size_t H = s.heads, DK = s.dk;

    /* --- FFN 反向 --- */
    REQ(s.wdown.gemm_batch_t_acc(s.dOut, s.f));
    std::fill(s.g_bdown.begin(), s.g_bdown.end(), 0.0f);
    REQ(s.wdown.col_sum(s.dOut, s.g_bdown.data()));
    REQ(s.df.zero());
    REQ(s.wdown.gemm_batch_x_acc(s.dOut, s.df));
    REQ(s.dfpre.zero());
    REQ(gelu_backward(s.fpre, s.df, s.dfpre));
    REQ(s.wup.gemm_batch_t_acc(s.dfpre, s.h2));
    std::fill(s.g_bup.begin(), s.g_bup.end(), 0.0f);
    REQ(s.wup.col_sum(s.dfpre, s.g_bup.data()));
    REQ(s.dh2.zero());
    REQ(s.wup.gemm_batch_x_acc(s.dfpre, s.dh2));

    /* --- LN2 反向（γ/β 梯度累加进 gg2/gb2） --- */
    REQ(s.gg2.zero()); REQ(s.gb2.zero());
    REQ(s.dy1Ln.zero());
    REQ(layernorm_backward(s.dh2, s.y1, s.ln2g.data(), s.mu2, s.sig2, s.dy1Ln, s.gg2, s.gb2));

    /* --- 残差 1 的上游：dy1 = dOut + d(LN2 输入) --- */
    REQ(copy_cols_device(s.dOut, s.dy1, 0, 0, s.dim));
    REQ(vec_add(s.dy1Ln, s.dy1));

    /* --- 注意力输出投影反向 --- */
    REQ(s.wo.gemm_batch_t_acc(s.dy1, s.ao));
    std::fill(s.g_bo.begin(), s.g_bo.end(), 0.0f);
    REQ(s.wo.col_sum(s.dy1, s.g_bo.data()));
    REQ(s.dao.zero());
    REQ(s.wo.gemm_batch_x_acc(s.dy1, s.dao));

    /* --- 逐头 attention 反向 ---
       ⚠ qh/kh/vh/sh/ph 是**逐头复用**的临时缓冲，前向结束时它们只保留最后一个头的值，
       所以反向必须**逐头重算一遍前向**（拷切片 → scores → 掩码 → softmax），
       否则每个头都会用错头的 q/k/v/p（本轮实测的正是这个错：Wv/Wq/Wk 全红、Wo 全绿）。 */
    REQ(s.dq.zero()); REQ(s.dk_b.zero()); REQ(s.dv.zero());
    for (std::size_t h = 0; h < H; ++h) {
        const std::size_t off = h * DK;
        REQ(copy_cols_device(s.q, s.qh, off, 0, DK));
        REQ(copy_cols_device(s.k, s.kh, off, 0, DK));
        REQ(copy_cols_device(s.v, s.vh, off, 0, DK));
        REQ(s.sh.zero());
        REQ(mm_nt_device(s.qh, s.kh, s.sh, s.scale));
        if (s.causal) { REQ(mask_causal_device(s.sh)); }
        REQ(softmax_rows_act(s.sh, s.ph));
        REQ(copy_cols_device(s.dao, s.dAoh, off, 0, DK));
        /* dP = dAo·Vᵀ ; dV = Pᵀ·dAo */
        REQ(s.dp.zero());
        REQ(mm_nt_device(s.dAoh, s.vh, s.dp, 1.0f));
        REQ(s.dvh.zero());
        REQ(mm_tn_device(s.ph, s.dAoh, s.dvh, 1.0f));
        REQ(copy_cols_device(s.dvh, s.dv, 0, off, DK));
        /* dS = softmax 的雅可比转置；dQ = dS·K·scale ; dK = dSᵀ·Q·scale
           ⚠ dS 是 (T,T)、K 是 (T,dk)：dQ 是 **mm_nn**（不是 nt）。 */
        REQ(s.dsh.zero());
        REQ(softmax_rows_bwd_act(s.ph, s.dp, s.dsh));
        REQ(s.dqh.zero());
        REQ(mm_nn_device(s.dsh, s.kh, s.dqh, s.scale));
        REQ(s.dkh.zero());
        REQ(mm_tn_device(s.dsh, s.qh, s.dkh, s.scale));
        REQ(copy_cols_device(s.dqh, s.dq, 0, off, DK));
        REQ(copy_cols_device(s.dkh, s.dk_b, 0, off, DK));
    }
    REQ(s.wq.gemm_batch_t_acc(s.dq, s.h1));
    REQ(s.wk.gemm_batch_t_acc(s.dk_b, s.h1));
    REQ(s.wv.gemm_batch_t_acc(s.dv, s.h1));
    REQ(s.dh1.zero());
    REQ(s.wq.gemm_batch_x_acc(s.dq, s.dh1));
    REQ(s.wk.gemm_batch_x_acc(s.dk_b, s.dh1));
    REQ(s.wv.gemm_batch_x_acc(s.dv, s.dh1));

    /* --- LN1 反向 + 残差直通 ---
       计算图是 x → LN1 → attn →（y1 = x + attn），所以 dL/dx 有两路：
         dL/dy1（残差直通） + dL/dh1·(dLN1/dx)
       漏掉前者时 LN1 反向的"行和为零"特性会让 dX 几乎完全错（本轮实测 0.382 vs −0.395）。 */
    REQ(s.gg1.zero()); REQ(s.gb1.zero());
    REQ(s.dx.zero());
    REQ(layernorm_backward(s.dh1, s.x, s.ln1g.data(), s.mu1, s.sig1, s.dx, s.gg1, s.gb1));
    REQ(vec_add(s.dy1, s.dx));
    return true;
}

bool DeviceTransformer::downloadWeights(HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadWeights 之前要先 build"); }
    const std::size_t D = s.dim, F = s.ffn;
    auto copyOut = [](const std::vector<float> &src, const float *&slot) {
        /* 只回读"调用方给了缓冲"的项；HostParams 是 const 指针，这里通过
           const_cast 写回用户自己的数组（与 HostGrads 的用法对称）。 */
        if (slot == nullptr) { return; }
        std::copy(src.begin(), src.end(), const_cast<float *>(slot));
    };
    /* 权重矩阵：GpuMatrix::read_weights 回读逻辑 [rows][cols] */
    auto matOut = [&s](GpuMatrix &m, const float *slot, std::size_t rows, std::size_t cols) {
        if (slot == nullptr) { return true; }
        s.wbuf.assign(rows * cols, 0.0f);
        if (!m.read_weights(s.wbuf.data())) { return false; }
        std::copy(s.wbuf.begin(), s.wbuf.begin() + (long)(rows * cols),
                  const_cast<float *>(slot));
        return true;
    };
    if (!matOut(s.wq, p.wq, D, D)) { return s.fail("读 Wq 失败"); }
    if (!matOut(s.wk, p.wk, D, D)) { return s.fail("读 Wk 失败"); }
    if (!matOut(s.wv, p.wv, D, D)) { return s.fail("读 Wv 失败"); }
    if (!matOut(s.wo, p.wo, D, D)) { return s.fail("读 Wo 失败"); }
    if (!matOut(s.wup, p.wUp, F, D)) { return s.fail("读 up.W 失败"); }
    if (!matOut(s.wdown, p.wDown, D, F)) { return s.fail("读 down.W 失败"); }
    copyOut(s.ln1g, p.ln1Gamma); copyOut(s.ln1b, p.ln1Beta);
    copyOut(s.ln2g, p.ln2Gamma); copyOut(s.ln2b, p.ln2Beta);
    copyOut(s.bo, p.bo); copyOut(s.bup, p.bUp); copyOut(s.bdown, p.bDown);
    return true;
}

bool DeviceTransformer::trainStepDevice(const GpuAct &x, const GpuAct &dOut, float lr, float rho,
                                        float eps, float decay, bool clip)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("trainStepDevice 之前要先 build"); }
    /* 全程设备端：激活与梯度都不回主机 */
    REQ(forwardTo(x, s.scratchOut));
    REQ(backwardTo(dOut, s.scratchDx));
    /* 梯度缓冲由 gemm_batch_t_acc 的覆盖语义写好；这里在设备上直接更新权重 */
    if (!s.wq.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) { return s.fail("Wq 更新失败"); }
    if (!s.wk.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) { return s.fail("Wk 更新失败"); }
    if (!s.wv.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) { return s.fail("Wv 更新失败"); }
    if (!s.wo.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) { return s.fail("Wo 更新失败"); }
    if (!s.wup.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) { return s.fail("up.W 更新失败"); }
    if (!s.wdown.rmsprop_update(lr, rho, eps, 0.0f, decay, clip)) {
        return s.fail("down.W 更新失败");
    }
    return true;
}

bool DeviceTransformer::downloadGrads(const HostGrads &g)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadGrads 之前要先 build"); }
    const std::size_t D = s.dim, F = s.ffn;
    auto mat = [&s](GpuMatrix &m, float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.gbuf.assign(rows * cols, 0.0f);
        if (!m.read_grad(s.gbuf.data())) { return false; }
        std::copy(s.gbuf.begin(), s.gbuf.begin() + (long)(rows * cols), dst);
        return true;
    };
    auto vec = [](GpuAct &acc, float *dst) {
        if (dst == nullptr) { return true; }
        return acc.download(dst);
    };
    if (!mat(s.wq, g.wq, D, D)) { return s.fail("读 Wq 梯度失败"); }
    if (!mat(s.wk, g.wk, D, D)) { return s.fail("读 Wk 梯度失败"); }
    if (!mat(s.wv, g.wv, D, D)) { return s.fail("读 Wv 梯度失败"); }
    if (!mat(s.wo, g.wo, D, D)) { return s.fail("读 Wo 梯度失败"); }
    if (!mat(s.wup, g.wUp, F, D)) { return s.fail("读 up.W 梯度失败"); }
    if (!mat(s.wdown, g.wDown, D, F)) { return s.fail("读 down.W 梯度失败"); }
    if (!vec(s.gg1, g.ln1Gamma)) { return s.fail("读 ln1.γ 梯度失败"); }
    if (!vec(s.gb1, g.ln1Beta)) { return s.fail("读 ln1.β 梯度失败"); }
    if (!vec(s.gg2, g.ln2Gamma)) { return s.fail("读 ln2.γ 梯度失败"); }
    if (!vec(s.gb2, g.ln2Beta)) { return s.fail("读 ln2.β 梯度失败"); }
    /* bias 梯度是主机数组（col_sum 已经累加好了） */
    auto cp = [](const std::vector<float> &src, float *dst) {
        if (dst != nullptr) { std::copy(src.begin(), src.end(), dst); }
        return true;
    };
    (void)cp(s.g_bo, g.bo);
    (void)cp(s.g_bup, g.bUp);
    (void)cp(s.g_bdown, g.bDown);
    return true;
}

#undef REQ

}  // namespace gpu
}  // namespace RL
