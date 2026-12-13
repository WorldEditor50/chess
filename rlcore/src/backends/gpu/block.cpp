
#include "block.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace RL {
namespace gpu {

/* ============================== DeviceTB ============================== */

struct DeviceTB::State
{
    Spec spec;
    std::size_t batch = 0, dk = 0;
    std::vector<GpuMatrix> wq, wk, wv;
    GpuMatrix wo, wup, wdown;
    /* 主机侧的小向量（γ/β 与 FFN 的 bias）：数量是 d_model/d_ff 级别，逐列广播用。
       [A1] 主机侧仍是**权威值**（优化器在主机侧更新它们），但每次前向/反向不再把它们
       重传：`dG1/dB1/dG2/dB2/dUpB/dDownB` 是设备常驻副本，只有主机值变了
       （setVector / update）才置脏、下一次用到时上传一次。 */
    std::vector<float> g1, b1, g2, b2, bUp, bDown;
    std::vector<float> gg1, gb1, gg2, gb2, gUpB, gDownB;
    std::vector<float> vg1, vb1, vg2, vb2, vUpB, vDownB;
    GpuAct dG1, dB1, dG2, dB2, dUpB, dDownB;
    bool dirtyG1 = true, dirtyB1 = true, dirtyG2 = true, dirtyB2 = true;
    bool dirtyUpB = true, dirtyDownB = true;
    long long vectorSyncCount = 0;   /* 规则 7: 数"上传了几次"，给闸门断言用 */
    /* 设备侧向量梯度的累加器（LN 的两段） */
    GpuAct accG1, accB1, accG2, accB2;
    /* 激活与缓存 */
    GpuAct xin, xn1, xn2, preH, hidden, aall, attnOut, res1, out;
    GpuAct mu1, sig1, mu2, sig2;
    std::vector<GpuAct> q, k, v, z;
    GpuAct zh, hh, ehHead, dvh, dzhat, dzh, dqh, dkh;
    GpuAct dRes, dHidden, dPre, dXn2, dXn1, da;
    bool vSeeded = false;            /* 主机侧向量的 v 是否已用 v0 播种 */
    std::string error;

    /* 激活缓冲按**当前实际行数**排：MoE 会把 batch 拆成每路 ~16 行的子批，
       所以不能固定成 build 时的 batch（第一版就是这里把子批喂进 64 行的缓冲，
       forward 的形状检查直接拒绝，表现为"前向/反向失败"）。 */
    std::size_t rows = 0;

    bool ensureRows(std::size_t n)
    {
        if (n == 0) { return false; }
        if (n == rows && xin.valid()) { return true; }
        const std::size_t D = spec.d_model, F = spec.d_ff;
        if (!xin.resize(n, D) || !xn1.resize(n, D) || !xn2.resize(n, D)) { return false; }
        if (!preH.resize(n, F) || !hidden.resize(n, F)) { return false; }
        if (!aall.resize(n, D) || !attnOut.resize(n, D) || !res1.resize(n, D)) { return false; }
        if (!out.resize(n, D)) { return false; }
        if (!mu1.resize(n, 1) || !sig1.resize(n, 1) ||
            !mu2.resize(n, 1) || !sig2.resize(n, 1)) { return false; }
        const std::size_t H = spec.heads;
        q.resize(H); k.resize(H); v.resize(H); z.resize(H);
        for (std::size_t h = 0; h < H; h++) {
            if (!q[h].resize(n, dk) || !k[h].resize(n, dk) || !v[h].resize(n, dk)) { return false; }
            if (!z[h].resize(n, dk * dk)) { return false; }
        }
        if (!zh.resize(n, dk * dk) || !dzhat.resize(n, dk * dk) || !dzh.resize(n, dk * dk)) {
            return false;
        }
        if (!hh.resize(n, dk) || !ehHead.resize(n, dk) || !dvh.resize(n, dk) ||
            !dqh.resize(n, dk) || !dkh.resize(n, dk)) {
            return false;
        }
        if (!dRes.resize(n, D) || !dXn2.resize(n, D) || !dXn1.resize(n, D) || !da.resize(n, D)) {
            return false;
        }
        if (!dHidden.resize(n, F) || !dPre.resize(n, F)) { return false; }
        if (!accG1.resize(1, D) || !accB1.resize(1, D) || !accG2.resize(1, D) || !accB2.resize(1, D)) {
            return false;
        }
        rows = n;
        return true;
    }

    /* [A1] 把脏掉的主机向量同步到设备常驻副本（每个脏标记只上传一次）。
       形状固定 [1][cols]，与 rows 无关 ⇒ 在 build 里一次性分配。 */
    bool uploadOne(GpuAct &dev, std::vector<float> &host, bool &dirty, std::size_t cols)
    {
        if (!dirty) { return true; }
        if (!dev.valid() && !dev.resize(1, cols)) { return false; }
        if (dev.cols() != cols) { return false; }
        if (!dev.upload(host.data())) { return false; }
        dirty = false;
        ++vectorSyncCount;
        return true;
    }

    bool syncVectors()
    {
        const std::size_t D = spec.d_model, F = spec.d_ff;
        if (!uploadOne(dG1, g1, dirtyG1, D) || !uploadOne(dB1, b1, dirtyB1, D) ||
            !uploadOne(dG2, g2, dirtyG2, D) || !uploadOne(dB2, b2, dirtyB2, D) ||
            !uploadOne(dUpB, bUp, dirtyUpB, F) || !uploadOne(dDownB, bDown, dirtyDownB, D)) {
            return false;
        }
        return true;
    }

    /* 把设备上的 LN 梯度累加器搬进主机向量（并在设备侧清零）。
       调用于 backward 末尾 ⇒ "梯度在 backward 之后就能读"，不依赖 update()。 */
    bool fetchVectorGrads()    {
        const std::size_t D = spec.d_model;
        std::vector<float> t1(D), t2(D), t3(D), t4(D);
        if (!accG1.download(t1.data()) || !accB1.download(t2.data()) ||
            !accG2.download(t3.data()) || !accB2.download(t4.data())) {
            return false;
        }
        auto addHost = [](std::vector<float> &acc, const std::vector<float> &add) {
            for (std::size_t k = 0; k < acc.size() && k < add.size(); k++) { acc[k] += add[k]; }
        };
        addHost(gg1, t1);
        addHost(gb1, t2);
        addHost(gg2, t3);
        addHost(gb2, t4);
        return accG1.zero() && accB1.zero() && accG2.zero() && accB2.zero();
    }
};

DeviceTB::DeviceTB() = default;
DeviceTB::~DeviceTB() = default;
DeviceTB::DeviceTB(DeviceTB&& other) noexcept : m_state(std::move(other.m_state)) {}
DeviceTB& DeviceTB::operator=(DeviceTB&& other) noexcept
{
    m_state = std::move(other.m_state);
    return *this;
}

bool DeviceTB::build(const Spec& spec, std::size_t batch)
{
    if (spec.d_model == 0 || spec.d_ff == 0 || spec.heads == 0 || batch == 0) { return false; }
    if (spec.d_model % spec.heads != 0) { return false; }
    auto st = std::make_unique<State>();
    st->spec = spec;
    st->batch = batch;
    st->dk = spec.d_model / spec.heads;
    const std::size_t D = spec.d_model, F = spec.d_ff, H = spec.heads;
    st->wq.resize(H); st->wk.resize(H); st->wv.resize(H);
    std::vector<float> z(std::max(D * D, std::max(H ? st->dk * D : 0, F * D) * 2), 0.0f);
    for (std::size_t h = 0; h < H; h++) {
        std::vector<float> wz(st->dk * D, 0.0f);
        if (!st->wq[h].set(wz.data(), st->dk, D)) { return false; }
        if (!st->wk[h].set(wz.data(), st->dk, D)) { return false; }
        if (!st->wv[h].set(wz.data(), st->dk, D)) { return false; }
    }
    {
        std::vector<float> wz(D * D, 0.0f);
        if (!st->wo.set(wz.data(), D, D)) { return false; }
    }
    {
        std::vector<float> wz(F * D, 0.0f);
        if (!st->wup.set(wz.data(), F, D)) { return false; }
    }
    {
        std::vector<float> wz(D * F, 0.0f);
        if (!st->wdown.set(wz.data(), D, F)) { return false; }
    }
    st->g1.assign(D, 1.0f); st->b1.assign(D, 0.0f);
    st->g2.assign(D, 1.0f); st->b2.assign(D, 0.0f);
    st->bUp.assign(F, 0.0f); st->bDown.assign(D, 0.0f);
    st->gg1.assign(D, 0.0f); st->gb1.assign(D, 0.0f);
    st->gg2.assign(D, 0.0f); st->gb2.assign(D, 0.0f);
    st->gUpB.assign(F, 0.0f); st->gDownB.assign(D, 0.0f);
    st->vg1.assign(D, 0.0f); st->vb1.assign(D, 0.0f);
    st->vg2.assign(D, 0.0f); st->vb2.assign(D, 0.0f);
    st->vUpB.assign(F, 0.0f); st->vDownB.assign(D, 0.0f);
    if (!st->ensureRows(batch)) { return false; }
    if (!st->accG1.zero() || !st->accB1.zero() || !st->accG2.zero() || !st->accB2.zero()) { return false; }
    m_state = std::move(st);
    return true;
}

bool DeviceTB::setTensor(TbTensor t, std::size_t head, const float* w)
{
    State *s = m_state.get();
    if (s == nullptr || w == nullptr) { return false; }
    const std::size_t D = s->spec.d_model, F = s->spec.d_ff;
    switch (t) {
    case TbTensor::Wq: return head < s->wq.size() && s->wq[head].set(w, s->dk, D);
    case TbTensor::Wk: return head < s->wk.size() && s->wk[head].set(w, s->dk, D);
    case TbTensor::Wv: return head < s->wv.size() && s->wv[head].set(w, s->dk, D);
    case TbTensor::Wo: return s->wo.set(w, D, D);
    case TbTensor::FfnUp: return s->wup.set(w, F, D);
    case TbTensor::FfnDown: return s->wdown.set(w, D, F);
    default: return false;
    }
}

bool DeviceTB::setVector(TbVector v, const float* x)
{
    State *s = m_state.get();
    if (s == nullptr || x == nullptr) { return false; }
    const std::size_t D = s->spec.d_model, F = s->spec.d_ff;
    switch (v) {
    case TbVector::Gamma1: std::memcpy(s->g1.data(), x, D * sizeof(float)); s->dirtyG1 = true; return true;
    case TbVector::Beta1: std::memcpy(s->b1.data(), x, D * sizeof(float)); s->dirtyB1 = true; return true;
    case TbVector::Gamma2: std::memcpy(s->g2.data(), x, D * sizeof(float)); s->dirtyG2 = true; return true;
    case TbVector::Beta2: std::memcpy(s->b2.data(), x, D * sizeof(float)); s->dirtyB2 = true; return true;
    case TbVector::FfnUpBias:
        std::memcpy(s->bUp.data(), x, F * sizeof(float));
        s->dirtyUpB = true;
        return true;
    case TbVector::FfnDownBias:
        std::memcpy(s->bDown.data(), x, D * sizeof(float));
        s->dirtyDownB = true;
        return true;
    default: return false;
    }
}

bool DeviceTB::readTensor(TbTensor t, std::size_t head, float* w) const
{
    State *s = const_cast<State *>(m_state.get());
    if (s == nullptr || w == nullptr) { return false; }
    switch (t) {
    case TbTensor::Wq: return head < s->wq.size() && s->wq[head].read_weights(w);
    case TbTensor::Wk: return head < s->wk.size() && s->wk[head].read_weights(w);
    case TbTensor::Wv: return head < s->wv.size() && s->wv[head].read_weights(w);
    case TbTensor::Wo: return s->wo.read_weights(w);
    case TbTensor::FfnUp: return s->wup.read_weights(w);
    case TbTensor::FfnDown: return s->wdown.read_weights(w);
    default: return false;
    }
}

bool DeviceTB::readGradTensor(TbTensor t, std::size_t head, float* g) const
{
    State *s = const_cast<State *>(m_state.get());
    if (s == nullptr || g == nullptr) { return false; }
    switch (t) {
    case TbTensor::Wq: return head < s->wq.size() && s->wq[head].read_grad(g);
    case TbTensor::Wk: return head < s->wk.size() && s->wk[head].read_grad(g);
    case TbTensor::Wv: return head < s->wv.size() && s->wv[head].read_grad(g);
    case TbTensor::Wo: return s->wo.read_grad(g);
    case TbTensor::FfnUp: return s->wup.read_grad(g);
    case TbTensor::FfnDown: return s->wdown.read_grad(g);
    default: return false;
    }
}

bool DeviceTB::readVector(TbVector v, float* x) const
{
    State *s = const_cast<State *>(m_state.get());
    if (s == nullptr || x == nullptr) { return false; }
    const std::size_t D = s->spec.d_model, F = s->spec.d_ff;
    switch (v) {
    case TbVector::Gamma1: std::memcpy(x, s->g1.data(), D * sizeof(float)); return true;
    case TbVector::Beta1: std::memcpy(x, s->b1.data(), D * sizeof(float)); return true;
    case TbVector::Gamma2: std::memcpy(x, s->g2.data(), D * sizeof(float)); return true;
    case TbVector::Beta2: std::memcpy(x, s->b2.data(), D * sizeof(float)); return true;
    case TbVector::FfnUpBias: std::memcpy(x, s->bUp.data(), F * sizeof(float)); return true;
    case TbVector::FfnDownBias: std::memcpy(x, s->bDown.data(), D * sizeof(float)); return true;
    default: return false;
    }
}

bool DeviceTB::readGradVector(TbVector v, float* g) const
{
    State *s = m_state.get();
    if (s == nullptr || g == nullptr) { return false; }
    const std::size_t D = s->spec.d_model, F = s->spec.d_ff;
    switch (v) {
    case TbVector::Gamma1: std::memcpy(g, s->gg1.data(), D * sizeof(float)); return true;
    case TbVector::Beta1: std::memcpy(g, s->gb1.data(), D * sizeof(float)); return true;
    case TbVector::Gamma2: std::memcpy(g, s->gg2.data(), D * sizeof(float)); return true;
    case TbVector::Beta2: std::memcpy(g, s->gb2.data(), D * sizeof(float)); return true;
    case TbVector::FfnUpBias: std::memcpy(g, s->gUpB.data(), F * sizeof(float)); return true;
    case TbVector::FfnDownBias: std::memcpy(g, s->gDownB.data(), D * sizeof(float)); return true;
    default: return false;
    }
}

bool DeviceTB::forward(const GpuAct& x, GpuAct& outAct)
{
    State *s = m_state.get();
    if (s == nullptr || !x.valid()) { return false; }
    if (x.cols() != s->spec.d_model || x.rows() == 0 || x.rows() > s->batch) { return false; }
    if (!s->ensureRows(x.rows())) { s->error = "激活缓冲按子批重排失败"; return false; }
    const std::size_t H = s->spec.heads;
    const float invScale = 1.0f / std::sqrt((float)s->dk);

    /* xin = x */
    if (!s->xin.zero() || !vec_add(x, s->xin)) { s->error = "TB.forward: xin"; return false; }
    /* [A1] γ/β 与 FFN bias 留在设备上：只有主机值变过才上传一次 */
    if (!s->syncVectors()) { s->error = "TB.forward: 向量同步"; return false; }
    /* LN1 */
    if (!layernorm_forward_dev(s->xin, s->dG1, s->dB1, s->xn1, s->mu1, s->sig1)) {
        s->error = "TB.forward: LN1";
        return false;
    }
    /* MHA：15 头 */
    if (!s->aall.zero()) { s->error = "TB.forward: aall"; return false; }
    for (std::size_t h = 0; h < H; h++) {
        if (!s->q[h].zero() || !s->wq[h].gemm_batch_acc(s->xn1, s->q[h])) { s->error = "TB.forward: q"; return false; }
        if (!s->k[h].zero() || !s->wk[h].gemm_batch_acc(s->xn1, s->k[h])) { s->error = "TB.forward: k"; return false; }
        if (!s->v[h].zero() || !s->wv[h].gemm_batch_acc(s->xn1, s->v[h])) { s->error = "TB.forward: v"; return false; }
        if (!outer_device(s->q[h], s->k[h], s->zh, invScale)) { s->error = "TB.forward: outer"; return false; }
        if (!softmax_rows_act(s->zh, s->z[h])) { s->error = "TB.forward: softmax"; return false; }
        if (!matvec_device(s->z[h], s->v[h], s->hh, 1.0f)) { s->error = "TB.forward: matvec"; return false; }
        if (!copy_cols_device(s->hh, s->aall, 0, h * s->dk, s->dk)) { s->error = "TB.forward: copy_cols"; return false; }
    }
    if (!s->attnOut.zero() || !s->wo.gemm_batch_acc(s->aall, s->attnOut)) { s->error = "TB.forward: Wo"; return false; }
    /* 残差 1 */
    if (!s->res1.zero() || !vec_add(s->xin, s->res1) || !vec_add(s->attnOut, s->res1)) {
        s->error = "TB.forward: res1"; return false;
    }
    /* LN2 */
    if (!layernorm_forward_dev(s->res1, s->dG2, s->dB2, s->xn2, s->mu2, s->sig2)) {
        s->error = "TB.forward: LN2";
        return false;
    }
    /* FFN */
    if (!s->preH.zero() || !s->wup.gemm_batch_acc(s->xn2, s->preH)) { s->error = "TB.forward: up"; return false; }
    if (!add_bias_dev(s->preH, s->dUpB)) { s->error = "TB.forward: up bias"; return false; }
    if (!gelu_forward(s->preH, s->hidden)) { s->error = "TB.forward: gelu"; return false; }
    if (!outAct.valid() || outAct.rows() != s->rows || outAct.cols() != s->spec.d_model) {
        if (!outAct.resize(s->rows, s->spec.d_model)) { return false; }
    }
    if (!outAct.zero() || !s->wdown.gemm_batch_acc(s->hidden, outAct)) { s->error = "TB.forward: down"; return false; }
    if (!add_bias_dev(outAct, s->dDownB)) { s->error = "TB.forward: down bias"; return false; }
    /* 残差 2：o = res1 + ffn_out */
    if (!vec_add(s->res1, outAct)) { s->error = "TB.forward: res2"; return false; }
    if (!s->out.valid() || s->out.rows() != s->rows || s->out.cols() != s->spec.d_model) {
        if (!s->out.resize(s->rows, s->spec.d_model)) { return false; }
    }
    if (!s->out.zero() || !vec_add(outAct, s->out)) { return false; }
    return true;
}

bool DeviceTB::backward(const GpuAct& dOut, GpuAct& dX, bool accumulate)
{
    State *s = m_state.get();
    if (s == nullptr || !dOut.valid() || !dX.valid()) { return false; }
    if (dOut.cols() != s->spec.d_model || dOut.rows() == 0 || dOut.rows() > s->batch) { return false; }
    if (dX.rows() != dOut.rows() || dX.cols() != dOut.cols()) { return false; }
    if (!s->ensureRows(dOut.rows())) { s->error = "激活缓冲按子批重排失败"; return false; }
    /* [A1] 反向也要用 γ：若 update() 刚改过主机值，这里补一次上传（否则只在脏时发生） */
    if (!s->syncVectors()) { s->error = "TB.backward: 向量同步"; return false; }
    const std::size_t H = s->spec.heads;
    const float invScale = 1.0f / std::sqrt((float)s->dk);


    /* dRes = dOut */
    if (!s->dRes.zero() || !vec_add(dOut, s->dRes)) { return false; }
    /* FFN 反向：dHidden = W_downᵀ·dOut；gW_down = dOut·hiddenᵀ；gB_down = Σ dOut */
    if (!s->dHidden.zero() || !s->wdown.gemm_batch_x_acc(dOut, s->dHidden)) { return false; }
    if (!s->wdown.gemm_batch_t_acc(dOut, s->hidden, accumulate)) { return false; }
    {
        std::vector<float> tmp(s->spec.d_model, 0.0f);
        if (!s->wdown.col_sum(dOut, tmp.data())) { return false; }
        for (std::size_t k = 0; k < s->gDownB.size(); k++) { s->gDownB[k] += tmp[k]; }
    }
    if (!gelu_backward(s->preH, s->dHidden, s->dPre)) { return false; }
    if (!s->dXn2.zero() || !s->wup.gemm_batch_x_acc(s->dPre, s->dXn2)) { return false; }
    if (!s->wup.gemm_batch_t_acc(s->dPre, s->xn2, accumulate)) { return false; }
    {
        std::vector<float> tmp(s->spec.d_ff, 0.0f);
        if (!s->wup.col_sum(s->dPre, tmp.data())) { return false; }
        for (std::size_t k = 0; k < s->gUpB.size(); k++) { s->gUpB[k] += tmp[k]; }
    }
    /* LN2 反向（累加进 dRes） */
    if (!layernorm_backward_dev(s->dXn2, s->res1, s->dG2, s->mu2, s->sig2, s->dRes,
                                s->accG2, s->accB2)) {
        s->error = "LN2 反向失败";
        return false;
    }
    /* MHA 反向（x = xn1） */
    if (!s->da.zero() || !s->wo.gemm_batch_x_acc(s->dRes, s->da)) { return false; }
    if (!s->wo.gemm_batch_t_acc(s->dRes, s->aall, accumulate)) { return false; }
    if (!s->dXn1.zero()) { return false; }
    for (std::size_t h = 0; h < H; h++) {
        if (!copy_cols_device(s->da, s->ehHead, h * s->dk, 0, s->dk)) { return false; }
        if (!matvec_t_device(s->z[h], s->ehHead, s->dvh, 1.0f)) { return false; }
        if (!outer_device(s->ehHead, s->v[h], s->dzhat, 1.0f)) { return false; }
        if (!softmax_rows_bwd_act(s->z[h], s->dzhat, s->dzh)) { return false; }
        if (!matvec_device(s->dzh, s->k[h], s->dqh, invScale)) { return false; }
        if (!matvec_t_device(s->dzh, s->q[h], s->dkh, invScale)) { return false; }
        if (!s->wq[h].gemm_batch_x_acc(s->dqh, s->dXn1)) { return false; }
        if (!s->wk[h].gemm_batch_x_acc(s->dkh, s->dXn1)) { return false; }
        if (!s->wv[h].gemm_batch_x_acc(s->dvh, s->dXn1)) { return false; }
        if (!s->wq[h].gemm_batch_t_acc(s->dqh, s->xn1, accumulate)) { return false; }
        if (!s->wk[h].gemm_batch_t_acc(s->dkh, s->xn1, accumulate)) { return false; }
        if (!s->wv[h].gemm_batch_t_acc(s->dvh, s->xn1, accumulate)) { return false; }
    }
    /* LN1 反向：dX += dRes（残差）+ LN1(dXn1) */
    if (!vec_add(s->dRes, dX)) { return false; }
    if (!layernorm_backward_dev(s->dXn1, s->xin, s->dG1, s->mu1, s->sig1, dX,
                                s->accG1, s->accB1)) {
        s->error = "LN1 反向失败";
        return false;
    }
    /* 把 LN 的向量梯度搬回主机，让"backward 之后梯度即可读"成立 */
    if (!s->fetchVectorGrads()) { s->error = "向量梯度回搬失败"; return false; }
    return true;
}

bool DeviceTB::update(float lr, float rho, float eps, float v0, float decay, bool clip)
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    const std::size_t H = s->spec.heads;
    for (std::size_t h = 0; h < H; h++) {
        if (!s->wq[h].rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
        if (!s->wk[h].rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
        if (!s->wv[h].rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
    }
    if (!s->wo.rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
    if (!s->wup.rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
    if (!s->wdown.rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
    /* 向量梯度已在 backward() 末尾搬到主机（见 State::fetchVectorGrads） */
    if (!s->vSeeded && v0 != 0.0f) {
        std::fill(s->vg1.begin(), s->vg1.end(), v0);
        std::fill(s->vb1.begin(), s->vb1.end(), v0);
        std::fill(s->vg2.begin(), s->vg2.end(), v0);
        std::fill(s->vb2.begin(), s->vb2.end(), v0);
        std::fill(s->vUpB.begin(), s->vUpB.end(), v0);
        std::fill(s->vDownB.begin(), s->vDownB.end(), v0);
        s->vSeeded = true;
    }
    /* 向量梯度也在主机侧，但口径必须与张量一致：裁剪是**逐张量**的，所以每个向量
       自己算一次 1/(‖g‖+1e-8)，再走 v/w 公式（含权重衰减）。 */
    auto rmsHost = [&](std::vector<float> &w, std::vector<float> &g, std::vector<float> &v) {
        float scale = 1.0f;
        if (clip) {
            double n2 = 0.0;
            for (float x : g) { n2 += (double)x * x; }
            scale = 1.0f / ((float)std::sqrt(n2) + 1e-8f);
        }
        for (std::size_t k = 0; k < w.size(); k++) {
            const float gk = g[k] * scale;
            v[k] = rho * v[k] + (1.0f - rho) * gk * gk;
            w[k] = (1.0f - decay) * w[k] - lr * gk / (std::sqrt(v[k]) + eps);
            g[k] = 0.0f;
        }
    };
    rmsHost(s->g1, s->gg1, s->vg1);
    rmsHost(s->b1, s->gb1, s->vb1);
    rmsHost(s->g2, s->gg2, s->vg2);
    rmsHost(s->b2, s->gb2, s->vb2);
    rmsHost(s->bUp, s->gUpB, s->vUpB);
    rmsHost(s->bDown, s->gDownB, s->vDownB);
    /* [A1] 主机值是权威 ⇒ 设备副本过期；下一次 forward/backward 开头各上传一次 */
    s->dirtyG1 = s->dirtyB1 = s->dirtyG2 = s->dirtyB2 = true;
    s->dirtyUpB = s->dirtyDownB = true;
    return true;
}

bool DeviceTB::zeroTensorGrads()
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    for (std::size_t h = 0; h < s->spec.heads; h++) {
        if (!s->wq[h].zero_grad() || !s->wk[h].zero_grad() || !s->wv[h].zero_grad()) { return false; }
    }
    return s->wo.zero_grad() && s->wup.zero_grad() && s->wdown.zero_grad();
}

bool DeviceTB::zeroVectorGrads()
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    std::fill(s->gg1.begin(), s->gg1.end(), 0.0f);
    std::fill(s->gb1.begin(), s->gb1.end(), 0.0f);
    std::fill(s->gg2.begin(), s->gg2.end(), 0.0f);
    std::fill(s->gb2.begin(), s->gb2.end(), 0.0f);
    std::fill(s->gUpB.begin(), s->gUpB.end(), 0.0f);
    std::fill(s->gDownB.begin(), s->gDownB.end(), 0.0f);
    return true;
}

std::size_t DeviceTB::dModel() const { return m_state ? m_state->spec.d_model : 0; }
std::size_t DeviceTB::dFf() const { return m_state ? m_state->spec.d_ff : 0; }
std::size_t DeviceTB::heads() const { return m_state ? m_state->spec.heads : 0; }
std::size_t DeviceTB::batch() const { return m_state ? m_state->batch : 0; }
const char* DeviceTB::last_error() const { return m_state ? m_state->error.c_str() : "DeviceTB 未建"; }

long long DeviceTB::vectorSyncCount() const
{
    return m_state ? m_state->vectorSyncCount : 0;
}


/* ============================== DeviceMoE ============================== */

struct DeviceMoE::State
{
    std::size_t batch = 0, E = 0, D = 0;
    std::vector<DeviceTB> exps;
    GpuMatrix wg;                    /* 门控 (E × D) */
    std::vector<float> bg, gbg, vbg; /* 门控偏置（主机） */
    std::vector<float> counts;       /* 最近一次前向的每路样本数 */
    GpuAct xin, gle, gate, idxA, valA, orderA, countA, slotA, raw, dvalA, dgateA, dlogitA;
    std::vector<std::unique_ptr<GpuAct>> subX, subOut, subGrad, subDX;
    std::string error;
};

DeviceMoE::DeviceMoE() = default;
DeviceMoE::~DeviceMoE() = default;
DeviceMoE::DeviceMoE(DeviceMoE&& other) noexcept : m_state(std::move(other.m_state)) {}
DeviceMoE& DeviceMoE::operator=(DeviceMoE&& other) noexcept
{
    m_state = std::move(other.m_state);
    return *this;
}

bool DeviceMoE::build(std::size_t experts, const DeviceTB::Spec& spec, std::size_t batch)
{
    if (experts == 0 || batch == 0 || spec.d_model == 0) { return false; }
    auto st = std::make_unique<State>();
    st->batch = batch;
    st->E = experts;
    st->D = spec.d_model;
    st->exps.resize(experts);
    for (std::size_t e = 0; e < experts; e++) {
        if (!st->exps[e].build(spec, batch)) { return false; }
    }
    {
        std::vector<float> wz(experts * st->D, 0.0f);
        if (!st->wg.set(wz.data(), experts, st->D)) { return false; }
    }
    st->bg.assign(experts, 0.0f);
    st->gbg.assign(experts, 0.0f);
    st->vbg.assign(experts, 0.0f);
    st->counts.assign(experts, 0.0f);
    if (!st->xin.resize(batch, st->D)) { return false; }
    if (!st->gle.resize(batch, experts) || !st->gate.resize(batch, experts)) { return false; }
    if (!st->idxA.resize(batch, 1) || !st->valA.resize(batch, 1) || !st->slotA.resize(batch, 1)) {
        return false;
    }
    if (!st->orderA.resize(experts, batch) || !st->countA.resize(experts, 1)) { return false; }
    if (!st->raw.resize(batch, st->D)) { return false; }
    if (!st->dvalA.resize(batch, 1) || !st->dgateA.resize(batch, experts) ||
        !st->dlogitA.resize(batch, experts)) {
        return false;
    }
    st->subX.resize(experts); st->subOut.resize(experts);
    st->subGrad.resize(experts); st->subDX.resize(experts);
    m_state = std::move(st);
    return true;
}

bool DeviceMoE::setGate(const float* wg, const float* bg)
{
    State *s = m_state.get();
    if (s == nullptr || wg == nullptr) { return false; }
    if (!s->wg.set(wg, s->E, s->D)) { return false; }
    if (bg != nullptr) {
        for (std::size_t e = 0; e < s->E; e++) { s->bg[e] = bg[e]; }
    }
    return true;
}

bool DeviceMoE::readGate(float* wg, float* bg) const
{
    State *s = const_cast<State *>(m_state.get());
    if (s == nullptr) { return false; }
    if (wg != nullptr && !s->wg.read_weights(wg)) { return false; }
    if (bg != nullptr) {
        for (std::size_t e = 0; e < s->E; e++) { bg[e] = s->bg[e]; }
    }
    return true;
}

bool DeviceMoE::readGateGrad(float* wg, float* bg) const
{
    State *s = const_cast<State *>(m_state.get());
    if (s == nullptr) { return false; }
    if (wg != nullptr && !s->wg.read_grad(wg)) { return false; }
    if (bg != nullptr) {
        for (std::size_t e = 0; e < s->E; e++) { bg[e] = s->gbg[e]; }
    }
    return true;
}

DeviceTB& DeviceMoE::expert(std::size_t i)
{
    static DeviceTB kEmpty;
    return (m_state && i < m_state->exps.size()) ? m_state->exps[i] : kEmpty;
}
const DeviceTB& DeviceMoE::expert(std::size_t i) const
{
    static const DeviceTB kEmpty;
    return (m_state && i < m_state->exps.size()) ? m_state->exps[i] : kEmpty;
}

bool DeviceMoE::forward(const GpuAct& x, GpuAct& out)
{
    State *s = m_state.get();
    if (s == nullptr || !x.valid()) { return false; }
    if (x.rows() != s->batch || x.cols() != s->D) { return false; }
    if (!s->xin.zero() || !vec_add(x, s->xin)) { s->error = "MoE.forward: xin"; return false; }
    /* 门控：logits = wg·x + bg → softmax（每行 E 个） */
    if (!s->gle.zero() || !s->wg.gemm_batch_acc(s->xin, s->gle)) { s->error = "MoE.forward: gate GEMM"; return false; }
    if (!add_bias(s->gle, s->bg.data())) { s->error = "MoE.forward: gate bias"; return false; }
    if (!softmax_rows_act(s->gle, s->gate)) { s->error = "MoE.forward: gate softmax"; return false; }
    /* 路由 */
    if (!moe_route(s->gate, s->idxA, s->valA, s->E)) { s->error = "MoE.forward: route"; return false; }
    if (!moe_order(s->idxA, s->orderA, s->countA)) { s->error = "MoE.forward: order"; return false; }
    if (!moe_slot(s->idxA, s->slotA)) { s->error = "MoE.forward: slot"; return false; }
    if (!s->countA.download(s->counts.data())) { s->error = "MoE.forward: counts"; return false; }
    /* 按专家 gather 成子批 → 专家前向 → scatter 合成 */
    if (!s->raw.zero()) { s->error = "MoE.forward: raw zero"; return false; }
    for (std::size_t e = 0; e < s->E; e++) {
        const std::size_t c = (std::size_t)s->counts[e];
        if (c == 0) { continue; }
        /* ⚠ **复用**已有对象（原来每次前向都 make_unique 重建 ⇒ 每路专家每步 2 次
           cl_mem 分配/释放；实测这会显著拖慢后续核的发射）。形状不变时 `resize` 直接返回。 */
        if (!s->subX[e]) { s->subX[e] = std::make_unique<GpuAct>(); }
        if (!s->subOut[e]) { s->subOut[e] = std::make_unique<GpuAct>(); }
        if (!s->subX[e]->resize(c, s->D) || !s->subOut[e]->resize(c, s->D)) {
            s->error = "MoE.forward: sub act"; return false;
        }
        if (!moe_gather(s->xin, *s->subX[e], s->orderA, c, e, nullptr)) {
            s->error = "MoE.forward: gather"; return false;
        }
        if (!s->exps[e].forward(*s->subX[e], *s->subOut[e])) {
            s->error = std::string("MoE.forward: expert ") + std::to_string(e) + " → " +
                       s->exps[e].last_error();
            return false;
        }
        if (!moe_scatter(*s->subOut[e], s->raw, s->slotA, s->idxA, e, nullptr)) {
            s->error = "MoE.forward: scatter"; return false;
        }
    }
    /* out = gate[S]·raw */
    if (!out.valid() || out.rows() != s->batch || out.cols() != s->D) {
        if (!out.resize(s->batch, s->D)) { return false; }
    }
    return out.zero() && scale_rows(s->raw, s->valA, out);
}

bool DeviceMoE::backward(const GpuAct& dOut, GpuAct& dX, bool accumulate)
{
    State *s = m_state.get();
    if (s == nullptr || !dOut.valid() || !dX.valid()) { return false; }
    if (dOut.rows() != s->batch || dOut.cols() != s->D) { return false; }
    if (dX.rows() != s->batch || dX.cols() != s->D) { return false; }
    /* 门控梯度：dgate[S] = dOut·raw；dlogit = Jᵀ_softmax ⊙ dgate */
    if (!row_dot(dOut, s->raw, s->dvalA)) { s->error = "MoE.backward: row_dot"; return false; }
    if (!s->dgateA.zero() || !put_indexed(s->dgateA, s->idxA, s->dvalA, s->E)) { s->error = "MoE.backward: put_indexed"; return false; }
    if (!softmax_rows_bwd_act(s->gate, s->dgateA, s->dlogitA)) { s->error = "MoE.backward: softmax bwd"; return false; }
    /* dX += wgᵀ·dlogit；g_wg += dlogit·xᵀ；g_bg += Σ_row dlogit */
    if (!s->wg.gemm_batch_x_acc(s->dlogitA, dX)) { s->error = "MoE.backward: dX"; return false; }
    if (!s->wg.gemm_batch_t_acc(s->dlogitA, s->xin, accumulate)) { s->error = "MoE.backward: g_wg"; return false; }
    {
        std::vector<float> tmp(s->E, 0.0f);
        if (!s->wg.col_sum(s->dlogitA, tmp.data())) { return false; }
        for (std::size_t e = 0; e < s->E; e++) { s->gbg[e] += tmp[e]; }
    }
    /* 专家梯度：subGrad = gate[S]·dOut → 专家反向 → 归并 dX */

    for (std::size_t e = 0; e < s->E; e++) {
        const std::size_t c = (std::size_t)s->counts[e];
        if (c == 0) { continue; }
        /* 同 forward：复用而非重建。 */
        if (!s->subGrad[e]) { s->subGrad[e] = std::make_unique<GpuAct>(); }
        if (!s->subDX[e]) { s->subDX[e] = std::make_unique<GpuAct>(); }
        if (!s->subGrad[e]->resize(c, s->D) || !s->subDX[e]->resize(c, s->D)) { s->error = "MoE.backward: sub act"; return false; }
        if (!moe_gather(dOut, *s->subGrad[e], s->orderA, c, e, &s->valA)) { s->error = "MoE.backward: gather"; return false; }

        if (!s->subDX[e]->zero()) { s->error = "MoE.backward: subDX"; return false; }
        if (!s->exps[e].backward(*s->subGrad[e], *s->subDX[e], accumulate)) {

            s->error = std::string("MoE.backward: expert ") + std::to_string(e) + " → " +
                       s->exps[e].last_error();
            return false;
        }
        if (!moe_scatter(*s->subDX[e], dX, s->slotA, s->idxA, e, nullptr)) { return false; }
    }
    return true;
}

bool DeviceMoE::update(float lr, float rho, float eps, float v0, float decay, bool clip)
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    if (!s->wg.rmsprop_update(lr, rho, eps, v0, decay, clip)) { return false; }
    for (std::size_t e = 0; e < s->E; e++) {
        if (!s->exps[e].update(lr, rho, eps, v0, decay, clip)) { return false; }
    }
    /* 门控偏置（E 个标量）在主机：逐张量裁剪 + 权重衰减，与张量口径一致。 */
    float scale = 1.0f;
    if (clip) {
        double n2 = 0.0;
        for (float x : s->gbg) { n2 += (double)x * x; }
        scale = 1.0f / ((float)std::sqrt(n2) + 1e-8f);
    }
    for (std::size_t k = 0; k < s->bg.size(); k++) {
        const float g = s->gbg[k] * scale;
        s->vbg[k] = rho * s->vbg[k] + (1.0f - rho) * g * g;
        s->bg[k] = (1.0f - decay) * s->bg[k] - lr * g / (std::sqrt(s->vbg[k]) + eps);
        s->gbg[k] = 0.0f;
    }
    return true;
}

bool DeviceMoE::addAuxGradient(float coef)
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    if (!(coef > 0.0f)) { return true; }          /* 生产里 coef=0 就是"不注入" */
    if (!s->gate.valid() || !s->idxA.valid() || !s->countA.valid() || !s->xin.valid()) {
        s->error = "MoE.addAuxGradient: 还没有可用的前向缓存";
        return false;
    }
    std::vector<float> dz(s->E, 0.0f);
    if (!gpu::moe_aux_grad(s->wg, s->gate, s->idxA, s->countA, s->xin, s->E, coef, dz.data())) {
        s->error = "MoE.addAuxGradient: moe_aux_grad";
        return false;
    }
    /* 门控偏置的梯度在生产侧是主机数组，这里把 dz（E 个数）累加进去 */
    for (std::size_t e = 0; e < s->E; e++) { s->gbg[e] += dz[e]; }
    return true;
}
bool DeviceMoE::zeroTensorGrads()
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    if (!s->wg.zero_grad()) { return false; }
    for (std::size_t e = 0; e < s->E; e++) {
        if (!s->exps[e].zeroTensorGrads()) { return false; }
    }
    return true;
}

bool DeviceMoE::zeroVectorGrads()
{
    State *s = m_state.get();
    if (s == nullptr) { return false; }
    std::fill(s->gbg.begin(), s->gbg.end(), 0.0f);
    for (std::size_t e = 0; e < s->E; e++) {
        if (!s->exps[e].zeroVectorGrads()) { return false; }
    }
    return true;
}

std::size_t DeviceMoE::experts() const { return m_state ? m_state->E : 0; }
std::size_t DeviceMoE::batch() const { return m_state ? m_state->batch : 0; }
const std::vector<float>& DeviceMoE::loadCounts() const
{
    static const std::vector<float> kEmpty;
    return m_state ? m_state->counts : kEmpty;
}
bool DeviceMoE::downloadGate(float* gateOut) const
{
    if (m_state == nullptr || gateOut == nullptr) { return false; }
    return m_state->gate.download(gateOut);
}
bool DeviceMoE::downloadIdx(float* idxOut) const
{
    if (m_state == nullptr || idxOut == nullptr) { return false; }
    return m_state->idxA.download(idxOut);
}

bool DeviceMoE::downloadRaw(float* rawOut) const
{
    if (m_state == nullptr || rawOut == nullptr) { return false; }
    return m_state->raw.download(rawOut);
}

bool DeviceMoE::downloadXin(float* out) const
{
    if (m_state == nullptr || out == nullptr) { return false; }
    return m_state->xin.download(out);
}

bool DeviceMoE::downloadLogitGrad(float* out) const
{
    if (m_state == nullptr || out == nullptr) { return false; }
    return m_state->dlogitA.download(out);
}

const char* DeviceMoE::last_error() const { return m_state ? m_state->error.c_str() : "DeviceMoE 未建"; }

}  // namespace gpu
}  // namespace RL
