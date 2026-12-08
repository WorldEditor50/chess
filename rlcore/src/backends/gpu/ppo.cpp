/*
 * gpu_ppo.cpp — HeadTrainer 的实现（见 gpu_ppo.hpp 的口径说明）。
 */
#include "ppo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace rlcore {
namespace gpu {

namespace {
double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}
}  // namespace

bool uploadFcLayerWeights(DeviceMLP &mlp, std::size_t layer, const float *w, const float *b)
{
    return mlp.setWeights(layer, w, b);
}

bool addFcLayerGrads(const DeviceMLP &mlp, std::size_t layer, float *gw, float *gb)
{
    if (!mlp.readGrads(layer, gw, gb)) { return false; }
    return true;
}

HeadTrainer::HeadTrainer() = default;
HeadTrainer::~HeadTrainer() = default;

bool HeadTrainer::build(const Spec &spec)
{
    m_batch = spec.batch;
    m_dmodel = spec.block.d_model;
    if (m_batch == 0 || m_dmodel == 0 || spec.head.empty()) {
        m_error = "HeadTrainer::build: 空的 batch/d_model/head";
        return false;
    }
    if (!m_moe.build(spec.experts, spec.block, m_batch)) {
        m_error = std::string("设备 MoE 建链失败: ") + m_moe.last_error();
        return false;
    }
    if (!m_head.build(spec.head, m_batch)) {
        m_error = std::string("设备头建链失败: ") + m_head.last_error();
        return false;
    }
    m_outCols = spec.head.back().out;
    bool ok = m_xa.resize(m_batch, m_dmodel) && m_trunk.resize(m_batch, m_dmodel) &&
              m_out.resize(m_batch, m_outCols) && m_dTrunk.resize(m_batch, m_dmodel) &&
              m_dx.resize(m_batch, m_dmodel) && m_dOut.resize(m_batch, m_outCols);
    if (ok) {
        ok = m_tgt.resize(m_batch, m_outCols) && m_sumT.resize(m_batch, 1) &&
             m_vals.resize(m_batch, 1);
    }
    if (!ok) { m_error = "GpuAct 分配失败"; }
    return ok;
}

bool HeadTrainer::forwardInternal(const float *states)
{
    if (states == nullptr) { m_error = "states 为空"; return false; }
    if (!m_xa.upload(states)) { m_error = "states 上传失败"; return false; }
    double t0 = nowMs();
    if (!m_moe.forward(m_xa, m_trunk)) {
        m_error = std::string("MoE 前向失败: ") + m_moe.last_error();
        return false;
    }
    const double t1 = nowMs();
    if (!m_head.forward(m_trunk, m_out)) {
        m_error = std::string("头前向失败: ") + m_head.last_error();
        return false;
    }
    const double t2 = nowMs();
    m_timing.fwdMoe += t1 - t0;
    m_timing.fwdHead += t2 - t1;
    return true;
}

bool HeadTrainer::forward(const float *states) { return forwardInternal(states); }

bool HeadTrainer::readOutput(float *out) const { return m_out.download(out); }

bool HeadTrainer::predict(const float *states, float *outPolicy)
{
    if (outPolicy == nullptr) { m_error = "outPolicy 为空"; return false; }
    if (!forwardInternal(states)) { return false; }
    return m_out.download(outPolicy);
}

bool HeadTrainer::readTrunkOutput(float *out) const { return m_trunk.download(out); }

bool HeadTrainer::beginStep()
{
    if (!m_moe.zeroTensorGrads() || !m_head.zeroTensorGrads()) {
        m_error = "清张量梯度失败";
        return false;
    }
    if (!m_moe.zeroVectorGrads() || !m_head.zeroGrads()) { m_error = "清向量梯度失败"; return false; }
    return true;
}

bool HeadTrainer::accumulateCE(const float *states, const float *target, double *ceSum,
                               double *ceMax, bool accumulateGrads)
{
    if (target == nullptr) { m_error = "target 为空"; return false; }
    /* 单批语义（默认）：本批的梯度自成一份，先清向量梯度 —— 与生产"每批从 g.zero() 开始"一致。
       多 epoch 语义（accumulateGrads=true）：由调用方先 `beginStep()`，这里**不清**。 */
    if (!accumulateGrads) {
        if (!m_moe.zeroVectorGrads() || !m_head.zeroGrads()) {
            m_error = "清梯失败（zeroVectorGrads/zeroGrads）";
            return false;
        }
    }
    if (!m_tgt.upload(target)) { m_error = "target 上传失败"; return false; }
    if (!row_sum(m_tgt, m_sumT)) { m_error = "row_sum 失败"; return false; }
    if (!forwardInternal(states)) { return false; }

    /* 损失（与 Loss::CrossEntropy::f + 生产的 ce 累加同口径）：-Σ t·ln(p + 1e-8) */
    const double tCe0 = nowMs();
    if (ceSum != nullptr || ceMax != nullptr) {
        std::vector<float> p(m_batch * m_outCols, 0.0f);
        if (!m_out.download(p.data())) { m_error = "头输出回读失败"; return false; }
        double total = 0.0, worst = 0.0;
        for (std::size_t b = 0; b < m_batch; b++) {
            double ce = 0.0;
            for (std::size_t i = 0; i < m_outCols; i++) {
                const double t = (double)target[b * m_outCols + i];
                if (t > 0.0) { ce -= t * std::log((double)p[b * m_outCols + i] + 1e-8); }
            }
            total += ce;
            worst = std::max(worst, ce);
        }
        if (ceSum != nullptr) { *ceSum = total; }
        if (ceMax != nullptr) { *ceMax = worst; }
    }
    m_timing.ceLoss += nowMs() - tCe0;

    /* 与生产一致：先给 e = −t/p，再由头里的 Softmax 层做雅可比转置
       （复合出来就是 p·Σt − t；这里**不能**直接喂复合结果，会多乘一次雅可比）。 */
    double tc0 = nowMs();
    if (!ce_raw_grad(m_out, m_tgt, m_dOut)) {
        m_error = "ce_raw_grad 失败";
        return false;
    }
    const double tc1 = nowMs();
    if (!m_dTrunk.zero() || !m_head.backward(m_dOut, m_dTrunk, accumulateGrads)) {
        m_error = std::string("头反向失败: ") + m_head.last_error();
        return false;
    }
    const double tc2 = nowMs();
    if (!m_dx.zero() || !m_moe.backward(m_dTrunk, m_dx, accumulateGrads)) {
        m_error = std::string("MoE 反向失败: ") + m_moe.last_error();
        return false;
    }
    const double tc3 = nowMs();
    m_timing.ceGrad += tc1 - tc0;
    m_timing.bwdHead += tc2 - tc1;
    m_timing.bwdMoe += tc3 - tc2;
    /* ⚠ L_aux **不在这里注入**：多 epoch 时会被注入多次（而生产是"所有 epoch 之后注入一次"）。
       由调用方在最后一批之后再调 `applyAuxGradient()`。 */
    return true;
}

bool HeadTrainer::accumulateMSE(const float *states, const float *valueTargets, double *mseSum,
                                 bool accumulateGrads)
{
    if (valueTargets == nullptr) { m_error = "valueTargets 为空"; return false; }
    if (m_outCols != 1) { m_error = "accumulateMSE 只支持 1 维输出"; return false; }
    if (!accumulateGrads && (!m_moe.zeroVectorGrads() || !m_head.zeroGrads())) {
        m_error = "清梯失败";
        return false;
    }
    if (!forwardInternal(states)) { return false; }
    /* 生产口径：err = v − clamp(target)；loss = err²；dv = err */
    if (!m_vals.upload(valueTargets)) { m_error = "valueTargets 上传失败"; return false; }
    if (!m_dOut.zero() || !sub_device(m_out, m_vals, m_dOut)) {
        m_error = "MSE 梯度失败";
        return false;
    }
    if (mseSum != nullptr) {
        std::vector<float> v(m_batch, 0.0f), t(m_batch, 0.0f);
        if (!m_out.download(v.data()) || !m_vals.download(t.data())) {
            m_error = "MSE 回读失败";
            return false;
        }
        double s = 0.0;
        for (std::size_t b = 0; b < m_batch; b++) {
            const double e = (double)v[b] - (double)t[b];
            s += e * e;
        }
        *mseSum = s;
    }
    if (!m_dTrunk.zero() || !m_head.backward(m_dOut, m_dTrunk, accumulateGrads)) {
        m_error = std::string("头反向失败: ") + m_head.last_error();
        return false;
    }
    if (!m_dx.zero() || !m_moe.backward(m_dTrunk, m_dx, accumulateGrads)) {
        m_error = std::string("MoE 反向失败: ") + m_moe.last_error();
        return false;
    }
    return true;
}

bool HeadTrainer::accumulateRaw(const float *states, const float *dOut)
{
    if (dOut == nullptr) { m_error = "dOut 为空"; return false; }
    if (!m_moe.zeroVectorGrads() || !m_head.zeroGrads()) { m_error = "清梯失败"; return false; }
    if (!m_dOut.upload(dOut)) { m_error = "dOut 上传失败"; return false; }
    if (!forwardInternal(states)) { return false; }
    if (!m_dTrunk.zero() || !m_head.backward(m_dOut, m_dTrunk)) {
        m_error = std::string("头反向失败: ") + m_head.last_error();
        return false;
    }
    if (!m_dx.zero() || !m_moe.backward(m_dTrunk, m_dx)) {
        m_error = std::string("MoE 反向失败: ") + m_moe.last_error();
        return false;
    }
    return true;
}

bool HeadTrainer::readHeadGrads(std::size_t layer, float *gw, float *gb) const
{
    return m_head.readGrads(layer, gw, gb);
}

bool HeadTrainer::benchMoe(int reps, double *fwdMs, double *bwdMs, double *wallMs)
{
    const double w0 = nowMs();
    if (reps <= 0) { return false; }
    double tf = 0.0, tb = 0.0;
    std::vector<float> sink(m_batch, 0.0f);
    /* ⚠ 先排空一次：下面的循环**不**回读任何东西，量到的是"主机侧把核发出去"的时间；
       队列里积压的活儿要到最后一次阻塞回读才结算。所以两种口径都要报：
         · 每次"发射"的时间（enqueue）
         · 总时间/次数（含最后一次排空的 drain）—— 这才是 GPU 的真实吞吐。 */
    if (!m_sumT.download(sink.data())) { return false; }
    for (int r = 0; r < reps; r++) {
        const double a0 = nowMs();
        if (!m_moe.forward(m_xa, m_trunk)) { return false; }
        const double a1 = nowMs();
        if (!m_dTrunk.zero() || !m_moe.backward(m_dTrunk, m_dx)) { return false; }
        const double a2 = nowMs();
        tf += a1 - a0;
        tb += a2 - a1;
    }
    if (!m_sumT.download(sink.data())) { return false; }   /* 排空：把队列里剩下的活儿结算掉 */
    const double wall = nowMs() - w0;
    if (fwdMs != nullptr) { *fwdMs = tf / reps; }
    if (bwdMs != nullptr) { *bwdMs = tb / reps; }
    if (wallMs != nullptr) { *wallMs = wall / reps; }
    return true;
}

bool HeadTrainer::applyAuxGradient()
{
    if (!(m_auxCoef > 0.0f)) { return true; }
    if (!m_moe.addAuxGradient(m_auxCoef)) {
        m_error = std::string("L_aux 注入失败: ") + m_moe.last_error();
        return false;
    }
    return true;
}

bool HeadTrainer::applyUpdate(float lr, float rho, float eps, float decay, bool clip, float v0)
{
    if (!m_moe.update(lr, rho, eps, v0, decay, clip)) {
        m_error = std::string("MoE RMSProp 失败: ") + m_moe.last_error();
        return false;
    }
    if (!m_head.update(lr, rho, eps, v0, decay, clip)) {
        m_error = std::string("头 RMSProp 失败: ") + m_head.last_error();
        return false;
    }
    return true;
}

}  // namespace gpu
}  // namespace rlcore
