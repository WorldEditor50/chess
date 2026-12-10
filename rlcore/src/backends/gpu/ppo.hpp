/*
 * gpu_ppo.hpp — PPO 的 **批量训练器**：把"MoE 骨干 + 若干全连接头"整条链放到设备上，
 * 一次前向 + 一次反向就把一个 batch 的权重梯度算完（梯度留在设备，回读后累加进生产层的 g）。
 *
 * 与生产路径的对应关系（口径必须逐条对齐，probe_gpu_learn_ab 逐项验证）：
 *
 *   actor : MoE(4×TB) → Tanh(1710→64) → Softmax(64→8100)
 *           loss   = -Σ_k t_k·ln(p_k + 1e-8)                （Loss::CrossEntropy::f）
 *           dlogit = p·(Σ_k t_k) − t                        （CE::df ∘ Softmax 雅可比转置）
 *   critic: MoE(4×TB) → Tanh(1710→64) → Linear(64→1)
 *           loss   = (v − clamp(target))²                    （Loss::MSE::f）
 *           dv     = v − clamp(target)                       （Loss::MSE::df）
 *
 * **不**在这里做的事：RMSProp、clipGrad、`usageBatch`/`lastLoss` 的批统计 ——
 * 它们留在生产的 `PPO::applyGradients()` 里，所以学习率/动量/裁剪口径与 CPU 完全同源。
 * 本训练器只保证"梯度累加得对"。
 *
 * 权重上传/梯度回写做成模板（`uploadMoEWeights` / `addMoEGrads`），对任意
 * `SparseMoE<TransformerBlock<...>,E,1>` 都成立，不写死 d_model/d_ff/头数。
 */
#ifndef RL_GPU_PPO_HPP
#define RL_GPU_PPO_HPP

#include <cstddef>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

#include "backend.hpp"
#include "block.hpp"
#include "mlp.hpp"

namespace RL {
namespace gpu {

/* ============================ 生产层 ↔ 设备 ============================ */

/* 把生产 MoE 的权重整套传到设备（门控 + 每个专家的 11 组张量/向量）。
   生产侧结构（`SparseMoE<TransformerBlock<...>,E,top>`）：
     wg [E][d_model]、bg [E]
     每个专家：attn.heads[h].{wq,wk,wv}、attn.wo、ffn_up.{w,b}、ffn_down.{w,b}、
               gamma1/beta1/gamma2/beta2
   用 `std::size(...)` 取长度，C 数组和 vector 都吃。 */
template <class MoE>
bool uploadMoEWeights(DeviceMoE &dev, const MoE &moe)
{
    bool ok = dev.setGate(moe.wg.data(), moe.bg.data());
    const std::size_t nExp = std::size(moe.experts);
    for (std::size_t k = 0; k < nExp && ok; k++) {
        const auto &tb = moe.experts[k];
        DeviceTB &dtb = dev.expert(k);
        const std::size_t nHead = std::size(tb.attn.heads);
        for (std::size_t h = 0; h < nHead && ok; h++) {
            ok = dtb.setTensor(TbTensor::Wq, h, tb.attn.heads[h].wq.data());
            ok = ok && dtb.setTensor(TbTensor::Wk, h, tb.attn.heads[h].wk.data());
            ok = ok && dtb.setTensor(TbTensor::Wv, h, tb.attn.heads[h].wv.data());
        }
        ok = ok && dtb.setTensor(TbTensor::Wo, 0, tb.attn.wo.data());
        ok = ok && dtb.setTensor(TbTensor::FfnUp, 0, tb.ffn_up.w.data());
        ok = ok && dtb.setTensor(TbTensor::FfnDown, 0, tb.ffn_down.w.data());
        ok = ok && dtb.setVector(TbVector::Gamma1, tb.gamma1.data());
        ok = ok && dtb.setVector(TbVector::Beta1, tb.beta1.data());
        ok = ok && dtb.setVector(TbVector::Gamma2, tb.gamma2.data());
        ok = ok && dtb.setVector(TbVector::Beta2, tb.beta2.data());
        ok = ok && dtb.setVector(TbVector::FfnUpBias, tb.ffn_up.b.data());
        ok = ok && dtb.setVector(TbVector::FfnDownBias, tb.ffn_down.b.data());
    }
    return ok;
}

/* 设备梯度 → 生产 MoE 的 g 数组（**累加**，与生产 `accumulateGrad` 的累加语义一致）。
   门控的 bg 梯度生产侧是 host 数组 `g_bg`，也在这里加。 */
template <class MoE>
bool addMoEGrads(const DeviceMoE &dev, MoE &moe)
{
    const std::size_t E = std::size(moe.experts);
    std::vector<float> wg(moe.g_wg.numel(), 0.0f), bg(E, 0.0f);
    if (!dev.readGateGrad(wg.data(), bg.data())) { return false; }
    for (std::size_t i = 0; i < wg.size(); i++) { moe.g_wg[i] += wg[i]; }
    for (std::size_t i = 0; i < bg.size(); i++) { moe.g_bg[i] += bg[i]; }

    for (std::size_t k = 0; k < E; k++) {
        auto &tb = moe.experts[k];
        const DeviceTB &dtb = dev.expert(k);
        std::vector<float> buf;
        /* 本批没被路由到的专家：设备侧没跑过 backward ⇒ 梯度缓冲还是 null，读回会失败。
           这种专家这一批的生产梯度本来就该保持 0（累加语义 = "不加"），所以跳过而不是报错。 */
        auto addT = [&](TbTensor t, std::size_t head, auto &dst) -> bool {
            buf.assign((std::size_t)dst.numel(), 0.0f);
            if (!dtb.readGradTensor(t, head, buf.data())) { return true; }
            for (std::size_t i = 0; i < (std::size_t)dst.numel(); i++) { dst[i] += buf[i]; }
            return true;
        };
        auto addV = [&](TbVector v, auto &dst) -> bool {
            buf.assign((std::size_t)dst.numel(), 0.0f);
            if (!dtb.readGradVector(v, buf.data())) { return true; }
            for (std::size_t i = 0; i < (std::size_t)dst.numel(); i++) { dst[i] += buf[i]; }
            return true;
        };
        const std::size_t nHead = std::size(tb.attn.heads);
        for (std::size_t h = 0; h < nHead; h++) {
            if (!addT(TbTensor::Wq, h, tb.attn.heads[h].g.wq)) { return false; }
            if (!addT(TbTensor::Wk, h, tb.attn.heads[h].g.wk)) { return false; }
            if (!addT(TbTensor::Wv, h, tb.attn.heads[h].g.wv)) { return false; }
        }
        if (!addT(TbTensor::Wo, 0, tb.attn.g.wo)) { return false; }
        if (!addT(TbTensor::FfnUp, 0, tb.ffn_up.g.w)) { return false; }
        if (!addT(TbTensor::FfnDown, 0, tb.ffn_down.g.w)) { return false; }
        if (!addV(TbVector::Gamma1, tb.g1.gamma)) { return false; }
        if (!addV(TbVector::Beta1, tb.g1.beta)) { return false; }
        if (!addV(TbVector::Gamma2, tb.g2.gamma)) { return false; }
        if (!addV(TbVector::Beta2, tb.g2.beta)) { return false; }
        if (!addV(TbVector::FfnUpBias, tb.ffn_up.g.b)) { return false; }
        if (!addV(TbVector::FfnDownBias, tb.ffn_down.g.b)) { return false; }
    }
    return true;
}

/* 设备权重 → 生产 MoE（只在"存档 / 交给 CPU 推理"时用，不是每步）。 */
template <class MoE>
bool downloadMoEWeights(const DeviceMoE &dev, MoE &moe)
{
    std::vector<float> wg(moe.wg.numel(), 0.0f), bg(std::size(moe.experts), 0.0f);
    if (!dev.readGate(wg.data(), bg.data())) { return false; }
    for (std::size_t i = 0; i < wg.size(); i++) { moe.wg[i] = wg[i]; }
    for (std::size_t i = 0; i < bg.size(); i++) { moe.bg[i] = bg[i]; }
    const std::size_t nExp = std::size(moe.experts);
    for (std::size_t k = 0; k < nExp; k++) {
        auto &tb = moe.experts[k];
        const DeviceTB &dtb = dev.expert(k);
        std::vector<float> buf;
        auto getT = [&](TbTensor t, std::size_t head, auto &dst) -> bool {
            buf.assign((std::size_t)dst.numel(), 0.0f);
            if (!dtb.readTensor(t, head, buf.data())) { return false; }
            for (std::size_t i = 0; i < (std::size_t)dst.numel(); i++) { dst[i] = buf[i]; }
            return true;
        };
        auto getV = [&](TbVector v, auto &dst) -> bool {
            buf.assign((std::size_t)dst.numel(), 0.0f);
            if (!dtb.readVector(v, buf.data())) { return false; }
            for (std::size_t i = 0; i < (std::size_t)dst.numel(); i++) { dst[i] = buf[i]; }
            return true;
        };
        const std::size_t nHead = std::size(tb.attn.heads);
        for (std::size_t h = 0; h < nHead; h++) {
            if (!getT(TbTensor::Wq, h, tb.attn.heads[h].wq)) { return false; }
            if (!getT(TbTensor::Wk, h, tb.attn.heads[h].wk)) { return false; }
            if (!getT(TbTensor::Wv, h, tb.attn.heads[h].wv)) { return false; }
        }
        if (!getT(TbTensor::Wo, 0, tb.attn.wo)) { return false; }
        if (!getT(TbTensor::FfnUp, 0, tb.ffn_up.w)) { return false; }
        if (!getT(TbTensor::FfnDown, 0, tb.ffn_down.w)) { return false; }
        if (!getV(TbVector::Gamma1, tb.gamma1)) { return false; }
        if (!getV(TbVector::Beta1, tb.beta1)) { return false; }
        if (!getV(TbVector::Gamma2, tb.gamma2)) { return false; }
        if (!getV(TbVector::Beta2, tb.beta2)) { return false; }
        if (!getV(TbVector::FfnUpBias, tb.ffn_up.b)) { return false; }
        if (!getV(TbVector::FfnDownBias, tb.ffn_down.b)) { return false; }
    }
    return true;
}

/* 生产全连接层 → 设备 / 设备梯度 → 生产层 g（累加）。layer 是 `iFcLayer`。 */
bool uploadFcLayerWeights(DeviceMLP &mlp, std::size_t layer, const float *w, const float *b);
bool addFcLayerGrads(const DeviceMLP &mlp, std::size_t layer, float *gw, float *gb);

/* ============================ 训练器 ============================ */

/* 一条"MoE + 全连接头"的链。actor/critic 各建一个。 */
class HeadTrainer
{
public:
    struct Spec
    {
        std::size_t experts = 0;
        DeviceTB::Spec block;          /* d_model / d_ff / heads */
        std::vector<LayerSpec> head;   /* 头：{(d_model,hid,Tanh),(hid,out,Softmax|Linear)} */
        std::size_t batch = 0;
    };

    HeadTrainer();
    ~HeadTrainer();
    HeadTrainer(const HeadTrainer &) = delete;
    HeadTrainer &operator=(const HeadTrainer &) = delete;

    bool build(const Spec &spec);
    DeviceMoE &moe() { return m_moe; }
    const DeviceMoE &moe() const { return m_moe; }
    DeviceMLP &head() { return m_head; }
    const DeviceMLP &head() const { return m_head; }

    /* 分项计时（毫秒，累计）。用来回答"一步里到底哪一段慢" —— 见 probe 的 PROBE_BREAKDOWN。 */
    struct Timing
    {
        double fwdMoe = 0.0;    /* MoE 骨干前向 */
        double fwdHead = 0.0;   /* 头前向（含 8100 维 softmax） */
        double ceLoss = 0.0;    /* 报 CE（现状：回读策略分布） */
        double ceGrad = 0.0;    /* CE 对 logits 的梯度 */
        double bwdHead = 0.0;   /* 头反向 */
        double bwdMoe = 0.0;    /* MoE 反向 */
        void reset() { *this = Timing(); }
    };
    const Timing &timing() const { return m_timing; }
    /* 微基准：只跑 reps 次 "MoE 前向 + 反向"（中间不夹别的工作），返回每次的毫秒数。
       用来区分"这条链本身慢"与"与主机段交替跑把 GPU 掉频了"。 */
    /* fwdMs/bwdMs 是**发射**时间（不含排队积压）；wallMs 是含最后一次排空的真实吞吐。 */
    bool benchMoe(int reps, double *fwdMs, double *bwdMs, double *wallMs = nullptr);
    void resetTiming() { m_timing.reset(); }

    /* **MoE 辅助负载损失**系数（= 生产 `PPO::moeAuxCoef`，默认 0.1）。
       设成 >0 时，每次 accumulate 会在 MoE 反向**之后**、优化器**之前**注入 L_aux 的梯度
       （与生产 `applyGradients` 里"先 addAuxGradient 再 RMSProp"的顺序一致）。
       0 表示不注入（探针里的老用例保持原样）。 */
    void setMoeAuxCoef(float coef) { m_auxCoef = coef; }
    float moeAuxCoef() const { return m_auxCoef; }

    std::size_t batch() const { return m_batch; }
    std::size_t outCols() const { return m_outCols; }
    const char *last_error() const { return m_error.c_str(); }

    /* states: [batch][d_model] 行主序（d_model = spec.block.d_model） */
    bool forward(const float *states);
    /* **推理快路径**：权重常驻设备，一次批量前向 + 只回读头输出（没有梯度、没有上传）。
       ⚠ `states` 必须是**恰好 batch() 行**（每层激活缓冲的 rows 在 build 时就定死了）；
       要换批大小就重建一条链（探针里就是这么量的）。B=1 时不会比 CPU 快，批大了才划算。 */
    bool predict(const float *states, float *outPolicy);
    /* 头的输出（[batch][outCols]，分布或标量）——前向之后可回读 */
    bool readOutput(float *out) const;
    /* 骨干（MoE）的输出 [batch][d_model] */
    bool readTrunkOutput(float *out) const;

    /* 一步（多 epoch）开始：清掉设备侧的**权重**梯度（张量 + 向量），之后用
       `accumulateCE(..., accumulateGrads=true)` 逐批累加，语义与生产 `g.zero()` + 多次
       `accumulateGrad` 完全一致。 */
    bool beginStep();

    /* 分类头（Softmax）的一条：前向 + CE 梯度 + 反向，梯度累加在设备。
       target: [batch][outCols] 行主序（稀疏目标未填处为 0）。
       ceSum / ceMax 可空：返回批内 Σ CE 与最大单样本 CE（与生产 lastActorLoss 同口径）。 */
    bool accumulateCE(const float *states, const float *target, double *ceSum = nullptr,
                      double *ceMax = nullptr, bool accumulateGrads = false);

    /* 回归头（Linear 1 维）的一条：前向 + MSE 梯度 + 反向。 */
    bool accumulateMSE(const float *states, const float *valueTargets, double *mseSum = nullptr,
                       bool accumulateGrads = false);

    /* 单一"给定输出梯度"的批量反向（诊断/自定义损失用）。 */
    bool accumulateRaw(const float *states, const float *dOut);

    /* 把设备侧的**头**梯度读回（设备梯度是"本批"的值，不是累加值）。 */
    bool readHeadGrads(std::size_t layer, float *gw, float *gb) const;

    /* **设备常驻优化器**：一次 accumulate 之后直接在这里更新权重与 v（都在设备上），
       口径与生产 `Optimize::RMSProp(..., clipGrad=true)` 一致：
         dw /= ‖dw‖+1e-8;  v = rho·v + (1-rho)·dw²;  w = (1-decay)·w − lr·dw/(√v+eps)
       调用它之后**不需要**回读梯度，也不需要回传权重（除非要存档/交给 CPU 推理）。 */
    /* L_aux 的梯度：**一次训练步只注入一次**（生产是在所有 epoch 之后调 addAuxGradient）。
       顺序：最后一次 accumulate 之后、`applyUpdate()` 之前。`moeAuxCoef<=0` 时是空操作。 */
    bool applyAuxGradient();

    bool applyUpdate(float lr, float rho, float eps, float decay = 0.0f, bool clip = true,
                     float v0 = 0.0f);

private:
    bool forwardInternal(const float *states);

    DeviceMoE m_moe;
    DeviceMLP m_head;
    GpuAct m_xa, m_trunk, m_out, m_dTrunk, m_dx;
    GpuAct m_tgt, m_sumT, m_dOut, m_vals;
    std::size_t m_batch = 0, m_dmodel = 0, m_outCols = 0;
    Timing m_timing;
    float m_auxCoef = 0.0f;
    std::string m_error;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_PPO_HPP
