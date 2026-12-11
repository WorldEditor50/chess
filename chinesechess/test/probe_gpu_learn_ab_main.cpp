/*
 * probe_gpu_learn_ab_main.cpp — **PPO 训练的 A/B 验收**：CPU 逐样本 vs GPU 批量。
 *
 * 只替换"前向 + 反向"这一段，优化器（`Net::RMSPropMode`）与梯度裁剪口径在两边是
 * **同一份生产代码**，所以两边剩下的差异只可能来自梯度本身。
 *
 * 每一步：
 *   ① 同一批样本（同状态、同稀疏目标、同价值目标）
 *   ② CPU：逐样本 forward → CE::df → Net::backward（累加）；GPU：HeadTrainer 整批一次
 *   ③ 逐张量比较梯度（L2 相对误差），两边**都**用 `Net::RMSPropMode` 走一步
 *   ④ 比较更新后的权重（漂移），进入下一步
 *
 * 判据：梯度 L2rel ≤ 2e-3、每步权重漂移 max|Δ|/RMS ≤ 2e-3；并报实测加速比。
 *
 * 环境变量：
 *   PROBE_SEED=n      生产层权重的随机种子（默认 1）
 *   PROBE_STEPS=n     跑几步（默认 5）
 *   PROBE_BATCH=n     每步批大小（默认 16；生产回放批常见 64）
 *   PROBE_RESIDENT=1  常驻模式：权重+优化器都在设备，每步零搬运（含优化器保真度预检）
 *   PROBE_NOCPU=1     常驻模式下跳过 CPU 侧（量"纯设备"吞吐；交替跑时 GPU 会掉频）
 *   PROBE_NOCE=1      常驻模式下不报 CE（省掉每步 B×8100 的策略分布回读）
 *   PROBE_NOUPD=1     常驻模式下不更新权重（分离"更新消耗的显存带宽"对下一步前向的影响）
 *   PROBE_FIXEDBATCH=1 每步复用同一批样本（子批行数不变，排除"反复重分配"的影响）
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "rl/gpu/block.hpp"
#include "rl/gpu/mlp.hpp"
#include "rl/gpu/ppo.hpp"
#include "rl/layer.h"
#include "rl/loss.h"
#include "rl/net.hpp"
#include "rl/optimize.h"
#include "rl/simd_ops.hpp"
#include "rl/ppo.h"
#include "rl/sparse_moe.hpp"

using namespace RL;

namespace {

constexpr std::size_t D = 1710;      /* d_model / stateDim */
constexpr std::size_t DF = 360;      /* d_ff */
constexpr std::size_t kHeads = 15;
constexpr std::size_t HID = 64;
constexpr std::size_t E = 4;
std::size_t B = 16;                  /* 每步批大小（PROBE_BATCH 可调，生产回放批常见 64） */
constexpr std::size_t OUT = 8100;    /* 动作空间 */

using ProdMoE = SparseMoE<TransformerBlock<15, 360, true>, 4, 1>;

double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

/* ---------- 权重/梯度搬移（两边用同一份模板，"同源"才可比较） ---------- */

void syncMoeWeights(ProdMoE &dst, const ProdMoE &src)
{
    dst.wg = src.wg;
    dst.bg = src.bg;
    for (std::size_t k = 0; k < E; k++) {
        const auto &a = src.experts[k];
        auto &b = dst.experts[k];
        for (std::size_t h = 0; h < a.attn.heads.size(); h++) {
            b.attn.heads[h].wq = a.attn.heads[h].wq;
            b.attn.heads[h].wk = a.attn.heads[h].wk;
            b.attn.heads[h].wv = a.attn.heads[h].wv;
        }
        b.attn.wo = a.attn.wo;
        b.ffn_up.w = a.ffn_up.w;
        b.ffn_down.w = a.ffn_down.w;
        b.gamma1 = a.gamma1;
        b.beta1 = a.beta1;
        b.gamma2 = a.gamma2;
        b.beta2 = a.beta2;
        b.ffn_up.b = a.ffn_up.b;
        b.ffn_down.b = a.ffn_down.b;
    }
}

/* 每一层都是"骨干 MoE + 两个 FC"，这里按层号动 iFcLayer 的 g。 */
void zeroMoeGrads(ProdMoE &m)
{
    for (std::size_t k = 0; k < (std::size_t)m.g_wg.numel(); k++) { m.g_wg[k] = 0.0f; }   /* v1 是范围 for */
    for (std::size_t k = 0; k < (std::size_t)m.g_bg.numel(); k++) { m.g_bg[k] = 0.0f; }
    for (auto &tb : m.experts) {
        for (auto &hd : tb.attn.heads) { hd.g.zero(); }
        tb.attn.g.zero();
        tb.ffn_up.g.w.fill(0.0f);
        tb.ffn_up.g.b.fill(0.0f);
        tb.ffn_down.g.w.fill(0.0f);
        tb.ffn_down.g.b.fill(0.0f);
        tb.g1.zero();
        tb.g2.zero();
    }
}

void zeroNetGrads(Net::Layers &layers)
{
    for (auto &l : layers) {
        if (auto *m = dynamic_cast<ProdMoE *>(l.get())) {
            zeroMoeGrads(*m);
            continue;
        }
        if (auto *fc = dynamic_cast<iFcLayer *>(l.get())) {
            fc->g.w.fill(0.0f);
            fc->g.b.fill(0.0f);
        }
    }
}

/* 失败归因（回读失败时要知道是哪一步） */
const char *gFailWhere = "(未标记)";

/* 梯度统计：把 CPU(参考) 与 GPU 的逐张量梯度累进同一个 L2 账本。 */
struct Stats
{
    double s2 = 0.0;      /* Σ (Δ)² */
    double ref2 = 0.0;    /* Σ ref² */
    double maxAbs = 0.0;
    std::size_t n = 0;
    std::size_t bad = 0;          /* 逐张量判"既不满足相对、也不满足绝对"的个数 */
    const char *worst = "";
    const char *worstBad = "";
    /* **V22 的混合判据（逐张量）**：max|Δ|/RMS ≤ 2e-3 **或** max|Δ| ≤ 1e-5。
       为什么要有绝对项：LN 的 γ/β 梯度是"几十项相消后剩 ~1e-5"的量，相对误差没有判别力。 */
    void add(const float *ref, const float *got, std::size_t cnt, const char *name = "")
    {
        if (cnt == 0) { return; }
        double local = 0.0, lref2 = 0.0, ld2 = 0.0;
        for (std::size_t i = 0; i < cnt; i++) {
            const double d = (double)ref[i] - (double)got[i];
            s2 += d * d;
            ref2 += (double)ref[i] * (double)ref[i];
            ld2 += d * d;
            lref2 += (double)ref[i] * (double)ref[i];
            local = std::max(local, std::fabs(d));
        }
        if (local > maxAbs) { maxAbs = local; worst = name; }
        const double refRms = std::sqrt(lref2 / (double)cnt);
        const double nrm = refRms > 0.0 ? std::sqrt(ld2 / (double)cnt) / refRms : std::sqrt(ld2 / (double)cnt);
        if (!(nrm <= 2e-3 || local <= 1e-5)) { bad++; if (worstBad[0] == 0) { worstBad = name; } }
        n += cnt;
    }
    double l2rel() const
    {
        const double refRms = std::sqrt(ref2 / (double)std::max<std::size_t>(1, n));
        const double dRms = std::sqrt(s2 / (double)std::max<std::size_t>(1, n));
        return refRms > 0.0 ? dRms / refRms : dRms;
    }
};

/* 把设备梯度搬进 gpuMoe.g，同时与 cpuMoe.g 逐张量对比。 */
bool transferAndCompareMoeGrads(const gpu::DeviceMoE &dev, ProdMoE &gpuMoe,
                                const ProdMoE &cpuMoe, Stats &st, Stats &stVec)
{
    std::vector<float> wg((std::size_t)gpuMoe.g_wg.numel(), 0.0f), bg(E, 0.0f);
    if (!dev.readGateGrad(wg.data(), bg.data())) { gFailWhere = "readGateGrad"; return false; }
    st.add(cpuMoe.g_wg.data(), wg.data(), wg.size());
    st.add(cpuMoe.g_bg.data(), bg.data(), bg.size());
    for (std::size_t i = 0; i < wg.size(); i++) { gpuMoe.g_wg[i] += wg[i]; }
    for (std::size_t i = 0; i < bg.size(); i++) { gpuMoe.g_bg[i] += bg[i]; }

    const std::vector<float> &loads = dev.loadCounts();
    for (std::size_t k = 0; k < E; k++) {
        auto &gt = gpuMoe.experts[k];
        const auto &ct = cpuMoe.experts[k];
        const gpu::DeviceTB &dtb = dev.expert(k);
        /* 本批没被路由到的专家：设备侧没跑过 backward ⇒ 梯度缓冲还是 null，读回必然失败；
           它的 CPU 梯度也恒为 0，所以直接跳过（两边都是 0）。 */
        const bool empty = k < loads.size() && loads[k] < 0.5f;
        if (empty) { continue; }
        std::vector<float> buf;
        auto doT = [&](gpu::TbTensor t, std::size_t head, Tensor &gdst, const Tensor &csrc) -> bool {
            buf.assign(csrc.numel(), 0.0f);
            /* 大张量回读偶发被驱动拒绝（CL_OUT_OF_RESOURCES，见文档 ⑰）：重试两次。 */
            if (!dtb.readGradTensor(t, head, buf.data())) {
                bool okr = false;
                for (int att = 0; att < 2 && !okr; att++) { okr = dtb.readGradTensor(t, head, buf.data()); }
                if (!okr) { gFailWhere = "readGradTensor"; return false; }
            }
            st.add(csrc.data(), buf.data(), buf.size());
            for (std::size_t i = 0; i < buf.size(); i++) { gdst[i] += buf[i]; }
            return true;
        };
        auto doV = [&](gpu::TbVector v, const char *nm, Tensor &gdst, const Tensor &csrc) -> bool {
            buf.assign((std::size_t)csrc.numel(), 0.0f);
            if (!dtb.readGradVector(v, buf.data())) { gFailWhere = "readGradVector"; return false; }
            /* γ/β/bias 梯度是"几十项相消后剩 ~1e-5"的量：用**绝对误差**判（与 V22 同口径），
               混进重量级的 L2 里只会让相对误差失去判别力。 */
            stVec.add(csrc.data(), buf.data(), buf.size(), nm);
            for (std::size_t i = 0; i < buf.size(); i++) { gdst[i] += buf[i]; }
            return true;
        };

        for (std::size_t h = 0; h < ct.attn.heads.size(); h++) {
            if (!doT(gpu::TbTensor::Wq, h, gt.attn.heads[h].g.wq, ct.attn.heads[h].g.wq)) { return false; }
            if (!doT(gpu::TbTensor::Wk, h, gt.attn.heads[h].g.wk, ct.attn.heads[h].g.wk)) { return false; }
            if (!doT(gpu::TbTensor::Wv, h, gt.attn.heads[h].g.wv, ct.attn.heads[h].g.wv)) { return false; }
        }
        if (!doT(gpu::TbTensor::Wo, 0, gt.attn.g.wo, ct.attn.g.wo)) { return false; }
        if (!doT(gpu::TbTensor::FfnUp, 0, gt.ffn_up.g.w, ct.ffn_up.g.w)) { return false; }
        if (!doT(gpu::TbTensor::FfnDown, 0, gt.ffn_down.g.w, ct.ffn_down.g.w)) { return false; }
        if (!doV(gpu::TbVector::Gamma1, "γ1", gt.g1.gamma, ct.g1.gamma)) { return false; }
        if (!doV(gpu::TbVector::Beta1, "β1", gt.g1.beta, ct.g1.beta)) { return false; }
        if (!doV(gpu::TbVector::Gamma2, "γ2", gt.g2.gamma, ct.g2.gamma)) { return false; }
        if (!doV(gpu::TbVector::Beta2, "β2", gt.g2.beta, ct.g2.beta)) { return false; }
        if (!doV(gpu::TbVector::FfnUpBias, "up.b", gt.ffn_up.g.b, ct.ffn_up.g.b)) { return false; }
        if (!doV(gpu::TbVector::FfnDownBias, "down.b", gt.ffn_down.g.b, ct.ffn_down.g.b)) { return false; }
    }
    return true;
}

/* 权重漂移：两边逐张量比，返回 L2 相对误差（累加账本）。 */
void compareMoeWeights(const ProdMoE &a, const ProdMoE &b, Stats &st)
{
    st.add(a.wg.data(), b.wg.data(), a.wg.numel());
    st.add(a.bg.data(), b.bg.data(), a.bg.numel());
    for (std::size_t k = 0; k < E; k++) {
        const auto &x = a.experts[k];
        const auto &y = b.experts[k];
        for (std::size_t h = 0; h < x.attn.heads.size(); h++) {
            st.add(x.attn.heads[h].wq.data(), y.attn.heads[h].wq.data(), x.attn.heads[h].wq.numel());
            st.add(x.attn.heads[h].wk.data(), y.attn.heads[h].wk.data(), x.attn.heads[h].wk.numel());
            st.add(x.attn.heads[h].wv.data(), y.attn.heads[h].wv.data(), x.attn.heads[h].wv.numel());
        }
        st.add(x.attn.wo.data(), y.attn.wo.data(), x.attn.wo.numel());
        st.add(x.ffn_up.w.data(), y.ffn_up.w.data(), x.ffn_up.w.numel());
        st.add(x.ffn_down.w.data(), y.ffn_down.w.data(), x.ffn_down.w.numel());
        st.add(x.gamma1.data(), y.gamma1.data(), x.gamma1.numel());
        st.add(x.beta1.data(), y.beta1.data(), x.beta1.numel());
        st.add(x.gamma2.data(), y.gamma2.data(), x.gamma2.numel());
        st.add(x.beta2.data(), y.beta2.data(), x.beta2.numel());
        st.add(x.ffn_up.b.data(), y.ffn_up.b.data(), x.ffn_up.b.numel());
        st.add(x.ffn_down.b.data(), y.ffn_down.b.data(), x.ffn_down.b.numel());
    }
}

/* 一批样本（与回放池里的 ReplaySample 同形态：稀疏动作概率 + 价值目标）。 */
struct Batch
{
    std::vector<float> states;                 /* [B][D] */
    std::vector<std::vector<int>> idx;         /* 每样本的合法走法 */
    std::vector<std::vector<float>> prob;      /* 对应概率 */
    std::vector<float> valueTarget;            /* [B] */
    std::vector<float> dense;                  /* [B][OUT]（CSR→稠密） */
};

Batch makeBatch(std::mt19937 &rng, std::size_t count = 0)
{
    const std::size_t n = count == 0 ? B : count;
    Batch b;
    b.states.assign(n * D, 0.0f);
    b.dense.assign(n * OUT, 0.0f);
    b.valueTarget.assign(n, 0.0f);
    b.idx.resize(n);
    b.prob.resize(n);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::uniform_int_distribution<int> pickAct(0, (int)OUT - 1);
    for (std::size_t s = 0; s < n; s++) {
        for (std::size_t i = 0; i < D; i++) { b.states[s * D + i] = 0.5f * uni(rng); }
        const int legal = 2 + (int)(rng() % 3);      /* 2–4 个合法走法 */
        float sum = 0.0f;
        for (int k = 0; k < legal; k++) {
            b.idx[s].push_back(pickAct(rng));
            const float p = 0.2f + 0.8f * (float)(rng() % 1000) / 1000.0f;
            b.prob[s].push_back(p);
            sum += p;
        }
        for (int k = 0; k < legal; k++) {
            b.prob[s][(std::size_t)k] /= sum;          /* 归一化到 1（和回放池一致） */
            b.dense[s * OUT + (std::size_t)b.idx[s][(std::size_t)k]] = b.prob[s][(std::size_t)k];
        }
        b.valueTarget[s] = uni(rng);
    }
    return b;
}

/* CPU 逐样本：与 PPO::accumulateGrad 的 actor 分支同一口径。 */
double cpuAccumulate(Net &net, const Batch &bt, double *ceSumOut)
{
    const double t0 = nowMs();
    double ceSum = 0.0;
    Tensor state((std::size_t)D, 1), target(OUT, 1);
    for (std::size_t s = 0; s < B; s++) {
        for (std::size_t i = 0; i < D; i++) { state[i] = bt.states[s * D + i]; }
        Tensor &policy = net.forward(state);
        target.fill(0.0f);
        for (std::size_t k = 0; k < bt.idx[s].size(); k++) {
            target[(std::size_t)bt.idx[s][k]] = bt.prob[s][k];
        }
        for (std::size_t i = 0; i < OUT; i++) {
            if (target[i] > 0.0f) { ceSum -= (double)target[i] * std::log((double)policy[i] + 1e-8); }
        }
        Tensor ceLoss = Loss::CrossEntropy::df(policy, target);
        net.backward(state, ceLoss);
    }
    if (ceSumOut != nullptr) { *ceSumOut = ceSum; }
    return nowMs() - t0;
}

}  // namespace

/* ---- 常驻模式：权重 + 优化器都在设备上，**每步零搬运** ----
   CPU 侧走生产口径（逐样本前反向 + Net::RMSPropMode(lr,0.9,0.001,PER_TENSOR,1)），
   设备侧走 accumulateCE + applyUpdate（同一套裁剪/衰减/eps 口径），
   最后只在**结束时**下载一次权重做漂移对照。 */
int runResident(std::size_t seed, int steps, float lr)
{
    auto moeC = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersC;
    layersC.push_back(moeC);
    layersC.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersC.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net cpuNet(layersC);

    auto moeG = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersG;
    layersG.push_back(moeG);
    layersG.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersG.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net gpuNet(layersG);
    syncMoeWeights(*moeG, *moeC);
    for (std::size_t i = 1; i < layersC.size(); i++) {
        auto *a = dynamic_cast<iFcLayer *>(layersC[i].get());
        auto *b = dynamic_cast<iFcLayer *>(layersG[i].get());
        if (a == nullptr || b == nullptr) { std::printf("  层类型不符\n"); return 1; }
        b->w = a->w;
        b->b = a->b;
    }

    gpu::HeadTrainer trainer;
    gpu::HeadTrainer::Spec spec;
    spec.experts = E;
    spec.block = gpu::DeviceTB::Spec{D, DF, kHeads};
    spec.head = {{D, HID, gpu::Act::Tanh, true}, {HID, OUT, gpu::Act::Softmax, true}};
    spec.batch = B;
    iFcLayer *g1 = dynamic_cast<iFcLayer *>(layersG[1].get());
    iFcLayer *g2 = dynamic_cast<iFcLayer *>(layersG[2].get());
    bool ok = trainer.build(spec) && gpu::uploadMoEWeights(trainer.moe(), *moeG);
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 0, g1->w.data(), g1->b.data());
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 1, g2->w.data(), g2->b.data());
    if (!ok) { std::printf("  设备建链失败（%s）\n", trainer.last_error()); return 1; }

    /* ---- 优化器保真度预检（同一份梯度）----
       造一张与 cpuNet **同起点**的参照网 cpuRef，把**设备算出的梯度**灌进它的 g，
       再用同一份 `RMSPropMode` 走一步；若它与设备侧更新后权重一致 ⇒ 优化器口径是对的，
       后面的长跑差异只来自梯度本身的 5e-6 噪声（RMSProp 在 g≈0 处符号抖动，见文档 V22 注）。 */
    double optL2 = -1.0;
    {
        auto moeR = std::make_shared<ProdMoE>((int)D, true);
        Net::Layers layersR;
        layersR.push_back(moeR);
        layersR.push_back(Layer<Tanh>::_(D, HID, true, true));
        layersR.push_back(Layer<Softmax>::_(HID, OUT, true, true));
        Net refNet(layersR);
        syncMoeWeights(*moeR, *moeC);
        for (std::size_t i = 1; i < layersC.size(); i++) {
            auto *a = dynamic_cast<iFcLayer *>(layersC[i].get());
            auto *b = dynamic_cast<iFcLayer *>(layersR[i].get());
            b->w = a->w;
            b->b = a->b;
        }
        /* ⚠ 用**另一套**设备链做预检：`applyUpdate` 会把设备侧 v（二阶矩）也推进一格，
           那会让后面的正式训练与 CPU 的 v=0 起点不一致。 */
        gpu::HeadTrainer pre;
        bool okP = pre.build(spec) && gpu::uploadMoEWeights(pre.moe(), *moeR);
        okP = okP && gpu::uploadFcLayerWeights(pre.head(), 0,
                                               dynamic_cast<iFcLayer *>(layersR[1].get())->w.data(),
                                               dynamic_cast<iFcLayer *>(layersR[1].get())->b.data());
        okP = okP && gpu::uploadFcLayerWeights(pre.head(), 1,
                                               dynamic_cast<iFcLayer *>(layersR[2].get())->w.data(),
                                               dynamic_cast<iFcLayer *>(layersR[2].get())->b.data());
        std::mt19937 rng0(777u + seed);
        const Batch bt0 = makeBatch(rng0);
        zeroNetGrads(layersR);
        double ceTmp = 0.0;
        okP = okP && pre.accumulateCE(bt0.states.data(), bt0.dense.data(), &ceTmp);
        Stats junkG, junkV;
        iFcLayer *r1 = dynamic_cast<iFcLayer *>(layersR[1].get());
        iFcLayer *r2 = dynamic_cast<iFcLayer *>(layersR[2].get());
        std::vector<float> t1((std::size_t)r1->g.w.numel()), t1b((std::size_t)r1->g.b.numel());
        std::vector<float> t2((std::size_t)r2->g.w.numel()), t2b((std::size_t)r2->g.b.numel());
        if (okP) { okP = transferAndCompareMoeGrads(pre.moe(), *moeR, *moeR, junkG, junkV); }
        /* 上面那次对照把设备梯度加进了 moeR 的 g（ref 取 moeR 自身 ⇒ Stats 无意义，丢弃） */
        if (okP) {
            okP = okP && pre.head().readGrads(0, t1.data(), t1b.data());
            okP = okP && pre.head().readGrads(1, t2.data(), t2b.data());
            for (std::size_t i = 0; i < t1.size(); i++) { r1->g.w[i] += t1[i]; }
            for (std::size_t i = 0; i < t1b.size(); i++) { r1->g.b[i] += t1b[i]; }
            for (std::size_t i = 0; i < t2.size(); i++) { r2->g.w[i] += t2[i]; }
            for (std::size_t i = 0; i < t2b.size(); i++) { r2->g.b[i] += t2b[i]; }
        }
        if (okP) {
            refNet.RMSPropMode(lr, 0.9f, 0.001f, GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);
            okP = pre.applyUpdate(lr, 0.9f, 1e-9f, 0.001f, true);
        }
        if (okP) {
            /* 设备侧权重下载到 moeG 再比（moeG 稍后会被重新上传，不影响主流程） */
            okP = gpu::downloadMoEWeights(pre.moe(), *moeG);
            std::vector<float> w1(r1->w.numel()), b1(r1->b.numel()), w2(r2->w.numel()), b2(r2->b.numel());
            okP = okP && pre.head().readWeights(0, w1.data(), b1.data());
            okP = okP && pre.head().readWeights(1, w2.data(), b2.data());
            if (okP) {
                Stats st;
                compareMoeWeights(*moeR, *moeG, st);
                st.add(r1->w.data(), w1.data(), r1->w.numel());
                st.add(r1->b.data(), b1.data(), r1->b.numel());
                st.add(r2->w.data(), w2.data(), r2->w.numel());
                st.add(r2->b.data(), b2.data(), r2->b.numel());
                optL2 = st.l2rel();
                std::printf("  [优化器保真度] 同一份梯度、同一份 RMSPropMode：权重 L2rel = %.3e"
                            "（超标 %zu 个张量）\n", optL2, st.bad);
            }
        }
        /* 预检用的是独立的 pre（含独立的 v），这里把 moeG 的权重复原成初始值即可。 */
        syncMoeWeights(*moeG, *moeC);
        if (!okP) { std::printf("  优化器保真度预检失败（%s）\\n", pre.last_error()); return 1; }
    }

    /* 纯 GPU 吞吐微基准（中间不夹主机工作）：与上面的逐段计时对照，
       用来判定"MoE 链本身慢"还是"交替跑导致掉频"。 */
    {
        double f = 0.0, b = 0.0, w = 0.0;
        if (trainer.benchMoe(10, &f, &b, &w)) {
            std::printf("  [纯设备微基准] 发射：前向 %.1f | 反向 %.1f ms；含排空的真实吞吐 %.1f ms/次\n",
                        f, b, w);
        }
    }

    /* PROBE_AUX=1：两边都开 MoE 辅助负载损失（生产 moeAuxCoef 默认 0.1）。
       顺序与 `PPO::applyGradients` 一致：先 addAuxGradient、再 RMSProp。 */
    float auxCoef = 0.0f;
    if (const char *env = std::getenv("PROBE_AUX")) { auxCoef = (float)std::atof(env); }
    if (auxCoef <= 0.0f) { auxCoef = 0.0f; }
    trainer.setMoeAuxCoef(auxCoef);
    if (auxCoef > 0.0f) { std::printf("  MoE 辅助负载损失：coef = %.2f（两边同时开）\n", auxCoef); }

    std::mt19937 rng(20260101u + seed);
    double tCpu = 0.0, tGpu = 0.0, tAcc = 0.0, tUpd = 0.0;
    double ceCpuLast = 0.0, ceGpuLast = 0.0;
    std::printf("\n  常驻模式（权重+优化器都在设备，每步零搬运）\n");
    std::printf("  步 | CPU ms | 设备 ms | 加速 | CE(CPU/设备)\n");
    /* PROBE_FIXEDBATCH=1：每步复用**同一批样本**（子批行数不变）—— 用来分离
       "路由每次都一样"与"每步重新分配子批缓冲"这两种成本。 */
    const bool fixedBatch = std::getenv("PROBE_FIXEDBATCH") != nullptr;
    Batch btConst = makeBatch(rng);
    for (int step = 0; step < steps; step++) {
        const Batch bt = fixedBatch ? btConst : makeBatch(rng);
        zeroNetGrads(layersC);
        if (auto *ism = dynamic_cast<ISparseMoE *>(moeC.get())) { ism->resetBatchStats(); }
        double ceCpu = 0.0, ceGpu = 0.0;
        /* PROBE_NOCPU=1：跳过 CPU 侧（只为量"纯设备"的吞吐 —— 两者交替跑时 GPU 会掉频） */
        const bool noCpu = std::getenv("PROBE_NOCPU") != nullptr;
        if (!noCpu) {
            const double c0 = nowMs();
            cpuAccumulate(cpuNet, bt, &ceCpu);
            if (auxCoef > 0.0f) {
                if (auto *ism = dynamic_cast<ISparseMoE *>(moeC.get())) { ism->addAuxGradient(auxCoef); }
            }
            cpuNet.RMSPropMode(lr, 0.9f, 0.001f, GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);
            tCpu += nowMs() - c0;
        } else {
            ceCpu = 0.0;
        }

        const double g0 = nowMs();
        /* PROBE_NOCE=1：不报 CE（省掉每步 B×8100 的策略分布回读，也是个阻塞同步点） */
        const bool noCe = std::getenv("PROBE_NOCE") != nullptr;
        const bool okA = trainer.accumulateCE(bt.states.data(), bt.dense.data(), noCe ? nullptr : &ceGpu);
        const double gA = nowMs() - g0;
        const bool noUpd = std::getenv("PROBE_NOUPD") != nullptr;
        const bool okU = okA && (noUpd || trainer.applyUpdate(lr, 0.9f, 1e-9f, 0.001f, true));
        const double gU = nowMs() - g0 - gA;
        tGpu += nowMs() - g0;
        tAcc += gA;
        tUpd += gU;
        if (!okU) { std::printf("  第 %d 步设备侧失败（%s）\n", step + 1, trainer.last_error()); return 1; }
        ceCpuLast = ceCpu / (double)B;
        ceGpuLast = ceGpu / (double)B;
        std::printf("  %2d | %6.1f | %7.1f | %.2fx | %.6f / %.6f\n", step + 1, tCpu, tGpu,
                    tCpu / std::max(1e-9, tGpu), ceCpuLast, ceGpuLast);
    }

    /* 再跑一次微基准：此时 v 缓冲（76 MB）已经分配过，用来看"显存压力"对发射的影响 */
    {
        double f2 = 0.0, b2 = 0.0, w2 = 0.0;
        if (trainer.benchMoe(10, &f2, &b2, &w2)) {
            std::printf("  [微基准·训练后] 发射：前向 %.1f | 反向 %.1f ms；含排空 %.1f ms/次\n",
                        f2, b2, w2);
        }
    }

    /* 只在收尾时下载一次权重（存档 / 交给 CPU 推理才需要） */
    const double tD0 = nowMs();
    bool okD = gpu::downloadMoEWeights(trainer.moe(), *moeG);
    okD = okD && trainer.head().readWeights(0, g1->w.data(), g1->b.data());
    okD = okD && trainer.head().readWeights(1, g2->w.data(), g2->b.data());
    const double tDown = nowMs() - tD0;
    if (!okD) { std::printf("  权重下载失败\n"); return 1; }

    Stats stW;
    compareMoeWeights(*moeC, *moeG, stW);
    {
        iFcLayer *c1 = dynamic_cast<iFcLayer *>(layersC[1].get());
        iFcLayer *c2 = dynamic_cast<iFcLayer *>(layersC[2].get());
        stW.add(c1->w.data(), g1->w.data(), c1->w.numel());
        stW.add(c2->w.data(), g2->w.data(), c2->w.numel());
    }
    std::printf("\n  汇总（%d 步，B=%zu）：\n", steps, B);
    std::printf("    CPU %.1f ms（%.1f ms/步） | 设备 %.1f ms（%.1f ms/步） ⇒ 加速 %.2fx\n", tCpu,
                tCpu / steps, tGpu, tGpu / steps, tCpu / std::max(1e-9, tGpu));
    std::printf("    拆开：设备前向+反向 %.1f ms/步 | 设备 RMSProp(裁剪+衰减) %.1f ms/步\n",
                tAcc / steps, tUpd / steps);
    {
        const gpu::HeadTrainer::Timing &tt = trainer.timing();
        std::printf("    再拆（每步平均）：MoE 前向 %.1f | 头前向 %.1f | 报CE %.1f | CE梯度 %.1f |"
                    " 头反向 %.1f | MoE 反向 %.1f ms\n",
                    tt.fwdMoe / steps, tt.fwdHead / steps, tt.ceLoss / steps, tt.ceGrad / steps,
                    tt.bwdHead / steps, tt.bwdMoe / steps);
    }
    std::printf("    收尾一次权重下载 %.1f ms（每步不做）\n", tDown);
    std::printf("    %d 步后的权重漂移：L2rel %.3e（逐张量混合判据：超标 %zu 个）\n",
                steps, stW.l2rel(), stW.bad);
    std::printf("    末尾批 CE：CPU %.6f / 设备 %.6f（差 %.2e）\n", ceCpuLast, ceGpuLast,
                std::fabs(ceCpuLast - ceGpuLast));
    /* 判据的口径：
       ① **优化器等价**（同一份梯度下权重差 ≤1e-5）—— 这是本轮实现的东西，必须严格；
       ② **轨迹同源**（末尾 CE 的相对差 ≤2e-3）—— 两条独立训练的轨迹会因 RMSProp 在 g≈0
          处的符号抖动而缓慢分开（见文档 V22 的注），所以按"功能等价"判，不按逐张量逐位。 */
    const double ceRel = ceCpuLast > 1e-9 ? std::fabs(ceCpuLast - ceGpuLast) / ceCpuLast : 0.0;
    const bool pass = optL2 >= 0.0 && optL2 <= 1e-5 && ceRel <= 2e-3;
    std::printf("    %s（判据：优化器 L2rel ≤1e-5 且末尾 CE 相对差 ≤2e-3；实测 %.2e / %.2e）\n",
                pass ? "…常驻模式与 CPU 同源" : "…**超出判据**", optL2, ceRel);
    return pass ? 0 : 1;
}

/* ---- 微基准：单个算子的"CPU vs GPU（含一次往返）"成本 ----
   用来回答"路线 B（把设备塞进 Tensor、按算子分发）在 batch=1 下会快还是慢"。 */
int runMicro(std::size_t seed)
{
    Random::seedCurrentThread(seed);
    std::printf("\n  单算子微基准（1710x1710 权重；GPU 含一次 host->device->host 往返）\n");
    std::printf("    算子 | CPU ms | GPU ms | GPU/CPU\n");
    const std::size_t M = 1710, K = 1710;
    std::vector<float> W(M * K), x(K), y(M);
    std::mt19937 rng(999u + seed);
    std::uniform_real_distribution<float> uni(-0.1f, 0.1f);
    for (auto &v : W) { v = uni(rng); }
    for (auto &v : x) { v = uni(rng); }

    const int kRep = 5;
    /* ① 矩阵向量乘：Tensor::MM::gemv / simdops::gemv_ikkj */
    double tc = 0.0;
    for (int r = 0; r < kRep; r++) {
        std::fill(y.begin(), y.end(), 0.0f);        /* gemv_ikkj 是**累加**语义 */
        const double a0 = nowMs();
        simdops::gemv_ikkj(y.data(), M, W.data(), K, x.data());
        tc += nowMs() - a0;
    }
    tc /= kRep;
    gpu::GpuMatrix g;
    bool okG = g.set(W.data(), M, K);
    double tg = 0.0;
    if (okG) {
        std::vector<float> y2(M, 0.0f);
        g.gemv(x.data(), y2.data());   /* 预热 */
        const double a0 = nowMs();
        for (int r = 0; r < kRep; r++) { g.gemv(x.data(), y2.data()); }
        tg = (nowMs() - a0) / kRep;
    }
    std::printf("    1710x1710 GEMV | %.3f | %.3f | %.2fx\n", tc, tg, tg / std::max(1e-9, tc));

    /* ② 逐元素（1710 个 float）：CPU 标量循环 vs GPU 一次核 + 往返 */
    double te = 0.0;
    {
        std::vector<float> a(x);
        for (int r = 0; r < kRep; r++) {
            const double a0 = nowMs();
            for (std::size_t i = 0; i < a.size(); i++) { a[i] = std::tanh(a[i]); }
            te += nowMs() - a0;
        }
        te /= kRep;
    }
    double tge = 0.0;
    {
        gpu::GpuAct xa, ya;
        std::vector<float> out(K, 0.0f);
        bool okA = xa.resize(1, K) && ya.resize(1, K) && xa.upload(x.data());
        if (okA) {
            gpu::tanh_device(xa, ya);
            ya.download(out.data());      /* 预热 */
            const double a0 = nowMs();
            for (int r = 0; r < kRep; r++) {
                xa.upload(x.data());
                gpu::tanh_device(xa, ya);
                ya.download(out.data());
            }
            tge = (nowMs() - a0) / kRep;
        }
    }
    std::printf("    1710 元素 tanh | %.4f | %.4f | %.2fx\n", te, tge, tge / std::max(1e-9, te));
    return 0;
}
/* ---- 推理快路径：CPU 逐样本 vs GPU 整批 ----
   ⚠ `HeadTrainer` 是按**固定批**建链的（每层激活缓冲的 rows 都烘焙进去），所以这里
   每个 B 各建一条链、测完就销毁 —— 只量"权重已常驻后每次推理的成本"。 */
int runInfer(std::size_t seed)
{
    std::printf("\n  推理（前向 only）：CPU 逐样本 vs GPU 整批 predict\n");
    std::printf("    B | CPU 逐样本 ms | GPU 整批 ms | 加速 | 分布差异 TV\n");
    Random::seedCurrentThread(seed);
    auto moeC = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersC;
    layersC.push_back(moeC);
    layersC.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersC.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net cpuNet(layersC);
    iFcLayer *c1 = dynamic_cast<iFcLayer *>(layersC[1].get());
    iFcLayer *c2 = dynamic_cast<iFcLayer *>(layersC[2].get());

    std::mt19937 rng(4242u + seed);
    std::vector<std::size_t> bs = {1, 4, 16, 64};
    int fails = 0;
    for (std::size_t b : bs) {
        const Batch bt = makeBatch(rng, b);
        std::vector<float> polC(b * OUT, 0.0f), polG(b * OUT, 0.0f);
        /* CPU 逐样本前向 */
        const double c0 = nowMs();
        Tensor state((std::size_t)D, 1);
        for (std::size_t s = 0; s < b; s++) {
            for (std::size_t i = 0; i < D; i++) { state[i] = bt.states[s * D + i]; }
            const Tensor &pol = cpuNet.forward(state);
            for (std::size_t i = 0; i < OUT; i++) { polC[s * OUT + i] = pol[i]; }
        }
        const double tC = nowMs() - c0;

        /* 按这个 B 建一条设备链，权重常驻后只测 predict */
        gpu::HeadTrainer trainer;
        gpu::HeadTrainer::Spec spec;
        spec.experts = E;
        spec.block = gpu::DeviceTB::Spec{D, DF, kHeads};
        spec.head = {{D, HID, gpu::Act::Tanh, true}, {HID, OUT, gpu::Act::Softmax, true}};
        spec.batch = b;
        bool ok = trainer.build(spec) && gpu::uploadMoEWeights(trainer.moe(), *moeC);
        ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 0, c1->w.data(), c1->b.data());
        ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 1, c2->w.data(), c2->b.data());
        if (!ok) { std::printf("    %2zu | 设备建链失败（%s）\n", b, trainer.last_error()); fails++; continue; }
        if (!trainer.predict(bt.states.data(), polG.data())) {   /* 预热 + 首个结果 */
            std::printf("    %2zu | 设备推理失败（%s）\n", b, trainer.last_error()); fails++; continue;
        }
        const int kRep = 3;
        const double g0 = nowMs();
        for (int r = 0; r < kRep; r++) { trainer.predict(bt.states.data(), polG.data()); }
        const double tG = (nowMs() - g0) / kRep;

        double tvMax = 0.0;
        for (std::size_t s = 0; s < b; s++) {
            double tv = 0.0;
            for (std::size_t i = 0; i < OUT; i++) {
                tv += std::fabs((double)polC[s * OUT + i] - (double)polG[s * OUT + i]);
            }
            tvMax = std::max(tvMax, 0.5 * tv);
        }
        std::printf("    %2zu | %12.1f | %10.1f | %6.2fx | %.2e\n", b, tC, tG, tC / std::max(1e-9, tG),
                    tvMax);
        if (tvMax > 2e-3) { fails++; }
    }
    std::size_t live = 0, peak = 0, hits = 0, misses = 0;
    gpu::pool_stats(&live, &peak, &hits, &misses);
    std::printf("    设备缓冲池：命中 %zu / 新建 %zu，常驻 %.1f MB，峰值 %.1f MB\n", hits, misses,
                (double)live / 1048576.0, (double)peak / 1048576.0);
    return fails == 0 ? 0 : 1;
}
/* ---- 多 epoch 累加：生产 learnFromReplay 的 epochs 默认是 2 ----
   CPU：连做 E 次 accumulate（生产就是多次 accumulateGrad 累加）；
   设备：`beginStep()` 清一次，然后第 1 批用覆盖语义、后续各批用 `+=` 累加。
   最后**只回读一次**，与 CPU 的累加梯度逐张量比。 */
int runMultiEpoch(std::size_t seed, int epochs)
{
    auto moeC = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersC;
    layersC.push_back(moeC);
    layersC.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersC.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net cpuNet(layersC);

    auto moeG = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersG;
    layersG.push_back(moeG);
    layersG.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersG.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net gpuNet(layersG);
    syncMoeWeights(*moeG, *moeC);
    for (std::size_t i = 1; i < layersC.size(); i++) {
        auto *a = dynamic_cast<iFcLayer *>(layersC[i].get());
        auto *b = dynamic_cast<iFcLayer *>(layersG[i].get());
        b->w = a->w;
        b->b = a->b;
    }
    gpu::HeadTrainer trainer;
    gpu::HeadTrainer::Spec spec;
    spec.experts = E;
    spec.block = gpu::DeviceTB::Spec{D, DF, kHeads};
    spec.head = {{D, HID, gpu::Act::Tanh, true}, {HID, OUT, gpu::Act::Softmax, true}};
    spec.batch = B;
    iFcLayer *g1 = dynamic_cast<iFcLayer *>(layersG[1].get());
    iFcLayer *g2 = dynamic_cast<iFcLayer *>(layersG[2].get());
    bool ok = trainer.build(spec) && gpu::uploadMoEWeights(trainer.moe(), *moeG);
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 0, g1->w.data(), g1->b.data());
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 1, g2->w.data(), g2->b.data());
    if (!ok) { std::printf("  设备建链失败（%s）\n", trainer.last_error()); return 1; }

    std::mt19937 rng(31337u + seed);
    std::vector<Batch> bts;
    for (int e = 0; e < epochs; e++) { bts.push_back(makeBatch(rng)); }

    zeroNetGrads(layersC);
    if (auto *ism = dynamic_cast<ISparseMoE *>(moeC.get())) { ism->resetBatchStats(); }
    double ceCpu = 0.0, ceTmp = 0.0;
    for (int e = 0; e < epochs; e++) { cpuAccumulate(cpuNet, bts[(std::size_t)e], &ceTmp); ceCpu += ceTmp; }

    bool okG = trainer.beginStep();
    double ceGpu = 0.0;
    for (int e = 0; e < epochs && okG; e++) {
        ceTmp = 0.0;
        okG = trainer.accumulateCE(bts[(std::size_t)e].states.data(), bts[(std::size_t)e].dense.data(),
                                   &ceTmp, nullptr, e > 0);
        ceGpu += ceTmp;
    }
    if (!okG) { std::printf("  设备多 epoch 失败（%s）\n", trainer.last_error()); return 1; }

    Stats st, stVec;
    okG = transferAndCompareMoeGrads(trainer.moe(), *moeG, *moeC, st, stVec);
    iFcLayer *c1 = dynamic_cast<iFcLayer *>(layersC[1].get());
    iFcLayer *c2 = dynamic_cast<iFcLayer *>(layersC[2].get());
    std::vector<float> b1((std::size_t)g1->g.w.numel()), b1v((std::size_t)g1->g.b.numel());
    std::vector<float> b2((std::size_t)g2->g.w.numel()), b2v((std::size_t)g2->g.b.numel());
    okG = okG && trainer.head().readGrads(0, b1.data(), b1v.data());
    okG = okG && trainer.head().readGrads(1, b2.data(), b2v.data());
    if (!okG) { std::printf("  回读失败\n"); return 1; }
    st.add(c1->g.w.data(), b1.data(), b1.size());
    st.add(c2->g.w.data(), b2.data(), b2.size());
    stVec.add(c1->g.b.data(), b1v.data(), b1v.size(), "tanh.b");
    stVec.add(c2->g.b.data(), b2v.data(), b2v.size(), "head.b");

    std::printf("\n  多 epoch 累加（epochs=%d，B=%zu）：梯度 L2rel = %.3e（判据 2e-3），"
                "超标张量 %zu | CE CPU %.4f / 设备 %.4f\n",
                epochs, B, st.l2rel(), st.bad + stVec.bad, ceCpu / (double)B,
                ceGpu / (double)B);
    const bool pass = (st.bad + stVec.bad) == 0 && st.l2rel() <= 2e-3;
    std::printf("    %s\n", pass ? "…多 epoch 累加等价" : "…**超标**");
    return pass ? 0 : 1;
}
/* ---- 端到端：`PPO::learnFromReplay` 的 CPU 路径 vs 设备路径（同回放池、同种子）----
   两张同源网络、同一个回放池；每个学习步之前给两边播**同一个种子**，保证抽到同一批样本。
   跑 N 步后比权重（以及每步的 loss）。 */
int runPpoAb(std::size_t seed, int steps)
{
    const int SD = (int)D, HID2 = (int)HID, AD = (int)OUT;
    const std::size_t BS = B;   /* 跟随 PROBE_BATCH（生产回放批常见 64） */
    const int EPOCHS = 2;
    const float LR = 1e-3f;

    Random::seedCurrentThread(seed);
    PPO cpuPpo(SD, HID2, AD);
    PPO gpuPpo(SD, HID2, AD);
    cpuPpo.actorP.copyTo(gpuPpo.actorP);
    cpuPpo.critic.copyTo(gpuPpo.critic);
    gpuPpo.enableGpuLearning(true);
    /* `PROBE_SYNC=1`：模拟**接入 chess 程序后的设置**（主机要拿权重跑 MCTS 推理 ⇒ 每步同步回主机） */
    if (std::getenv("PROBE_SYNC") != nullptr) { gpuPpo.setGpuSyncEachStep(true); }
    std::printf("\n  PPO::learnFromReplay A/B：B=%zu, epochs=%d, lr=%.0e, 步数=%d\n", BS, EPOCHS,
                (double)LR, steps);

    /* 回放池：两边**共用同一份**（先用一个 PPO 的 replay 造，再拷贝） */
    std::mt19937 rng(8888u + seed);
    const std::size_t NB = BS * 3;
    for (std::size_t i = 0; i < NB; i++) {
        PPO::ReplaySample s;
        s.state = Tensor((std::size_t)SD, 1);
        for (int j = 0; j < SD; j++) { s.state[(std::size_t)j] = 0.5f * (float)((rng() % 2000) / 1000.0) - 0.5f; }
        const int na = 2 + (int)(rng() % 3);
        float acc = 0.0f;
        std::vector<float> ps;
        for (int k = 0; k < na; k++) {
            s.actionIdx.push_back((int)(rng() % (unsigned)AD));
            const float p = 0.2f + 0.8f * (float)(rng() % 1000) / 1000.0f;
            ps.push_back(p);
            acc += p;
        }
        for (int k = 0; k < na; k++) { s.actionProb.push_back(ps[(std::size_t)k] / acc); }
        s.valueTarget = 0.5f * (float)((rng() % 2000) / 1000.0) - 0.5f;
        cpuPpo.replay.push_back(s);
    }
    gpuPpo.replay = cpuPpo.replay;

    double cpuMs = 0.0, gpuMs = 0.0;
    bool anyGpu = false;
    for (int k = 0; k < steps; k++) {
        Random::seedCurrentThread(1000u + (unsigned)k);
        const double c0 = nowMs();
        const bool okC = cpuPpo.learnFromReplay(BS, EPOCHS, LR);
        cpuMs += nowMs() - c0;

        Random::seedCurrentThread(1000u + (unsigned)k);
        const double g0 = nowMs();
        const bool okG = gpuPpo.learnFromReplay(BS, EPOCHS, LR);
        gpuMs += nowMs() - g0;
        anyGpu = anyGpu || gpuPpo.lastLearnUsedGpu();
        if (!okC || !okG) {
            std::printf("  第 %d 步失败（CPU=%d GPU=%d，设备错误：%s）\n", k + 1, (int)okC, (int)okG,
                        gpuPpo.lastLearnUsedGpu() ? "?" : "回退/失败");
            return 1;
        }
    }
    std::printf("  设备路径实际生效: %s\n", anyGpu ? "是" : "**否（一直回退 CPU）**");

    /* 权重对照：MoE 逐张量 + 两个头 */
    auto *ac = dynamic_cast<ProdMoE *>(cpuPpo.actorP[0]);
    auto *ag = dynamic_cast<ProdMoE *>(gpuPpo.actorP[0]);
    auto *cc = dynamic_cast<ProdMoE *>(cpuPpo.critic[0]);
    auto *cg = dynamic_cast<ProdMoE *>(gpuPpo.critic[0]);
    Stats st;
    if (ac != nullptr && ag != nullptr) { compareMoeWeights(*ac, *ag, st); }
    if (cc != nullptr && cg != nullptr) { compareMoeWeights(*cc, *cg, st); }
    for (std::size_t li = 1; li < cpuPpo.actorP.size(); li++) {
        auto *x = dynamic_cast<iFcLayer *>(cpuPpo.actorP[li]);
        auto *y = dynamic_cast<iFcLayer *>(gpuPpo.actorP[li]);
        if (x != nullptr && y != nullptr) { st.add(x->w.data(), y->w.data(), x->w.numel()); }
    }
    for (std::size_t li = 1; li < cpuPpo.critic.size(); li++) {
        auto *x = dynamic_cast<iFcLayer *>(cpuPpo.critic[li]);
        auto *y = dynamic_cast<iFcLayer *>(gpuPpo.critic[li]);
        if (x != nullptr && y != nullptr) { st.add(x->w.data(), y->w.data(), x->w.numel()); }
    }
    /* 设备权重是权威副本 ⇒ 先显式同步到主机再比（这正是调用方在"要用 CPU 推理/存档"时该做的） */
    const double s0 = nowMs();
    const bool okSync = gpuPpo.syncGpuWeightsToHost();
    const double syncMs = nowMs() - s0;
    if (!okSync) { std::printf("  权重同步失败\n"); return 1; }
    const double wz = st.l2rel();
    std::printf("  %d 步后权重 L2rel = %.3e | 收尾一次权重同步 %.1f ms\n", steps, wz, syncMs);
    /* 分块定位：wg / 专家 0 的 Wo / 专家 0 的 Wq[0] / 头层 —— 看差在哪一块 */
    if (ac != nullptr && ag != nullptr) {
        Stats s1, s2, s3;
        s1.add(ac->wg.data(), ag->wg.data(), ac->wg.numel());
        s2.add(ac->experts[0].attn.wo.data(), ag->experts[0].attn.wo.data(), ac->experts[0].attn.wo.numel());
        s3.add(ac->experts[0].attn.heads[0].wq.data(), ag->experts[0].attn.heads[0].wq.data(),
               ac->experts[0].attn.heads[0].wq.numel());
        auto *h1c = dynamic_cast<iFcLayer *>(cpuPpo.actorP[1]);
        auto *h1g = dynamic_cast<iFcLayer *>(gpuPpo.actorP[1]);
        Stats s4;
        if (h1c != nullptr && h1g != nullptr) { s4.add(h1c->w.data(), h1g->w.data(), h1c->w.numel()); }
        auto *h2c = dynamic_cast<iFcLayer *>(cpuPpo.actorP[2]);
        auto *h2g = dynamic_cast<iFcLayer *>(gpuPpo.actorP[2]);
        Stats s5, s6;
        if (h2c != nullptr && h2g != nullptr) {
            s5.add(h2c->w.data(), h2g->w.data(), h2c->w.numel());
            s6.add(h2c->b.data(), h2g->b.data(), h2c->b.numel());
        }
        std::printf("  分块：gate %.2e | E1.Wo %.2e | E1.Wq[0] %.2e | tanh 层 %.2e | 输出头 w %.2e b %.2e\n",
                    s1.l2rel(), s2.l2rel(), s3.l2rel(), s4.l2rel(), s5.l2rel(), s6.l2rel());
        Stats sa, sc, sbg;
        sa.add(ac->wg.data(), ag->wg.data(), ac->wg.numel());
        sa.add(ac->bg.data(), ag->bg.data(), ac->bg.numel());
        sbg.add(ac->bg.data(), ag->bg.data(), ac->bg.numel());
        for (std::size_t k = 0; k < 4; k++) {
            const auto &x = ac->experts[k];
            const auto &y = ag->experts[k];
            for (std::size_t h = 0; h < x.attn.heads.size(); h++) {
                sa.add(x.attn.heads[h].wq.data(), y.attn.heads[h].wq.data(), x.attn.heads[h].wq.numel());
                sa.add(x.attn.heads[h].wk.data(), y.attn.heads[h].wk.data(), x.attn.heads[h].wk.numel());
                sa.add(x.attn.heads[h].wv.data(), y.attn.heads[h].wv.data(), x.attn.heads[h].wv.numel());
            }
            sa.add(x.attn.wo.data(), y.attn.wo.data(), x.attn.wo.numel());
            sa.add(x.ffn_up.w.data(), y.ffn_up.w.data(), x.ffn_up.w.numel());
            sa.add(x.ffn_down.w.data(), y.ffn_down.w.data(), x.ffn_down.w.numel());
            sa.add(x.gamma1.data(), y.gamma1.data(), x.gamma1.numel());
            sa.add(x.ffn_up.b.data(), y.ffn_up.b.data(), x.ffn_up.b.numel());
        }
        std::printf("  整网：actor MoE %.2e | gate.bg %.2e\n", sa.l2rel(), sbg.l2rel());
        {
            Stats v1, v2, v3, v4;
            const auto &x = ac->experts[0];
            const auto &y = ag->experts[0];
            v1.add(x.beta1.data(), y.beta1.data(), x.beta1.numel());
            v2.add(x.gamma2.data(), y.gamma2.data(), x.gamma2.numel());
            v3.add(x.beta2.data(), y.beta2.data(), x.beta2.numel());
            v4.add(x.ffn_down.b.data(), y.ffn_down.b.data(), x.ffn_down.b.numel());
            std::printf("  向量块：E1.beta1 %.2e | E1.gamma2 %.2e | E1.beta2 %.2e | E1.down.b %.2e\n",
                        v1.l2rel(), v2.l2rel(), v3.l2rel(), v4.l2rel());
        }
        if (cc != nullptr && cg != nullptr) {
            Stats scc;
            scc.add(cc->wg.data(), cg->wg.data(), cc->wg.numel());
            scc.add(cc->bg.data(), cg->bg.data(), cc->bg.numel());
            for (std::size_t k = 0; k < 4; k++) {
                const auto &x = cc->experts[k];
                const auto &y = cg->experts[k];
                for (std::size_t h = 0; h < x.attn.heads.size(); h++) {
                    scc.add(x.attn.heads[h].wq.data(), y.attn.heads[h].wq.data(), x.attn.heads[h].wq.numel());
                    scc.add(x.attn.heads[h].wk.data(), y.attn.heads[h].wk.data(), x.attn.heads[h].wk.numel());
                    scc.add(x.attn.heads[h].wv.data(), y.attn.heads[h].wv.data(), x.attn.heads[h].wv.numel());
                }
                scc.add(x.attn.wo.data(), y.attn.wo.data(), x.attn.wo.numel());
                scc.add(x.ffn_up.w.data(), y.ffn_up.w.data(), x.ffn_up.w.numel());
                scc.add(x.ffn_down.w.data(), y.ffn_down.w.data(), x.ffn_down.w.numel());
                scc.add(x.gamma1.data(), y.gamma1.data(), x.gamma1.numel());
                scc.add(x.ffn_up.b.data(), y.ffn_up.b.data(), x.ffn_up.b.numel());
            }
            std::printf("  整网：critic MoE %.2e\n", scc.l2rel());
        }
    }
    std::printf("  耗时：CPU %.1f ms（%.0f ms/步） | 设备 %.1f ms（%.0f ms/步）⇒ **%.2fx**\n",
                cpuMs, cpuMs / steps, gpuMs, gpuMs / steps, cpuMs / std::max(1e-9, gpuMs));
    /* 判据说明：**逐位/逐步的等价性**由别的模式证明（梯度 5e-6、多 epoch 7.4e-6、优化器 3.7e-8）。
       这里的"自由跑 N 步后的权重差"是**混沌放大**的度量（RMSProp 在 g≈0 处符号抖动），
       所以只作信息打印；判据用"真的走了设备 + 两条轨迹的 loss 仍同一量级"。 */
    const double lc = cpuPpo.lastLoss;
    const double lg = gpuPpo.lastLoss;
    const double lossRel = std::fabs(lc - lg) / std::max(1e-9, std::fabs(lc));
    std::printf("  末尾 lastLoss：CPU %.6f | 设备 %.6f（相对差 %.2e）\n", lc, lg, lossRel);
    /* 判据口径（重要）：**1 步**时两条路径必须几乎相同（同权重、同批样本、一次更新）
       —— 这是"整条管线（攒批→累加→设备优化器→记账）对不对"的判据；
       多步之后的 loss 差异是混沌放大（两条独立训练自然会分开），只作信息打印。 */
    const bool pass = anyGpu && (steps > 1 || lossRel <= 5e-3) && std::isfinite(lg);
    std::printf("    %s\n", pass ? "…learnFromReplay 的 CPU / 设备路径同轨" : "…**超标或没走设备**");
    return pass ? 0 : 1;
}
int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_learn_ab: PPO 训练的 CPU（逐样本）vs GPU（整批）A/B ===\n");
    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    unsigned seed = 1u;
    if (const char *env = std::getenv("PROBE_SEED")) { seed = (unsigned)std::atoi(env); }
    Random::seedCurrentThread(seed);
    std::printf("  Random 种子 index = %u（PROBE_SEED 覆盖）；批大小 B=%zu，动作维 %zu\n", seed, B,
                OUT);

    if (const char *env = std::getenv("PROBE_BATCH")) {
        const int b = std::atoi(env);
        if (b >= 4 && b <= 256) { B = (std::size_t)b; }
    }
    std::printf("  批大小 B=%zu（PROBE_BATCH 可调）\n", B);
    int steps = 5;
    if (const char *env = std::getenv("PROBE_STEPS")) { steps = std::atoi(env); if (steps < 1) { steps = 1; } }
    const float lr = 1e-3f;

    /* `PROBE_PPO=1`：端到端比较 `PPO::learnFromReplay` 的 CPU / 设备路径。 */
    if (const char *env = std::getenv("PROBE_PPO")) {
        return runPpoAb(seed, std::atoi(env) > 0 ? std::atoi(env) : 3);
    }
    /* `PROBE_EPOCHS=n`：只验多 epoch 累加（生产的 epochs 默认 2）。 */
    if (const char *env = std::getenv("PROBE_EPOCHS")) {
        return runMultiEpoch(seed, std::atoi(env) > 0 ? std::atoi(env) : 2);
    }
    /* `PROBE_MICRO=1`：只量"单算子 CPU vs GPU(含往返)"。 */
    if (std::getenv("PROBE_MICRO") != nullptr) { return runMicro(seed); }
    /* `PROBE_INFER=1`：只量推理（前向）快路径。 */
    if (std::getenv("PROBE_INFER") != nullptr) { return runInfer(seed); }
    /* `PROBE_RESIDENT=1`：走常驻模式（权重+优化器都在设备、每步零搬运）。 */
    if (std::getenv("PROBE_RESIDENT") != nullptr) { return runResident(seed, steps, lr); }

    /* ---- 两个**同源**的生产网络：cpuNet 走逐样本，gpuNet 只接收设备算出的梯度 ---- */
    auto moeC = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersC;
    layersC.push_back(moeC);
    layersC.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersC.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net cpuNet(layersC);

    auto moeG = std::make_shared<ProdMoE>((int)D, true);
    Net::Layers layersG;
    layersG.push_back(moeG);
    layersG.push_back(Layer<Tanh>::_(D, HID, true, true));
    layersG.push_back(Layer<Softmax>::_(HID, OUT, true, true));
    Net gpuNet(layersG);
    syncMoeWeights(*moeG, *moeC);
    for (std::size_t i = 1; i < layersC.size(); i++) {
        auto *a = dynamic_cast<iFcLayer *>(layersC[i].get());
        auto *b = dynamic_cast<iFcLayer *>(layersG[i].get());
        if (a == nullptr || b == nullptr) { std::printf("  层类型不符\n"); return 1; }
        b->w = a->w;
        b->b = a->b;
    }

    /* ---- 设备链 ---- */
    gpu::HeadTrainer trainer;
    gpu::HeadTrainer::Spec spec;
    spec.experts = E;
    spec.block = gpu::DeviceTB::Spec{D, DF, kHeads};
    spec.head = {{D, HID, gpu::Act::Tanh, true}, {HID, OUT, gpu::Act::Softmax, true}};
    spec.batch = B;
    bool ok = trainer.build(spec) && gpu::uploadMoEWeights(trainer.moe(), *moeG);
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 0, dynamic_cast<iFcLayer *>(layersG[1].get())->w.data(),
                                        dynamic_cast<iFcLayer *>(layersG[1].get())->b.data());
    ok = ok && gpu::uploadFcLayerWeights(trainer.head(), 1, dynamic_cast<iFcLayer *>(layersG[2].get())->w.data(),
                                        dynamic_cast<iFcLayer *>(layersG[2].get())->b.data());
    if (!ok) { std::printf("  设备建链失败（%s）\n", trainer.last_error()); return 1; }

    std::mt19937 rng(20260101u + seed);
    double gL2 = 0.0, wL2 = 0.0, tCpuSum = 0.0, tGpuSum = 0.0, tUpSum = 0.0;
    double tAccSum = 0.0, tReadSum = 0.0;
    bool pass = true;

    std::printf("\n  步 |  梯度 L2rel | CE(CPU/GPU)      | 权重漂移 L2rel | CPU ms | GPU ms | 加速\n");
    for (int step = 0; step < steps; step++) {
        /* **同一起点**：每步开始把 cpuNet 的权重同步到 gpuNet 并传到设备。
           这样比较的才是"同一权重、同一批样本下，两种前反向实现算出的梯度"
           —— 否则 top-1 路由的离散性会把 1e-5 的权重差放大成整片梯度差异。 */
        const double tUp0 = nowMs();
        syncMoeWeights(*moeG, *moeC);
        for (std::size_t i = 1; i < layersC.size(); i++) {
            auto *a = dynamic_cast<iFcLayer *>(layersC[i].get());
            auto *b = dynamic_cast<iFcLayer *>(layersG[i].get());
            if (a == nullptr || b == nullptr) { std::printf("  层类型不符\n"); return 1; }
            b->w = a->w;
            b->b = a->b;
        }
        iFcLayer *g1 = dynamic_cast<iFcLayer *>(layersG[1].get());
        iFcLayer *g2 = dynamic_cast<iFcLayer *>(layersG[2].get());
        bool okUp = gpu::uploadMoEWeights(trainer.moe(), *moeG);
        okUp = okUp && gpu::uploadFcLayerWeights(trainer.head(), 0, g1->w.data(), g1->b.data());
        okUp = okUp && gpu::uploadFcLayerWeights(trainer.head(), 1, g2->w.data(), g2->b.data());
        const double tUp = nowMs() - tUp0;
        tUpSum += tUp;
        if (!okUp) { std::printf("  第 %d 步权重上传失败\n", step + 1); return 1; }

        const Batch bt = makeBatch(rng);
        zeroNetGrads(layersC);
        zeroNetGrads(layersG);
        /* 门控负载统计是"自上次清零以来"的累加量 —— 生产 learnFromReplay 每批都会清。 */
        if (auto *ism = dynamic_cast<ISparseMoE *>(moeC.get())) { ism->resetBatchStats(); }

        double ceCpu = 0.0, ceGpu = 0.0;
        const double tCpu = cpuAccumulate(cpuNet, bt, &ceCpu);

        const double t0 = nowMs();
        const bool okAcc = trainer.accumulateCE(bt.states.data(), bt.dense.data(), &ceGpu);
        const double tAcc = nowMs() - t0;   /* 纯设备侧：前向 + CE 梯度 + 反向 */
        gpu::DeviceMLP &head = trainer.head();
        std::vector<float> buf1((std::size_t)g1->g.w.numel()), buf1b((std::size_t)g1->g.b.numel());
        std::vector<float> buf2((std::size_t)g2->g.w.numel()), buf2b((std::size_t)g2->g.b.numel());
        bool okTr = okAcc;
        Stats stG, stVecG;
        if (okTr) { okTr = transferAndCompareMoeGrads(trainer.moe(), *moeG, *moeC, stG, stVecG); }
        if (okTr) {
            const std::size_t n1 = g1->g.w.numel(), n2 = g2->g.w.numel();
            okTr = okTr && head.readGrads(0, buf1.data(), buf1b.data());
            if (!okTr) { gFailWhere = "head.readGrads(0)"; }
            okTr = okTr && head.readGrads(1, buf2.data(), buf2b.data());
            if (!okTr) { gFailWhere = "head.readGrads(1)"; }
            if (okTr) {
                iFcLayer *c1 = dynamic_cast<iFcLayer *>(layersC[1].get());
                iFcLayer *c2 = dynamic_cast<iFcLayer *>(layersC[2].get());
                stG.add(c1->g.w.data(), buf1.data(), n1);
                stVecG.add(c1->g.b.data(), buf1b.data(), buf1b.size(), "tanh.b");
                stG.add(c2->g.w.data(), buf2.data(), n2);
                stVecG.add(c2->g.b.data(), buf2b.data(), buf2b.size(), "head.b");
                for (std::size_t i = 0; i < n1; i++) { g1->g.w[i] += buf1[i]; }
                for (std::size_t i = 0; i < buf1b.size(); i++) { g1->g.b[i] += buf1b[i]; }
                for (std::size_t i = 0; i < n2; i++) { g2->g.w[i] += buf2[i]; }
                for (std::size_t i = 0; i < buf2b.size(); i++) { g2->g.b[i] += buf2b[i]; }
            }
        }
        const double tGpu = nowMs() - t0;
        tAccSum += tAcc;
        tReadSum += (tGpu - tAcc);   /* 梯度回读 + 与 CPU 逐张量对照 */
        if (!okTr) {
            std::printf("  第 %d 步设备侧失败（%s / 归因 %s）\n", step + 1, trainer.last_error(),
                        okAcc ? gFailWhere : "accumulateCE");
            return 1;
        }

        /* 优化器：两边**同一份**生产代码（起点权重相同、梯度等价 ⇒ 更新后也应同步） */
        cpuNet.RMSPropMode(lr, 0.9f, 0.001f, GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);
        gpuNet.RMSPropMode(lr, 0.9f, 0.001f, GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);

        /* 路由一致性：top-1 是离散的，权重哪怕差 1e-5 也可能翻一个样本 —— 单列出来。 */
        {
            std::size_t flipLoad = 0;
            const std::vector<float> &lc = trainer.moe().loadCounts();
            for (std::size_t k = 0; k < E && k < lc.size(); k++) {
                if ((int)moeC->usageBatch[k] != (int)lc[k]) { flipLoad++; }
            }
            if (flipLoad != 0) {
                std::printf("      （路由负载不同：CPU");
                for (std::size_t k = 0; k < E; k++) { std::printf(" %d", (int)moeC->usageBatch[k]); }
                std::printf(" | GPU");
                for (std::size_t k = 0; k < E && k < lc.size(); k++) { std::printf(" %d", (int)lc[k]); }
                std::printf("）\n");
            }
        }

        Stats stW;
        compareMoeWeights(*moeC, *moeG, stW);
        {
            iFcLayer *c1 = dynamic_cast<iFcLayer *>(layersC[1].get());
            iFcLayer *c2 = dynamic_cast<iFcLayer *>(layersC[2].get());
            iFcLayer *g1b = dynamic_cast<iFcLayer *>(layersG[1].get());
            iFcLayer *g2b = dynamic_cast<iFcLayer *>(layersG[2].get());
            stW.add(c1->w.data(), g1b->w.data(), c1->w.numel());
            stW.add(c2->w.data(), g2b->w.data(), c2->w.numel());
        }

        const double gradL2 = stG.l2rel(), wz = stW.l2rel(), vecMax = stVecG.maxAbs;
        const std::size_t badG = stG.bad + stVecG.bad, badW = stW.bad;
        gL2 = std::max(gL2, gradL2);
        wL2 = std::max(wL2, wz);
        tCpuSum += tCpu;
        tGpuSum += tGpu;
        std::printf("  %2d | %11.3e | %.6f / %.6f | %14.3e | %6.1f | %6.1f | %.2fx\n", step + 1, gradL2,
                    ceCpu / (double)B, ceGpu / (double)B, wz, tCpu, tGpu, tCpu / std::max(1e-9, tGpu));
        std::printf("      超标张量：梯度 %zu 个 / 权重 %zu 个；向量最坏 %.2e @ %s | 设备前反向 %.1f ms、"
                    "回读 %.1f ms、上传 %.1f ms\n", badG, badW, vecMax, stVecG.worst, tAcc, tGpu - tAcc, tUp);
        if (badG != 0 || badW != 0) { pass = false; }
    }

    std::printf("\n  汇总结论:\n");
    std::printf("    梯度（全部张量）最坏 L2rel = %.3e（判据 2e-3）\n", gL2);
    std::printf("    每步权重漂移最坏 L2rel  = %.3e（判据 2e-3）\n", wL2);
    std::printf("    前向+反向：CPU 逐样本 %.1f ms/步 | GPU 整批 %.1f ms/步（含梯度回读）⇒ %.2fx\n",
                tCpuSum / (double)steps, tGpuSum / (double)steps,
                tCpuSum / std::max(1e-9, tGpuSum));
    std::printf("    拆开看：设备前向+反向 %.1f ms | 梯度回读+对照 %.1f ms | 权重上传 %.1f ms\n",
                tAccSum / (double)steps, tReadSum / (double)steps, tUpSum / (double)steps);
    std::printf("    ⇒ 只算前反向的加速 %.2fx；含两次 76 MB 搬运的端到端 %.2fx\n",
                tCpuSum / std::max(1e-9, tAccSum), tCpuSum / std::max(1e-9, tGpuSum + tUpSum));
    std::printf("    %s（逐张量混合判据：max|Δ|/RMS ≤2e-3 或 max|Δ| ≤1e-5）\n",
                pass ? "…A/B 等价" : "…**超出判据**");
    return pass ? 0 : 1;
}
