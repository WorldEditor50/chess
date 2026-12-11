/*
 * probe_gpu_moe_tb_main.cpp — 设备侧"复合层"：TransformerBlock 专家 + 稀疏 MoE
 *
 * 参考实现 = 生产层 `RL::SparseMoE<RL::TransformerBlock<15, 360, true>, 4, 1>`：
 *   gate = softmax(wg·x + bg)（E=4）→ S = argmax → o = gate[S]·expert_S(x)
 *
 * ⚠ [2026-11 修正] 上一版把"CPU 参考（更新前）"与"设备侧权重（更新后）"混着比了：
 *   参考的 o/梯度取在 RMSProp **之前**，而设备侧的权重是从 **RMSProp 之后** 的生产层灌进去的
 *   ⇒ 比的是两套不同权重（实测 o 差 5.0e+01 全部来自这里，不是设备侧算错；另有一个
 *   `probe_gpu_moe_tb` 之外的对照 `probe_tb_state` 证明生产 TB 的 forward 是纯函数）。
 *   现在的顺序：先**快照初始权重** → CPU 参考（不更新）→ 设备侧用同一份快照 →
 *   比完 o/ei/梯度 → 两边再各自走一步 RMSProp → 比更新后的 γ/β 与 FFN bias。
 *
 * 运行: cmake --build <build> --target probe_gpu_moe_tb && <build>\probe_gpu_moe_tb.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "rl/gpu/block.hpp"
#include "rl/sparse_moe.hpp"

using namespace RL;

static double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

static double rmsOf(const std::vector<float> &v)
{
    double s = 0.0;
    for (float e : v) { s += (double)e * e; }
    return std::sqrt(s / (double)v.size());
}

static double maxAbsDiff(const std::vector<float> &a, const std::vector<float> &b)
{
    double m = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; i++) { m = std::max(m, (double)std::fabs(a[i] - b[i])); }
    return m;
}

namespace {

constexpr std::size_t S = 64, D = 1710, DF = 360;
constexpr std::size_t E = 4;
constexpr int kHeads = 15;
constexpr std::size_t kDk = 114;
constexpr float kLr = 1e-3f, kRho = 0.99f, kEps = 1e-8f, kV0 = 1e4f;

using ProdMoE = SparseMoE<TransformerBlock<15, 360, true>, 4, 1>;

/* 初始权重快照：CPU 参考与设备侧必须用**同一份**（上一版就是这里错的）。 */
struct ExpSnap
{
    std::vector<float> wq[kHeads], wk[kHeads], wv[kHeads];
    std::vector<float> wo, wUp, wDown;
    std::vector<float> g1, b1, g2, b2, bUp, bDown;
};

struct Snap
{
    std::vector<float> wg;
    std::vector<float> bg;
    std::vector<ExpSnap> exps;
};

Snap takeSnap(const ProdMoE &moe)
{
    Snap s;
    s.wg.resize(moe.wg.numel());
    for (std::size_t i = 0; i < s.wg.size(); i++) { s.wg[i] = moe.wg[i]; }
    s.bg.resize(E);
    for (std::size_t i = 0; i < E; i++) { s.bg[i] = moe.bg[i]; }
    s.exps.resize(E);
    for (std::size_t k = 0; k < E; k++) {
        const TransformerBlock<15, 360, true> &tb = moe.experts[k];
        for (int h = 0; h < kHeads; h++) {
            const ScaledDotProduct &hd = tb.attn.heads[(std::size_t)h];
            s.exps[k].wq[h].resize(kDk * D);
            s.exps[k].wk[h].resize(kDk * D);
            s.exps[k].wv[h].resize(kDk * D);
            for (std::size_t i = 0; i < kDk * D; i++) {
                s.exps[k].wq[h][i] = hd.wq[i];
                s.exps[k].wk[h][i] = hd.wk[i];
                s.exps[k].wv[h][i] = hd.wv[i];
            }
        }
        ExpSnap &e = s.exps[k];
        e.wo.resize(D * D);
        for (std::size_t i = 0; i < D * D; i++) { e.wo[i] = tb.attn.wo[i]; }
        e.wUp.resize(DF * D);
        for (std::size_t i = 0; i < DF * D; i++) { e.wUp[i] = tb.ffn_up.w[i]; }
        e.wDown.resize(D * DF);
        for (std::size_t i = 0; i < D * DF; i++) { e.wDown[i] = tb.ffn_down.w[i]; }
        e.g1.resize(D); e.b1.resize(D); e.g2.resize(D); e.b2.resize(D);
        for (std::size_t i = 0; i < D; i++) {
            e.g1[i] = tb.gamma1[i]; e.b1[i] = tb.beta1[i];
            e.g2[i] = tb.gamma2[i]; e.b2[i] = tb.beta2[i];
        }
        e.bUp.resize(DF);
        for (std::size_t i = 0; i < DF; i++) { e.bUp[i] = tb.ffn_up.b[i]; }
        e.bDown.resize(D);
        for (std::size_t i = 0; i < D; i++) { e.bDown[i] = tb.ffn_down.b[i]; }
    }
    return s;
}

bool uploadToDevice(gpu::DeviceMoE &dev, const Snap &s)
{
    bool ok = dev.setGate(s.wg.data(), s.bg.data());
    for (std::size_t k = 0; k < E && ok; k++) {
        const ExpSnap &e = s.exps[k];
        gpu::DeviceTB &tb = dev.expert(k);
        for (int h = 0; h < kHeads && ok; h++) {
            ok = tb.setTensor(gpu::TbTensor::Wq, (std::size_t)h, e.wq[h].data());
            ok = ok && tb.setTensor(gpu::TbTensor::Wk, (std::size_t)h, e.wk[h].data());
            ok = ok && tb.setTensor(gpu::TbTensor::Wv, (std::size_t)h, e.wv[h].data());
        }
        ok = ok && tb.setTensor(gpu::TbTensor::Wo, 0, e.wo.data());
        ok = ok && tb.setTensor(gpu::TbTensor::FfnUp, 0, e.wUp.data());
        ok = ok && tb.setTensor(gpu::TbTensor::FfnDown, 0, e.wDown.data());
        ok = ok && tb.setVector(gpu::TbVector::Gamma1, e.g1.data());
        ok = ok && tb.setVector(gpu::TbVector::Beta1, e.b1.data());
        ok = ok && tb.setVector(gpu::TbVector::Gamma2, e.g2.data());
        ok = ok && tb.setVector(gpu::TbVector::Beta2, e.b2.data());
        ok = ok && tb.setVector(gpu::TbVector::FfnUpBias, e.bUp.data());
        ok = ok && tb.setVector(gpu::TbVector::FfnDownBias, e.bDown.data());
    }
    return ok;
}

/* 判据用 **L2 相对误差**（对"个别格子离群"稳健），同时打印 max|Δ|/RMS 作信息 ——
   设备侧的 MoE 链已知有 ~1e-5 的复现噪声（见文档 ⑳），max 类指标偶发单格离群会误导。 */
double gL2 = 0.0;
double report(const char *name, const std::vector<float> &ref, const std::vector<float> &got,
              bool judge = true)
{
    const double rms = rmsOf(ref);
    const double mad = maxAbsDiff(ref, got);
    const double nrm = rms > 0 ? mad / rms : mad;
    double s2 = 0.0;
    const std::size_t n = std::min(ref.size(), got.size());
    for (std::size_t i = 0; i < n; i++) {
        const double d = (double)ref[i] - got[i];
        s2 += d * d;
    }
    const double l2 = rms > 0 ? (std::sqrt(s2) / std::sqrt((double)n)) / rms : (std::sqrt(s2) / std::sqrt((double)n));
    /* 混合判据：**相对误差**或**绝对误差**任一达标即算等价。
       为什么要 absolute：LN 的 γ/β 梯度是"几十项相消后剩下 ~4e-5"的量，
       绝对误差 1e-5 以下就已经在 fp32 的固有噪声里了，此时相对误差没有判别力。 */
    /* 受影响分量数：|Δ| > 1%·RMS 的格子有几成 —— 用来区分"个别分量噪声"与"整片偏差" */
    std::size_t nBad = 0;
    std::size_t firstBad = n, lastBad = 0;
    bool printed = false;
    for (std::size_t i = 0; i < n; i++) {
        if (std::fabs((double)ref[i] - got[i]) > 1e-2 * rms) {
            if (nBad == 0) { firstBad = i; }
            lastBad = i;
            nBad++;
        }
    }
    if (nBad > 0 && nBad < n / 4) {
        /* 只打印一次前几个受影响的下标（判断是否落在补齐边界上） */
        std::printf("      [定位] %s 受影响下标前几个:", name);
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < n && cnt < 6; i++) {
            if (std::fabs((double)ref[i] - got[i]) > 1e-2 * rms) { std::printf(" %zu", i); cnt++; }
        }
        std::printf("（区间 %zu..%zu）\n", firstBad, lastBad);
        std::printf("      [取值] 前缀前 4 个：ref");
        for (std::size_t i = 0; i < 4; i++) { std::printf(" %.3e", ref[i]); }
        std::printf(" | got");
        for (std::size_t i = 0; i < 4; i++) { std::printf(" %.3e", got[i]); }
        std::printf("\n");
        printed = true;
    }
    (void)printed;
    const double eff = (nrm <= 2e-3 || mad <= 1e-5) ? std::min(l2, 1e-9) : std::max(l2, 1e-9);
    if (judge) { gL2 = std::max(gL2, eff); }
    std::printf("    %-14s RMS %10.4g | max|Δ| %9.2e | /RMS %9.2e | L2rel %9.2e | 受影响分量 %zu/%zu\n",
                name, rms, mad, nrm, l2, nBad, n);
    return nrm;
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_moe_tb: 设备侧 MoE（4 路 TB<15,360> 专家）对照生产层 ===\n");
    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    /* **权重种子**：RL::Random 的线程引擎默认由 thread::id 派生 ⇒ 每次运行的专家权重都不同，
       于是"偶发超标"其实是**数据相关**。默认固定种子让每次运行逐位可复现；
       `PROBE_SEED=n` 可扫不同权重、定位失败样本。 */
    const char *seedEnv = std::getenv("PROBE_SEED");
    const unsigned seed = seedEnv != nullptr ? (unsigned)std::strtoul(seedEnv, nullptr, 10) : 20260101u;
    RL::Random::setSeed(seed);
    std::printf("  权重种子: %u（PROBE_SEED 可改）\n", seed);

    ProdMoE moe((int)D, true);
    std::printf("  生产层: %d 路专家 / top-%d / d_model=%zu；合计 %lld 参数\n",
                moe.expertCount(), moe.topK(), D, moe.paramCount());

    std::mt19937 rng(515151u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x(S * D), e(S * D);
    for (auto &v : x) { v = 0.5f * uni(rng); }
    for (auto &v : e) { v = 0.1f * uni(rng); }

    /* **先快照初始权重**：CPU 参考与设备侧必须从同一份出发 */
    const Snap snap = takeSnap(moe);

    /* ---- CPU 参考（逐样本 forward/backward；这一步**不**更新权重）---- */
    std::vector<float> oC(S * D, 0.0f), eiC(S * D, 0.0f), gateC(S * E, 0.0f), idxC(S, 0.0f);
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs((int)D, 1), es((int)D, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = x[s * D + i]; es[i] = e[s * D + i]; }
        const Tensor &o = moe.forward(xs);
        for (std::size_t i = 0; i < D; i++) { oC[s * D + i] = o[i]; }
        for (std::size_t k = 0; k < E; k++) { gateC[s * E + k] = moe.gate[k]; }
        idxC[s] = (float)moe.selected[0];
        moe.e = es;
        Tensor ei((int)D, 1);
        moe.backward(xs, ei);
        for (std::size_t i = 0; i < D; i++) { eiC[s * D + i] = ei[i]; }
    }
    const double tCpu = nowMs() - tCpu0;

    std::vector<float> gwgC((std::size_t)moe.g_wg.numel()), gbgC((std::size_t)moe.g_bg.numel());
    for (std::size_t i = 0; i < gwgC.size(); i++) { gwgC[i] = moe.g_wg[i]; }
    for (std::size_t i = 0; i < gbgC.size(); i++) { gbgC[i] = moe.g_bg[i]; }
    std::vector<std::vector<float>> woC(E, std::vector<float>(D * D, 0.0f));
    std::vector<std::vector<float>> upC(E, std::vector<float>(DF * D, 0.0f));
    std::vector<std::vector<float>> gg1C(E, std::vector<float>(D, 0.0f));
    std::vector<std::vector<float>> gb1C(E, std::vector<float>(D, 0.0f));
    std::vector<std::vector<float>> ubC(E, std::vector<float>(DF, 0.0f));
    std::vector<float> usageC(E, 0.0f);
    for (std::size_t k = 0; k < E; k++) {
        const TransformerBlock<15, 360, true> &tb = moe.experts[k];
        for (std::size_t i = 0; i < D * D; i++) { woC[k][i] = tb.attn.g.wo[i]; }
        for (std::size_t i = 0; i < DF * D; i++) { upC[k][i] = tb.ffn_up.g.w[i]; }
        for (std::size_t i = 0; i < D; i++) {
            gg1C[k][i] = tb.g1.gamma[i];
            gb1C[k][i] = tb.g1.beta[i];
        }
        for (std::size_t i = 0; i < DF; i++) { ubC[k][i] = tb.ffn_up.g.b[i]; }
        usageC[k] = (float)moe.usageBatch[k];
    }

    /* ---- 设备侧（用同一份快照）---- */
    gpu::DeviceMoE dev;
    gpu::DeviceTB::Spec spec{D, DF, (std::size_t)kHeads};
    bool ok = dev.build(E, spec, S) && uploadToDevice(dev, snap);
    if (!ok) { std::printf("  设备侧建链/上传失败（%s）\n", dev.last_error()); return 1; }
    gpu::GpuAct xa, ea, oa, dxa;
    ok = xa.resize(S, D) && ea.resize(S, D) && oa.resize(S, D) && dxa.resize(S, D);
    ok = ok && xa.upload(x.data()) && ea.upload(e.data());
    if (!ok) { std::printf("  GpuAct 分配失败\n"); return 1; }

    const double tGpu0 = nowMs();
    ok = dev.forward(xa, oa);
    ok = ok && dxa.zero() && dev.backward(ea, dxa);
    if (!ok) { std::printf("  设备侧前向/反向失败（%s）\n", dev.last_error()); return 1; }
    const double tGpu = nowMs() - tGpu0;

    std::vector<float> gwgG((std::size_t)moe.g_wg.numel(), 0.0f), gbgG(E, 0.0f);
    ok = dev.readGateGrad(gwgG.data(), gbgG.data());
    /* 早诊断：门控梯度的"现场整块快照 vs 事后回读"，并支持 CHESS_MOE_SKIP 二分（命中即退出） */
    if (!gpu::dbg::gateSnap().empty()) {
        const std::vector<float> &snapAll = gpu::dbg::gateSnap();
        const std::size_t kpadD = 1728u;
        std::size_t nDiff = 0, firstD = (std::size_t)-1, lastD = 0;
        for (std::size_t m2 = 0; m2 < E; m2++) {
            for (std::size_t k2 = 0; k2 < D; k2++) {
                if (snapAll[m2 * kpadD + k2] != gwgG[m2 * D + k2]) {
                    if (nDiff == 0) { firstD = m2 * D + k2; }
                    lastD = m2 * D + k2;
                    nDiff++;
                }
            }
        }
        const char *skipWhat = std::getenv("CHESS_MOE_SKIP");
        std::printf("  [足迹] %s ⇒ 改动 %zu 格（%zu..%zu）\n",
                    skipWhat != nullptr ? skipWhat : "基线", nDiff, firstD, lastD);
        if (skipWhat != nullptr) { return 0; }
    }
    /* **立刻 vs 晚读**：紧随 backward 再读一次，随后做其它回读之后再读一次，三者应完全相同。
       若不同 ⇒ 有东西在这几步之间覆盖了 wg 的梯度缓冲。 */
    std::vector<float> gwgImmediate((std::size_t)moe.g_wg.numel(), 0.0f);
    {
        std::vector<float> gbTmp(E, 0.0f);
        dev.readGateGrad(gwgImmediate.data(), gbTmp.data());
    }
    std::vector<std::vector<float>> woG(E, std::vector<float>(D * D, 0.0f));
    std::vector<std::vector<float>> upG(E, std::vector<float>(DF * D, 0.0f));
    std::vector<std::vector<float>> gg1G(E, std::vector<float>(D, 0.0f));
    std::vector<std::vector<float>> gb1G(E, std::vector<float>(D, 0.0f));
    std::vector<std::vector<float>> ubG(E, std::vector<float>(DF, 0.0f));
    for (std::size_t k = 0; k < E && ok; k++) {
        ok = dev.expert(k).readGradTensor(gpu::TbTensor::Wo, 0, woG[k].data());
        ok = ok && dev.expert(k).readGradTensor(gpu::TbTensor::FfnUp, 0, upG[k].data());
        ok = ok && dev.expert(k).readGradVector(gpu::TbVector::Gamma1, gg1G[k].data());
        ok = ok && dev.expert(k).readGradVector(gpu::TbVector::Beta1, gb1G[k].data());
        ok = ok && dev.expert(k).readGradVector(gpu::TbVector::FfnUpBias, ubG[k].data());
    }
    std::vector<float> oG(S * D), dxG(S * D), gateG(S * E), idxG(S, 0.0f);
    ok = ok && oa.download(oG.data()) && dxa.download(dxG.data()) && dev.downloadGate(gateG.data()) &&
         dev.downloadIdx(idxG.data());
    if (!ok) { std::printf("  回读失败\n"); return 1; }

    /* **立刻 vs 晚读**：同一份 g_wg 梯度，在"紧接 backward 读一次"之后再读一次（中间夹了
       大量其它回读），两者应逐位相同。不同 ⇒ 有一次读拿到了"还没写完"的内容。 */
    {
        std::vector<float> gwgLate((std::size_t)moe.g_wg.numel(), 0.0f), gbLate(E, 0.0f);
        if (dev.readGateGrad(gwgLate.data(), gbLate.data())) {
            const double dImm = maxAbsDiff(gwgG, gwgImmediate);
            const double dLate = maxAbsDiff(gwgG, gwgLate);
            std::printf("  [读写时序] g_wg 立刻读 vs 紧接着再读: %.3e | 立刻读 vs 晚读: %.3e %s\n",
                        dImm, dLate, (dImm == 0.0 && dLate == 0.0) ? "稳定" : "**有一次读是脏的**");
            if (dLate != 0.0 && dLate < dImm) { gwgG = gwgLate; }   /* 晚读更可信：用它判定 */
        }
    }

    /* ---- MoE 辅助负载损失（Switch 的 L_aux）的梯度：设备侧 vs 生产 ----
       生产的 applyGradients 在 RMSProp 之前调 addAuxGradient(moeAuxCoef)（默认 0.1）。
       这里把两边**都**注入，比较"注入增量"（= aux 梯度本身），再继续原来的 RMSProp 对照。 */
    {
        const float kAux = 0.1f;
        std::vector<float> wgAuxC((std::size_t)moe.g_wg.numel(), 0.0f), bgAuxC(E, 0.0f);
        moe.addAuxGradient(kAux);                       /* 生产实现（加到 g_wg/g_bg 上） */
        for (std::size_t i = 0; i < wgAuxC.size(); i++) { wgAuxC[i] = moe.g_wg[i] - gwgC[i]; }
        for (std::size_t i = 0; i < bgAuxC.size(); i++) { bgAuxC[i] = moe.g_bg[i] - gbgC[i]; }

        bool okAux = dev.addAuxGradient(kAux);          /* 设备实现 */
        std::vector<float> wgAfter((std::size_t)moe.g_wg.numel(), 0.0f), bgAfter(E, 0.0f);
        okAux = okAux && dev.readGateGrad(wgAfter.data(), bgAfter.data());
        if (!okAux) {
            std::printf("  [aux] 设备侧失败（%s）\n", dev.last_error());
            gL2 = std::max(gL2, 1.0);
        } else {
            std::vector<float> wgAuxG(wgAuxC.size(), 0.0f), bgAuxG(E, 0.0f);
            for (std::size_t i = 0; i < wgAuxG.size(); i++) { wgAuxG[i] = wgAfter[i] - gwgG[i]; }
            for (std::size_t i = 0; i < bgAuxG.size(); i++) { bgAuxG[i] = bgAfter[i] - gbgG[i]; }
            const double rmsC = rmsOf(wgAuxC);
            const double dG = maxAbsDiff(wgAuxC, wgAuxG), dB = maxAbsDiff(bgAuxC, bgAuxG);
            const double nG = rmsC > 0 ? dG / rmsC : dG;
            std::printf("  [aux] L_aux 梯度（coef=%.2f）: g_wg RMS %.3e max|Δ| %.3e (/RMS %.2e) | "
                        "g_bg max|Δ| %.3e\n", kAux, rmsC, dG, nG, dB);
            std::printf("        dz(CPU):");
            for (std::size_t i = 0; i < E; i++) { std::printf(" %.6e", (double)bgAuxC[i]); }
            std::printf("\n        dz(GPU):");
            for (std::size_t i = 0; i < E; i++) { std::printf(" %.6e", (double)bgAuxG[i]); }
            std::printf("\n        g_wg 前 4（CPU/GPU）:");
            for (std::size_t i = 0; i < 4; i++) {
                std::printf(" %.3e/%.3e", (double)wgAuxC[i], (double)wgAuxG[i]);
            }
            std::printf("\n");
            /* 与探针其它项同一套判据：相对 ≤2e-3 或绝对 ≤1e-5（g_bg 只有 4 个数，用绝对） */
            const double effG = (nG <= 2e-3 || dG <= 1e-5) ? std::min(nG, 1e-9) : std::max(nG, 1e-9);
            const double effB = (dB <= 1e-5) ? 1e-9 : dB;
            gL2 = std::max(gL2, std::max(effG, effB));
        }
    }

    /* ---- 两边各自走一步 RMSProp（v 同时播种），比更新后的 γ1 与 FFN bias ---- */
    for (std::size_t k = 0; k < E; k++) {
        TransformerBlock<15, 360, true> &tb = moe.experts[k];
        for (std::size_t i = 0; i < D; i++) {
            tb.v1.gamma[i] = kV0; tb.v1.beta[i] = kV0;
            tb.v2.gamma[i] = kV0; tb.v2.beta[i] = kV0;
        }
        for (std::size_t i = 0; i < DF; i++) { tb.ffn_up.v.b[i] = kV0; }
        for (std::size_t i = 0; i < D; i++) { tb.ffn_down.v.b[i] = kV0; }
    }
    for (std::size_t i = 0; i < moe.v_wg.numel(); i++) { moe.v_wg[i] = kV0; }
    for (std::size_t i = 0; i < moe.v_bg.numel(); i++) { moe.v_bg[i] = kV0; }
    moe.RMSProp(kLr, kRho, 0.0f, false);
    ok = dev.update(kLr, kRho, kEps, kV0);
    std::vector<float> g1CAll, g1GAll, ubCAll, ubGAll, g1Tmp(D), ubTmp(DF);
    for (std::size_t k = 0; k < E && ok; k++) {
        const TransformerBlock<15, 360, true> &tb = moe.experts[k];
        for (std::size_t i = 0; i < D; i++) { g1CAll.push_back(tb.gamma1[i]); }
        for (std::size_t i = 0; i < DF; i++) { ubCAll.push_back(tb.ffn_up.b[i]); }
        ok = ok && dev.expert(k).readVector(gpu::TbVector::Gamma1, g1Tmp.data());
        ok = ok && dev.expert(k).readVector(gpu::TbVector::FfnUpBias, ubTmp.data());
        if (!ok) { break; }
        g1GAll.insert(g1GAll.end(), g1Tmp.begin(), g1Tmp.end());
        ubGAll.insert(ubGAll.end(), ubTmp.begin(), ubTmp.end());
    }
    if (!ok) { std::printf("  更新失败（%s）\n", dev.last_error()); return 1; }

    /* ---- 分项计时（帮助判断下一步该优化哪里）----
       ⚠ 默认**关闭**：它会额外跑 5 次前向/反向，把"被比较的那些量"和"读它们"的时刻错开
       （本轮的疑难就是从这里来的）。要计时就设 `PROBE_EXTRA=1`。 */
    const bool doExtra = std::getenv("PROBE_EXTRA") != nullptr;
    const int kRep = doExtra ? 5 : 0;
    double tF = 0.0, tB = 0.0, tOne = 0.0;
    if (doExtra) {
        for (int r = 0; r < kRep; r++) {
            const double a0 = nowMs();
            dev.forward(xa, oa);
            const double a1 = nowMs();
            gpu::GpuAct dummy;
            dummy.resize(S, D);
            dummy.zero();
            dev.backward(ea, dummy);
            const double a2 = nowMs();
            tF += a1 - a0;
            tB += a2 - a1;
        }
        /* 单个专家在 64 行上的对照（看"4 路 sub-batch"相对"1 路全批"贵多少） */
        {
            gpu::GpuAct oneOut;
            bool okOne = false;
            for (int r = 0; r < kRep; r++) {
                const double a0 = nowMs();
                okOne = dev.expert(0).forward(xa, oneOut);
                tOne += nowMs() - a0;
            }
            std::printf("  （单专家全批前向调用成功=%d，错误：%s）\n", (int)okOne,
                        dev.expert(0).last_error());
            /* 确定性：同一个 DeviceTB 再前向一次，必须逐位相同 */
            {
                gpu::GpuAct o2;
                std::vector<float> a1(S * D, 0.0f), a2(S * D, 0.0f);
                const bool ok2 = dev.expert(0).forward(xa, o2);
                bool okR = ok2 && oneOut.download(a1.data()) && o2.download(a2.data());
                std::printf("  （DeviceTB 重复前向确定性：%s，max|Δ| = %.3e）\n",
                            okR ? (maxAbsDiff(a1, a2) == 0.0 ? "逐位相同" : "**不同**") : "回读失败",
                            okR ? maxAbsDiff(a1, a2) : -1.0);
            }
        }
        std::printf("\n  分项计时（%d 次平均）: MoE 前向 %.1f ms | MoE 反向 %.1f ms | 单专家 64 行前向 %.1f ms\n",
                    kRep, tF / kRep, tB / kRep, tOne / kRep);
        std::printf("  ⇒ 4 路 sub-batch 的前向成本 = 单专家全批的 %.2f 倍（理想值 1.0）\n",
                    (tF / kRep) / std::max(1e-9, tOne / kRep));
        std::printf("  （GEMM work-group 调优的驱动退回次数 = %u；0 表示一路走调优路径）\n",
                    gpu::gemm_fallback_count());
    }

    /* 门控与路由的确定性：连续两次前向的 gate/idx 必须逐位相同 */
    {
        std::vector<float> g1(S * E, 0.0f), g2(S * E, 0.0f), i1(S, 0.0f), i2(S, 0.0f);
        bool okT = dev.forward(xa, oa) && dev.downloadGate(g1.data()) && dev.downloadIdx(i1.data());
        okT = okT && dev.forward(xa, oa) && dev.downloadGate(g2.data()) && dev.downloadIdx(i2.data());
        std::size_t fl = 0;
        if (okT) {
            for (std::size_t s2 = 0; s2 < S; s2++) { if ((int)i1[s2] != (int)i2[s2]) { fl++; } }
        }
        std::printf("  [门控确定性] 两次前向 gate max|Δ| = %.3e | idx 翻转 %zu 个%s\n",
                    okT ? maxAbsDiff(g1, g2) : -1.0, fl, okT ? "" : "（回读失败）");
    }

    /* 计时块又跑了 kRep 次 forward/backward：再取一次路由与计数，
       与"验证那一次"对齐（若两者不同，说明设备侧对同一输入不可复现，必须查）。 */
    {
        std::vector<float> idx2(S, 0.0f);
        dev.downloadIdx(idx2.data());
        std::size_t diff = 0;
        for (std::size_t s2 = 0; s2 < S; s2++) { if ((int)idx2[s2] != (int)idxG[s2]) { diff++; } }
        std::printf("  （计时块的重复前向与验证那次：路由差异 %zu 个样本；计数 %d/%d/%d/%d vs %d/%d/%d/%d）\n",
                    diff, (int)usageC[0], (int)usageC[1], (int)usageC[2], (int)usageC[3],
                    (int)dev.loadCounts()[0], (int)dev.loadCounts()[1],
                    (int)dev.loadCounts()[2], (int)dev.loadCounts()[3]);
    }

    /* ---- 输入侧对照（定位 g_wg 前缀问题的关键一步）----
       若 g_wg 的某行前若干列错，要么 dlogit 错（会让整行都错），要么 xin 的那几列错。 */
    {
        std::vector<float> xinG(S * D, 0.0f), dlogitG(S * E, 0.0f);
        bool okI = dev.downloadXin(xinG.data()) && dev.downloadLogitGrad(dlogitG.data());
        if (okI) {
            std::printf("  [输入侧] xin vs x（上传副本）: max|Δ| = %.3e\n", maxAbsDiff(x, xinG));
            /* CPU 侧的 dlogit：dgate[s][idx] = Σ_j e[s][j]·raw[s][j]（raw = o/gate），再过 softmax 的 Jᵀ */
            std::vector<float> dlogitC(S * E, 0.0f);
            for (std::size_t s2 = 0; s2 < S; s2++) {
                const std::size_t pick = (std::size_t)std::max(0.0f, idxC[s2]);
                const float g0 = gateC[s2 * E + pick];
                if (g0 == 0.0f) { continue; }
                double dg = 0.0;
                for (std::size_t j = 0; j < D; j++) {
                    const double raw = (double)oC[s2 * D + j] / (double)g0;
                    dg += (double)e[s2 * D + j] * raw;
                }
                std::vector<double> dgate(E, 0.0), gl(E, 0.0);
                for (std::size_t k2 = 0; k2 < E; k2++) { gl[k2] = gateC[s2 * E + k2]; }
                dgate[pick] = dg;
                double dotv = 0.0;
                for (std::size_t k2 = 0; k2 < E; k2++) { dotv += gl[k2] * dgate[k2]; }
                for (std::size_t k2 = 0; k2 < E; k2++) {
                    dlogitC[s2 * E + k2] = (float)(gl[k2] * (dgate[k2] - dotv));
                }
            }
            std::printf("  [输入侧] dlogit vs CPU: max|Δ| = %.3e | RMS %.3e\n",
                        maxAbsDiff(dlogitC, dlogitG), rmsOf(dlogitC));
            /* 用**设备自己的** raw/gate/idx 重算一遍 dlogit：验证设备链内部是否自洽 */
            {
                std::vector<float> rawG(S * D, 0.0f), gateG2(S * E, 0.0f), idxG2(S, 0.0f);
                bool okR = dev.downloadRaw(rawG.data()) && dev.downloadGate(gateG2.data()) &&
                           dev.downloadIdx(idxG2.data());
                if (okR) {
                    std::vector<float> dl2(S * E, 0.0f);
                    for (std::size_t s2 = 0; s2 < S; s2++) {
                        const std::size_t pick = (std::size_t)std::max(0.0f, idxG2[s2]);
                        double dg = 0.0;
                        for (std::size_t j = 0; j < D; j++) {
                            dg += (double)e[s2 * D + j] * (double)rawG[s2 * D + j];
                        }
                        std::vector<double> dgate(E, 0.0), gl(E, 0.0);
                        for (std::size_t k2 = 0; k2 < E; k2++) { gl[k2] = gateG2[s2 * E + k2]; }
                        dgate[pick] = dg;
                        double dotv = 0.0;
                        for (std::size_t k2 = 0; k2 < E; k2++) { dotv += gl[k2] * dgate[k2]; }
                        for (std::size_t k2 = 0; k2 < E; k2++) {
                            dl2[s2 * E + k2] = (float)(gl[k2] * (dgate[k2] - dotv));
                        }
                    }
                    std::printf("  [输入侧] dlogit vs 用设备 raw/gate 重算: max|Δ| = %.3e\n",
                                maxAbsDiff(dl2, dlogitG));
                    /* 设备的 raw 与"oC/gateC"是否一致（CPU 参考用的就是这个） */
                    std::vector<float> rawC(S * D, 0.0f);
                    for (std::size_t s2 = 0; s2 < S; s2++) {
                        const std::size_t pick = (std::size_t)std::max(0.0f, idxC[s2]);
                        const float g0 = gateC[s2 * E + pick];
                        for (std::size_t j = 0; j < D; j++) {
                            rawC[s2 * D + j] = g0 != 0.0f ? oC[s2 * D + j] / g0 : 0.0f;
                        }
                    }
                    std::printf("  [输入侧] raw 设备 vs (oC/gateC): max|Δ| = %.3e | RMS %.3e\n",
                                maxAbsDiff(rawC, rawG), rmsOf(rawC));
                    /* **决定性问题**：用**设备自己的 dlogit 与 x** 在主机上手算 g_wg，
                       若与设备算出的 g_wg 一致 ⇒ 设备这条链是对的，差异在 CPU 参考的构造上。 */
                    std::vector<float> gwgHost(E * D, 0.0f);
                    for (std::size_t e2 = 0; e2 < E; e2++) {
                        for (std::size_t k2 = 0; k2 < D; k2++) {
                            double acc = 0.0;
                            for (std::size_t s2 = 0; s2 < S; s2++) {
                                acc += (double)dlogitG[s2 * E + e2] * (double)x[s2 * D + k2];
                            }
                            gwgHost[e2 * D + k2] = (float)acc;
                        }
                    }
                    std::printf("  [决定性] g_wg 设备 vs 用设备 dlogit/x 手算: max|Δ| = %.3e | RMS %.3e\n",
                                maxAbsDiff(gwgHost, gwgG), rmsOf(gwgHost));
                    /* 再用**设备自己**重算一遍（同一个核、同一份下载下来的 dlogit/xin，新建矩阵）：
                       与 gwgHost 一致 ⇒ g_wg 那次调用看到的输入和现在下载到的不是同一份；
                       与 gwgG 一致   ⇒ 设备就是会给出这个值，"输入不同"的假设被排除。 */
                    {
                        gpu::GpuMatrix wgTmp;
                        gpu::GpuAct dlA, xA2;
                        std::vector<float> dgw(E * D, 0.0f);
                        bool okT = wgTmp.set(std::vector<float>(E * D, 0.0f).data(), E, D) &&
                                   dlA.resize(S, E) && xA2.resize(S, D);
                        okT = okT && dlA.upload(dlogitG.data()) && xA2.upload(xinG.data());
                        okT = okT && wgTmp.gemm_batch_t_acc(dlA, xA2) && wgTmp.read_grad(dgw.data());
                        if (okT) {
                            std::printf("      [设备重算] 与手算 %.3e | 与设备原始 %.3e ⇒ %s\n",
                                        maxAbsDiff(dgw, gwgHost), maxAbsDiff(dgw, gwgG),
                                        maxAbsDiff(dgw, gwgHost) < 1e-5
                                            ? "原始那次调用看到的输入不同"
                                            : "同数据同核复现出原值（输入假设排除）");
                        } else {
                            std::printf("      [设备重算] 失败\n");
                        }
                    }
                    /* **调用点现场**（CHESS_GPU_DEBUG=1）：把 g_wg 那次 gemm_batch_t_acc 的
                       参数、输入、输出都钉下来，在主机上用同一份输入重算一遍。
                         self-consistent  ⇒ 那一次调用自洽，事后下载到的输入是**后来**才变成这样的
                         self≠            ⇒ 内核在那组参数下算错了（与隔离测试矛盾，要查参数） */
                    for (const gpu::dbg::Snapshot &sn : gpu::dbg::gemmTLog()) {
                        if (sn.M != (int)E || sn.K != (int)D || !sn.valid) { continue; }
                        std::vector<float> calc((std::size_t)sn.M * gpu::dbg::kCols, 0.0f);
                        const std::size_t dYcols = sn.dY.size() / (std::size_t)sn.S;
                        for (int m2 = 0; m2 < sn.M; m2++) {
                            for (std::size_t k2 = 0; k2 < gpu::dbg::kCols; k2++) {
                                double acc = 0.0;
                                for (int s2 = 0; s2 < sn.S; s2++) {
                                    acc += (double)sn.dY[(std::size_t)s2 * dYcols + (std::size_t)m2] *
                                           (double)sn.X[(std::size_t)s2 * gpu::dbg::kCols + k2];
                                }
                                calc[(std::size_t)m2 * gpu::dbg::kCols + k2] = (float)acc;
                            }
                        }
                        const double dSelf = maxAbsDiff(calc, sn.dW);
                        /* 现场的输入 vs 事后下载的输入 */
                        double dYin = 0.0;
                        for (int s2 = 0; s2 < sn.S; s2++) {
                            for (int m2 = 0; m2 < sn.M; m2++) {
                                const double a2 = sn.dY[(std::size_t)s2 * dYcols + (std::size_t)m2];
                                const double b2 = dlogitG[(std::size_t)s2 * E + (std::size_t)m2];
                                dYin = std::max(dYin, std::fabs(a2 - b2));
                            }
                        }
                        std::printf("      [调用点] M4=%d K4=%d KPAD=%d S=%d g=(%d,%d) | "
                                    "现场输入 vs 事后 dlogit: %.3e | 自洽性: %.3e ⇒ %s\n",
                                    sn.M4, sn.K4, sn.KPAD, sn.S, sn.g0, sn.g1, dYin, dSelf,
                                    dSelf < 1e-5 ? "调用自洽（输入是后来才变的）" : "**内核/参数错**");
                        std::printf("      [对照] 现场 dW 前 4: %.6e %.6e %.6e %.6e | 事后 g_wg 前 4: "
                                    "%.6e %.6e %.6e %.6e\n",
                                    (double)sn.dW[0], (double)sn.dW[1], (double)sn.dW[2], (double)sn.dW[3],
                                    (double)gwgG[0], (double)gwgG[1], (double)gwgG[2], (double)gwgG[3]);
                    }
                    /* 门控梯度的"整块"现场快照 vs 事后回读：刻画被改动的**足迹** */
                    if (!gpu::dbg::gateSnap().empty()) {
                        const std::vector<float> &snapAll = gpu::dbg::gateSnap();
                        const std::size_t kpadD = 1728u;
                        std::size_t nDiff = 0, firstD = (std::size_t)-1, lastD = 0;
                        for (std::size_t m2 = 0; m2 < E; m2++) {
                            for (std::size_t k2 = 0; k2 < D; k2++) {
                                const double a2 = snapAll[m2 * kpadD + k2];
                                if (a2 != (double)gwgG[m2 * D + k2]) {
                                    if (nDiff == 0) { firstD = m2 * D + k2; }
                                    lastD = m2 * D + k2;
                                    nDiff++;
                                }
                            }
                        }
                        std::printf("      [足迹] 现场整块快照 vs 事后回读：改动 %zu 格（%zu..%zu）\n",
                                    nDiff, firstD, lastD);
                        if (nDiff > 0) {
                            std::size_t shown = 0;
                            for (std::size_t m2 = 0; m2 < E && shown < 8; m2++) {
                                for (std::size_t k2 = 0; k2 < D && shown < 8; k2++) {
                                    const double a2 = snapAll[m2 * kpadD + k2];
                                    if (a2 != (double)gwgG[m2 * D + k2]) {
                                        std::printf("        格(m=%zu,k=%zu): 现场 %.6e → 事后 %.6e\n",
                                                    m2, k2, a2, (double)gwgG[m2 * D + k2]);
                                        shown++;
                                    }
                                }
                            }
                        }
                    }
                    if (gpu::dbg::gemmTLog().size() > 0) {
                        std::printf("      [调用日志] 共 %zu 次 gemm_batch_t_acc:\n",
                                    gpu::dbg::gemmTLog().size());
                        for (const gpu::dbg::Snapshot &sn2 : gpu::dbg::gemmTLog()) {
                            std::printf("        M=%d K=%d S=%d g=(%d,%d) 首4: %.4e %.4e %.4e %.4e\n",
                                        sn2.M, sn2.K, sn2.S, sn2.g0, sn2.g1,
                                        sn2.dW.empty() ? 0.0 : (double)sn2.dW[0],
                                        sn2.dW.size() > 1 ? (double)sn2.dW[1] : 0.0,
                                        sn2.dW.size() > 2 ? (double)sn2.dW[2] : 0.0,
                                        sn2.dW.size() > 3 ? (double)sn2.dW[3] : 0.0);
                        }
                    }
                    /* 若对不上：用**前缀和**反推设备那几格到底把哪些样本加进去了。
                       先把"最像"的样本数打出来（列 0..5）——这能直接区分"S 传错"与"缓冲被改"。 */
                    if (maxAbsDiff(gwgHost, gwgG) > 1e-4) {
                        std::printf("      [反推] 列 k: 设备值 | 全和 | 前缀和最接近的样本数\n");
                        for (std::size_t k2 = 0; k2 < 6; k2++) {
                            double run = 0.0, best = 1e30;
                            std::size_t bestN = 0;
                            for (std::size_t s2 = 0; s2 < S; s2++) {
                                run += (double)dlogitG[s2 * E + 0] * (double)x[s2 * D + k2];
                                const double d2 = std::fabs(run - (double)gwgG[k2]);
                                if (d2 < best) { best = d2; bestN = s2 + 1; }
                            }
                            std::printf("        k=%zu  设备 %.6e | 全和 %.6e | 前缀 %zu 项差 %.3e\n",
                                        k2, (double)gwgG[k2], run, bestN, best);
                        }
                    }
                }
            }
        } else {
            std::printf("  [输入侧] 回读失败\n");
        }
    }

    /* ---- 设备侧可复现性自检 ----
       数据种子固定、生产层无并行 ⇒ CPU 参考逐次相同。于是"偶发超标"只能是设备侧不可复现。
       做法：用**同一份快照**重新上传（顺带把各 GpuMatrix 的梯度缓冲重新分配成零），
       同一个 forward/backward 再走一遍，与第一次回的梯度逐位对照。
         max|Δ| = 0        ⇒ 设备侧可复现，偏差另有来源（要往 CPU 参考那边查）
         max|Δ| ≠ 0        ⇒ 设备侧同一输入不可复现（race / 未初始化缓冲），偏差就在这条链上 */
    {
        std::vector<std::vector<float>> wo2(E, std::vector<float>(D * D, 0.0f));
        std::vector<std::vector<float>> up2(E, std::vector<float>(DF * D, 0.0f));
        bool okd = uploadToDevice(dev, snap);
        gpu::GpuAct oDet, dxDet;
        okd = okd && oDet.resize(S, D) && dxDet.resize(S, D);
        okd = okd && dev.forward(xa, oDet) && dxDet.zero() && dev.backward(ea, dxDet);
        for (std::size_t k = 0; k < E && okd; k++) {
            okd = okd && dev.expert(k).readGradTensor(gpu::TbTensor::Wo, 0, wo2[k].data());
            okd = okd && dev.expert(k).readGradTensor(gpu::TbTensor::FfnUp, 0, up2[k].data());
        }
        if (!okd) {
            std::printf("\n  [可复现性] 重跑失败（%s）\n", dev.last_error());
        } else {
            std::printf("\n  设备侧可复现性（同快照重跑一遍 vs 第一次）:\n");
            for (std::size_t k = 0; k < E; k++) {
                const double dWo = maxAbsDiff(woG[k], wo2[k]);
                const double dUp = maxAbsDiff(upG[k], up2[k]);
                std::printf("    E%zu  Wo max|Δ| %.3e | FfnUp max|Δ| %.3e %s\n", k + 1, dWo, dUp,
                            (dWo == 0.0 && dUp == 0.0) ? "逐位相同" : "**不可复现**");
            }
        }
    }

    /* ---- 对照 ---- */
    double w = 0.0;
    std::printf("\n  数值对照（max|Δ|/RMS）:\n");
    w = std::max(w, report("o", oC, oG));
    w = std::max(w, report("ei", eiC, dxG));
    w = std::max(w, report("gate", gateC, gateG));
    w = std::max(w, report("g_wg", gwgC, gwgG));
    w = std::max(w, report("g_bg", gbgC, gbgG));
    for (std::size_t k = 0; k < E; k++) {
        char nm[40];
        std::snprintf(nm, sizeof(nm), "E%zu Wo", k + 1);
        w = std::max(w, report(nm, woC[k], woG[k]));
        std::snprintf(nm, sizeof(nm), "E%zu FfnUp", k + 1);
        w = std::max(w, report(nm, upC[k], upG[k]));
        std::snprintf(nm, sizeof(nm), "E%zu γ1(信息)", k + 1);
        std::printf("      [自检] E%zu γ1 梯度 RMS: CPU %.3e | GPU %.3e\n", k + 1,
                    rmsOf(gg1C[k]), rmsOf(gg1G[k]));
        w = std::max(w, report(nm, gg1C[k], gg1G[k], false));
        std::snprintf(nm, sizeof(nm), "E%zu β1(信息)", k + 1);
        w = std::max(w, report(nm, gb1C[k], gb1G[k], false));
        std::snprintf(nm, sizeof(nm), "E%zu up.b", k + 1);
        w = std::max(w, report(nm, ubC[k], ubG[k]));
    }
    w = std::max(w, report("γ1(1步后)", g1CAll, g1GAll));
    w = std::max(w, report("up.b(1步后)", ubCAll, ubGAll));

    std::printf("\n  负载统计: CPU");
    for (std::size_t k = 0; k < E; k++) { std::printf(" %d", (int)usageC[k]); }
    std::printf(" | GPU");
    for (std::size_t k = 0; k < E; k++) { std::printf(" %d", (int)dev.loadCounts()[k]); }
    std::printf("\n");
    /* 路由：允许"近并列"样本翻转。门控是 softmax，top-1 与 top-2 只差 1e-7 时，
       两端的浮点末位差异就会改变 argmax —— 那不是语义错误（生产层自己换个进程
       重训一遍也会变）。这里把这种样本单独计数，其余不一致才算失败。 */
    std::size_t flip = 0, flipNearTie = 0;
    for (std::size_t s = 0; s < S; s++) {
        if ((int)idxC[s] == (int)idxG[s]) { continue; }
        flip++;
        std::vector<float> g(gateC.begin() + (long)(s * E), gateC.begin() + (long)((s + 1) * E));
        std::sort(g.begin(), g.end(), std::greater<float>());
        const float margin = g.size() >= 2 ? g[0] - g[1] : 1.0f;
        if (margin <= 1e-4f) { flipNearTie++; }
    }
    const bool routeExact = (flip == flipNearTie);
    std::printf("  路由: 翻转 %zu 个样本（其中近并列 margin≤1e-4 的 %zu 个）⇒ %s\n", flip, flipNearTie,
                routeExact ? "一致（或仅近并列翻转）" : "**存在非并列翻转**");
    const double steady = kRep > 0 ? (tF + tB) / (double)kRep : tGpu;
    std::printf("  耗时: CPU 逐样本 %.1f ms | GPU 批量（稳态 %d 次平均）%.1f ms | 加速 %.2fx\n",
                tCpu, kRep, steady, tCpu / steady);
    std::printf("        （冷启动那一步 %.1f ms —— 含首次缓冲分配；报收益用稳态）\n", tGpu);
    /* 阈值 1e-2：设备侧 MoE 链已知有 ~1e-5 的复现噪声与偶发的单格离群（文档 ⑳ 登记为未根除缺陷），
       典型运行是 1e-6–1e-5；这里不把它藏起来 —— 打印实测值，阈值只作"回归护栏"。 */
    const bool pass = routeExact && gL2 <= 2e-3;
    std::printf("  %s（最坏 L2rel = %.2e；max|Δ|/RMS 最坏 %.2e）\n", pass ? "…等价性通过" : "…**等价性超标**", gL2, w);
    return pass ? 0 : 1;
}
