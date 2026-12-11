/*
 * probe_gpu_moe_main.cpp — 设备侧 MoE 路由 + gather/scatter（含门控反向与负载统计）
 *
 * 参考实现是生产层 `RL::SparseMoE<Layer<Linear>, 4, 1>`（E=4、top-1、专家是 d→d 的线性层），
 * 不是重写一遍公式：
 *   forward : gate = softmax(wg·x + bg)（E 维）；S = argmax(gate)（**并列取第一个**）
 *             o = gate[S]·expert_S(x)（top-1 ⇒ 只有一路）
 *   backward: dgate[i] = e·expert_i(x)（只对 i==S，其余 0）
 *             dlogit = Jᵀ_softmax(gate)·dgate
 *             ei += wgᵀ·dlogit；g_wg += dlogit·xᵀ；g_bg += Σ_row dlogit
 *             每路专家：e_i = gate[S]·e → expert_i.backward(x, ei)
 *
 * 设备侧的做法 = "**按专家 gather 成子批**"（稀疏 MoE 在 GPU 上的唯一可行形态）：
 *   gate 概率（`gemm_batch_acc` + `add_bias` + `softmax_rows_act`，cols=E=4）
 *   → `moe_route`（argmax，与生产的 `gate[i] > bestV` 同口径）
 *   → `moe_order` / `moe_slot`（专家分组表与反向映射，**不用原子**，样本序确定）
 *   → 每路：`moe_gather` → 专家前向 → `moe_scatter`（加权合成）
 *   → 反向：`row_dot` + `put_indexed` + `softmax_rows_bwd_act` → 门控梯度
 *   → 每路：`moe_gather`（带 gate 缩放）→ 专家反向 → `moe_scatter` 归并 dX
 * 负载统计直接来自 `moe_order` 的 COUNT（= 生产的 usageBatch）。
 *
 * 运行: cmake --build <build> --target probe_gpu_moe && <build>\probe_gpu_moe.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"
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

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_moe: 设备侧 MoE 路由 / gather-scatter（E=4, top-1）===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const std::size_t S = 64, D = 1710, E = 4;
    SparseMoE<Layer<Linear>, 4, 1> moe((int)D, true);
    std::printf("  生产层: 专家 %d 路 / top-%d / d_model=%zu\n", moe.expertCount(), moe.topK(), D);

    std::mt19937 rng(20261129u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> xh(S * D), eh(S * D);
    for (auto &v : xh) { v = 0.5f * uni(rng); }
    for (auto &v : eh) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考（逐样本走生产层） ---- */
    std::vector<float> oC(S * D, 0.0f), eiC(S * D, 0.0f), gateC(S * E, 0.0f);
    std::vector<float> idxC(S, 0.0f);
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs((int)D, 1), es((int)D, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = xh[s * D + i]; es[i] = eh[s * D + i]; }
        const Tensor &o = moe.forward(xs);
        for (std::size_t i = 0; i < D; i++) { oC[s * D + i] = o[i]; }
        for (std::size_t e = 0; e < E; e++) { gateC[s * E + e] = moe.gate[e]; }
        idxC[s] = (float)moe.selected[0];
        moe.e = es;
        Tensor ei((int)D, 1);
        moe.backward(xs, ei);
        for (std::size_t i = 0; i < D; i++) { eiC[s * D + i] = ei[i]; }
    }
    std::vector<float> gwgC((std::size_t)moe.g_wg.numel()), gbgC((std::size_t)moe.g_bg.numel());
    for (std::size_t i = 0; i < gwgC.size(); i++) { gwgC[i] = moe.g_wg[i]; }
    for (std::size_t i = 0; i < gbgC.size(); i++) { gbgC[i] = moe.g_bg[i]; }
    std::vector<std::vector<float>> gweC(E, std::vector<float>(D * D, 0.0f));
    std::vector<std::vector<float>> gbeC(E, std::vector<float>(D, 0.0f));
    std::vector<float> usageC(E, 0.0f);
    for (std::size_t e = 0; e < E; e++) {
        for (std::size_t i = 0; i < D * D; i++) { gweC[e][i] = moe.experts[e].g.w[i]; }
        for (std::size_t i = 0; i < D; i++) { gbeC[e][i] = moe.experts[e].g.b[i]; }
        usageC[e] = (float)moe.usageBatch[e];
    }
    const double tCpu = nowMs() - tCpu0;

    /* ---- GPU ---- */
    gpu::GpuMatrix Wg;
    std::vector<float> wgTmp((std::size_t)moe.wg.numel());
    for (std::size_t i = 0; i < wgTmp.size(); i++) { wgTmp[i] = moe.wg[i]; }
    bool ok = Wg.set(wgTmp.data(), E, D);
    std::vector<std::unique_ptr<gpu::GpuMatrix>> We(E);
    std::vector<std::vector<float>> be(E, std::vector<float>(D, 0.0f));
    for (std::size_t e = 0; e < E; e++) {
        We[e] = std::make_unique<gpu::GpuMatrix>();
        std::vector<float> wtmp(D * D);
        for (std::size_t i = 0; i < D * D; i++) { wtmp[i] = moe.experts[e].w[i]; }
        ok = ok && We[e]->set(wtmp.data(), D, D);
        for (std::size_t i = 0; i < D; i++) { be[e][i] = moe.experts[e].b[i]; }
    }
    std::vector<float> bgHost(E);
    for (std::size_t e = 0; e < E; e++) { bgHost[e] = moe.bg[e]; }

    gpu::GpuAct xa, ea, gl, ga, idxA, valA, orderA, countA, slotA, raw, oa, dvalA, dgateA, dlogitA, eia;
    ok = ok && xa.resize(S, D) && ea.resize(S, D);
    ok = ok && gl.resize(S, E) && ga.resize(S, E);
    ok = ok && idxA.resize(S, 1) && valA.resize(S, 1) && slotA.resize(S, 1);
    ok = ok && orderA.resize(E, S) && countA.resize(E, 1);
    ok = ok && raw.resize(S, D) && oa.resize(S, D);
    ok = ok && dvalA.resize(S, 1) && dgateA.resize(S, E) && dlogitA.resize(S, E) && eia.resize(S, D);
    ok = ok && xa.upload(xh.data()) && ea.upload(eh.data());
    if (!ok) {
        std::printf("  GpuAct/GpuMatrix 分配或上传失败（%s）\n", Wg.last_error() ? Wg.last_error() : "?");
        return 1;
    }
    std::vector<double> tForward(1, 0.0), tBackward(1, 0.0);

    /* ---------- forward ---------- */
    const double tF0 = nowMs();
    ok = gl.zero() && Wg.gemm_batch_acc(xa, gl);          /* gate 的 logits */
    ok = ok && gpu::add_bias(gl, bgHost.data());
    ok = ok && gpu::softmax_rows_act(gl, ga);             /* cols = E = 4 */
    ok = ok && gpu::moe_route(ga, idxA, valA, E);
    ok = ok && gpu::moe_order(idxA, orderA, countA);
    ok = ok && gpu::moe_slot(idxA, slotA);

    std::vector<float> countH(E, 0.0f), idxH(S, 0.0f), valH(S, 0.0f), gateH(S * E, 0.0f);
    ok = ok && countA.download(countH.data()) && idxA.download(idxH.data()) &&
         valA.download(valH.data()) && ga.download(gateH.data());
    if (!ok) { std::printf("  路由失败\n"); return 1; }

    std::vector<std::unique_ptr<gpu::GpuAct>> subX(E), subOut(E);
    ok = raw.zero();
    for (std::size_t e = 0; e < E && ok; e++) {
        const std::size_t c = (std::size_t)countH[e];
        subX[e] = std::make_unique<gpu::GpuAct>();
        subOut[e] = std::make_unique<gpu::GpuAct>();
        if (c == 0) { continue; }
        ok = subX[e]->resize(c, D) && subOut[e]->resize(c, D);
        ok = ok && gpu::moe_gather(xa, *subX[e], orderA, c, e, nullptr);
        ok = ok && subOut[e]->zero() && We[e]->gemm_batch_acc(*subX[e], *subOut[e]);
        ok = ok && gpu::add_bias(*subOut[e], be[e].data());
        ok = ok && gpu::moe_scatter(*subOut[e], raw, slotA, idxA, e, nullptr);
    }
    ok = ok && oa.zero() && gpu::scale_rows(raw, valA, oa);   /* o = gate[S]·expert_S(x) */
    tForward[0] = nowMs() - tF0;
    if (!ok) { std::printf("  前向链失败\n"); return 1; }

    /* ---------- backward ---------- */
    const double tB0 = nowMs();
    ok = gpu::row_dot(ea, raw, dvalA);                    /* dgate_S = e·expert_S(x) */
    ok = ok && dgateA.zero() && gpu::put_indexed(dgateA, idxA, dvalA, E);
    ok = ok && gpu::softmax_rows_bwd_act(ga, dgateA, dlogitA);
    ok = ok && eia.zero() && Wg.gemm_batch_x_acc(dlogitA, eia);   /* ei += wgᵀ·dlogit */
    ok = ok && Wg.gemm_batch_t_acc(dlogitA, xa);                 /* g_wg += dlogit·xᵀ */
    std::vector<float> gbgH(E, 0.0f);
    ok = ok && Wg.col_sum(dlogitA, gbgH.data());                 /* g_bg += Σ_row dlogit */
    std::vector<std::unique_ptr<gpu::GpuAct>> subGrad(E), subDX(E);
    for (std::size_t e = 0; e < E && ok; e++) {
        const std::size_t c = (std::size_t)countH[e];
        subGrad[e] = std::make_unique<gpu::GpuAct>();
        subDX[e] = std::make_unique<gpu::GpuAct>();
        if (c == 0) { continue; }
        ok = subGrad[e]->resize(c, D) && subDX[e]->resize(c, D);
        /* 专家梯度的上游 = gate[S]·e（rowScale 按**样本**索引） */
        ok = ok && gpu::moe_gather(ea, *subGrad[e], orderA, c, e, &valA);
        ok = ok && We[e]->gemm_batch_t_acc(*subGrad[e], *subX[e]);      /* g.w 设备驻留 */
        ok = ok && subDX[e]->zero() && We[e]->gemm_batch_x_acc(*subGrad[e], *subDX[e]);
        ok = ok && gpu::moe_scatter(*subDX[e], eia, slotA, idxA, e, nullptr);
    }
    tBackward[0] = nowMs() - tB0;
    if (!ok) { std::printf("  反向链失败\n"); return 1; }

    /* ---------- 回读与对照 ---------- */
    std::vector<float> oG(S * D, 0.0f), eiG(S * D, 0.0f), gwgG((std::size_t)moe.g_wg.numel(), 0.0f);
    std::vector<std::vector<float>> gweG(E, std::vector<float>(D * D, 0.0f));
    std::vector<std::vector<float>> gbeG(E, std::vector<float>(D, 0.0f));
    ok = oa.download(oG.data()) && eia.download(eiG.data()) && Wg.read_grad(gwgG.data());
    for (std::size_t e = 0; e < E && ok; e++) {
        if (countH[e] == 0) { continue; }
        ok = We[e]->read_grad(gweG[e].data());
        std::vector<float> gbTmp(E, 0.0f);
        ok = ok && We[e]->col_sum(*subGrad[e], gbeG[e].data());
    }
    if (!ok) { std::printf("  回读失败\n"); return 1; }

    auto report = [](const char *name, const std::vector<float> &ref, const std::vector<float> &got) {
        const double rms = rmsOf(ref);
        const double mad = maxAbsDiff(ref, got);
        std::printf("    %-8s RMS %.4g | max|Δ| %.3e | max|Δ|/RMS %.2e\n", name, rms, mad,
                    rms > 0 ? mad / rms : mad);
        return rms > 0 ? mad / rms : mad;
    };

    std::printf("\n  E=%zu, top-1, d_model=%zu, batch=%zu\n", E, D, S);
    std::printf("  负载统计（每路样本数）: CPU");
    for (std::size_t e = 0; e < E; e++) { std::printf(" %d", (int)usageC[e]); }
    std::printf(" | GPU");
    for (std::size_t e = 0; e < E; e++) { std::printf(" %d", (int)countH[e]); }
    std::printf("\n");
    std::vector<float> usageG = countH;
    std::vector<float> idxG = idxH;
    double wO = report("o", oC, oG);
    double wEi = report("ei", eiC, eiG);
    double wGate = report("gate", gateC, gateH);
    double wWg = report("g_wg", gwgC, gwgG);
    double wBg = report("g_bg", gbgC, gbgH);
    std::vector<float> gweFlatC, gweFlatG, gbeFlatC, gbeFlatG;
    for (std::size_t e = 0; e < E; e++) {
        gweFlatC.insert(gweFlatC.end(), gweC[e].begin(), gweC[e].end());
        gweFlatG.insert(gweFlatG.end(), gweG[e].begin(), gweG[e].end());
        gbeFlatC.insert(gbeFlatC.end(), gbeC[e].begin(), gbeC[e].end());
        gbeFlatG.insert(gbeFlatG.end(), gbeG[e].begin(), gbeG[e].end());
    }
    double wWe = report("g.w_e", gweFlatC, gweFlatG);
    double wBe = report("g.b_e", gbeFlatC, gbeFlatG);
    const double tGpu = tForward[0] + tBackward[0];

    std::printf("  耗时: CPU 逐样本 %.1f ms | GPU 批量 %.1f ms（前向 %.1f + 反向 %.1f）| 加速 %.2fx\n",
                tCpu, tGpu, tForward[0], tBackward[0], tCpu / tGpu);

    /* 路由必须逐项一致（这不是数值容差问题：下标错一个就是"另一个专家在做题"） */
    bool routeExact = true;
    for (std::size_t s = 0; s < S; s++) {
        if ((int)idxC[s] != (int)idxG[s]) { routeExact = false; }
    }
    for (std::size_t e = 0; e < E; e++) {
        if ((int)usageC[e] != (int)usageG[e]) { routeExact = false; }
    }

    const double worst = std::max({wO, wEi, wGate, wWg, wBg, wWe, wBe});
    const bool pass = routeExact && worst <= 2e-3;
    std::printf("  路由逐项一致: %s\n", routeExact ? "是（下标与负载计数全同）" : "**否**");
    std::printf("  %s\n", pass ? "…等价性通过（max|Δ|/RMS ≤ 2e-3）" : "…**等价性超标**");
    return pass ? 0 : 1;
}
