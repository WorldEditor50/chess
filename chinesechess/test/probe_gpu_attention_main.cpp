/*
 * probe_gpu_attention_main.cpp — 设备侧多头注意力（TB<15,360> 的 MHA 块）
 *
 * 参考实现是生产层 `RL::MultiHeadAttention<15, true>`（d_model = 1710 → 15 头 × d_k = 114），
 * 不是重写一遍公式：
 *   forward : q = Wq·x, k = Wk·x, v = Wv·x, z = softmax(q·kᵀ/√d_k)（**整块** d_k² 平坦 softmax）
 *             head_i = z·v；a = [head_0..head_14]；o = Wo·a
 *   backward: da = Woᵀ·e → 每头 e_i = da 的第 i 块；
 *             dv = zᵀ·e_i, dẑ = e_i·vᵀ, dz = Jᵀ_softmax(z)·dẑ,
 *             dq = dz·k/√d_k, dk = dzᵀ·q/√d_k,
 *             ei += Wqᵀdq + Wkᵀdk + Wvᵀdv, g.wq += dq·xᵀ（wk/wv 同理）, g.wo += e·aᵀ
 *
 * 设备侧只用 6 类算子拼出来（全在显存里，没有逐 head 往返）：
 *   gemm_batch_acc（q/k/v/o 投影）、outer_device（q·kᵀ、e·vᵀ）、softmax_rows_act（整块 softmax）、
 *   matvec_device / matvec_t_device（z·v、dz·k、zᵀ·e、dzᵀ·q）、copy_cols_device（head ↔ 拼接）、
 *   gemm_batch_x_acc / gemm_batch_t_acc（ei 与各 W 的梯度）。
 *
 * 两种输入量级各跑一遍（同一个生产层实例，权重一起缩放）：
 *   [A] 实测口径 权重 ×0.05（fan_in≈1710 的典型训练量级）：softmax 与各条支路都在正常量级；
 *   [B] 压力口径 权重 ×1.0（uniform(-1,1) 原值）：q·kᵀ 被放大到 ~50 ⇒ softmax 近似 one-hot、
 *       大量 dz 接近 0 ⇒ 逐元素相对误差会被"接近 0 的分母"放大，这时要看 max|Δ|/RMS。
 *
 * 运行: cmake --build <build> --target probe_gpu_attention && <build>\probe_gpu_attention.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/attention.hpp"
#include "rl/gpu/backend.hpp"

using namespace RL;

static double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

namespace {

constexpr int kHeads = 15;
constexpr std::size_t S = 64, D = 1710, DK = 114;

struct CaseStats
{
    double relO = 0, relA = 0, relEi = 0, relWo = 0, relWq = 0;
    double rmsO = 0, rmsA = 0, rmsEi = 0, rmsWo = 0, rmsWq = 0;
    double absO = 0, absA = 0, absEi = 0, absWo = 0, absWq = 0;
    double cpuMs = 0, gpuMs = 0;
    bool ok = true;
};

double relOf(double ref, double got) { return std::fabs(ref - got) / (1.0 + std::fabs(ref)); }
double rmsOf(const std::vector<float> &v)
{
    double s = 0.0;
    for (float e : v) { s += (double)e * e; }
    return std::sqrt(s / (double)v.size());
}

/* 一种输入量级下完整跑一遍：CPU（生产层逐样本）vs GPU（设备常驻链）。 */
CaseStats runCase(float wscale, const char *label)
{
    CaseStats st;
    const float invScale = 1.0f / std::sqrt((float)DK);

    MultiHeadAttention<15, true> mha((int)D, (int)D, true);
    /* 权重整体缩放（模长口径，不改变任何结构；头铺满 15×114 = 1710） */
    for (int h = 0; h < kHeads; h++) {
        ScaledDotProduct &hd = mha.heads[(std::size_t)h];
        for (std::size_t i = 0; i < hd.wq.numel(); i++) { hd.wq[i] *= wscale; }
        for (std::size_t i = 0; i < hd.wk.numel(); i++) { hd.wk[i] *= wscale; }
        for (std::size_t i = 0; i < hd.wv.numel(); i++) { hd.wv[i] *= wscale; }
    }
    for (std::size_t i = 0; i < mha.wo.numel(); i++) { mha.wo[i] *= wscale; }

    std::mt19937 rng(31337u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> xh(S * D), eh(S * D);
    for (auto &v : xh) { v = uni(rng); }          /* LayerNorm 之后量级 ~1 */
    for (auto &v : eh) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考 ---- */
    std::vector<float> oC(S * D, 0.0f), aC(S * D, 0.0f), eiC(S * D, 0.0f);
    std::vector<std::vector<float>> gwC((std::size_t)kHeads, std::vector<float>(DK * D, 0.0f));
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs((int)D, 1), es((int)D, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = xh[s * D + i]; es[i] = eh[s * D + i]; }
        const Tensor &o = mha.forward(xs);
        for (std::size_t i = 0; i < D; i++) { oC[s * D + i] = o[i]; aC[s * D + i] = mha.a[i]; }
        mha.e = es;
        Tensor ei((int)D, 1);
        mha.backward(xs, ei);
        for (std::size_t i = 0; i < D; i++) { eiC[s * D + i] = ei[i]; }
    }
    for (int h = 0; h < kHeads; h++) {
        for (std::size_t i = 0; i < DK * D; i++) {
            gwC[(std::size_t)h][i] = mha.heads[(std::size_t)h].g.wq[i];
        }
    }
    std::vector<float> gwoC(D * D);
    for (std::size_t i = 0; i < D * D; i++) { gwoC[i] = mha.g.wo[i]; }
    st.cpuMs = nowMs() - tCpu0;

    /* ---- GPU ---- */
    std::vector<gpu::GpuMatrix> Wq((std::size_t)kHeads), Wk((std::size_t)kHeads), Wv((std::size_t)kHeads);
    gpu::GpuMatrix Wo;
    std::vector<float> wtmp(DK * D);
    for (int h = 0; h < kHeads; h++) {
        const ScaledDotProduct &hd = mha.heads[(std::size_t)h];
        for (std::size_t i = 0; i < DK * D; i++) { wtmp[i] = hd.wq[i]; }
        st.ok = st.ok && Wq[(std::size_t)h].set(wtmp.data(), DK, D);
        for (std::size_t i = 0; i < DK * D; i++) { wtmp[i] = hd.wk[i]; }
        st.ok = st.ok && Wk[(std::size_t)h].set(wtmp.data(), DK, D);
        for (std::size_t i = 0; i < DK * D; i++) { wtmp[i] = hd.wv[i]; }
        st.ok = st.ok && Wv[(std::size_t)h].set(wtmp.data(), DK, D);
    }
    std::vector<float> woTmp(D * D);
    for (std::size_t i = 0; i < D * D; i++) { woTmp[i] = mha.wo[i]; }
    st.ok = st.ok && Wo.set(woTmp.data(), D, D);

    gpu::GpuAct xa, ea, aact, outa, da, eia;
    st.ok = st.ok && xa.resize(S, D) && ea.resize(S, D) && aact.resize(S, D) &&
            outa.resize(S, D) && da.resize(S, D) && eia.resize(S, D);
    st.ok = st.ok && xa.upload(xh.data()) && ea.upload(eh.data());
    std::vector<gpu::GpuAct> qa((std::size_t)kHeads), ka((std::size_t)kHeads), va((std::size_t)kHeads),
                             za((std::size_t)kHeads);
    for (int h = 0; h < kHeads; h++) {
        st.ok = st.ok && qa[(std::size_t)h].resize(S, DK) && ka[(std::size_t)h].resize(S, DK) &&
                va[(std::size_t)h].resize(S, DK) && za[(std::size_t)h].resize(S, DK * DK);
    }
    gpu::GpuAct zh, hh, eh_head, dvh, dzhat, dzh, dqh, dkh;
    st.ok = st.ok && zh.resize(S, DK * DK) && dzhat.resize(S, DK * DK) && dzh.resize(S, DK * DK);
    st.ok = st.ok && hh.resize(S, DK) && eh_head.resize(S, DK) && dvh.resize(S, DK) &&
            dqh.resize(S, DK) && dkh.resize(S, DK);

    const double tGpu0 = nowMs();
    /* forward */
    st.ok = st.ok && aact.zero();
    for (int h = 0; h < kHeads && st.ok; h++) {
        const std::size_t hi = (std::size_t)h;
        st.ok = qa[hi].zero() && Wq[hi].gemm_batch_acc(xa, qa[hi]);
        st.ok = st.ok && ka[hi].zero() && Wk[hi].gemm_batch_acc(xa, ka[hi]);
        st.ok = st.ok && va[hi].zero() && Wv[hi].gemm_batch_acc(xa, va[hi]);
        st.ok = st.ok && gpu::outer_device(qa[hi], ka[hi], zh, invScale);
        st.ok = st.ok && gpu::softmax_rows_act(zh, za[hi]);
        st.ok = st.ok && gpu::matvec_device(za[hi], va[hi], hh, 1.0f);
        st.ok = st.ok && gpu::copy_cols_device(hh, aact, 0, (std::size_t)h * DK, DK);
    }
    st.ok = st.ok && outa.zero() && Wo.gemm_batch_acc(aact, outa);
    /* backward */
    st.ok = st.ok && da.zero() && Wo.gemm_batch_x_acc(ea, da);
    st.ok = st.ok && Wo.gemm_batch_t_acc(ea, aact);
    st.ok = st.ok && eia.zero();
    for (int h = 0; h < kHeads && st.ok; h++) {
        const std::size_t hi = (std::size_t)h;
        st.ok = gpu::copy_cols_device(da, eh_head, (std::size_t)h * DK, 0, DK);
        st.ok = st.ok && gpu::matvec_t_device(za[hi], eh_head, dvh, 1.0f);
        st.ok = st.ok && gpu::outer_device(eh_head, va[hi], dzhat, 1.0f);
        st.ok = st.ok && gpu::softmax_rows_bwd_act(za[hi], dzhat, dzh);
        st.ok = st.ok && gpu::matvec_device(dzh, ka[hi], dqh, invScale);
        st.ok = st.ok && gpu::matvec_t_device(dzh, qa[hi], dkh, invScale);
        st.ok = st.ok && Wq[hi].gemm_batch_x_acc(dqh, eia);
        st.ok = st.ok && Wk[hi].gemm_batch_x_acc(dkh, eia);
        st.ok = st.ok && Wv[hi].gemm_batch_x_acc(dvh, eia);
        st.ok = st.ok && Wq[hi].gemm_batch_t_acc(dqh, xa);
        st.ok = st.ok && Wk[hi].gemm_batch_t_acc(dkh, xa);
        st.ok = st.ok && Wv[hi].gemm_batch_t_acc(dvh, xa);
    }
    std::vector<float> oG(S * D, 0.0f), aG(S * D, 0.0f), eiG(S * D, 0.0f), gwoG(D * D, 0.0f);
    std::vector<std::vector<float>> gwG((std::size_t)kHeads, std::vector<float>(DK * D, 0.0f));
    st.ok = st.ok && outa.download(oG.data()) && aact.download(aG.data()) && eia.download(eiG.data()) &&
            Wo.read_grad(gwoG.data());
    for (int h = 0; h < kHeads && st.ok; h++) {
        st.ok = st.ok && Wq[(std::size_t)h].read_grad(gwG[(std::size_t)h].data());
    }
    st.gpuMs = nowMs() - tGpu0;
    if (!st.ok) {
        std::printf("  [%s] GPU 链失败（%s）\n", label, Wq[0].last_error() ? Wq[0].last_error() : "?");
        return st;
    }

    std::vector<float> gwAllC, gwAllG;
    gwAllC.reserve(DK * D * (std::size_t)kHeads);
    gwAllG.reserve(DK * D * (std::size_t)kHeads);
    for (int h = 0; h < kHeads; h++) {
        for (std::size_t i = 0; i < DK * D; i++) {
            gwAllC.push_back(gwC[(std::size_t)h][i]);
            gwAllG.push_back(gwG[(std::size_t)h][i]);
        }
    }
    st.rmsO = rmsOf(oC);   st.rmsA = rmsOf(aC);   st.rmsEi = rmsOf(eiC);
    st.rmsWo = rmsOf(gwoC); st.rmsWq = rmsOf(gwAllC);
    for (std::size_t i = 0; i < oC.size(); i++) {
        st.relO = std::max(st.relO, relOf(oC[i], oG[i]));
        st.relA = std::max(st.relA, relOf(aC[i], aG[i]));
        st.relEi = std::max(st.relEi, relOf(eiC[i], eiG[i]));
        st.absO = std::max(st.absO, (double)std::fabs(oC[i] - oG[i]));
        st.absA = std::max(st.absA, (double)std::fabs(aC[i] - aG[i]));
        st.absEi = std::max(st.absEi, (double)std::fabs(eiC[i] - eiG[i]));
    }
    for (std::size_t i = 0; i < gwoC.size(); i++) {
        st.relWo = std::max(st.relWo, relOf(gwoC[i], gwoG[i]));
        st.absWo = std::max(st.absWo, (double)std::fabs(gwoC[i] - gwoG[i]));
    }
    for (std::size_t i = 0; i < gwAllC.size(); i++) {
        st.relWq = std::max(st.relWq, relOf(gwAllC[i], gwAllG[i]));
        st.absWq = std::max(st.absWq, (double)std::fabs(gwAllC[i] - gwAllG[i]));
    }

    std::printf("\n  [%s] 权重缩放 ×%.2f（batch=%zu，%d 头 × d_k=%zu）\n", label, (double)wscale, S, kHeads, DK);
    std::printf("    RMS: o %.3g | a %.3g | ei %.3g | g.wo %.3g | g.wq %.3g\n",
                st.rmsO, st.rmsA, st.rmsEi, st.rmsWo, st.rmsWq);
    std::printf("    逐元素相对:   o %.2e | a %.2e | ei %.2e | g.wo %.2e | g.wq %.2e\n",
                st.relO, st.relA, st.relEi, st.relWo, st.relWq);
    std::printf("    max|Δ|/RMS:   o %.2e | a %.2e | ei %.2e | g.wo %.2e | g.wq %.2e\n",
                st.absO / st.rmsO, st.absA / st.rmsA, st.absEi / st.rmsEi,
                st.absWo / st.rmsWo, st.absWq / st.rmsWq);
    std::printf("    耗时: CPU 逐样本 %.1f ms | GPU 批量 %.1f ms | 加速 %.2fx\n",
                st.cpuMs, st.gpuMs, st.cpuMs / st.gpuMs);
    return st;
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_attention: 设备侧 MultiHeadAttention<15,true>（对照生产层） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const CaseStats a = runCase(0.05f, "A 实测量级");
    const CaseStats b = runCase(1.0f, "B 压力量级");

    /* 判定口径：max|Δ| / RMS(ref) ≤ 2e-3 —— 即"误差不超过张量尺度的 0.2%"。
       逐元素相对误差在 [B] 里会被接近 0 的分母放大（softmax 近似 one-hot 时 dz≈0），
       所以两个读数都打出来，但判定用尺度归一化的那个。 */
    auto bad = [](const CaseStats &s) {
        return s.absO / s.rmsO > 2e-3 || s.absA / s.rmsA > 2e-3 || s.absEi / s.rmsEi > 2e-3 ||
               s.absWo / s.rmsWo > 2e-3 || s.absWq / s.rmsWq > 2e-3;
    };
    const bool ok = a.ok && b.ok && !bad(a) && !bad(b);
    std::printf("\n  判定（max|Δ|/RMS ≤ 2e-3）：[A] %s | [B] %s\n",
                bad(a) ? "超标" : "通过", bad(b) ? "超标" : "通过");
    std::printf("  %s\n", ok ? "…等价性通过" : "…**等价性超标**");
    return ok ? 0 : 1;
}
