/*
 * probe_sum_kernels_main.cpp — 定位"按列对批次求和"这两类核的索引问题
 *
 * 起因（chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3.2 ㉔）：MoE 链上偶发的偏差总是落在
 * **一段列前缀**（长度 ≈ 子批样本数），而两个出问题的量都是"按列对批次求和"：
 *   * `g_wg`  ← GpuMatrix::gemm_batch_t_acc(dlogit, xin)   （Σ_s dY[s][m]·X[s][k]）
 *   * `γ1/β1` ← layernorm_backward 里的 rl_ln_wgrad          （Σ_r dNorm[r][c]·xhat[r][c]）
 * 加上 `col_sum`（bias 梯度，Σ_r src[r][c]）也一起测。
 *
 * 手段：**输入取小整数**（±1..7）⇒ 所有求和都能在 fp32 里精确表示 ⇒ 设备与主机必须**逐位相同**，
 * 任何索引错位都会立刻暴露成大偏差。形状覆盖"样本数不是 64 的倍数""列数不是 64 的倍数"等情形。
 *
 * 运行: cmake --build <build> --target probe_sum_kernels && <build>\probe_sum_kernels.exe
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"

using namespace RL;

static double refRms(const std::vector<float> &a)
{
    double s = 0.0;
    for (float v : a) { s += (double)v * v; }
    return a.empty() ? 0.0 : std::sqrt(s / (double)a.size());
}

static double maxAbsDiff(const std::vector<float> &a, const std::vector<float> &b)
{
    double m = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; i++) { m = std::max(m, (double)std::fabs(a[i] - b[i])); }
    return m;
}

namespace {

/* 小整数输入（可精确求和） */
/* 取值 ±4 的确定性哈希噪声：避免与 M/K 的倍数产生伪周期（旧的 %5 在 M、K 都是 5 的倍数时会让 ref 恒为 0） */
float ival(int i)
{
    unsigned h = (unsigned)i * 2654435761u;
    h ^= h >> 13;
    h *= 2246822519u;
    h ^= h >> 16;
    return (float)((int)(h % 9u) - 4);
}

int gFails = 0;

/* [1] gemm_batch_t_acc：gW[m][k] = Σ_s dY[s][m]·X[s][k] */
void testGemmT(std::size_t S, std::size_t M, std::size_t K)
{
    std::vector<float> dY(S * M), X(S * K), W(M * K, 0.0f);
    for (std::size_t i = 0; i < dY.size(); i++) { dY[i] = ival((int)i); }
    for (std::size_t i = 0; i < X.size(); i++) { X[i] = ival((int)i + 11); }

    std::vector<float> ref(M * K, 0.0f);
    for (std::size_t s = 0; s < S; s++) {
        for (std::size_t m = 0; m < M; m++) {
            for (std::size_t k = 0; k < K; k++) {
                ref[m * K + k] += dY[s * M + m] * X[s * K + k];
            }
        }
    }

    gpu::GpuMatrix g;
    bool ok = g.set(W.data(), M, K);
    gpu::GpuAct dyA, xA;
    ok = ok && dyA.resize(S, M) && xA.resize(S, K);
    ok = ok && dyA.upload(dY.data()) && xA.upload(X.data());
    ok = ok && g.gemm_batch_t_acc(dyA, xA);
    std::vector<float> got(M * K, 0.0f);
    ok = ok && g.read_grad(got.data());
    const double d = ok ? maxAbsDiff(ref, got) : -1.0;
    if (!ok || d != 0.0) { gFails++; }
    std::printf("  [gemm_batch_t_acc] S=%zu M=%zu K=%zu → max|Δ| = %.3e %s\n", S, M, K, d,
                (!ok ? "**调用失败**" : (d == 0.0 ? "逐位相同" : "**不等**")));
    if (d > 0.0 && d > 0) {
        std::size_t bad = 0, firstBad = 0;
        for (std::size_t i = 0; i < M * K; i++) {
            if (ref[i] != got[i]) { if (bad == 0) { firstBad = i; } bad++; }
        }
        std::printf("      └ 不同的格子 %zu/%zu，首个下标 %zu（=m %zu, k %zu）\n", bad, M * K,
                    firstBad, firstBad / K, firstBad % K);
    }
}

/* [1b] gemm_batch_x_acc：dX[s][k] = Σ_m dY[s][m]·W[m][k]（也是"一个线程 4 行"） */
void testGemmX(std::size_t S, std::size_t M, std::size_t K)
{
    std::vector<float> dY(S * M), W(M * K);
    for (std::size_t i = 0; i < dY.size(); i++) { dY[i] = ival((int)i + 3); }
    for (std::size_t i = 0; i < W.size(); i++) { W[i] = ival((int)i + 17); }

    std::vector<float> ref(S * K, 0.0f);
    for (std::size_t s = 0; s < S; s++) {
        for (std::size_t k = 0; k < K; k++) {
            for (std::size_t m = 0; m < M; m++) { ref[s * K + k] += dY[s * M + m] * W[m * K + k]; }
        }
    }

    gpu::GpuMatrix g;
    bool ok = g.set(W.data(), M, K);
    gpu::GpuAct dyA, dxA;
    ok = ok && dyA.resize(S, M) && dxA.resize(S, K);
    ok = ok && dyA.upload(dY.data()) && dxA.zero();
    ok = ok && g.gemm_batch_x_acc(dyA, dxA);
    std::vector<float> got(S * K, 0.0f);
    ok = ok && dxA.download(got.data());
    const double d = ok ? maxAbsDiff(ref, got) : -1.0;
    const double rr = refRms(ref);
    if (!ok || rr == 0.0 || d != 0.0) {
        gFails++;
        std::size_t bad = 0, firstBad = 0;
        for (std::size_t i = 0; ok && i < ref.size(); i++) {
            if (ref[i] != got[i]) { if (bad == 0) { firstBad = i; } bad++; }
        }
        if (ok) {
            std::printf("      └ 不同格子 %zu/%zu，首个下标 %zu（=s %zu, k %zu）\n", bad, ref.size(),
                        firstBad, firstBad / K, firstBad % K);
        }
    }
    std::printf("  [gemm_batch_x_acc]  S=%zu M=%zu K=%zu → refRMS=%.3e max|Δ| = %.3e %s\n", S, M, K, rr, d,
                (!ok ? "**调用失败**" : (d == 0.0 ? "逐位相同" : "**不等**")));
}

/* [1c] gemm_batch_acc：y[s][m] = Σ_k x[s][k]·W[m][k] */
void testGemmAcc(std::size_t S, std::size_t M, std::size_t K)
{
    std::vector<float> X(S * K), W(M * K);
    for (std::size_t i = 0; i < X.size(); i++) { X[i] = ival((int)i + 23); }
    for (std::size_t i = 0; i < W.size(); i++) { W[i] = ival((int)i + 29); }

    std::vector<float> ref(S * M, 0.0f);
    for (std::size_t s = 0; s < S; s++) {
        for (std::size_t m = 0; m < M; m++) {
            for (std::size_t k = 0; k < K; k++) { ref[s * M + m] += X[s * K + k] * W[m * K + k]; }
        }
    }

    gpu::GpuMatrix g;
    bool ok = g.set(W.data(), M, K);
    gpu::GpuAct xA, yA;
    ok = ok && xA.resize(S, K) && yA.resize(S, M);
    ok = ok && xA.upload(X.data()) && yA.zero();
    ok = ok && g.gemm_batch_acc(xA, yA);
    std::vector<float> got(S * M, 0.0f);
    ok = ok && yA.download(got.data());
    const double d = ok ? maxAbsDiff(ref, got) : -1.0;
    const double rr = refRms(ref);
    if (!ok || rr == 0.0 || d != 0.0) { gFails++; }
    std::printf("  [gemm_batch_acc]    S=%zu M=%zu K=%zu → refRMS=%.3e max|Δ| = %.3e %s\n", S, M, K, rr, d,
                (!ok ? "**调用失败**" : (d == 0.0 ? "逐位相同" : "**不等**")));
}
/* [4] 行式 softmax 前向/反向：每行独立归一化，反向 out = y·(v − Σ y·v) */
void testSoftmaxRows(std::size_t S, std::size_t C)
{
    std::vector<float> x(S * C), v(S * C);
    for (std::size_t i = 0; i < x.size(); i++) { x[i] = ival((int)(i % 9973)); }
    for (std::size_t i = 0; i < v.size(); i++) { v[i] = ival((int)((i * 3 + 7) % 9973)); }

    std::vector<float> refY(S * C, 0.0f), refD(S * C, 0.0f);
    for (std::size_t r = 0; r < S; r++) {
        double mx = -1e30;
        for (std::size_t c = 0; c < C; c++) { mx = std::max(mx, (double)x[r * C + c]); }
        double sum = 0.0;
        for (std::size_t c = 0; c < C; c++) {
            const double e = std::exp((double)x[r * C + c] - mx);
            refY[r * C + c] = (float)e;
            sum += e;
        }
        for (std::size_t c = 0; c < C; c++) { refY[r * C + c] = (float)(refY[r * C + c] / sum); }
        double dot = 0.0;
        for (std::size_t c = 0; c < C; c++) {
            dot += (double)refY[r * C + c] * (double)v[r * C + c];
        }
        for (std::size_t c = 0; c < C; c++) {
            refD[r * C + c] = (float)((double)refY[r * C + c] *
                                      ((double)v[r * C + c] - dot));
        }
    }

    gpu::GpuAct xa, ya, va, da;
    bool ok = xa.resize(S, C) && ya.resize(S, C) && va.resize(S, C) && da.resize(S, C);
    ok = ok && xa.upload(x.data()) && va.upload(v.data());
    ok = ok && gpu::softmax_rows_act(xa, ya);
    ok = ok && gpu::softmax_rows_bwd_act(ya, va, da);
    std::vector<float> gotY(S * C, 0.0f), gotD(S * C, 0.0f);
    ok = ok && ya.download(gotY.data()) && da.download(gotD.data());
    const double dY = ok ? maxAbsDiff(refY, gotY) : -1.0;
    const double dD = ok ? maxAbsDiff(refD, gotD) : -1.0;
    const double tol = 1e-6;
    const bool pass = ok && dY <= tol && dD <= tol;
    if (!pass) { gFails++; }
    std::printf("  [softmax_rows]     S=%zu C=%zu → 前向 %.3e | 反向 %.3e %s\n", S, C, dY, dD,
                !ok ? "**调用失败**" : (pass ? "通过" : "**不等**"));
}

/* [2] col_sum：acc[c] += Σ_r src[r][c] */
void testColSum(std::size_t S, std::size_t C)
{
    std::vector<float> src(S * C);
    for (std::size_t i = 0; i < src.size(); i++) { src[i] = ival((int)i + 5); }
    std::vector<float> ref(C, 0.0f), got(C, 0.0f);
    for (std::size_t r = 0; r < S; r++) {
        for (std::size_t c = 0; c < C; c++) { ref[c] += src[r * C + c]; }
    }
    gpu::GpuMatrix g;
    bool ok = g.set(std::vector<float>(64 * 64, 0.0f).data(), 64, 64);   /* col_sum 不依赖权重，占个位 */
    gpu::GpuAct a;
    ok = ok && a.resize(S, C) && a.upload(src.data());
    ok = ok && g.col_sum(a, got.data());
    const double d = ok ? maxAbsDiff(ref, got) : -1.0;
    if (!ok || d != 0.0) { gFails++; }
    std::printf("  [col_sum]          S=%zu C=%zu → max|Δ| = %.3e %s\n", S, C, d,
                (!ok ? "**调用失败**" : (d == 0.0 ? "逐位相同" : "**不等**")));
}

/* [3] layernorm_backward 的 γ/β 梯度：Σ_r dNorm[r][c]·xhat[r][c] / Σ_r dNorm[r][c] */
void testLnWgrad(std::size_t S, std::size_t C)
{
    std::vector<float> x(S * C), dn(S * C), gamma(C), b(C, 0.0f);
    for (std::size_t i = 0; i < x.size(); i++) { x[i] = (float)(((int)i * 13 + 1) % 9 - 4) * 0.5f; }
    for (std::size_t i = 0; i < dn.size(); i++) { dn[i] = (float)(((int)i * 5 + 2) % 7 - 3) * 0.25f; }
    for (std::size_t c = 0; c < C; c++) { gamma[c] = 1.0f + 0.01f * (float)(c % 5); }

    std::vector<float> mu(S), sig(S);
    for (std::size_t r = 0; r < S; r++) {
        double s = 0.0;
        for (std::size_t c = 0; c < C; c++) { s += x[r * C + c]; }
        const double m = s / (double)C;
        double v = 0.0;
        for (std::size_t c = 0; c < C; c++) {
            const double dd = x[r * C + c] - m;
            v += dd * dd;
        }
        mu[r] = (float)m;
        sig[r] = (float)std::sqrt(v / (double)C + 1e-9);
    }


    std::vector<float> refG(C, 0.0f), refB(C, 0.0f);
    for (std::size_t c = 0; c < C; c++) {
        double sg = 0.0, sb = 0.0;
        for (std::size_t r = 0; r < S; r++) {
            const double xh = ((double)x[r * C + c] - mu[r]) / sig[r];
            sg += (double)dn[r * C + c] * xh;
            sb += dn[r * C + c];
        }
        refG[c] = (float)sg;
        refB[c] = (float)sb;
    }

    gpu::GpuMatrix g;
    bool ok = g.set(std::vector<float>(16 * 16, 0.0f).data(), 16, 16);
    gpu::GpuAct xA, dnA, dx, gGam, gBet, muA, sigA;
    ok = ok && xA.resize(S, C) && dnA.resize(S, C) && dx.resize(S, C);
    ok = ok && gGam.resize(1, C) && gBet.resize(1, C) && muA.resize(S, 1) && sigA.resize(S, 1);
    ok = ok && xA.upload(x.data()) && dnA.upload(dn.data());
    ok = ok && muA.upload(mu.data()) && sigA.upload(sig.data());
    ok = ok && dx.zero() && gGam.zero() && gBet.zero();
    ok = ok && gpu::layernorm_backward(dnA, xA, gamma.data(), muA, sigA, dx, gGam, gBet);
    std::vector<float> gotG(C, 0.0f), gotB(C, 0.0f);
    ok = ok && gGam.download(gotG.data()) && gBet.download(gotB.data());
    const double dG = ok ? maxAbsDiff(refG, gotG) : -1.0;
    const double dB = ok ? maxAbsDiff(refB, gotB) : -1.0;
    /* 这里不是整数输入，用"相对 RMS"作判据 */
    double rmsG = 0.0, rmsB = 0.0;
    for (std::size_t c = 0; c < C; c++) { rmsG += refG[c] * refG[c]; rmsB += refB[c] * refB[c]; }
    rmsG = std::sqrt(rmsG / (double)C);
    rmsB = std::sqrt(rmsB / (double)C);
    const double relG = rmsG > 0 ? dG / rmsG : dG, relB = rmsB > 0 ? dB / rmsB : dB;
    const bool pass = ok && relG <= 2e-3 && relB <= 2e-3;
    if (!pass) { gFails++; }
    std::printf("  [LN γ/β 梯度]     S=%zu C=%zu → max|Δ| γ %.2e / β %.2e（相对 %.1e / %.1e）%s\n",
                S, C, dG, dB, relG, relB, pass ? "通过" : "**超标**");
    if (!pass && ok) {
        std::size_t badG = 0, badB = 0, firstG = 0;
        for (std::size_t c = 0; c < C; c++) {
            if (std::fabs(refG[c] - gotG[c]) > 1e-2 * rmsG) { if (badG == 0) { firstG = c; } badG++; }
            if (std::fabs(refB[c] - gotB[c]) > 1e-2 * rmsB) { badB++; }
        }
        std::printf("      └ γ 受影响 %zu/%zu（首个 %zu）| β 受影响 %zu/%zu\n", badG, C, firstG, badB, C);
    }
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_sum_kernels: 定位「按列对批次求和」三个核的索引 ===\n");
    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n\n", di.name.c_str());

    /* 形状覆盖：样本数 6/13/17/24/64，列数 7/60/100/1710（都不是 64 的倍数，除了最后一个的补齐） */
    const std::size_t Ss[] = {6, 13, 17, 24, 64};
    std::printf("[1] gemm_batch_t_acc（gW = Σ_s dY[s][m]·X[s][k]）\n");
    for (std::size_t S : Ss) {
        testGemmT(S, 5, 7);
        testGemmT(S, 38, 60);
        testGemmT(S, 114, 100);
    }
    testGemmT(17, 5, 1710);
    testGemmT(24, 1710, 360);
    /* 门控的**真实形状**：M = E = 4、K = d_model = 1710、S = 64 */
    testGemmT(64, 4, 1710);
    testGemmT(17, 4, 1710);
    testGemmT(24, 4, 1710);
    testGemmT(64, 4, 64);
    /* **子批真实大小**（MoE 每路 ~15/20/23 个样本）+ 专家的真实形状（Wo = 1710×1710） */
    testGemmT(15, 1710, 1710);
    testGemmT(20, 1710, 1710);
    testGemmT(23, 1710, 1710);
    testGemmT(20, 114, 1710);
    testGemmT(23, 360, 1710);

    std::printf("\n[1b] gemm_batch_x_acc（dX = Σ_m dY[s][m]·W[m][k]）\n");
    for (std::size_t S : {std::size_t(15), std::size_t(20), std::size_t(23), std::size_t(64)}) {
        testGemmX(S, 114, 1710);
        testGemmX(S, 1710, 360);
    }
    testGemmX(20, 1710, 1710);

    std::printf("\n[1c] gemm_batch_acc（y = x·Wᵀ）\n");
    for (std::size_t S : {std::size_t(15), std::size_t(20), std::size_t(23), std::size_t(64)}) {
        testGemmAcc(S, 114, 1710);
        testGemmAcc(S, 360, 1710);
    }
    testGemmAcc(20, 1710, 1710);

    std::printf("\n[2] col_sum（bias 梯度）\n");
    for (std::size_t S : Ss) {
        testColSum(S, 7);
        testColSum(S, 60);
    }
    testColSum(17, 1710);

    std::printf("\n[3] LayerNorm 的 γ/β 梯度\n");
    for (std::size_t S : Ss) {
        testLnWgrad(S, 7);
        testLnWgrad(S, 60);
        testLnWgrad(S, 100);
    }
    testLnWgrad(17, 1710);
    testLnWgrad(24, 1710);

    std::printf("\n[4] 行式 softmax（含 114²=12996 这种非 64 倍数列数）\n");
    /* 这里曾有一个**越界写**：global size 被补到 64 的倍数后，末尾多出的 work-item
       算出 r == ROWS（越过最后一行），把相邻缓冲（MoE 的门控梯度）头部写坏。
       症状是"某些权重种子下某个专家梯度偏大"，与数据无关、只与形状有关。
       本组用例覆盖 rows*cols % 64 != 0 的各种组合（数值正确性）。 */
    for (std::size_t S2 : {std::size_t(13), std::size_t(14), std::size_t(15), std::size_t(17),
                           std::size_t(20), std::size_t(23), std::size_t(63)}) {
        testSoftmaxRows(S2, 12996);
    }
    testSoftmaxRows(14, 5);
    testSoftmaxRows(15, 1);
    testSoftmaxRows(17, 1710);

    std::printf("\n  结果: %s（失败 %d 项）\n", gFails == 0 ? "全部通过" : "**有失败项**", gFails);
    return gFails == 0 ? 0 : 1;
}
