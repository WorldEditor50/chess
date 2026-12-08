/*
 * probe_gpu_mlp_chain_main.cpp — P1 的"两层 + tanh 激活"全设备训练步
 *
 * 在 probe_gpu_train_step（单层 FC）之上再走一步：验证**层链**的接线形态
 * （TB 专家的 FFN 就是 W1(360x1710) -> tanh -> W2(1710x360) 这样的链）：
 *
 *   forward : h = X·W1ᵀ -> tanh(h) -> out = h·W2ᵀ
 *   backward: dOut = out - target
 *             dW2 = dOutᵀ·h          （gemm_batch_t，梯度留设备）
 *             dH  = dOut·W2          （gemm_batch_x）
 *             dHt = dH ⊙ (1 - h²)    （tanh_backward）
 *             dW1 = dHtᵀ·X           （gemm_batch_t）
 *             dX  = dHt·W1           （gemm_batch_x）
 *   优化器  : 两个 W 各跑一次设备侧 RMSProp（v 常驻）
 *
 * 与 CPU 参考逐步对照（out / dX / W1 / W2），两步（含 RMSProp 的 v 累积）。
 * 运行: cmake --build <build> --target probe_gpu_mlp_chain && <build>\probe_gpu_mlp_chain.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"
#include "rl/simd_ops.hpp"

using namespace RL;

static double nowUs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::micro>(steady_clock::now() - t0).count();
}

static void rmspropCpu(float *w, const float *g, float *v, std::size_t n, float lr, float rho, float eps)
{
    for (std::size_t i = 0; i < n; i++) {
        v[i] = rho * v[i] + (1.0f - rho) * g[i] * g[i];
        w[i] -= lr * g[i] / (std::sqrt(v[i]) + eps);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_mlp_chain: 两层 + tanh 的全设备训练步（P1 层链接线） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const std::size_t S = 64, K1 = 1710, H = 360, M2 = 1710;   /* FFN: 1710 -> 360 -> 1710 */
    const int kSteps = 2;
    const float lr = 0.001f, rho = 0.99f, eps = 1e-8f, v0 = 1e4f;

    std::mt19937 rng(99u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x(S * K1), w1(H * K1), w2(M2 * H), dOut0(S * M2);
    for (auto &v : x) { v = uni(rng); }
    for (auto &v : w1) { v = uni(rng); }
    for (auto &v : w2) { v = uni(rng); }
    for (auto &v : dOut0) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考 ---- */
    std::vector<float> hc(S * H, 0.0f), htc(S * H, 0.0f), outc(S * M2, 0.0f);
    std::vector<float> dw2c(M2 * H, 0.0f), dhc(S * H, 0.0f), dhtc(S * H, 0.0f);
    std::vector<float> dw1c(H * K1, 0.0f), dxc(S * K1, 0.0f);
    std::vector<float> w1c = w1, w2c = w2, v1c(H * K1, v0), v2c(M2 * H, v0);


    const double tCpu0 = nowUs();
    for (int step = 0; step < kSteps; step++) {
        std::fill(hc.begin(), hc.end(), 0.0f);
        simdops::mm_ikjk<float>(hc.data(), S, H, x.data(), S, K1, w1c.data(), H, K1);
        for (std::size_t i = 0; i < hc.size(); i++) { htc[i] = std::tanh(hc[i]); }
        std::fill(outc.begin(), outc.end(), 0.0f);
        simdops::mm_ikjk<float>(outc.data(), S, M2, htc.data(), S, H, w2c.data(), M2, H);
        const std::vector<float> &dOutC = dOut0;
        std::fill(dw2c.begin(), dw2c.end(), 0.0f);
        simdops::mm_kikj<float>(dw2c.data(), M2, H, dOutC.data(), S, M2, htc.data(), S, H);
        std::fill(dhc.begin(), dhc.end(), 0.0f);
        simdops::mm_ikkj<float>(dhc.data(), S, H, dOutC.data(), S, M2, w2c.data(), M2, H);
        for (std::size_t i = 0; i < dhc.size(); i++) { dhtc[i] = dhc[i] * (1.0f - htc[i] * htc[i]); }
        std::fill(dw1c.begin(), dw1c.end(), 0.0f);
        simdops::mm_kikj<float>(dw1c.data(), H, K1, dhtc.data(), S, H, x.data(), S, K1);
        std::fill(dxc.begin(), dxc.end(), 0.0f);
        simdops::mm_ikkj<float>(dxc.data(), S, K1, dhtc.data(), S, H, w1c.data(), H, K1);
        rmspropCpu(w1c.data(), dw1c.data(), v1c.data(), w1c.size(), lr, rho, eps);
        rmspropCpu(w2c.data(), dw2c.data(), v2c.data(), w2c.size(), lr, rho, eps);
    }
    const double tCpu = nowUs() - tCpu0;

    /* ---- GPU 层链（权重/梯度/优化器都在设备；激活/中间量按当前 API 走主机中转） ---- */
    gpu::GpuMatrix g1, g2;
    if (!g1.set(w1.data(), H, K1) || !g2.set(w2.data(), M2, H)) {
        std::printf("  GPU 权重上传失败: %s\n",
                    (g1.last_error() ? g1.last_error() : (g2.last_error() ? g2.last_error() : "?")));
        return 1;
    }
    std::vector<float> outgLast(S * M2, 0.0f), dxgLast(S * K1, 0.0f);
    std::vector<float> dhLast(S * H, 0.0f), dhtLast(S * H, 0.0f), htLast(S * H, 0.0f);
    const double tGpu0 = nowUs();
    for (int step = 0; step < kSteps; step++) {
        std::vector<float> hg(S * H, 0.0f), htg(S * H, 0.0f), outg(S * M2, 0.0f);
        if (!g1.gemm_batch(x.data(), S, hg.data())) { std::printf("gemm_batch(layer1) 失败\n"); return 1; }
        if (!g1.tanh_forward(hg.data(), htg.data(), S * H)) { std::printf("tanh_forward 失败\n"); return 1; }
        if (!g2.gemm_batch(htg.data(), S, outg.data())) { std::printf("gemm_batch(layer2) 失败\n"); return 1; }
        const std::vector<float> &dOut = dOut0;
        if (!g2.gemm_batch_t(dOut.data(), S, htg.data(), nullptr)) { std::printf("gemm_batch_t(layer2) 失败\n"); return 1; }
        std::vector<float> dhg(S * H, 0.0f), dhtg(S * H, 0.0f);
        if (!g2.gemm_batch_x(dOut.data(), S, dhg.data())) { std::printf("gemm_batch_x(layer2) 失败\n"); return 1; }
        if (!g1.tanh_backward(htg.data(), dhg.data(), dhtg.data(), S * H)) { std::printf("tanh_backward 失败\n"); return 1; }
        if (!g1.gemm_batch_t(dhtg.data(), S, x.data(), nullptr)) { std::printf("gemm_batch_t(layer1) 失败\n"); return 1; }
        std::vector<float> dxg(S * K1, 0.0f);
        if (!g1.gemm_batch_x(dhtg.data(), S, dxg.data())) { std::printf("gemm_batch_x(layer1) 失败\n"); return 1; }
        if (!g1.rmsprop_update(lr, rho, eps, v0) || !g2.rmsprop_update(lr, rho, eps, v0)) {
            std::printf("rmsprop_update 失败\n");
            return 1;
        }
        if (step == kSteps - 1) { outgLast = outg; dxgLast = dxg; dhLast = dhg; dhtLast = dhtg; htLast = htg; }
    }
    std::vector<float> w1g = w1, w2g = w2;
    if (!g1.read_weights(w1g.data()) || !g2.read_weights(w2g.data())) {
        std::printf("read_weights 失败\n");
        return 1;
    }
    const double tGpu = nowUs() - tGpu0;

    /* ---- 对照 ---- */
    auto rel = [](double ref, double got) { return std::fabs(ref - got) / (1.0 + std::fabs(ref)); };
    double worstOut = 0.0, worstHt = 0.0, worstDh = 0.0, worstDht = 0.0, worstDx = 0.0, worstW1 = 0.0, worstW2 = 0.0;
    for (std::size_t i = 0; i < outc.size(); i++) { worstOut = std::max(worstOut, rel(outc[i], outgLast[i])); }
    for (std::size_t i = 0; i < htc.size(); i++) { worstHt = std::max(worstHt, rel(htc[i], htLast[i])); }
    for (std::size_t i = 0; i < dhc.size(); i++) { worstDh = std::max(worstDh, rel(dhc[i], dhLast[i])); }
    for (std::size_t i = 0; i < dhtc.size(); i++) { worstDht = std::max(worstDht, rel(dhtc[i], dhtLast[i])); }
    for (std::size_t i = 0; i < dxc.size(); i++) { worstDx = std::max(worstDx, rel(dxc[i], dxgLast[i])); }
    for (std::size_t i = 0; i < w1c.size(); i++) { worstW1 = std::max(worstW1, rel(w1c[i], w1g[i])); }
    for (std::size_t i = 0; i < w2c.size(); i++) { worstW2 = std::max(worstW2, rel(w2c[i], w2g[i])); }

    std::printf("\n  FFN 链 1710->360->1710，batch=%d，%d 步（含 tanh 反向与 RMSProp）\n", (int)S, kSteps);
    std::printf("  数值对照: out %.2e | ht %.2e | dH %.2e | dHt %.2e | dX %.2e | W1 %.2e | W2 %.2e\n",
                worstOut, worstHt, worstDh, worstDht, worstDx, worstW1, worstW2);
    const bool pass = worstOut <= 2e-3 && worstDx <= 2e-3 && worstW1 <= 2e-3 && worstW2 <= 2e-3;
    std::printf("  %s\n", pass ? "…等价性通过" : "…**等价性超标**");
    std::printf("  耗时: CPU 全参考 %.1f ms | GPU 全链 %.1f ms | 加速 %.2fx\n",
                tCpu / 1000.0, tGpu / 1000.0, tCpu / tGpu);
    std::printf("  注: 中间量（h/dH）目前经主机中转；设备直连（Y/dX 常驻）是 P1 接线的下一步。\n");
    return pass ? 0 : 1;
}
