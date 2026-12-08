/*
 * probe_gpu_chain_dev_main.cpp — P1 的"设备常驻链"：整条 FFN + 反向 + 优化器零主机往返
 *
 * 与 probe_gpu_mlp_chain 的形状/参考完全相同（FFN 1710->360->1710，batch=64，2 步），
 * 区别只在**中间量不再经主机中转**：所有激活都是 `GpuAct`（设备缓冲，列补齐到 64），
 * 用 `gemm_batch_acc` / `gemm_batch_t_acc` / `gemm_batch_x_acc` / `tanh_act` /
 * `tanh_grad_act` 串起来 —— 一步里只有两次显式主机边界（入口 upload、出口 download）。
 *
 *   forward : ha  = xa·W1ᵀ        (gemm_batch_acc)
 *             hta = tanh(ha)      (tanh_act)
 *             outa = hta·W2ᵀ      (gemm_batch_acc)
 *   backward: dW2 = dOutaᵀ·hta   (gemm_batch_t_acc，梯度留设备)
 *             dha = dOuta·W2      (gemm_batch_x_acc)
 *             dhta = dha⊙(1-hta²) (tanh_grad_act)
 *             dW1 = dhtaᵀ·xa      (gemm_batch_t_acc)
 *             dxa = dhta·W1       (gemm_batch_x_acc)
 *   optimizer: 两个 W 各跑一次设备侧 RMSProp（v 常驻）
 *
 * 运行: cmake --build <build> --target probe_gpu_chain_dev && <build>\probe_gpu_chain_dev.exe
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
    std::printf("=== probe_gpu_chain_dev: 设备常驻链（FFN 两层 + tanh + RMSProp，零主机往返） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const std::size_t S = 64, K1 = 1710, H = 360, M2 = 1710;
    const int kSteps = 2;
    const float lr = 0.001f, rho = 0.99f, eps = 1e-8f, v0 = 1e4f;

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x(S * K1), w1(H * K1), w2(M2 * H), dOut0(S * M2);
    for (auto &v : x) { v = uni(rng); }
    for (auto &v : w1) { v = uni(rng); }
    for (auto &v : w2) { v = uni(rng); }
    for (auto &v : dOut0) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考（与 probe_gpu_mlp_chain 同一套公式） ---- */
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
        std::fill(dw2c.begin(), dw2c.end(), 0.0f);
        simdops::mm_kikj<float>(dw2c.data(), M2, H, dOut0.data(), S, M2, htc.data(), S, H);
        std::fill(dhc.begin(), dhc.end(), 0.0f);
        simdops::mm_ikkj<float>(dhc.data(), S, H, dOut0.data(), S, M2, w2c.data(), M2, H);
        for (std::size_t i = 0; i < dhc.size(); i++) { dhtc[i] = dhc[i] * (1.0f - htc[i] * htc[i]); }
        std::fill(dw1c.begin(), dw1c.end(), 0.0f);
        simdops::mm_kikj<float>(dw1c.data(), H, K1, dhtc.data(), S, H, x.data(), S, K1);
        std::fill(dxc.begin(), dxc.end(), 0.0f);
        simdops::mm_ikkj<float>(dxc.data(), S, K1, dhtc.data(), S, H, w1c.data(), H, K1);
        rmspropCpu(w1c.data(), dw1c.data(), v1c.data(), w1c.size(), lr, rho, eps);
        rmspropCpu(w2c.data(), dw2c.data(), v2c.data(), w2c.size(), lr, rho, eps);
    }
    const double tCpu = nowUs() - tCpu0;

    /* ---- 设备常驻链 ---- */
    gpu::GpuMatrix g1, g2;
    if (!g1.set(w1.data(), H, K1) || !g2.set(w2.data(), M2, H)) {
        std::printf("  GPU 权重上传失败\n");
        return 1;
    }

    gpu::GpuAct xa, ha, hta, outa, dOuta, dha, dhta, dxa;
    bool ok = xa.resize(S, K1) && ha.resize(S, H) && hta.resize(S, H) && outa.resize(S, M2) &&
              dOuta.resize(S, M2) && dha.resize(S, H) && dhta.resize(S, H) && dxa.resize(S, K1);
    ok = ok && xa.upload(x.data()) && dOuta.upload(dOut0.data());
    if (!ok) {
        std::printf("  GpuAct 分配/上传失败\n");
        return 1;
    }

    std::vector<float> outg(S * M2, 0.0f), dxg(S * K1, 0.0f), htg(S * H, 0.0f);
    const double tGpu0 = nowUs();
    for (int step = 0; step < kSteps; step++) {
        ok = ha.zero() && g1.gemm_batch_acc(xa, ha);
        ok = ok && g1.tanh_act(ha, hta);
        ok = ok && outa.zero() && g2.gemm_batch_acc(hta, outa);
        ok = ok && g2.gemm_batch_t_acc(dOuta, hta);
        ok = ok && dha.zero() && g2.gemm_batch_x_acc(dOuta, dha);
        ok = ok && g1.tanh_grad_act(hta, dha, dhta);
        ok = ok && g1.gemm_batch_t_acc(dhta, xa);
        ok = ok && dxa.zero() && g1.gemm_batch_x_acc(dhta, dxa);
        ok = ok && g1.rmsprop_update(lr, rho, eps, v0) && g2.rmsprop_update(lr, rho, eps, v0);
        if (!ok) {
            std::printf("  设备链第 %d 步失败（%s / %s）\n", step,
                        g1.last_error() ? g1.last_error() : "?",
                        g2.last_error() ? g2.last_error() : "?");
            return 1;
        }
        if (step == kSteps - 1) {
            ok = ok && hta.download(htg.data());
            ok = ok && outa.download(outg.data());
            ok = ok && dxa.download(dxg.data());
            if (!ok) { std::printf("  下载失败\n"); return 1; }
        }
    }
    std::vector<float> w1g = w1, w2g = w2;
    if (!g1.read_weights(w1g.data()) || !g2.read_weights(w2g.data())) {
        std::printf("  read_weights 失败\n");
        return 1;
    }
    const double tGpu = nowUs() - tGpu0;

    auto rel = [](double ref, double got) { return std::fabs(ref - got) / (1.0 + std::fabs(ref)); };
    double wOut = 0.0, wHt = 0.0, wDx = 0.0, wW1 = 0.0, wW2 = 0.0;
    for (std::size_t i = 0; i < outc.size(); i++) { wOut = std::max(wOut, rel(outc[i], outg[i])); }
    for (std::size_t i = 0; i < htc.size(); i++) { wHt = std::max(wHt, rel(htc[i], htg[i])); }
    for (std::size_t i = 0; i < dxc.size(); i++) { wDx = std::max(wDx, rel(dxc[i], dxg[i])); }
    for (std::size_t i = 0; i < w1c.size(); i++) { wW1 = std::max(wW1, rel(w1c[i], w1g[i])); }
    for (std::size_t i = 0; i < w2c.size(); i++) { wW2 = std::max(wW2, rel(w2c[i], w2g[i])); }

    std::printf("\n  FFN 链 1710->360->1710，batch=%d，%d 步（设备常驻，零主机往返）\n", (int)S, kSteps);
    std::printf("  数值对照: out %.2e | ht %.2e | dX %.2e | W1 %.2e | W2 %.2e\n",
                wOut, wHt, wDx, wW1, wW2);
    const bool pass = wOut <= 2e-3 && wHt <= 2e-3 && wDx <= 2e-3 && wW1 <= 2e-3 && wW2 <= 2e-3;
    std::printf("  %s\n", pass ? "…等价性通过" : "…**等价性超标**");
    std::printf("  耗时: CPU 全参考 %.1f ms | GPU 设备常驻链 %.1f ms | 加速 %.2fx\n",
                tCpu / 1000.0, tGpu / 1000.0, tCpu / tGpu);
    std::printf("  对比 probe_gpu_mlp_chain（主机中转）: 同样形状 16.2 ms ⇒ 设备常驻省掉的是往返。\n");
    return pass ? 0 : 1;
}
