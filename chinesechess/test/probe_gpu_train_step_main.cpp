/*
 * probe_gpu_train_step_main.cpp — P1 的"单层全设备训练步"验证（最小可验证单元）
 *
 * P1 的落地形态是"整批 GEMM + 权重/梯度/优化器常驻 GPU"。在把整个 PPO 训练路径搬上设备
 * 之前，这里先用**一个 FC 层（1710x1710，batch=64）的两步训练**验证这条链路：
 *
 *   forward   : Y[s][m] = X[s][k]·W[m][k]        （gemm_batch）
 *   dY        : Y - target                        （主机算，之后回传）
 *   grad      : dW = dYᵀ·X                        （gemm_batch_t，**梯度留在设备**）
 *   dX        : dX = dY·W                         （gemm_batch_x）
 *   RMSProp   : v = rho·v + (1-rho)·g²; w -= lr·g/(sqrt(v)+eps)  （rmsprop_update，设备侧）
 *
 * 每一步都与 CPU 参考实现逐步对照（Y / dX / 更新后的 W），并报告两端耗时。
 * 运行: cmake --build <build> --target probe_gpu_train_step && <build>\probe_gpu_train_step.exe
 * 口径: 读数随机器漂（chinesechess/docs/seq_transformer_design.md §8.4）；只比同一轮内的比值。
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

static bool close_to(double ref, double got, double abs_tol, double rel_tol)
{
    return std::fabs(ref - got) <= abs_tol + rel_tol * std::fabs(ref);
}

/* CPU 参考 RMSProp（与 rl/optimize.h 同一公式；与 GPU 逐步对照用） */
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
    std::printf("=== probe_gpu_train_step: FC 层全设备训练步（P1 最小可验证单元） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;   /* 跳过 */
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const std::size_t M = 1710, K = 1710, S = 64;   /* 一个 TB 专家的 Wq 层 */
    const int kSteps = 2;                            /* 两步：让 RMSProp 的 v 累积也被验证 */
    const float lr = 0.001f, rho = 0.99f, eps = 1e-8f;
    /* v0 = RMSProp 的**热启动**初值（与 |g| 同量级）。冷启动 v0=0 时更新量是 lr*sign(g)
       —— g≈0 的格子上 CPU/GPU 的末位差异会翻转符号，那是 RMSProp 的固有性质、不是内核错。 */
    const float v0 = 1e4f;

    std::mt19937 rng(2024u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> w(M * K), x(S * K), target(S * M);
    for (auto &v : w) { v = uni(rng); }
    for (auto &v : x) { v = uni(rng); }
    for (auto &v : target) { v = 0.1f * uni(rng); }

    std::vector<float> yc(S * M, 0.0f), yg(S * M, 0.0f), dy(S * M, 0.0f);
    std::vector<float> dwc(M * K, 0.0f), dxc(S * K, 0.0f), dxg(S * K, 0.0f);
    std::vector<float> wc = w, vc(M * K, v0);     /* CPU 侧权重与 v（v 用同一个 v0 播种） */
    

    /* ---- CPU 参考: kSteps 步 ---- */
    const double tCpu0 = nowUs();
    for (int step = 0; step < kSteps; step++) {
        /* forward (累加语义: 先清零) */
        for (auto &v : yc) { v = 0.0f; }
        simdops::mm_ikjk<float>(yc.data(), S, M, x.data(), S, K, wc.data(), M, K);
        /* dY */
        for (std::size_t i = 0; i < yc.size(); i++) { dy[i] = yc[i] - target[i]; }
        /* dW = dYᵀ·X */
        for (auto &v : dwc) { v = 0.0f; }
        simdops::mm_kikj<float>(dwc.data(), M, K, dy.data(), S, M, x.data(), S, K);
        /* dX = dY·W */
        for (auto &v : dxc) { v = 0.0f; }
        simdops::mm_ikkj<float>(dxc.data(), S, K, dy.data(), S, M, wc.data(), M, K);
        /* RMSProp */
        rmspropCpu(wc.data(), dwc.data(), vc.data(), wc.size(), lr, rho, eps);
    }
    const double tCpu = nowUs() - tCpu0;

    /* ---- GPU: 同一组数据、同一个流程（权重/梯度/优化器都在设备端） ---- */
    gpu::GpuMatrix g;
    if (!g.set(w.data(), M, K)) {
        std::printf("  GPU 权重上传失败: %s\n", g.last_error() ? g.last_error() : "?");
        return 1;
    }
    const double tGpu0 = nowUs();
    for (int step = 0; step < kSteps; step++) {
        for (auto &v : yg) { v = 0.0f; }
        if (!g.gemm_batch(x.data(), S, yg.data())) { std::printf("gemm_batch 失败\n"); return 1; }
        for (std::size_t i = 0; i < yg.size(); i++) { dy[i] = yg[i] - target[i]; }
        if (!g.gemm_batch_t(dy.data(), S, x.data(), nullptr)) { std::printf("gemm_batch_t 失败\n"); return 1; }
        for (std::size_t i = 0; i < dxg.size(); i++) { dxg[i] = 0.0f; }
        if (!g.gemm_batch_x(dy.data(), S, dxg.data())) { std::printf("gemm_batch_x 失败\n"); return 1; }
        if (!g.rmsprop_update(lr, rho, eps, v0)) { std::printf("rmsprop_update 失败\n"); return 1; }
    }
    /* 验证需要回读 Y/dX/W —— 真实训练里这些都不回读（除了 Y 在本实现里仍回读） */
    std::vector<float> wg = w;
    if (!g.read_weights(wg.data())) { std::printf("read_weights 失败\n"); return 1; }
    const double tGpu = nowUs() - tGpu0;

    /* ---- 对照（Y 与 dX 用最后一步的；W 用两步之后） ---- */
    double worstY = 0.0, worstDx = 0.0, worstW = 0.0;
    for (std::size_t i = 0; i < yc.size(); i++) {
        worstY = std::max(worstY, std::fabs((double)yc[i] - (double)yg[i]) / (1.0 + std::fabs((double)yc[i])));
    }
    for (std::size_t i = 0; i < dxc.size(); i++) {
        worstDx = std::max(worstDx, std::fabs((double)dxc[i] - (double)dxg[i]) / (1.0 + std::fabs((double)dxc[i])));
    }
    for (std::size_t i = 0; i < wc.size(); i++) {
        worstW = std::max(worstW, std::fabs((double)wc[i] - (double)wg[i]) / (1.0 + std::fabs((double)wc[i])));
    }

    std::printf("\n  FC 1710x1710，batch=%d，%d 步（含 RMSProp）\n", (int)S, kSteps);
    std::printf("  数值对照: Y rel %.2e | dX rel %.2e | W(两步后) rel %.2e（容差 2e-3）\n",
                worstY, worstDx, worstW);
    const bool pass = close_to(0.0, worstY, 2e-3, 0.0) && close_to(0.0, worstDx, 2e-3, 0.0) &&
                      close_to(0.0, worstW, 2e-3, 0.0);
    std::printf("  %s\n", pass ? "…等价性通过" : "…**等价性超标**");
    std::printf("  耗时: CPU 全参考 %.1f ms | GPU 全链路 %.1f ms（含回读）| 加速 %.2fx\n",
                tCpu / 1000.0, tGpu / 1000.0, tCpu / tGpu);
    std::printf("  ⇒ 若 Y/dX 也常驻设备（训练时 dY 本来就在设备上产生），GPU 链路还能再省掉"
                "每次 ~0.2-0.8 ms 的回读\n");
    return pass ? 0 : 1;
}
