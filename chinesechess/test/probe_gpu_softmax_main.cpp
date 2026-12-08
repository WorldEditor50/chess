/*
 * probe_gpu_softmax_main.cpp — 设备侧 softmax 前/反向的等价与成本
 *
 * 生产形态：actor 头的 `Layer<Softmax>`（hidden=64 -> actionDim=8100），
 *   前向  y = softmax(x)                          （RL::Softmax::f）
 *   反向  out = Jᵀ·v = y ⊙ (v − y·v)              （Softmax::jacobian_transpose_mul）
 * 两者都是"按样本、平坦 8100 元素"地算；attention 的 N×N 矩阵也是同一口径。
 *
 * 本 probe 对 8100 / 1710 / 64 三种长度做 GPU vs CPU 对照（容差 2e-3），
 * 再按 batch=64 行 × 8100 测设备侧每次调用的墙钟（含上传/回读）。
 *
 * 运行: cmake --build <build> --target probe_gpu_softmax && <build>\probe_gpu_softmax.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/activate.h"
#include "rl/gpu/backend.hpp"
#include "rl/tensor.hpp"

using namespace RL;

static double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_softmax: 设备侧 softmax 前/反向（P1 层链接线） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    gpu::GpuMatrix g;

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> uni(-6.0f, 6.0f);

    int fails = 0;
    const std::size_t sizes[] = {8100, 1710, 64};
    for (std::size_t n : sizes) {
        std::vector<float> x(n), v(n);
        for (auto &e : x) { e = uni(rng); }
        for (auto &e : v) { e = 0.1f * uni(rng); }

        /* CPU 参考 */
        Tensor xt(static_cast<int>(n));
        Tensor vt(static_cast<int>(n));
        for (std::size_t i = 0; i < n; i++) { xt[i] = x[i]; vt[i] = v[i]; }
        Tensor yc = Softmax::f(xt);
        Tensor bc_(static_cast<int>(n));
        Softmax::jacobian_transpose_mul(yc, vt, bc_);

        std::vector<float> yg(n, 0.0f), bg(n, 0.0f);
        const double t0 = nowMs();
        const bool okF = g.softmax_forward(x.data(), yg.data(), n);
        const bool okB = okF && g.softmax_backward(yg.data(), v.data(), bg.data(), n);
        const double t1 = nowMs();

        float df = 0.0f, db = 0.0f;
        for (std::size_t i = 0; i < n; i++) {
            df = std::max(df, std::fabs(yc[i] - yg[i]));
            db = std::max(db, std::fabs(bc_[i] - bg[i]));
        }
        const bool pass = okF && okB && df < 2e-3f && db < 2e-3f;
        if (!pass) { fails++; }
        std::printf("  N=%-5zu fwd/bwd ok=%d/%d  |Δy|=%.2e |Δb|=%.2e  %.2f ms  %s\n",
                    n, (int)okF, (int)okB, (double)df, (double)db, t1 - t0,
                    pass ? "PASS" : "FAIL");
    }

    /* 生产形态：batch=64 行 × 8100，逐行 fwd+bwd（与 Layer<Softmax> 的调用粒度相同） */
    {
        const std::size_t n = 8100, rows = 64;
        std::vector<float> x(rows * n), y(rows * n), vv(rows * n), b(rows * n);
        for (auto &e : x) { e = uni(rng); }
        for (auto &e : vv) { e = 0.1f * uni(rng); }

        const double t0 = nowMs();
        for (std::size_t r = 0; r < rows; r++) {
            g.softmax_forward(x.data() + r * n, y.data() + r * n, n);
        }
        const double t1 = nowMs();
        for (std::size_t r = 0; r < rows; r++) {
            g.softmax_backward(y.data() + r * n, vv.data() + r * n, b.data() + r * n, n);
        }
        const double t2 = nowMs();
        std::printf("  batch 64 x 8100 逐行调用: fwd %.2f ms (%.3f ms/行)，bwd %.2f ms (%.3f ms/行)\n",
                    t1 - t0, (t1 - t0) / rows, t2 - t1, (t2 - t1) / rows);

        /* 行式（一次往返） */
        std::vector<float> y2(rows * n, 0.0f), b2(rows * n, 0.0f);
        const double t3 = nowMs();
        const bool okF = g.softmax_rows_forward(x.data(), y2.data(), rows, n);
        const double t4 = nowMs();
        const bool okB = okF && g.softmax_rows_backward(y2.data(), vv.data(), b2.data(), rows, n);
        const double t5 = nowMs();
        float df = 0.0f, db = 0.0f;
        for (std::size_t i = 0; i < rows * n; i++) {
            df = std::max(df, std::fabs(y[i] - y2[i]));
            db = std::max(db, std::fabs(b[i] - b2[i]));
        }
        const bool pass = okF && okB && df < 2e-3f && db < 2e-3f;
        if (!pass) { fails++; }
        std::printf("  batch 64 x 8100 行式(1 次往返):  fwd %.2f ms，bwd %.2f ms  "
                    "|Δy|=%.2e |Δb|=%.2e  %s\n",
                    t4 - t3, t5 - t4, (double)df, (double)db, pass ? "PASS" : "FAIL");
        std::printf("  （行式是生产形态；逐行调用只为把\"每次往返约 0.44 ms\"这个固定成本量出来）\n");
    }

    std::printf("  结果: %s\n", fails == 0 ? "全部通过" : "有失败项");
    return fails == 0 ? 0 : 1;
}
