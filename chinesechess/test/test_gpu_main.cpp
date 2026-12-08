/*
 * test_gpu_main.cpp - OpenCL GPU 张量后端（src/rl/gpu/backend.hpp）的等价性与速率
 *
 * 为什么需要它（见 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3 P2 的验收口径）:
 *   GPU 内核改的是"实现"，不是"数学"；而本仓库的纪律是 **先量后判** + **成对 A/B**。
 *   这个测试同时做三件事:
 *     1. 等价性: GPU 的 gemv/gemm_batch 与 double 精度参考在**真实张量形状**上逐元素一致
 *        （相对误差 ≤ 1e-3 量级 —— 与 chinesechess/docs/tensor_optimization_plan.md 的容差口径一致，
 *         GPU 浮点加法顺序不同，**不可能**逐位相同，见 chinesechess/docs/..._recommendations §5）；
 *     2. 语义: 与 simdops 相同的**累加**（两次调用 = 两倍），不是覆盖；
 *     3. 速率: 同机同轮量 CPU(simdops) vs GPU 的 GFLOP/s —— 这是"训练批路径值不值
 *        得上 GPU"的判据（探针结论: 64x1710x1710 约 140x，见 §2）。
 *
 * 没有 GPU 型 OpenCL 设备的机器上: 打印原因并 **exit 0**（跳过），CPU 路径不受影响。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"
#include "rl/simd_ops.hpp"

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

static double now_us()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::micro>(steady_clock::now() - t0).count();
}

static double median_of(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* 相对误差口径: |ref - got| <= abs_tol + rel_tol*|ref|（GPU 浮点加法顺序与 double 参考不同） */
static bool close_to(double ref, double got, double abs_tol, double rel_tol)
{
    return std::fabs(ref - got) <= abs_tol + rel_tol * std::fabs(ref);
}

/* TB 专家的真实层形状集（batch=64）。定义在文件作用域，供 [3]（GPU 逐层）与
   [4]（CPU 逐样本 vs CPU 整批 GEMM）共用。形状来源（**2026-11 核对过的真实构造**）：
   - src/rl/ppo.cpp 的非共享分支: actorP = [SparseMoE<TB<15,360>,4,1>(1710),
     Layer<Tanh>(1710 -> 64), Layer<Softmax>(64 -> 8100)]，critic 把 Softmax 换成
     Linear(64 -> 1) —— **策略头是 64x8100，不是 8100x1710**（隐藏维 64 是
     PPOMCTSAgent 的 hiddenDim）。
   - TransformerBlock<15,360>（d_model=1710）：Wq/Wk/Wv/Wo 各 1710x1710、
     FFN up 360x1710、FFN down 1710x360；attention 的 dk² 小项与激活不计。 */
struct TBShape { const char *name; int count; std::size_t m, k; };
static const TBShape kTbShapes[] = {
    { "Wq/Wk/Wv/Wo", 4, 1710, 1710 },
    { "FFN up",      1, 360, 1710 },
    { "FFN down",    1, 1710, 360 },
    { "Tanh linear", 2, 64, 1710 },    /* actor 与 critic 各一 (1710 -> 64) */
    { "actor head",  1, 8100, 64 },    /* Linear(64 -> 8100) + softmax */
};
static const int kTbShapeCount = 5;
static double g_gpu_us[kTbShapeCount] = { 0.0, 0.0, 0.0, 0.0, 0.0 };   /* [3] 填充, [4] 使用 */

static void fill_random(std::vector<float>& v, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (std::size_t i = 0; i < v.size(); i++) { v[i] = uni(rng); }
}

int main()
{
    std::printf(" test_gpu — OpenCL GPU 张量后端 (gemv / gemm_batch) 的等价性与速率\n\n");

    /* ---------------- [0] 设备探测 ---------------- */
    const RL::gpu::DeviceInfo& di = RL::gpu::probe();
    if (!di.available) {
        std::printf("  [0] 没有可用的 GPU 型 OpenCL 设备: %s\n", di.error != nullptr ? di.error : "?");
        std::printf("      ⇒ 跳过 GPU 部分 (exit 0)；CPU 路径不受影响\n");
        return 0;
    }
    std::printf("  [0] 设备: %s\n", di.name.c_str());
    std::printf("      %s | %s | CUs=%u @ %u MHz | 显存 %llu MB | maxWG %u\n",
                di.vendor.c_str(), di.version.c_str(), di.compute_units, di.clock_mhz,
                (unsigned long long)(di.global_mem >> 20), di.max_workgroup);
    std::printf("      CPU SIMD = %s\n", RL::simdops::instructionSet());

    /* ---------------- [1] 等价性: gemv ---------------- */
    std::printf("\n  [1] 等价性 (vs double 参考; 容差 2e-3 + 2e-3*|ref|)\n");
    struct GemvCase { std::size_t m, k; };
    const GemvCase gemv_cases[] = { {90, 64}, {360, 1710}, {1710, 1710} };
    for (const GemvCase& cs : gemv_cases) {
        std::vector<float> w(cs.m * cs.k), x(cs.k), y(cs.m, 0.0f);
        fill_random(w, (unsigned)(1000 + cs.m + cs.k));
        fill_random(x, (unsigned)(2000 + cs.m * 7 + cs.k));
        RL::gpu::GpuMatrix g;
        const bool ok = g.set(w.data(), cs.m, cs.k) && g.gemv(x.data(), y.data());
        CHECK(ok, "gemv 调用成功");
        if (!ok) {
            std::printf("      gemv %zu x %zu: 失败 (%s)\n", cs.m, cs.k,
                        g.last_error() != nullptr ? g.last_error() : "?");
            continue;
        }
        double worst = 0.0;
        bool finite = true;
        for (std::size_t i = 0; i < cs.m; i++) {
            double ref = 0.0;
            for (std::size_t k = 0; k < cs.k; k++) { ref += (double)w[i * cs.k + k] * x[k]; }
            if (!std::isfinite(y[i])) { finite = false; }
            if (!close_to(ref, y[i], 2e-3, 2e-3)) { finite = false; }
            worst = std::max(worst, std::fabs(ref - (double)y[i]) / (1.0 + std::fabs(ref)));
        }
        CHECK(finite, "gemv 数值全部落在容差内");
        std::printf("      gemv %zu x %zu: 最大 |diff|/(1+|ref|) = %.2e\n", cs.m, cs.k, worst);

        /* 累加语义: 同一输入再调一次 == 两倍 */
        std::vector<float> y2 = y;
        g.gemv(x.data(), y2.data());
        double acc_err = 0.0;
        for (std::size_t i = 0; i < cs.m; i++) { acc_err = std::max(acc_err, (double)std::fabs(y2[i] - 2.0f * y[i])); }
        CHECK(acc_err <= 4e-3 + 1e-3 * (double)(cs.m * 0 + 1), "gemv 两次调用 = 两倍 (累加语义)");
    }

    /* ---------------- [1b] 等价性: gemm_batch ---------------- */
    struct GemmCase { std::size_t samples, m, k; };
    const GemmCase gemm_cases[] = { {16, 90, 64}, {64, 360, 1710}, {64, 1710, 1710} };
    for (const GemmCase& cs : gemm_cases) {
        std::vector<float> w(cs.m * cs.k), x(cs.samples * cs.k), y(cs.samples * cs.m, 0.0f);
        fill_random(w, (unsigned)(3000 + cs.m + cs.k));
        fill_random(x, (unsigned)(4000 + cs.samples + cs.k));
        RL::gpu::GpuMatrix g;
        const bool ok = g.set(w.data(), cs.m, cs.k) && g.gemm_batch(x.data(), cs.samples, y.data());
        CHECK(ok, "gemm_batch 调用成功");
        if (!ok) {
            std::printf("      gemm_batch %zu x %zu x %zu: 失败 (%s)\n", cs.samples, cs.m, cs.k,
                        g.last_error() != nullptr ? g.last_error() : "?");
            continue;
        }
        double worst = 0.0;
        bool finite = true;
        for (std::size_t s = 0; s < cs.samples; s++) {
            for (std::size_t m = 0; m < cs.m; m++) {
                double ref = 0.0;
                for (std::size_t k = 0; k < cs.k; k++) { ref += (double)x[s * cs.k + k] * w[m * cs.k + k]; }
                if (!std::isfinite(y[s * cs.m + m])) { finite = false; }
                if (!close_to(ref, y[s * cs.m + m], 2e-3, 2e-3)) { finite = false; }
                worst = std::max(worst, std::fabs(ref - (double)y[s * cs.m + m]) / (1.0 + std::fabs(ref)));
            }
        }
        CHECK(finite, "gemm_batch 数值全部落在容差内");
        std::printf("      gemm_batch S=%zu M=%zu K=%zu: 最大 |diff|/(1+|ref|) = %.2e\n",
                    cs.samples, cs.m, cs.k, worst);
    }

    /* ---------------- [2] 速率: CPU(simdops) vs GPU ---------------- */
    std::printf("\n  [2] 速率 (同机同轮, 中位数)\n");
    const std::size_t m = 1710, k = 1710;

    /* [2a] 上传一次 1710x1710 的耗时（权重每轮只传一次; 主机→设备约 5 GB/s） */
    {
        std::vector<float> w(m * k);
        fill_random(w, 7u);
        RL::gpu::GpuMatrix g;
        const double t0 = now_us();
        const bool ok = g.set(w.data(), m, k);
        const double t = now_us() - t0;
        CHECK(ok, "权重上传成功");
        std::printf("      上传权重 1710x1710 (%.2f MB): %.1f us\n", m * k * 4.0 / 1048576.0, t);
    }

    /* [2b] GEMV 1710x1710（TB 专家前向的主要形状） */
    {
        std::vector<float> w(m * k), x(k), y(m, 0.0f), yc(m, 0.0f);
        fill_random(w, 11u);
        fill_random(x, 12u);
        RL::gpu::GpuMatrix g;
        g.set(w.data(), m, k);
        std::vector<double> tg, tc;
        for (int r = 0; r < 30; r++) { const double t0 = now_us(); g.gemv(x.data(), y.data()); tg.push_back(now_us() - t0); }
        for (int r = 0; r < 15; r++) {
            const double t0 = now_us();
            RL::simdops::gemv_ikkj<float>(yc.data(), m, w.data(), k, x.data());
            tc.push_back(now_us() - t0);
        }
        const double gm = median_of(tg), cm = median_of(tc);
        const double mac = (double)m * (double)k;
        std::printf("      GEMV 1710x1710: GPU %.1f us | CPU %.1f us | 加速 %.2fx | GPU %.0f GFLOP/s | CPU %.0f GFLOP/s\n",
                    gm, cm, cm / gm, 2.0 * mac / (gm * 1e3), 2.0 * mac / (cm * 1e3));
        CHECK(gm > 0.0 && cm > 0.0, "GEMV 计时有效");
    }

    /* [2c] 批量 GEMM 64x1710x1710（训练批的形状; 本机探针的"140x"就出在这里） */
    {
        std::vector<float> w(m * k), x(64 * k), y(64 * m, 0.0f), yc(64 * m, 0.0f);
        fill_random(w, 21u);
        fill_random(x, 22u);
        RL::gpu::GpuMatrix g;
        g.set(w.data(), m, k);
        std::vector<double> tg, tc;
        for (int r = 0; r < 15; r++) { const double t0 = now_us(); g.gemm_batch(x.data(), 64, y.data()); tg.push_back(now_us() - t0); }
        for (int r = 0; r < 3; r++) {
            const double t0 = now_us();
            RL::simdops::mm_ikjk<float>(yc.data(), 64, m, x.data(), 64, k, w.data(), m, k);
            tc.push_back(now_us() - t0);
        }
        const double gm = median_of(tg), cm = median_of(tc);
        const double mac = 64.0 * (double)m * (double)k;
        std::printf("      GEMM 64x1710x1710: GPU %.1f us | CPU %.1f us | 加速 %.1fx | GPU %.0f GFLOP/s | CPU %.0f GFLOP/s\n",
                    gm, cm, cm / gm, 2.0 * mac / (gm * 1e3), 2.0 * mac / (cm * 1e3));
        CHECK(gm > 0.0 && cm > 0.0, "GEMM 计时有效");
    }

    /* [2d] 小批量 GEMM 16x90x64（"逐算子 GPU 化"的反例: 只有启动开销） */
    {
        std::vector<float> w(90 * 64), x(16 * 64), y(16 * 90, 0.0f), yc(16 * 90, 0.0f);
        fill_random(w, 31u);
        fill_random(x, 32u);
        RL::gpu::GpuMatrix g;
        g.set(w.data(), 90, 64);
        std::vector<double> tg, tc;
        for (int r = 0; r < 50; r++) { const double t0 = now_us(); g.gemm_batch(x.data(), 16, y.data()); tg.push_back(now_us() - t0); }
        for (int r = 0; r < 500; r++) {
            const double t0 = now_us();
            RL::simdops::mm_ikjk<float>(yc.data(), 16, 90, x.data(), 16, 64, w.data(), 90, 64);
            tc.push_back(now_us() - t0);
        }
        const double gm = median_of(tg), cm = median_of(tc);
        std::printf("      GEMM 16x90x64:   GPU %.1f us | CPU %.1f us | GPU 慢 %.1fx (启动开销主导)\n", gm, cm, gm / cm);
        CHECK(gm > 0.0 && cm > 0.0, "小 GEMM 计时有效");
    }

    /* [3] TB 专家的真实层形状集（batch=64 前向的 GPU 估计）
       形状来源见文件作用域 kTbShapes 的注释（2026-11 按 ppo.cpp 的真实构造核对：
       actor = MoE<TB,4,1> -> Tanh(1710->64) -> Softmax(64->8100)）。这张表把
       "训练路径 GPU 化能到多少"从"一个 1710² 的 GEMM"变成"整套层的加和"，供
       chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3.2 的估算（attention 的
       dk² 小项与激活/元素级不计 —— 它们在两边的差一个量级以上）。 */
    std::printf("\n  [3] TB 专家层形状集（batch=64，GPU 前向估计）\n");
    {
        for (int si = 0; si < kTbShapeCount; si++) {
            const TBShape &ls = kTbShapes[si];
            std::vector<float> w(ls.m * ls.k), x(64 * ls.k), y(64 * ls.m, 0.0f);
            fill_random(w, (unsigned)(5000 + ls.m + ls.k));
            fill_random(x, (unsigned)(6000 + ls.m * 3 + ls.k));
            RL::gpu::GpuMatrix g;
            const bool ok = g.set(w.data(), ls.m, ls.k);
            CHECK(ok, "TB 层上传成功");
            if (!ok) { continue; }
            /* 正确性: 用 8 样本对 double 参考（8100 行的 double 参考 64 样本太慢） */
            {
                std::vector<float> y8(8 * ls.m, 0.0f);
                const bool ok8 = g.gemm_batch(x.data(), 8, y8.data());
                CHECK(ok8, "TB 层 gemm_batch 调用成功");
                if (ok8) {
                    double worst = 0.0;
                    for (std::size_t s = 0; s < 8; s++) {
                        for (std::size_t mm = 0; mm < ls.m; mm += 97) {   /* 采样检查, 控制时间 */
                            double ref = 0.0;
                            for (std::size_t kk = 0; kk < ls.k; kk++) {
                                ref += (double)x[s * ls.k + kk] * w[mm * ls.k + kk];
                            }
                            worst = std::max(worst, std::fabs(ref - (double)y8[s * ls.m + mm]) / (1.0 + std::fabs(ref)));
                        }
                    }
                    CHECK(worst <= 2e-3, "TB 层数值在容差内");
                }
            }
            std::vector<double> tg;
            for (int r = 0; r < 5; r++) { const double t0 = now_us(); g.gemm_batch(x.data(), 64, y.data()); tg.push_back(now_us() - t0); }
            const double gm = median_of(tg);
            g_gpu_us[si] = gm;
            const double mac = 64.0 * (double)ls.m * (double)ls.k;
            std::printf("      %-13s x%d  %4zu x %4zu: %.1f us/layer | %.0f GFLOP/s\n",
                        ls.name, ls.count, ls.m, ls.k, gm, 2.0 * mac / (gm * 1e3));
        }
        /* 用真实结构汇总（见文件头的形状来源）：
             expert fwd = 4×QKV + FFN up + FFN down
             actor fwd  = expert + Tanh(1710->64) + head(64->8100)
             critic fwd = expert + Tanh(1710->64)（价值头 64->1 可忽略）
             更新 ≈ 3 × (actor fwd + critic fwd)   （bwd≈2×fwd ⇒ 每网 1 fwd + 2 反向量） */
        const double expert = 4.0 * g_gpu_us[0] + g_gpu_us[1] + g_gpu_us[2];
        const double actor_fwd = expert + g_gpu_us[3] + g_gpu_us[4];
        const double critic_fwd = expert + g_gpu_us[3];
        const double upd = 3.0 * (actor_fwd + critic_fwd);
        std::printf("      ⇒ 64 样本: expert fwd %.2f ms | actor fwd %.2f ms | critic fwd %.2f ms\n",
                    expert / 1000.0, actor_fwd / 1000.0, critic_fwd / 1000.0);
        std::printf("      ⇒ 按 bwd≈2×fwd 计的批更新估计 = 3×(actor+critic) = %.1f ms/批"
                    "（对照 bench_ppo_backbone_tb 实测的 CPU 批更新）\n", upd / 1000.0);
        CHECK(upd > 0.0, "TB 层计时有效");
    }

    /* [4] CPU 批量化收益（P1-CPU 验证）：逐样本 GEMV（生产路径的形态）vs 整批 GEMM
       —— "把逐样本循环改成整批 GEMM"在 CPU 上到底省多少？这是决定"要先做 CPU 批量化
       还是直接上 GPU"的那条判据（见建议文档 §9.3）。 */
    std::printf("\n  [4] CPU 逐样本 vs CPU 整批 vs GPU 整批（batch=64；P1-CPU 验证）\n");
    {
        for (int si = 0; si < kTbShapeCount; si++) {
            const TBShape &ls = kTbShapes[si];
            std::vector<float> w(ls.m * ls.k), x(64 * ls.k), y(64 * ls.m, 0.0f), yb(64 * ls.m, 0.0f);
            fill_random(w, (unsigned)(7000 + ls.m + ls.k));
            fill_random(x, (unsigned)(8000 + ls.m * 3 + ls.k));
            /* 逐样本：64 次 gemv_ikkj —— 与 iFcLayer::forward 的 MM::ikkj 列向量路径同一内核 */
            std::vector<double> tps;
            for (int r = 0; r < 2; r++) {
                const double t0 = now_us();
                for (std::size_t s = 0; s < 64; s++) {
                    RL::simdops::gemv_ikkj<float>(y.data() + s * ls.m, ls.m, w.data(), ls.k, x.data() + s * ls.k);
                }
                tps.push_back(now_us() - t0);
            }
            /* 整批：一次 mm_ikjk（与 seq_transformer 的 fcFwdBatch 同一内核） */
            std::vector<double> tb;
            for (int r = 0; r < 2; r++) {
                const double t0 = now_us();
                RL::simdops::mm_ikjk<float>(yb.data(), 64, ls.m, x.data(), 64, ls.k, w.data(), ls.m, ls.k);
                tb.push_back(now_us() - t0);
            }
            const double ps = median_of(tps), bt = median_of(tb);
            /* 两条 CPU 路径的数值一致性（同一批、不同加法顺序） */
            double worst = 0.0;
            for (std::size_t i = 0; i < y.size(); i += 1013) {
                worst = std::max(worst, std::fabs((double)y[i] - (double)yb[i]) / (1.0 + std::fabs((double)y[i])));
            }
            CHECK(worst <= 2e-3, "CPU 逐样本与整批结果一致");
            const double g = g_gpu_us[si];
            std::printf("      %-13s 逐样本 %8.1f us | 整批 %8.1f us (批量化 %.2fx) | GPU %8.1f us (GPU/整批 %.1fx) | 一致性 %.1e\n",
                        ls.name, ps, bt, ps / bt, g, bt / g, worst);
        }
    }

    /* [5] 权重重传代价（对照"权重必须常驻显存"的结论, 建议文档 §5 风险表） */
    std::printf("\n  [5] 权重重传代价（TB actor 规模的上传一次要多久）\n");
    {
        const std::size_t m = 30600, k = 1710;   /* 52.3 M float ≈ 199 MB */
        std::vector<float> w(m * k, 0.5f);
        RL::gpu::GpuMatrix g;
        const double t0 = now_us();
        const bool ok = g.set(w.data(), m, k);
        const double t = now_us() - t0;
        CHECK(ok, "大权重上传成功");
        const double mb = (double)(m * k) * 4.0 / 1048576.0;
        std::printf("      %zu 参数 (%.0f MB): %.1f ms = %.2f GB/s ⇒ actor+critic 约两倍: 每步重传 +%.0f ms\n",
                    m * k, mb, t / 1000.0, (mb / 1024.0) / (t / 1e6), 2.0 * t / 1000.0);
    }

    /* [6] 权重梯度累加（mm_kikj 的 GPU 版 = gemm_batch_t）的等价性与速率
       —— P2 的"第 3 个内核"：FC 反向的 dW += dYᵀ·X。本实现把 dW 整块回读
       （1710² 约 11.7 MB）算进耗时；真实 P1 接线里 dW 常驻设备时回读不算。 */
    std::printf("\n  [6] 权重梯度 gemm_batch_t（mm_kikj 的批量版，batch=64）\n");
    {
        const std::size_t m = 1710, k = 1710;
        std::vector<float> w(m * k, 0.1f), dy(64 * m), x(64 * k);
        fill_random(dy, 41u);
        fill_random(x, 42u);
        std::vector<float> dwg(m * k, 0.0f), dwc(m * k, 0.0f);
        RL::gpu::GpuMatrix g;
        const bool ok = g.set(w.data(), m, k) && g.gemm_batch_t(dy.data(), 64, x.data(), dwg.data());
        CHECK(ok, "gemm_batch_t 调用成功");
        if (ok) {
            RL::simdops::mm_kikj<float>(dwc.data(), m, k, dy.data(), 64, m, x.data(), 64, k);
            double worst = 0.0;
            for (std::size_t i = 0; i < dwg.size(); i += 1013) {
                worst = std::max(worst, std::fabs((double)dwg[i] - (double)dwc[i]) / (1.0 + std::fabs((double)dwc[i])));
            }
            CHECK(worst <= 2e-3, "gemm_batch_t 与 CPU mm_kikj 一致");
            std::vector<double> tg, tc;
            for (int r = 0; r < 5; r++) {
                const double t0 = now_us();
                g.gemm_batch_t(dy.data(), 64, x.data(), dwg.data());
                tg.push_back(now_us() - t0);
            }
            for (int r = 0; r < 2; r++) {
                const double t0 = now_us();
                RL::simdops::mm_kikj<float>(dwc.data(), m, k, dy.data(), 64, m, x.data(), 64, k);
                tc.push_back(now_us() - t0);
            }
            const double gm2 = median_of(tg), cm2 = median_of(tc);
            std::printf("      dW(1710x1710) += dY^T X: GPU %.1f us (含 11.7 MB 回读) | CPU %.1f us"
                        " | 加速 %.2fx | 一致性 %.1e\n",
                        gm2, cm2, cm2 / gm2, worst);
        }
    }

    /* [7] 输入梯度 gemm_batch_x（dX = dY·W）的等价性：两种层形状各测一次
       —— 层链（probe_gpu_mlp_chain）里出现过 dX 不一致，这里把它孤立成一条断言。 */
    std::printf("\n  [7] 输入梯度 gemm_batch_x（FC 反向的 dX = dY·W）\n");
    {
        struct XShape { const char *name; std::size_t m, k; };
        const XShape xs[] = { { "1710x360", 1710, 360 }, { "360x1710", 360, 1710 } };
        for (const XShape &ls : xs) {
            const std::size_t m = ls.m, k = ls.k;
            std::vector<float> w(m * k), dy(64 * m), dxg(64 * k, 0.0f), dxc(64 * k, 0.0f);
            fill_random(w, (unsigned)(9000 + m + k));
            fill_random(dy, (unsigned)(9100 + m + k));
            RL::gpu::GpuMatrix g;
            const bool ok = g.set(w.data(), m, k) && g.gemm_batch_x(dy.data(), 64, dxg.data());
            CHECK(ok, "gemm_batch_x 调用成功");
            if (!ok) { continue; }
            RL::simdops::mm_ikkj<float>(dxc.data(), 64, k, dy.data(), 64, m, w.data(), m, k);
            double worst = 0.0;
            for (std::size_t i = 0; i < dxg.size(); i += 1013) {
                worst = std::max(worst, std::fabs((double)dxg[i] - (double)dxc[i]) / (1.0 + std::fabs((double)dxc[i])));
            }
            std::printf("      dX %s (batch=64): 最大 rel = %.2e\n", ls.name, worst);
            CHECK(worst <= 2e-3, "gemm_batch_x 与 CPU mm_ikkj 一致");
        }
    }

    /* ---------------- 汇总 ---------------- */
    std::printf("\n=== test_gpu: %d 项断言, %d 失败 ===\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
