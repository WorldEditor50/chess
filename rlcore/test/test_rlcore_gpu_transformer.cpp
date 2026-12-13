/*
   ============================================================
    test_rlcore_gpu_transformer — 设备侧 Transformer 直通的对拍闸门
   ============================================================
    对拍对象：`layers::Transformer`（CPU，rlcore 新栈） ↔ `gpu::DeviceTransformer`
    形状口径：一条序列 T 个 token、每 token D 维、H 头、FFN 隐层 F。

    闸门（都按规则 4 打印**最坏点**的下标与两侧的值）：
      1. 前向 out；
      2. 反向 dX；
      3. 六个权重梯度 + 三个 bias 梯度 + 两组 LN 的 γ/β 梯度；
      4. 同一轮内的端到端计时（含 upload/download，如实报出）。

    精度口径：设备 GEMM 是 fp32 顺序累加，**不保证**与 CPU 逐位相等
    （CPU 的 `matmulAcc` 也是 k 升序 fp32，但驱动可以把乘加融合成 FMA），
    所以用 1e-5 绝对 / 1e-4 相对。GPU 不可用时整测试跳过（返回 0），不算失败。
   ============================================================
*/
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#include "backends/gpu/backend.hpp"      /* probe() */
#include "backends/gpu/transformer.hpp"
#include "data/tensor.h"
#include "layers/transformer.h"

using RL::Shape;
using RL::Tensor;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char *what)
{
    if (ok) {
        ++g_pass;
        std::printf("  [ OK ] %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 规则 4：打印最坏点下标 + 两侧的值 + 判据 */
static bool cmpVec(const char *what, const std::vector<float> &dev, const std::vector<float> &ref,
                   float atol, float rtol)
{
    if (dev.size() != ref.size()) {
        std::printf("  [FAIL] %s: 长度 %zu vs %zu\n", what, dev.size(), ref.size());
        ++g_fail;
        return false;
    }
    double worst = 0.0;
    std::size_t wi = 0;
    float wd = 0.0f, wr = 0.0f, wcrit = 0.0f;
    for (std::size_t i = 0; i < dev.size(); ++i) {
        const double d = std::fabs((double)dev[i] - (double)ref[i]);
        const double crit =
            (double)atol + (double)rtol * std::max(std::fabs(dev[i]), std::fabs(ref[i]));
        const double r = crit > 0.0 ? d / crit : d;
        if (r > worst) {
            worst = r;
            wi = i;
            wd = dev[i];
            wr = ref[i];
            wcrit = (float)crit;
        }
    }
    const bool ok = worst <= 1.0;
    std::printf("  [%s] %-16s n=%-5zu worst@%zu: 设备=%.9g 参考=%.9g |D|=%.3g 判据=%.3g 比值=%.2f\n",
                ok ? " OK " : "FAIL", what, dev.size(), wi, (double)wd, (double)wr,
                std::fabs((double)wd - (double)wr), (double)wcrit, worst);
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
    return ok;
}

static void fillRandom(std::vector<float> &v, unsigned seed, float lo, float hi)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (float &x : v) {
        x = d(rng);
    }
}

static void copyTensor(const Tensor &t, std::vector<float> &dst)
{
    const int64_t n = t.numel();
    const float *p = t.data();
    dst.assign((std::size_t)n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        dst[(std::size_t)i] = p[i];
    }
}

struct Cfg
{
    int D = 16, H = 4, F = 32, T = 6;
};

/* 把 CPU 的 13 个参数张量按 HostParams/HostGrads 的顺序摊成指针表 */
static void bindParams(const std::vector<Tensor *> &ps, std::vector<std::vector<float>> &v)
{
    v.assign(13, std::vector<float>());
    for (std::size_t i = 0; i < 13; ++i) {
        copyTensor(*ps[i], v[i]);
    }
}

/* ============================================================
    微内核闸门：先把「设备 GEMM / 列拷贝」这两个基础件单独验一遍。
    这是 G1 轮 backward 对不上时的定位手段（把范围从"整层"缩到"某个算子"），
    以后换驱动/换设备也靠它快速定性。
   ============================================================ */
static void runMicroGates()
{
    std::printf("\n==== 微内核闸门（mm_nt / mm_nn / mm_tn / copy_cols）====\n");
    using RL::gpu::GpuAct;
    /* ⚠ fillRandom 只填"已有的元素"，所以这里必须先 resize（空 vec 的 data() 可能是 nullptr） */
    auto hostFill = [](std::vector<float> &v, std::size_t n, unsigned seed) {
        v.assign(n, 0.0f);
        fillRandom(v, seed, -1.0f, 1.0f);
    };
    /* 参考：C = op(A,B)，主机标量三循环，不经过任何 rlcore 线性代数。
       kind 0 (nt): a(ar,ac)、b(br,ac) → c(ar,br)
       kind 1 (nn): a(ar,ac)、b(ac,bc) → c(ar,bc)
       kind 2 (tn): a(ac,ar)、b(ac,bc) → c(ar,bc) */
    auto refCompute = [](int kind, const float *a, int ar, int ac, const float *b, int br, int bc,
                         float *c) {
        const int cols = (kind == 0) ? br : bc;
        for (int i = 0; i < ar; ++i) {
            for (int j = 0; j < cols; ++j) {
                double s = 0.0;
                for (int k = 0; k < ac; ++k) {
                    if (kind == 0) {
                        s += (double)a[i * ac + k] * (double)b[j * ac + k];
                    } else if (kind == 1) {
                        s += (double)a[i * ac + k] * (double)b[k * bc + j];
                    } else {
                        s += (double)a[k * ar + i] * (double)b[k * bc + j];
                    }
                }
                c[i * cols + j] = (float)s;
            }
        }
    };
    auto gate = [](const char *what, const std::vector<float> &dev, const std::vector<float> &ref) {
        cmpVec(what, dev, ref, 1e-6f, 1e-6f);
    };

    /* --- mm_nt: A(3,2)·B(4,2)ᵀ → C(3,4) --- */
    {
        const int ar = 3, ac = 2, bc = 4;
        std::vector<float> ah, bh, ch;
        hostFill(ah, (std::size_t)ar * ac, 11u);
        hostFill(bh, (std::size_t)bc * ac, 12u);
        GpuAct A, B, C;
        A.resize(ar, ac); B.resize(bc, ac); C.resize(ar, bc);
        A.upload(ah.data()); B.upload(bh.data()); C.zero();
        check(RL::gpu::mm_nt_device(A, B, C, 1.0f), "mm_nt 调用");
        ch.resize((std::size_t)ar * bc);
        std::printf("    [g1] resize ok\n");
        const bool dlOk = C.download(ch.data());
        std::printf("    [g2] download=%d\n", (int)dlOk);
        std::vector<float> ref((std::size_t)ar * bc, 0.0f);
        std::printf("    [g3] ref 分配 ok\n");
        refCompute(0, ah.data(), ar, ac, bh.data(), bc, 0, ref.data());
        std::printf("    [g4] ref 计算 ok\n");
        gate("mm_nt(3x2,4x2)", ch, ref);
    }
    /* --- mm_nn: A(3,2)·B(2,5) → C(3,5) --- */
    {
        const int ar = 3, ac = 2, bc = 5;
        std::vector<float> ah, bh, ch;
        hostFill(ah, (std::size_t)ar * ac, 21u);
        hostFill(bh, (std::size_t)ac * bc, 22u);
        GpuAct A, B, C;
        A.resize(ar, ac); B.resize(ac, bc); C.resize(ar, bc);
        A.upload(ah.data()); B.upload(bh.data()); C.zero();
        check(RL::gpu::mm_nn_device(A, B, C, 1.0f), "mm_nn 调用");
        ch.resize((std::size_t)ar * bc);
        C.download(ch.data());
        std::vector<float> ref((std::size_t)ar * bc, 0.0f);
        refCompute(1, ah.data(), ar, ac, bh.data(), 0, bc, ref.data());
        gate("mm_nn(3x2,2x5)", ch, ref);
    }
    /* --- mm_tn: A(2,3)ᵀ·B(2,4) → C(3,4) --- */
    {
        const int ar = 3, ac = 2, bc = 4;   /* A 实际存成 (ac,ar) */
        std::vector<float> ah, bh, ch;
        hostFill(ah, (std::size_t)ac * ar, 31u);
        hostFill(bh, (std::size_t)ac * bc, 32u);
        GpuAct A, B, C;
        A.resize(ac, ar); B.resize(ac, bc); C.resize(ar, bc);
        A.upload(ah.data()); B.upload(bh.data()); C.zero();
        check(RL::gpu::mm_tn_device(A, B, C, 1.0f), "mm_tn 调用");
        ch.resize((std::size_t)ar * bc);
        C.download(ch.data());
        std::vector<float> ref((std::size_t)ar * bc, 0.0f);
        refCompute(2, ah.data(), ar, ac, bh.data(), 0, bc, ref.data());
        gate("mm_tn(2x3)^T,2x4", ch, ref);
    }
    /* --- copy_cols：把 (6,8) 的第 2..5 列搬到 (6,4) --- */
    {
        const int rows = 6, cols = 8, dk = 4, off = 2;
        std::vector<float> sh, dh((std::size_t)rows * dk, 0.0f);
        hostFill(sh, (std::size_t)rows * cols, 41u);
        GpuAct S, D;
        S.resize(rows, cols); D.resize(rows, dk);
        S.upload(sh.data()); D.zero();
        check(RL::gpu::copy_cols_device(S, D, (std::size_t)off, 0, (std::size_t)dk), "copy_cols 调用");
        D.download(dh.data());
        std::vector<float> ref((std::size_t)rows * dk, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < dk; ++c) {
                ref[(std::size_t)r * dk + c] = sh[(std::size_t)r * cols + off + c];
            }
        }
        gate("copy_cols(6x8 -> 6x4)", dh, ref);
    }
}

static void runParity(const Cfg &cfg, bool causal)
{
    std::printf("\n==== 对拍 D=%d H=%d F=%d T=%d causal=%d ====\n", cfg.D, cfg.H, cfg.F, cfg.T,
                (int)causal);
    RL::layers::Transformer<RL::policies::Gelu> cpu(cfg.D, cfg.H, cfg.F, causal, 1e-5f, 7u,
                                                      false);
    std::vector<Tensor *> ps = cpu.params();
    std::printf("  参数张量 %zu 个, paramCount=%lld\n", ps.size(), (long long)cpu.paramCount());
    const bool shapeOk = ps.size() == 13 && ps[0]->numel() == cfg.D && ps[1]->numel() == cfg.D &&
                         ps[2]->numel() == cfg.D * cfg.D && ps[5]->numel() == cfg.D * cfg.D &&
                         ps[6]->numel() == cfg.D && ps[7]->numel() == cfg.F * cfg.D &&
                         ps[8]->numel() == cfg.F && ps[9]->numel() == cfg.D * cfg.F &&
                         ps[10]->numel() == cfg.D && ps[11]->numel() == cfg.D;
    check(shapeOk, "参数个数/形状与 HostParams 的顺序一致");
    if (!shapeOk) {
        return;
    }
    std::vector<std::vector<float>> v;
    bindParams(ps, v);
    std::printf("  参数已摊平\n");

    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{1, cfg.T, cfg.D});
    Tensor dy(Shape{1, cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);

    Tensor y = cpu.forward(x);
    std::vector<float> yh;
    copyTensor(y, yh);
    std::printf("  CPU 前向完成\n");

    RL::gpu::DeviceTransformer dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceTransformer::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.heads = (std::size_t)cfg.H;
    spec.ffnHidden = (std::size_t)cfg.F;
    spec.seqLen = (std::size_t)cfg.T;
    spec.eps = 1e-5f;
    spec.causal = causal;
    std::printf("  build 开始...\n");
    check(dev.build(spec), "DeviceTransformer::build");
    if (!dev.built()) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return;
    }
    std::printf("  build 完成, 参数 %zu 个\n", dev.paramCount());

    RL::gpu::DeviceTransformer::HostParams hp;
    hp.ln1Gamma = v[0].data(); hp.ln1Beta = v[1].data();
    hp.wq = v[2].data(); hp.wk = v[3].data(); hp.wv = v[4].data();
    hp.wo = v[5].data(); hp.bo = v[6].data();
    hp.wUp = v[7].data(); hp.bUp = v[8].data();
    hp.wDown = v[9].data(); hp.bDown = v[10].data();
    hp.ln2Gamma = v[11].data(); hp.ln2Beta = v[12].data();
    check(dev.setParams(hp), "DeviceTransformer::setParams");
    check(dev.paramCount() == (std::size_t)cpu.paramCount(),
          "paramCount 与 CPU 一致（参数分项自检）");

    std::vector<float> yd(n, 0.0f);
    if (!dev.forward(xh.data(), yd.data())) {
        std::printf("  forward 失败: %s\n", dev.last_error());
        check(false, "DeviceTransformer::forward");
        return;
    }
    check(true, "DeviceTransformer::forward");
    cmpVec("forward out", yd, yh, 1e-5f, 1e-4f);

    Tensor dx = cpu.backward(dy);
    std::vector<float> dxh;
    copyTensor(dx, dxh);
    std::vector<float> dxd(n, 0.0f);
    if (!dev.backward(dyh.data(), dxd.data())) {
        std::printf("  backward 失败: %s\n", dev.last_error());
        check(false, "DeviceTransformer::backward");
        return;
    }
    check(true, "DeviceTransformer::backward");
    cmpVec("backward dX", dxd, dxh, 1e-5f, 1e-4f);

    /* CPU 的 grads() 与 params() 同序 */
    std::vector<std::vector<float>> g;
    bindParams(cpu.grads(), g);
    std::vector<std::vector<float>> dg(13);
    dg[0].assign((std::size_t)cfg.D, 0.0f);
    dg[1].assign((std::size_t)cfg.D, 0.0f);
    dg[2].assign((std::size_t)cfg.D * cfg.D, 0.0f);
    dg[3].assign((std::size_t)cfg.D * cfg.D, 0.0f);
    dg[4].assign((std::size_t)cfg.D * cfg.D, 0.0f);
    dg[5].assign((std::size_t)cfg.D * cfg.D, 0.0f);
    dg[6].assign((std::size_t)cfg.D, 0.0f);
    dg[7].assign((std::size_t)cfg.F * cfg.D, 0.0f);
    dg[8].assign((std::size_t)cfg.F, 0.0f);
    dg[9].assign((std::size_t)cfg.D * cfg.F, 0.0f);
    dg[10].assign((std::size_t)cfg.D, 0.0f);
    dg[11].assign((std::size_t)cfg.D, 0.0f);
    dg[12].assign((std::size_t)cfg.D, 0.0f);
    RL::gpu::DeviceTransformer::HostGrads hg;
    hg.ln1Gamma = dg[0].data(); hg.ln1Beta = dg[1].data();
    hg.wq = dg[2].data(); hg.wk = dg[3].data(); hg.wv = dg[4].data();
    hg.wo = dg[5].data(); hg.bo = dg[6].data();
    hg.wUp = dg[7].data(); hg.bUp = dg[8].data();
    hg.wDown = dg[9].data(); hg.bDown = dg[10].data();
    hg.ln2Gamma = dg[11].data(); hg.ln2Beta = dg[12].data();
    if (!dev.downloadGrads(hg)) {
        std::printf("  downloadGrads 失败: %s\n", dev.last_error());
        check(false, "DeviceTransformer::downloadGrads");
        return;
    }
    check(true, "DeviceTransformer::downloadGrads");

    /* 梯度的量级比激活小一档，绝对容差跟着收一档（仍是相对判据为主） */
    const float ga = 1e-6f, gr = 2e-4f;
    static const char *names[13] = {"grad ln1.gamma", "grad ln1.beta",  "grad Wq",
                                    "grad Wk",        "grad Wv",        "grad Wo",
                                    "grad o.bias",    "grad ffn.up.W",  "grad ffn.up.b",
                                    "grad ffn.down.W", "grad ffn.down.b", "grad ln2.gamma",
                                    "grad ln2.beta"};
    for (int i = 0; i < 13; ++i) {
        cmpVec(names[i], dg[(std::size_t)i], g[(std::size_t)i], ga, gr);
    }

    /* 数值微分仲裁：设备梯度与 CPU 梯度不一致时，看第三个独立证据（中心差分）
       跟谁一致。L = Σ out·dOut，沿 v[4]（Wv）与 v[2]（Wq）各一个元素。 */
    auto lossOf = [&](std::vector<float> &outBuf) {
        double acc = 0.0;
        for (std::size_t i = 0; i < outBuf.size(); ++i) {
            acc += (double)outBuf[i] * (double)dyh[i];
        }
        return acc;
    };
    struct FdCase
    {
        const char *what;
        int which;
        std::size_t idx;
        float device;
        float cpu;
    };
    FdCase cases[2] = {{"Wv[0]", 4, 0, dg[4][0], g[4][0]}, {"Wq[0]", 2, 0, dg[2][0], g[2][0]}};
    for (const FdCase &c0 : cases) {
        const float keep = v[(std::size_t)c0.which][c0.idx];
        const float hstep = 1e-3f;
        std::vector<float> tmp = v[(std::size_t)c0.which];
        std::vector<float> outBuf(n, 0.0f);
        tmp[c0.idx] = keep + hstep;
        v[(std::size_t)c0.which] = tmp;
        dev.setParams(hp);
        dev.forward(xh.data(), outBuf.data());
        const double lp = lossOf(outBuf);
        tmp[c0.idx] = keep - hstep;
        v[(std::size_t)c0.which] = tmp;
        dev.setParams(hp);
        dev.forward(xh.data(), outBuf.data());
        const double lm = lossOf(outBuf);
        tmp[c0.idx] = keep;
        v[(std::size_t)c0.which] = tmp;
        dev.setParams(hp);
        const double fd = (lp - lm) / (2.0 * (double)hstep);
        std::printf("  [FD ] %-5s 中心差分=%.6g 设备=%.6g CPU=%.6g → 设备|Δ|=%.3g CPU|Δ|=%.3g\n",
                    c0.what, fd, (double)c0.device, (double)c0.cpu,
                    std::fabs(fd - (double)c0.device), std::fabs(fd - (double)c0.cpu));
    }
}

/* ============================================================
    设备侧训练步（遗留 2）+ 设备常驻入口（遗留 1）
    - 三个入口的差值就是"每步 upload/download"与"设备侧优化器"的净收益：
        A: forward()+backward()          2 次上传 + 2 次回读
        B: forwardTo()+backwardTo()      0 次往返（激活全程留显存）
        C: trainStepDevice()             B + 六个权重在设备侧 RMSProp 更新
    - 正确性：一步之后把权重读回，与**主机独立算的 RMSProp**（冷启动 v=0）对拍。
      注意本层只有 6 个权重矩阵在设备侧更新；LN 的 γ/β 与各 bias 仍是主机标量
      （这是已知边界，见 docs/gpu_transformer_g1_2026_12.md §5）。
   ============================================================ */
static void runTrainStep(const Cfg &cfg, float lr, float rho, float eps, int iters)
{
    std::printf("\n==== 设备侧训练步 D=%d H=%d F=%d T=%d (lr=%.3g rho=%.2f eps=%.1g) ====\n",
                cfg.D, cfg.H, cfg.F, cfg.T, (double)lr, (double)rho, (double)eps);

    /* 先量"单次内核启动的代价"：三次重复调用同一算子的平均耗时。B/A≈0.98 说明
       瓶颈不是 96 个 float 的往返，而是**内核启动次数**，这个读数把它钉死。 */
    {
        using Clock = std::chrono::steady_clock;
        RL::gpu::GpuAct a1, a2, a3, a4;
        const std::size_t T = (std::size_t)cfg.T, D = (std::size_t)cfg.D, DK = D / (std::size_t)cfg.H;
        a1.resize(T, D); a2.resize(T, D); a3.resize(T, T); a4.resize(T, D);
        std::vector<float> tmp(T * D, 0.5f);
        a1.upload(tmp.data()); a2.upload(tmp.data()); a3.zero(); a4.zero();
        RL::gpu::GpuAct qh, kh;
        qh.resize(T, DK); kh.resize(T, DK);
        qh.upload(std::vector<float>(T * DK, 0.25f).data());
        kh.upload(std::vector<float>(T * DK, 0.25f).data());
        const int N = 200;
        auto t0 = Clock::now();
        for (int i = 0; i < N; ++i) { RL::gpu::vec_add(a1, a2); }
        auto t1 = Clock::now();
        for (int i = 0; i < N; ++i) { RL::gpu::mm_nt_device(qh, kh, a3, 0.5f); }
        auto t2 = Clock::now();
        for (int i = 0; i < N; ++i) { RL::gpu::copy_cols_device(a1, a4, 0, 0, D); }
        auto t3 = Clock::now();
        a2.download(tmp.data());   /* 保证最后一次也算完 */
        const double usVec = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;
        const double usMm = std::chrono::duration<double, std::micro>(t2 - t1).count() / N;
        const double usCp = std::chrono::duration<double, std::micro>(t3 - t2).count() / N;
        std::printf("  [读数] 单次启动代价: vec_add %.1f us | mm_nt %.1f us | copy_cols %.1f us\n",
                    usVec, usMm, usCp);
    }
    RL::layers::Transformer<RL::policies::Gelu> cpu(cfg.D, cfg.H, cfg.F, false, 1e-5f, 7u,
                                                      false);
    std::vector<Tensor *> ps = cpu.params();
    std::vector<std::vector<float>> v;
    bindParams(ps, v);

    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{1, cfg.T, cfg.D});
    Tensor dy(Shape{1, cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);

    /* CPU 参考：一次前向+反向拿到解析梯度，再按 RMSProp 冷启动公式独立更新 */
    cpu.forward(x);
    cpu.backward(dy);
    std::vector<std::vector<float>> g;
    bindParams(cpu.grads(), g);

    RL::gpu::DeviceTransformer dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceTransformer::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.heads = (std::size_t)cfg.H;
    spec.ffnHidden = (std::size_t)cfg.F;
    spec.seqLen = (std::size_t)cfg.T;
    spec.eps = 1e-5f;
    spec.causal = false;
    if (!dev.build(spec)) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return;
    }
    RL::gpu::DeviceTransformer::HostParams hp;
    hp.ln1Gamma = v[0].data(); hp.ln1Beta = v[1].data();
    hp.wq = v[2].data(); hp.wk = v[3].data(); hp.wv = v[4].data();
    hp.wo = v[5].data(); hp.bo = v[6].data();
    hp.wUp = v[7].data(); hp.bUp = v[8].data();
    hp.wDown = v[9].data(); hp.bDown = v[10].data();
    hp.ln2Gamma = v[11].data(); hp.ln2Beta = v[12].data();
    if (!dev.setParams(hp)) {
        std::printf("  setParams 失败: %s\n", dev.last_error());
        return;
    }

    /* 设备端输入缓冲（一次上传，之后计时循环里不再往返） */
    RL::gpu::GpuAct xd, dod, outd, dxd;
    xd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    dod.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    outd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    dxd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    xd.upload(xh.data());
    dod.upload(dyh.data());

    /* --- 正确性：一步设备训练 vs 主机独立 RMSProp --- */
    if (!dev.trainStepDevice(xd, dod, lr, rho, eps, 0.0f, false)) {
        std::printf("  trainStepDevice 失败: %s\n", dev.last_error());
        check(false, "trainStepDevice");
        return;
    }
    check(true, "trainStepDevice 调用");
    std::vector<std::vector<float>> w1 = v;   /* 设备更新后的权重读回这里 */
    RL::gpu::DeviceTransformer::HostParams hpw;
    hpw.ln1Gamma = w1[0].data(); hpw.ln1Beta = w1[1].data();
    hpw.wq = w1[2].data(); hpw.wk = w1[3].data(); hpw.wv = w1[4].data();
    hpw.wo = w1[5].data(); hpw.bo = w1[6].data();
    hpw.wUp = w1[7].data(); hpw.bUp = w1[8].data();
    hpw.wDown = w1[9].data(); hpw.bDown = w1[10].data();
    hpw.ln2Gamma = w1[11].data(); hpw.ln2Beta = w1[12].data();
    if (!dev.downloadWeights(hpw)) {
        std::printf("  downloadWeights 失败: %s\n", dev.last_error());
        check(false, "downloadWeights");
        return;
    }
    check(true, "downloadWeights");

    /* 主机参考：**用设备自己的梯度**做 RMSProp（v=(1−rho)·g²，冷启动 v0=0）
       ⚠ 不能用 CPU 梯度当参考：RMSProp 里有 1/(sqrt(v)+eps)，当 |g| ≪ eps 时
       更新量 ≈ lr·g/eps **与 g 成正比**，于是 CPU/设备梯度那 1e-5 量级的相对差
       会被放大到 1e-6 的权重差（本轮 Wk 就这样假红过一次）。
       分成两个闸门：①本闸门验"设备优化器公式"；②`grad *` 闸门验"梯度本身"。 */
    std::vector<std::vector<float>> dgr(13);
    dgr[0].assign(v[0].size(), 0.0f); dgr[1].assign(v[1].size(), 0.0f);
    dgr[2].assign(v[2].size(), 0.0f); dgr[3].assign(v[3].size(), 0.0f);
    dgr[4].assign(v[4].size(), 0.0f); dgr[5].assign(v[5].size(), 0.0f);
    dgr[6].assign(v[6].size(), 0.0f); dgr[7].assign(v[7].size(), 0.0f);
    dgr[8].assign(v[8].size(), 0.0f); dgr[9].assign(v[9].size(), 0.0f);
    dgr[10].assign(v[10].size(), 0.0f); dgr[11].assign(v[11].size(), 0.0f);
    dgr[12].assign(v[12].size(), 0.0f);
    RL::gpu::DeviceTransformer::HostGrads hgd;
    hgd.ln1Gamma = dgr[0].data(); hgd.ln1Beta = dgr[1].data();
    hgd.wq = dgr[2].data(); hgd.wk = dgr[3].data(); hgd.wv = dgr[4].data();
    hgd.wo = dgr[5].data(); hgd.bo = dgr[6].data();
    hgd.wUp = dgr[7].data(); hgd.bUp = dgr[8].data();
    hgd.wDown = dgr[9].data(); hgd.bDown = dgr[10].data();
    hgd.ln2Gamma = dgr[11].data(); hgd.ln2Beta = dgr[12].data();
    if (!dev.downloadGrads(hgd)) {
        std::printf("  训练步后读梯度失败: %s\n", dev.last_error());
        check(false, "训练步后 downloadGrads");
        return;
    }
    int idx[6] = {2, 3, 4, 5, 7, 9};   /* Wq Wk Wv Wo up.W down.W */
    const char *nm[6] = {"Wq", "Wk", "Wv", "Wo", "up.W", "down.W"};
    for (int k = 0; k < 6; ++k) {
        std::vector<float> refW = v[(std::size_t)idx[k]];
        const std::vector<float> &gr = dgr[(std::size_t)idx[k]];
        for (std::size_t i = 0; i < refW.size(); ++i) {
            const double gg = (double)gr[i];
            const double vv = (1.0 - (double)rho) * gg * gg;
            refW[i] = (float)((double)refW[i] - (double)lr * gg / (std::sqrt(vv) + (double)eps));
        }
        std::string label = std::string("一步后 ") + nm[k];
        cmpVec(label.c_str(), w1[(std::size_t)idx[k]], refW, 1e-7f, 1e-5f);
    }
    /* 附带读数：设备梯度与 CPU 梯度的相对差（说明①与②的分工） */
    {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < dgr[2].size(); ++i) {
            num = std::max(num, std::fabs((double)dgr[2][i] - (double)g[2][i]));
            den = std::max(den, std::fabs((double)g[2][i]));
        }
        std::printf("  [读数] dWq 设备/CPU 最大绝对差 %.3g（参考量级 %.3g）\n", num, den);
    }

    /* --- 台账 A3 闸门：训练步**不在每步重传权重** ---
       `GpuMatrix::set()` 每次都把主机权重整块重传（1710²≈11.7 MB）；设备侧已经能在
       `rmsprop_update` 里就地更新（`trainStepDevice` 的六个矩阵），所以一条训练循环
       只该在开头 `set` 一次。这里连跑两步，用 `gpu::weight_upload_count()` 的**增量**
       判定，而不是去读 `trainStepDevice` 的代码（规则 7）。 */
    {
        RL::gpu::reset_weight_upload_count();
        bool okW = true;
        for (int i = 0; i < 2 && okW; ++i) {
            okW = dev.trainStepDevice(xd, dod, lr, rho, eps, 0.0f, false);
        }
        const std::size_t up = RL::gpu::weight_upload_count();
        std::printf("  [A3] 连跑 2 步训练，权重上传计数 = %zu（期望 0）\n", up);
        check(okW, "两步 trainStepDevice 调用");
        check(up == 0, "训练步不重传权重（A3：只 set 一次）");
    }

    /* --- 台账 A1 闸门：γ/β 与三个 bias 不再**每次调用**重传 ---
       老实现里 `layernorm_forward/backward/add_bias` 都是"主机指针进、现场 CreateBuffer +
       COPY_HOST_PTR 一份 cols 个 float"（一个 Transformer 每步 2 次 LN 前向 + 2 次反向 +
       3 次 bias）。现在它们留在设备上，只有主机值变过（`setParams`）才上传一次。判定用
       两个计数器（规则 7：数计数器，不读代码推断）：
         * `gpu::host_vector_upload_count()` —— 还在走主机指针老路的次数；
         * `dev.vectorSyncCount()` —— 设备副本上传次数（7 个向量各算一次）。 */
    {
        RL::gpu::reset_host_vector_upload_count();
        const long long sync0 = dev.vectorSyncCount();
        bool okA = true;
        for (int i = 0; i < 2 && okA; ++i) {
            okA = dev.trainStepDevice(xd, dod, lr, rho, eps, 0.0f, false);
        }
        const std::size_t hup = RL::gpu::host_vector_upload_count();
        const long long syncSteps = dev.vectorSyncCount();
        /* 正对照：重新 setParams（主机值变了）之后，下一次前向必须**恰好**上传 7 个向量 */
        okA = okA && dev.setParams(hp);
        okA = okA && dev.forwardTo(xd, outd);
        const long long syncAfterSet = dev.vectorSyncCount();
        std::printf("  [A1] 连跑 2 步：主机指针上传=%zu（期望 0）；向量同步 %lld -> %lld"
                    "（两步，期望不变），setParams 后一次前向 -> +%lld（期望 +7）\n",
                    hup, sync0, syncSteps, syncAfterSet - syncSteps);
        check(okA, "两步 trainStepDevice + setParams + 一次前向");
        check(hup == 0, "训练步不重传小向量（A1：γ/β 与 bias 常驻设备）");
        check(syncSteps == sync0, "训练步不上传（脏标记已清）");
        check(syncAfterSet - syncSteps == 7, "主机值变了才上传：7 个向量各一次");

        /* 正对照：计数器必须"会动" —— 否则"读数为 0"可能只是它根本没被加过。
           直接调一次**主机指针版** LN（老路径仍保留给其它调用方），计数应 +1。 */
        {
            RL::gpu::GpuAct a, b, mu, sig;
            std::vector<float> gam(spec.dim, 1.0f), bet(spec.dim, 0.0f);
            const bool alloc = a.resize(spec.seqLen, spec.dim) && b.resize(spec.seqLen, spec.dim) &&
                               mu.resize(spec.seqLen, 1) && sig.resize(spec.seqLen, 1) && a.zero();
            RL::gpu::reset_host_vector_upload_count();
            const bool okOld = alloc &&
                               RL::gpu::layernorm_forward(a, gam.data(), bet.data(), b, mu, sig, 1e-5f);
            const std::size_t oldUp = RL::gpu::host_vector_upload_count();
            std::printf("  [A1] 正对照：调一次主机指针版 LN ⇒ 上传计数 = %zu（期望 1）\n", oldUp);
            check(okOld && oldUp == 1, "计数器对老路径敏感（正对照）");
        }
    }

    /* --- 三个入口的耗时（同一轮；预热 3 次） --- */
    std::vector<float> oh(n), dh(n);
    for (int i = 0; i < 3; ++i) {
        dev.forward(xh.data(), oh.data());
        dev.backward(dyh.data(), dh.data());
        dev.forwardTo(xd, outd);
        dev.backwardTo(dod, dxd);
        dev.trainStepDevice(xd, dod, lr, rho, eps, 0.0f, false);
    }
    using Clock = std::chrono::steady_clock;
    double tA = 1e9, tB = 1e9, tC = 1e9;
    for (int it = 0; it < iters; ++it) {
        auto t0 = Clock::now();
        dev.forward(xh.data(), oh.data());
        dev.backward(dyh.data(), dh.data());
        auto t1 = Clock::now();
        dev.forwardTo(xd, outd);
        dev.backwardTo(dod, dxd);
        auto t2 = Clock::now();
        dev.trainStepDevice(xd, dod, lr, rho, eps, 0.0f, false);
        auto t3 = Clock::now();
        tA = std::min(tA, std::chrono::duration<double, std::micro>(t1 - t0).count());
        tB = std::min(tB, std::chrono::duration<double, std::micro>(t2 - t1).count());
        tC = std::min(tC, std::chrono::duration<double, std::micro>(t3 - t2).count());
    }
    std::printf("  A 主机入口 fwd+bwd（含 2 上传 + 2 回读）: %8.1f us\n", tA);
    std::printf("  B 设备常驻 fwdTo+bwdTo（0 往返）        : %8.1f us  (B/A = %.2f)\n", tB, tB / tA);
    std::printf("  C trainStepDevice（B + 6 个设备侧 RMSProp）: %8.1f us  (C/B = %.2f)\n", tC,
                tC / tB);
}

/* 同一轮内的端到端计时（规则 3：只报同轮比值，附绝对读数） */
static void runTiming(const Cfg &cfg, int iters)
{
    std::printf("\n==== 计时 D=%d H=%d F=%d T=%d (iters=%d) ====\n", cfg.D, cfg.H, cfg.F, cfg.T,
                iters);
    RL::layers::Transformer<RL::policies::Gelu> cpu(cfg.D, cfg.H, cfg.F, false, 1e-5f, 7u,
                                                      false);
    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{1, cfg.T, cfg.D});
    Tensor dy(Shape{1, cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);

    RL::gpu::DeviceTransformer dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceTransformer::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.heads = (std::size_t)cfg.H;
    spec.ffnHidden = (std::size_t)cfg.F;
    spec.seqLen = (std::size_t)cfg.T;
    spec.eps = 1e-5f;
    spec.causal = false;
    if (!dev.build(spec)) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return;
    }
    std::vector<std::vector<float>> v;
    bindParams(cpu.params(), v);
    RL::gpu::DeviceTransformer::HostParams hp;
    hp.ln1Gamma = v[0].data(); hp.ln1Beta = v[1].data();
    hp.wq = v[2].data(); hp.wk = v[3].data(); hp.wv = v[4].data();
    hp.wo = v[5].data(); hp.bo = v[6].data();
    hp.wUp = v[7].data(); hp.bUp = v[8].data();
    hp.wDown = v[9].data(); hp.bDown = v[10].data();
    hp.ln2Gamma = v[11].data(); hp.ln2Beta = v[12].data();
    if (!dev.setParams(hp)) {
        std::printf("  setParams 失败: %s\n", dev.last_error());
        return;
    }
    std::vector<float> yd(n), dxd(n);
    for (int i = 0; i < 3; ++i) {   /* 预热：内核首启动 + 缓冲池 */
        dev.forward(xh.data(), yd.data());
        dev.backward(dyh.data(), dxd.data());
    }
    using Clock = std::chrono::steady_clock;
    double tCpuF = 1e9, tDevF = 1e9, tCpuB = 1e9, tDevB = 1e9;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = Clock::now();
        Tensor y = cpu.forward(x);
        const auto t1 = Clock::now();
        Tensor dx = cpu.backward(dy);
        const auto t2 = Clock::now();
        dev.forward(xh.data(), yd.data());
        const auto t3 = Clock::now();
        dev.backward(dyh.data(), dxd.data());
        const auto t4 = Clock::now();
        tCpuF = std::min(tCpuF, std::chrono::duration<double, std::micro>(t1 - t0).count());
        tCpuB = std::min(tCpuB, std::chrono::duration<double, std::micro>(t2 - t1).count());
        tDevF = std::min(tDevF, std::chrono::duration<double, std::micro>(t3 - t2).count());
        tDevB = std::min(tDevB, std::chrono::duration<double, std::micro>(t4 - t3).count());
        (void)y;
        (void)dx;
    }
    std::printf("  前向: CPU %8.1f us | 设备 %8.1f us | 设备/CPU = %.2fx\n", tCpuF, tDevF,
                tDevF / tCpuF);
    std::printf("  反向: CPU %8.1f us | 设备 %8.1f us | 设备/CPU = %.2fx\n", tCpuB, tDevB,
                tDevB / tCpuB);
    std::printf("  （设备读数**含**每步 upload/download；T*D = %zu 个 float，"
                "小形状下传输与内核启动占主导）\n",
                n);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== rlcore GPU Transformer 直通闸门 ==\n");
    if (!RL::gpu::probe().available) {
        std::printf("[SKIP] 设备不可用: %s\n",
                    RL::gpu::probe().error ? RL::gpu::probe().error : "?");
        return 0;
    }
    Cfg small;
    try {
        runMicroGates();
        runParity(small, false);
        runTrainStep(small, 0.01f, 0.9f, 1e-6f, 20);
        runTiming(small, 30);
    } catch (const std::exception &e) {
        std::printf("[异常] %s\n", e.what());
        ++g_fail;
    }

    Cfg big;
    big.D = 64;
    big.H = 4;
    big.F = 128;
    big.T = 16;
    try {
        runTiming(big, 10);
    } catch (const std::exception &e) {
        std::printf("[异常] %s\n", e.what());
        ++g_fail;
    }

    std::printf("\n==== 汇总: 通过 %d / 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
