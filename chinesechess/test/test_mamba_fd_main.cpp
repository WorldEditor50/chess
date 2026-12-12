/*
 * test_mamba_fd_main.cpp — `MambaLayer` 的 BPTT 反向的中心差分闸门
 *
 * 为什么单开一个目标（台账 G27/G28）：全仓**没有任何** test/probe 引用
 * `MambaLayer`（`rl/mamba.h` 的 Select-SSM），而它的反向是 BPTT 形态 ——
 * `backward(std::vector<Tensor> x, std::vector<Tensor> E)`，与逐层 `backward(dY)`
 * 不是一个形状。于是"梯度对不对"从来没被量过：`test_grad` / `test_grad_main`
 * 覆盖的是 MLP / TB / MoE，`test_rlcore_recurrent` 覆盖的是 rlcore 的 `layers::Mamba`
 * （那是另一份实现，C9），这份老实现一直是空白。
 *
 * 口径：
 *   fwd  : reset() 之后逐时间步 forward(x[t]) → y[t] = tanh(C·h[t] + b)
 *   loss : L = Σ_t Σ_i c_i·y[t][i]（c 是常量权重 ⇒ E[t] = c 就是 dL/dy[t]）
 *   bwd  : backward(xs, Es) 把这个 L 的梯度累加进 g_*（调用前先全部清零）
 *   gate : 对**每个**参数张量取 |g| 最大的那个元素，沿它做中心差分
 *          (L(w+h) − L(w−h))/(2h)，与解析梯度比对。每格都打印两侧的值（规则 4）。
 *          只挑 |g| 最大的元素是必要的：|g| 太小的元素上，2h·|g| 会落到 float32
 *          的损失分辨率以下，差分读数就是噪声 —— 那种格子**不能**当闸门。
 *
 * 另带两条不变量：
 *   * "零输入 + 零初态" ⇒ h 恒 0 ⇒ y = tanh(b)（前向公式的最低限度）；
 *   * T=1 时解析梯度与"手工单步公式"独立算出来的一致（t-1 项必须为 0）——
 *     这条专门盯 BPTT 里最容易错的下标（`states[t-1]` / `delta_.h`）。
 *
 * 运行: cmake --build <build> --target test_mamba_fd && <build>\test_mamba_fd.exe
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "rl/mamba.h"

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

static void zeroGrads(RL::MambaLayer &m)
{
    RL::Tensor *all[] = {&m.g_W_in, &m.g_b_in, &m.g_A_diag, &m.g_W_B, &m.g_b_B,
                         &m.g_W_delta, &m.g_b_delta, &m.g_C, &m.g_b};
    for (RL::Tensor *t : all) {
        if (t->valid() && t->numel() > 0) { t->fill(0.0f); }
    }
}

/* 参数张量里 |g| 最大的那个下标（闸门只在这个位置上做差分，理由见文件头） */
static std::size_t argmaxAbs(const RL::Tensor &g)
{
    std::size_t best = 0;
    double bv = -1.0;
    for (std::size_t i = 0; i < (std::size_t)g.numel(); i++) {
        const double v = std::fabs((double)g[i]);
        if (v > bv) { bv = v; best = i; }
    }
    return best;
}

int main()
{
    std::printf("========================================\n");
    std::printf("  MambaLayer 的 BPTT 中心差分闸门\n");
    std::printf("========================================\n");

    const int IN = 3, HID = 4, OUT = 2, T = 5;
    RL::Random::setSeed(20240613u);
    std::srand(20240613);

    RL::MambaLayer m((std::size_t)IN, (std::size_t)HID, (std::size_t)OUT, true);
    std::printf("  形状: input=%d hidden=%d output=%d T=%d\n", IN, HID, OUT, T);

    /* 输入序列与损失权重（常量，确定性） */
    std::vector<RL::Tensor> xs((std::size_t)T);
    for (int t = 0; t < T; t++) {
        xs[(std::size_t)t] = RL::Tensor((std::size_t)IN, 1);
        for (int i = 0; i < IN; i++) {
            xs[(std::size_t)t][(std::size_t)i] =
                0.3f * (float)((t * 7 + i * 3) % 5) - 0.6f;
        }
    }
    RL::Tensor c((std::size_t)OUT, 1);
    for (int i = 0; i < OUT; i++) { c[(std::size_t)i] = 0.7f - 0.4f * (float)i; }

    /* 损失函数（每次从零初态重跑整条序列；不碰梯度） */
    auto lossAt = [&]() {
        m.reset();
        double L = 0.0;
        for (int t = 0; t < T; t++) {
            const RL::Tensor &y = m.forward(xs[(std::size_t)t]);
            for (int i = 0; i < OUT; i++) { L += (double)c[(std::size_t)i] * (double)y[(std::size_t)i]; }
        }
        return L;
    };

    /* ---- 1) 解析梯度: 一次前向 + 一次 BPTT ---- */
    m.reset();
    zeroGrads(m);
    for (int t = 0; t < T; t++) { (void)m.forward(xs[(std::size_t)t]); }
    std::vector<RL::Tensor> Es((std::size_t)T);
    for (int t = 0; t < T; t++) { Es[(std::size_t)t] = c.clone(); }
    m.backward(xs, Es);
    const double L0 = lossAt();
    std::printf("  中心点 L = %.9f（BPTT 之后重跑前向，梯度仍留在 g_* 里）\n", L0);

    /* ---- 2) 逐参数中心差分 ---- */
    struct Item
    {
        const char *name;
        RL::Tensor *w;
        RL::Tensor *g;
    };
    std::vector<Item> items;
    if (m.W_in.numel() > 0) {
        items.push_back({"W_in", &m.W_in, &m.g_W_in});
        items.push_back({"b_in", &m.b_in, &m.g_b_in});
    }
    items.push_back({"A_diag", &m.A_diag, &m.g_A_diag});
    items.push_back({"W_B", &m.W_B, &m.g_W_B});
    items.push_back({"b_B", &m.b_B, &m.g_b_B});
    items.push_back({"W_delta", &m.W_delta, &m.g_W_delta});
    items.push_back({"b_delta", &m.b_delta, &m.g_b_delta});
    items.push_back({"C", &m.C, &m.g_C});
    items.push_back({"b", &m.b, &m.g_b});

    double worstRatio = 0.0;
    for (const Item &it : items) {
        const std::size_t j = argmaxAbs(*it.g);
        const double ana = (double)(*it.g)[j];
        const double keep = (double)(*it.w)[j];
        /* h 按参数量级取：W_delta ~1e-2 与 C ~1 需要不同的绝对步长 */
        const double h = 1e-3 * std::max(1.0, std::fabs(keep));
        (*it.w)[j] = (float)(keep + h);
        const double lp = lossAt();
        (*it.w)[j] = (float)(keep - h);
        const double lm = lossAt();
        (*it.w)[j] = (float)keep;
        const double fd = (lp - lm) / (2.0 * h);
        const double crit = 5e-5 + 2e-2 * std::max(std::fabs(fd), std::fabs(ana));
        const double r = std::fabs(fd - ana) / crit;
        if (r > worstRatio) { worstRatio = r; }
        std::printf("  [FD ] %-8s @%-3zu w=%.6g h=%.2g: 解析=%.6g 中心差分=%.6g "
                    "|Δ|=%.3g 判据=%.3g 比值=%.2f\n",
                    it.name, j, keep, h, ana, fd, std::fabs(fd - ana), crit, r);
        std::string msg = std::string(it.name) + " 的解析梯度 == 中心差分";
        CHECK(r <= 1.0, msg.c_str());
        CHECK(std::fabs(ana) > 0.0, (std::string(it.name) + " 的解析梯度非零（否则闸门自证）").c_str());
    }
    std::printf("  [读数] 最坏比值 = %.2f（判据 ≤ 1.0）\n", worstRatio);

    /* ---- 3) 不变量: 零输入 + 零初态 ⇒ h ≡ 0 ⇒ y = tanh(b) ----
       ⚠ 这条只在**没有输入投影**时成立（inputDim == hiddenDim）：
       有 W_in 时 x_proj = W_in·0 + b_in = b_in ≠ 0 ⇒ h 不会恒为 0。
       第一版把这条不变量按"有 W_in"的形状写成断言，读数 1.015 是**断言错**，
       不是层算错 —— 这正是规则 4 要两侧值的原因。 */
    {
        RL::MambaLayer mi((std::size_t)HID, (std::size_t)HID, (std::size_t)OUT, false);
        mi.reset();
        RL::Tensor zeroIn((std::size_t)HID, 1);
        zeroIn.fill(0.0f);
        for (int t = 0; t < T; t++) { (void)mi.forward(zeroIn); }
        const RL::Tensor &y = mi.o;
        double worst = 0.0;
        for (int i = 0; i < OUT; i++) {
            const double want = std::tanh((double)mi.b[(std::size_t)i]);
            worst = std::max(worst, std::fabs((double)y[(std::size_t)i] - want));
        }
        std::printf("  [不变量] 零输入零初态（无输入投影）: max|y − tanh(b)| = %.3e\n", worst);
        CHECK(worst < 1e-6, "零输入 + 零初态时 y = tanh(b)（h 恒为 0）");
    }

    /* ---- 4) T=1 的独立路径: 手工单步公式（BPTT 的 t-1 项必须为 0）---- */
    {
        RL::MambaLayer m1((std::size_t)IN, (std::size_t)HID, (std::size_t)OUT, true);
        m1.reset();
        zeroGrads(m1);
        RL::Tensor x0((std::size_t)IN, 1);
        for (int i = 0; i < IN; i++) { x0[(std::size_t)i] = 0.25f * (float)(i + 1); }
        std::vector<RL::Tensor> xv{x0};
        std::vector<RL::Tensor> ev{c.clone()};
        m1.reset();
        (void)m1.forward(x0);
        m1.backward(xv, ev);

        /* 手工重算: h = B̄⊙x_proj（初态 0）；δy = c⊙(1−y²)；δh = Cᵀ·δy
           dA_bar = δh⊙h_{−1} = 0 ⇒ g_A_diag 必须**恰好**为 0 */
        double worstG_A = 0.0;
        for (std::size_t i = 0; i < (std::size_t)m1.g_A_diag.numel(); i++) {
            worstG_A = std::max(worstG_A, std::fabs((double)m1.g_A_diag[i]));
        }
        std::printf("  [T=1] |g_A_diag|max = %.3e（初态为 0 ⇒ dĀ 的贡献必须为 0）\n", worstG_A);
        CHECK(worstG_A == 0.0, "T=1 时 g_A_diag **恰好**为 0（t-1 项没有越界读）");
        /* g_C = δy·hᵀ 的独立复算 */
        double worstC = 0.0, worstb = 0.0;
        const RL::Tensor &h = m1.o;   /* 仅用于尺寸 */
        (void)h;
        /* 用状态缓存里最后一步的 h 复算 */
        /* 状态在 backward 末尾被清空 ⇒ 这里改用"前向重跑"得到的 h */
        RL::MambaLayer::State st = m1.feedForward(x0, RL::Tensor::zeros(RL::Shape({HID, 1})));
        for (int i = 0; i < OUT; i++) {
            const double dy = (double)c[(std::size_t)i] *
                              (1.0 - std::pow((double)st.y[(std::size_t)i], 2.0));
            worstb = std::max(worstb, std::fabs(dy - (double)m1.g_b[(std::size_t)i]));
            for (int j = 0; j < HID; j++) {
                const double want = dy * (double)st.h[(std::size_t)j];
                const double got = (double)m1.g_C[(std::size_t)(i * HID + j)];
                worstC = std::max(worstC, std::fabs(want - got));
            }
        }
        std::printf("  [T=1] |g_C − δy·hᵀ|max = %.3e, |g_b − δy|max = %.3e\n", worstC, worstb);
        CHECK(worstC < 1e-6 && worstb < 1e-6, "T=1 的 g_C / g_b 与手工单步公式一致");
    }

    std::printf("\n========================================\n");
    std::printf("  %d 项检查, %d 项失败\n", g_checks, g_failed);
    std::printf("========================================\n");
    return g_failed == 0 ? 0 : 1;
}
