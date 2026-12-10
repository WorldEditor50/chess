/*
 * probe_tb_state_main.cpp — 诊断：生产层 TransformerBlock 的 forward 是否是**纯函数**
 *
 * 起因（见 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3.2 ⑯）：
 * 同一份权重下，生产层的 TB 专家
 *   * 直接调用 `experts[k].forward(x)` 输出 A；
 *   * 经 `SparseMoE::forward` 调用输出 ≈ A / 5.5；
 * 且"前向→反向→前向"交替时与"纯前向扫"也不一致。这个探针把问题**收敛到一个 TB 实例**上：
 *   [1] forward(x) 连跑两次是否逐位相同            （纯函数性）
 *   [2] forward(x) → backward(x) → forward(x) 是否与第一次相同（backward 是否污染 forward）
 *   [3] 若 [2] 不一致，逐个中间量定位：x_norm1 / x_res1 / x_norm2 / ffn_hidden / attn.a
 *
 * 运行: cmake --build <build> --target probe_tb_state && <build>\probe_tb_state.exe
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/transformer.hpp"

using namespace RL;

static constexpr int kD = 1710, kF = 360;

static double maxAbsDiff(const Tensor &a, const Tensor &b)
{
    const std::size_t n = std::min(a.numel(), b.numel());
    double m = 0.0;
    for (std::size_t i = 0; i < n; i++) { m = std::max(m, (double)std::fabs(a[i] - b[i])); }
    return m;
}

static double rmsOf(const Tensor &a)
{
    double s = 0.0;
    for (std::size_t i = 0; i < a.numel(); i++) { s += (double)a[i] * a[i]; }
    return std::sqrt(s / (double)std::max<std::size_t>(1, a.numel()));
}

static void cmp(const char *name, const Tensor &ref, const Tensor &got)
{
    const double rms = rmsOf(ref);
    std::printf("      %-12s RMS %10.4g | max|Δ| %10.3e | /RMS %9.2e\n",
                name, rms, maxAbsDiff(ref, got), rms > 0 ? maxAbsDiff(ref, got) / rms : 0.0);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_tb_state: 生产层 TransformerBlock 的 forward 是不是纯函数？ ===\n");

    TransformerBlock<15, 360, true> tb(kD, true);
    std::mt19937 rng(777001u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    Tensor x((int)kD, 1), e((int)kD, 1);
    for (std::size_t i = 0; i < (std::size_t)kD; i++) {
        x[i] = 0.5f * uni(rng);
        e[i] = 0.1f * uni(rng);
    }

    /* ---- [1] 连跑两次 forward ---- */
    const Tensor o1 = tb.forward(x);
    const Tensor x_norm1_a = tb.x_norm1, x_res1_a = tb.x_res1, x_norm2_a = tb.x_norm2;
    const Tensor hid_a = tb.ffn_hidden, a_a = tb.attn.a;
    const double mu1_a = tb.mu1, sig1_a = tb.sig1;

    const Tensor o2 = tb.forward(x);
    std::printf("  [1] forward 连跑两次：");
    cmp("o", o1, o2);
    std::printf("      mu1 %.9g→%.9g | sig1 %.9g→%.9g\n", mu1_a, tb.mu1, sig1_a, tb.sig1);

    /* ---- [2] backward 之后再 forward ---- */
    tb.e = e;
    Tensor ei((int)kD, 1);
    ei.fill(0.0f);
    tb.backward(x, ei);

    const Tensor o3 = tb.forward(x);
    std::printf("  [2] forward → backward → forward：");
    cmp("o", o1, o3);

    /* ---- [3] 逐中间量定位 ---- */
    std::printf("  [3] 中间量定位（对比第一次 forward 时抓的快照）:\n");
    cmp("x_norm1", x_norm1_a, tb.x_norm1);
    cmp("x_res1", x_res1_a, tb.x_res1);
    cmp("x_norm2", x_norm2_a, tb.x_norm2);
    cmp("ffn_hidden", hid_a, tb.ffn_hidden);
    cmp("attn.a", a_a, tb.attn.a);
    std::printf("      mu1 %.9g→%.9g | sig1 %.9g→%.9g\n", mu1_a, tb.mu1, sig1_a, tb.sig1);

    /* ---- [4] 两次 forward 之间只做 backward 的各个子步骤，找出是哪一步导致 ---- */
    /* 先恢复：再跑两次 forward 看是否稳定 */
    const Tensor o4 = tb.forward(x);
    std::printf("  [4] 再来一次 forward（第三次之后）：");
    cmp("o", o1, o4);

    const bool pure = maxAbsDiff(o1, o2) == 0.0;
    const bool afterBwd = maxAbsDiff(o1, o3) == 0.0;
    std::printf("\n  结论：纯函数=%s（两次 forward %s），backward 后仍一致=%s\n",
                pure ? "是" : "**否**", pure ? "逐位相同" : "**不同**",
                afterBwd ? "是" : "**否**");
    if (!pure) {
        std::printf("  ⚠ 连跑两次都不一致 ⇒ 是 forward 自身带有跨调用状态，与 backward 无关。\n");
    } else if (!afterBwd) {
        std::printf("  ⚠ backward 之后 forward 结果变了 ⇒ **backward 留下了影响 forward 的状态**。\n");
        std::printf("     看上面 [3] 里第一个不一致的中间量，就是被污染的位置。\n");
    }
    return (pure && afterBwd) ? 0 : 1;
}
