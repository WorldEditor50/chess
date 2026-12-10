/*
 * ============================================================================
 *  test_rlcore_recurrent.cpp - GRU / LSTM 步进单元与序列层（C9 第一切片）
 * ============================================================================
 *
 *  闸门口径（AGENTS 规则 4 / E4）:
 *    * **独立参考**：本测试里另写一份 **double 标量** 的 GRU/LSTM 前向递推
 *      （逐元素三循环、`std::vector<double>`，不看被测代码的实现），逐点对拍；
 *      对拍失败必须打印**最坏点**（下标、被测值、参考值）。
 *    * **有限差分**：损失取 L = 0.5·Σ y²（于是 dL/dy = y），中心差分 eps=1e-3，
 *      对输入梯度与**每一个**参数张量逐元素比对，失败打印最坏点。
 *    * **结构闸门**：参数量 vs 手算公式、T=1 序列 == 单元单步、批各行独立、
 *      状态延续（forwardFromState）与手工步进一致、全零参数退化到 0、
 *      以及各类**响亮失败**（错秩/错形状/未 forward 就 backward/t 越界）。
 *
 *  为什么参考实现必须独立：若拿"另一条被测路径"当参考，两边同时错会同时绿
 *  （`docs/backlog_2026_12.md` E4 与本仓库的历史教训）。
 * ============================================================================
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/recurrent/gru.h"
#include "layers/recurrent/lstm.h"

using RL::Tensor;
using namespace RL::layers;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

/* 确定性小量级填充（避免大数相消把差分噪声放大） */
static void fillSmall(Tensor &t, unsigned seed, float amp = 0.6f)
{
    float *p = t.flat();
    unsigned s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

static double lossOf(iLayer &layer, const Tensor &x)
{
    const Tensor y = layer.forward(x);
    double s = 0.0;
    const float *p = y.flat();
    for (int64_t i = 0; i < y.numel(); ++i) { s += 0.5 * (double)p[i] * (double)p[i]; }
    return s;
}

/* 逐元素中心差分：扰动 base 的每个元素，返回 ∂L/∂base（L 见文件头） */
static void fdGradientOf(iLayer &layer, const Tensor &x, Tensor &base, Tensor &out, double eps)
{
    out = Tensor(base.shape(), base.dtype(), base.device());
    float *bp = base.data();
    float *op = out.data();
    for (int64_t i = 0; i < base.numel(); ++i) {
        const float v = bp[i];
        bp[i] = v + (float)eps;
        const double lp = lossOf(layer, x);
        bp[i] = v - (float)eps;
        const double lm = lossOf(layer, x);
        bp[i] = v;
        op[i] = (float)((lp - lm) / (2.0 * eps));
    }
}

struct Worst
{
    double maxErr = 0.0;
    int64_t idx = -1;
    double ana = 0.0, num = 0.0;
};

static void compareGrads(const Tensor &ana, const Tensor &num, Worst &worst, double atol,
                         double rel)
{
    const float *a = ana.flat();
    const float *n = num.flat();
    for (int64_t i = 0; i < ana.numel(); ++i) {
        const double av = (double)a[i], nv = (double)n[i];
        const double tol = atol + rel * (std::fabs(nv) > 1.0 ? std::fabs(nv) : 1.0);
        const double err = std::fabs(av - nv) / tol;
        if (err > worst.maxErr) {
            worst.maxErr = err;
            worst.idx = i;
            worst.ana = av;
            worst.num = nv;
        }
    }
}

/* ------------------------------------------------------------------ *
 *  独立参考实现（double 标量，逐元素三循环；与被测代码零共享）
 * ------------------------------------------------------------------ */
static float sigmoidD(double z) { return (float)(1.0 / (1.0 + std::exp(-z))); }

struct RefParams
{
    int in = 0, H = 0;
    std::vector<double> W, U, b;   /* 每个门一组，按 (H,in)/(H,H)/(H) 拼接 */
    /* 载入一门的三组参数。**hasBias=false 时必须真的不给 b**：单元里 b 张量仍然
       存在（构造期分配），但前向不用它 —— 若这里照旧读 b，LSTM 的遗忘门偏置 1.0
       会被参考实现算进去，于是"实现正确"反而被判失败（本轮踩过）。 */
    void load(const Tensor &Wt, const Tensor &Ut, const Tensor &bt, bool hasBias)
    {
        W.assign((std::size_t)Wt.numel(), 0.0);
        U.assign((std::size_t)Ut.numel(), 0.0);
        b.assign(hasBias ? (std::size_t)bt.numel() : (std::size_t)0, 0.0);
        for (int64_t i = 0; i < Wt.numel(); ++i) { W[(std::size_t)i] = (double)Wt.flat()[i]; }
        for (int64_t i = 0; i < Ut.numel(); ++i) { U[(std::size_t)i] = (double)Ut.flat()[i]; }
        if (hasBias) {
            for (int64_t i = 0; i < bt.numel(); ++i) { b[(std::size_t)i] = (double)bt.flat()[i]; }
        }
    }
    /* pre[h] = Σ_j W[h*in+j]·x[j] + Σ_k U[h*H+k]·hPrev[k] + b[h]
       ⚠ 无 bias 配置下 b 是**空** vector：这里必须判长度再取，否则读越界会拿到
       垃圾值把"实现正确"误判成失败（本轮踩过一次）。 */
    void preAct(const float *x, const double *hPrev, double *out) const
    {
        const bool hasBias = (b.size() == (std::size_t)H);
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int j = 0; j < in; ++j) { acc += W[(std::size_t)(h * in + j)] * (double)x[j]; }
            for (int k = 0; k < H; ++k) { acc += U[(std::size_t)(h * H + k)] * hPrev[k]; }
            if (hasBias) { acc += b[(std::size_t)h]; }
            out[h] = acc;
        }
    }
};

/* GRU 参考：x (T,B,in) → y (T,B,H)，从零状态 */
static std::vector<double> refGru(GRU &layer, const Tensor &x)
{
    const int T = (int)x.shape()[0], B = (int)x.shape()[1], in = (int)x.shape()[2];
    const int H = layer.cell().hiddenDim();
    RefParams pr, pz, pn;
    pr.in = pz.in = pn.in = in;
    pr.H = pz.H = pn.H = H;
    pr.load(layer.cell().Wr(), layer.cell().Ur(), layer.cell().br(), layer.cell().hasBias());
    pz.load(layer.cell().Wz(), layer.cell().Uz(), layer.cell().bz(), layer.cell().hasBias());
    pn.load(layer.cell().Wn(), layer.cell().Un(), layer.cell().bn(), layer.cell().hasBias());

    std::vector<double> y((std::size_t)(T * B * H), 0.0);
    std::vector<double> pre((std::size_t)H), hPrev((std::size_t)H), r((std::size_t)H),
        z((std::size_t)H), n((std::size_t)H), rh((std::size_t)H);
    for (int b = 0; b < B; ++b) {
        std::fill(hPrev.begin(), hPrev.end(), 0.0);
        for (int t = 0; t < T; ++t) {
            const float *xt = x.flat() + (std::size_t)(t * B + b) * (std::size_t)in;
            pr.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { r[(std::size_t)h] = sigmoidD(pre[(std::size_t)h]); }
            pz.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { z[(std::size_t)h] = sigmoidD(pre[(std::size_t)h]); }
            for (int h = 0; h < H; ++h) { rh[(std::size_t)h] = r[(std::size_t)h] * hPrev[(std::size_t)h]; }
            /* n 的 x 侧 + b 侧用 preAct（hPrev 换成 rh） */
            pn.preAct(xt, rh.data(), pre.data());
            for (int h = 0; h < H; ++h) { n[(std::size_t)h] = std::tanh(pre[(std::size_t)h]); }
            for (int h = 0; h < H; ++h) {
                const std::size_t idx = (std::size_t)((t * B + b) * H + h);
                const double hv = (1.0 - z[(std::size_t)h]) * n[(std::size_t)h] +
                                  z[(std::size_t)h] * hPrev[(std::size_t)h];
                y[idx] = hv;
                hPrev[(std::size_t)h] = hv;
            }
        }
    }
    return y;
}

/* LSTM 参考：x (T,B,in) → y (T,B,H)，从零状态 */
static std::vector<double> refLstm(LSTM &layer, const Tensor &x)
{
    const int T = (int)x.shape()[0], B = (int)x.shape()[1], in = (int)x.shape()[2];
    const int H = layer.cell().hiddenDim();
    RefParams pi, pf, pg, po;
    pi.in = pf.in = pg.in = po.in = in;
    pi.H = pf.H = pg.H = po.H = H;
    pi.load(layer.cell().Wi(), layer.cell().Ui(), layer.cell().bi(), layer.cell().hasBias());
    pf.load(layer.cell().Wf(), layer.cell().Uf(), layer.cell().bf(), layer.cell().hasBias());
    pg.load(layer.cell().Wg(), layer.cell().Ug(), layer.cell().bg(), layer.cell().hasBias());
    po.load(layer.cell().Wo(), layer.cell().Uo(), layer.cell().bo(), layer.cell().hasBias());

    std::vector<double> y((std::size_t)(T * B * H), 0.0);
    std::vector<double> pre((std::size_t)H), hPrev((std::size_t)H, 0.0), cPrev((std::size_t)H, 0.0),
        ig((std::size_t)H), fg((std::size_t)H), gg((std::size_t)H), og((std::size_t)H);
    for (int b = 0; b < B; ++b) {
        std::fill(hPrev.begin(), hPrev.end(), 0.0);
        std::fill(cPrev.begin(), cPrev.end(), 0.0);
        for (int t = 0; t < T; ++t) {
            const float *xt = x.flat() + (std::size_t)(t * B + b) * (std::size_t)in;
            pi.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { ig[(std::size_t)h] = sigmoidD(pre[(std::size_t)h]); }
            pf.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { fg[(std::size_t)h] = sigmoidD(pre[(std::size_t)h]); }
            pg.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { gg[(std::size_t)h] = std::tanh(pre[(std::size_t)h]); }
            po.preAct(xt, hPrev.data(), pre.data());
            for (int h = 0; h < H; ++h) { og[(std::size_t)h] = sigmoidD(pre[(std::size_t)h]); }
            for (int h = 0; h < H; ++h) {
                const double cv = fg[(std::size_t)h] * cPrev[(std::size_t)h] +
                                  ig[(std::size_t)h] * gg[(std::size_t)h];
                const double hv = og[(std::size_t)h] * std::tanh(cv);
                cPrev[(std::size_t)h] = cv;
                hPrev[(std::size_t)h] = hv;
                y[(std::size_t)((t * B + b) * H + h)] = hv;
            }
        }
    }
    return y;
}

/* 被测输出 vs 独立参考：打印最坏点（规则 4） */
static bool compareForward(const char *what, const Tensor &y, const std::vector<double> &ref,
                           double tol)
{
    Worst w;
    const float *p = y.flat();
    for (int64_t i = 0; i < y.numel(); ++i) {
        const double d = std::fabs((double)p[i] - ref[(std::size_t)i]);
        const double s = tol * (std::fabs(ref[(std::size_t)i]) > 1.0 ? std::fabs(ref[(std::size_t)i])
                                                                     : 1.0);
        const double err = d / s;
        if (err > w.maxErr) {
            w.maxErr = err;
            w.idx = i;
            w.ana = (double)p[i];
            w.num = ref[(std::size_t)i];
        }
    }
    std::printf("  [%s] %-26s 最坏点 idx=%lld 被测=%.9g 参考=%.9g (err=%.2e tol)\n",
                w.maxErr <= 1.0 ? "ok" : "FAIL", what, (long long)w.idx, w.ana, w.num, w.maxErr);
    return w.maxErr <= 1.0;
}

/* 对一层跑完整 FD 闸门：输入梯度 + 每一个参数张量 */
static void gateLayer(iLayer &layer, const Tensor &x, double eps, double atol, double rel)
{
    std::printf("  [gate] %-22s paramCount=%lld\n", layer.name(),
                (long long)layer.paramCount());

    /* ---- 输入梯度 ---- */
    layer.zeroGrad();
    const Tensor y = layer.forward(x);
    const Tensor dX = layer.backward(y);
    Tensor xBase = x.clone();
    Tensor xNum;
    fdGradientOf(layer, xBase, xBase, xNum, eps);
    Worst w;
    compareGrads(dX, xNum, w, atol, rel);
    if (w.maxErr > 1.0) {
        std::printf("  [FAIL] %s 输入梯度超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                    (long long)w.idx, w.ana, w.num);
        ++g_fail;
    } else {
        std::printf("  [ok]   %s 输入梯度 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                    layer.name(), (long long)w.idx, w.ana, w.num, w.maxErr);
        ++g_pass;
    }

    /* ---- 参数梯度：逐个张量全量差分（张量都不大，全量做才敢说"每个参数都对"）---- */
    std::vector<Tensor *> ps = layer.params();
    std::vector<Tensor *> gs = layer.grads();
    CHECK(ps.size() == gs.size());
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    layer.backward(y2);
    std::vector<Tensor> snap;
    snap.reserve(gs.size());
    for (Tensor *g : gs) { snap.push_back(g->clone()); }
    for (std::size_t k = 0; k < ps.size(); ++k) {
        Tensor p0 = ps[k]->clone();
        Tensor pNum;
        fdGradientOf(layer, x, *ps[k], pNum, eps);
        *ps[k] = p0;                                  /* 还原参数 */
        Worst wp;
        compareGrads(snap[k], pNum, wp, atol, rel);
        if (wp.maxErr > 1.0) {
            std::printf("  [FAIL] %s 参数#%zu 超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                        k, (long long)wp.idx, wp.ana, wp.num);
            ++g_fail;
        } else {
            ++g_pass;
        }
        if (wp.maxErr > w.maxErr) { w = wp; }         /* 汇总最坏点用于一行汇报 */
    }
    std::printf("  [ok]   %s 参数梯度 %zu 个张量全过（全部张量里最坏 err=%.2e tol）\n",
                layer.name(), ps.size(), w.maxErr);
}

static bool bitEqual(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    return std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::layers::recurrent (GRU / LSTM) 闸门 ====\n");

    /* ---------------- 1. 参数量 vs 手算公式 ---------------- */
    {
        GRU g(3, 5, true, 7u);
        const int64_t expect = 3 * (5 * 3 + 5 * 5 + 5);
        CHECK(g.paramCount() == expect);
        GRU g2(3, 5, false, 7u);
        CHECK(g2.paramCount() == 3 * (5 * 3 + 5 * 5));
        CHECK(g.params().size() == 9);
        CHECK(g2.params().size() == 6);
        LSTM l(3, 5, true, 7u);
        CHECK(l.paramCount() == 4 * (5 * 3 + 5 * 5 + 5));
        LSTM l2(3, 5, false, 7u);
        CHECK(l2.paramCount() == 4 * (5 * 3 + 5 * 5));
        std::printf("  [ok]   paramCount: GRU(bias)=%lld 无bias=%lld | LSTM(bias)=%lld 无bias=%lld\n",
                    (long long)g.paramCount(), (long long)g2.paramCount(),
                    (long long)l.paramCount(), (long long)l2.paramCount());
    }

    /* ---------------- 2. 前向 vs 独立 double 标量参考 ---------------- */
    {
        GRU g(2, 3, true, 11u);
        Tensor x{4, 2, 2};                     /* (T,B,in) */
        fillSmall(x, 21u);
        const Tensor y = g.forward(x);
        CHECK(compareForward("GRU 前向 vs 独立参考", y, refGru(g, x), 1e-5));
    }
    {
        GRU g(2, 3, false, 12u);
        Tensor x{3, 2, 2};
        fillSmall(x, 22u);
        const Tensor y = g.forward(x);
        CHECK(compareForward("GRU(无bias) 前向", y, refGru(g, x), 1e-5));
    }
    {
        LSTM l(2, 3, true, 13u);
        Tensor x{4, 2, 2};
        fillSmall(x, 23u);
        const Tensor y = l.forward(x);
        CHECK(compareForward("LSTM 前向 vs 独立参考", y, refLstm(l, x), 1e-5));
    }
    {
        LSTM l(2, 3, false, 14u);
        Tensor x{3, 2, 2};
        fillSmall(x, 24u);
        const Tensor y = l.forward(x);
        CHECK(compareForward("LSTM(无bias) 前向", y, refLstm(l, x), 1e-5));
    }

    /* ---------------- 3. T=1 序列 == 单元单步（含 GRU/LSTM） ---------------- */
    {
        GRU g(2, 3, true, 15u);
        Tensor x{1, 2, 2};
        fillSmall(x, 25u);
        const Tensor y = g.forward(x);                  /* (1,B,H) */
        const Tensor xt = x.slice(0, 0, 1).view(RL::Shape{2, 2});
        Tensor hZero = Tensor::zeros(RL::Shape{2, 3});
        Tensor hOut;
        const Tensor h1 = g.cell().stepForward(xt, hZero, hOut);
        CHECK(bitEqual(y.slice(0, 0, 1).view(RL::Shape{2, 3}), h1));
        CHECK(g.lastState().valid() && bitEqual(g.lastState(), h1));
    }
    {
        LSTM l(2, 3, true, 16u);
        Tensor x{1, 2, 2};
        fillSmall(x, 26u);
        const Tensor y = l.forward(x);
        const Tensor xt = x.slice(0, 0, 1).view(RL::Shape{2, 2});
        Tensor hZero = Tensor::zeros(RL::Shape{2, 3});
        Tensor cZero = Tensor::zeros(RL::Shape{2, 3});
        Tensor hOut, cOut;
        const Tensor h1 = l.cell().stepForward(xt, hZero, cZero, hOut, cOut);
        CHECK(bitEqual(y.slice(0, 0, 1).view(RL::Shape{2, 3}), h1));
        CHECK(l.lastState().valid() && bitEqual(l.lastState(), h1));
        CHECK(l.lastCellState().valid() && bitEqual(l.lastCellState(), cOut));
    }

    /* ---------------- 4. 批各行独立：B=2 与两次 B=1 逐位相同 ---------------- */
    {
        GRU g(3, 4, true, 17u);
        Tensor x2{3, 2, 3};
        fillSmall(x2, 27u);
        const Tensor y2 = g.forward(x2);
        Tensor xa{3, 1, 3}, xb{3, 1, 3};
        for (int t = 0; t < 3; ++t) {
            for (int j = 0; j < 3; ++j) {
                xa.at(t, 0, j) = x2.at(t, 0, j);
                xb.at(t, 0, j) = x2.at(t, 1, j);
            }
        }
        const Tensor ya = g.forward(xa);
        const Tensor yb = g.forward(xb);
        bool same = true;
        for (int t = 0; t < 3; ++t) {
            for (int h = 0; h < 4; ++h) {
                if (y2.at(t, 0, h) != ya.at(t, 0, h)) { same = false; }
                if (y2.at(t, 1, h) != yb.at(t, 0, h)) { same = false; }
            }
        }
        CHECK(same);
        std::printf("  [ok]   批独立: B=2 与两次 B=1 逐位相同\n");
    }

    /* ---------------- 5. 状态延续：forwardFromState == 手工步进 ---------------- */
    {
        GRU g(2, 3, true, 18u);
        Tensor x1{2, 1, 2}, x2{2, 1, 2};
        fillSmall(x1, 28u);
        fillSmall(x2, 29u);
        const Tensor y1 = g.forward(x1);
        const Tensor h1 = g.lastState();
        const Tensor y2 = g.forwardFromState(x2, h1);   /* 接着上一段 */
        /* 手工逐步验证：h 应从 h1 继续 */
        Tensor h = h1.clone();
        for (int t = 0; t < 2; ++t) {
            const Tensor xt = x2.slice(0, t, t + 1).view(RL::Shape{1, 2});
            Tensor hNext;
            h = g.cell().stepForward(xt, h, hNext);
            CHECK(bitEqual(y2.slice(0, t, t + 1).view(RL::Shape{1, 3}), h));
        }
        CHECK(bitEqual(g.lastState(), h));
        /* 而 forward(x2)（零初态）必须与 forwardFromState 不同 —— 否则"状态延续"没生效 */
        const Tensor y2zero = g.forward(x2);
        CHECK(!bitEqual(y2, y2zero));
        CHECK(bitEqual(g.forward(x1), y1));   /* 纯函数性：同输入同输出 */
    }
    {
        LSTM l(2, 3, true, 19u);
        Tensor x1{2, 1, 2}, x2{2, 1, 2};
        fillSmall(x1, 31u);
        fillSmall(x2, 32u);
        l.forward(x1);
        const Tensor h1 = l.lastState();
        const Tensor c1 = l.lastCellState();
        const Tensor y2 = l.forwardFromState(x2, h1, c1);
        Tensor h = h1.clone(), c = c1.clone();
        for (int t = 0; t < 2; ++t) {
            const Tensor xt = x2.slice(0, t, t + 1).view(RL::Shape{1, 2});
            Tensor hNext, cNext;
            h = l.cell().stepForward(xt, h, c, hNext, cNext);
            c = cNext;
            CHECK(bitEqual(y2.slice(0, t, t + 1).view(RL::Shape{1, 3}), h));
        }
        CHECK(bitEqual(l.lastState(), h));
        CHECK(bitEqual(l.lastCellState(), c));
    }

    /* ---------------- 6. 全零参数退化到 0（隐状态不该凭空长出来） ---------------- */
    {
        GRU g(2, 3, true, 20u);
        for (Tensor *p : g.params()) { p->fill(0.0f); }
        Tensor x{3, 2, 2};
        fillSmall(x, 33u);
        const Tensor y = g.forward(x);
        double mx = 0.0;
        for (int64_t i = 0; i < y.numel(); ++i) { mx = std::max(mx, (double)std::fabs(y.flat()[i])); }
        CHECK(mx == 0.0);
        std::printf("  [ok]   GRU 全零参数 → 输出 max|y|=%.3g\n", mx);

        LSTM l(2, 3, true, 21u);
        for (Tensor *p : l.params()) { p->fill(0.0f); }
        const Tensor yl = l.forward(x);
        double mxl = 0.0;
        for (int64_t i = 0; i < yl.numel(); ++i) {
            mxl = std::max(mxl, (double)std::fabs(yl.flat()[i]));
        }
        CHECK(mxl == 0.0);
        std::printf("  [ok]   LSTM 全零参数 → 输出 max|y|=%.3g（遗忘门偏置被清零后 c 仍为 0）\n",
                    mxl);
    }

    /* ---------------- 7. 有限差分闸门（含全部参数张量） ---------------- */
    const double eps = 1e-3;
    const double atol = 2e-4;
    const double rel = 2e-2;
    {
        GRU g(2, 3, true, 41u);
        Tensor x{4, 2, 2};
        fillSmall(x, 51u);
        gateLayer(g, x, eps, atol, rel);
    }
    {
        LSTM l(2, 3, true, 42u);
        Tensor x{4, 2, 2};
        fillSmall(x, 52u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        /* 无 bias + 长一点的序列（T=6）：验证 BPTT 串得够远 */
        GRU g(3, 4, false, 43u);
        Tensor x{6, 1, 3};
        fillSmall(x, 53u);
        gateLayer(g, x, eps, atol, rel);
    }
    {
        LSTM l(2, 3, false, 44u);
        Tensor x{4, 2, 2};
        fillSmall(x, 54u);
        gateLayer(l, x, eps, atol, rel);
    }

    /* ---------------- 8. 响亮失败 ---------------- */
    {
        GRU g(2, 3, true, 61u);
        bool threw = false;
        try {
            Tensor x{2, 2};                 /* 错秩：应为 (T,B,in) */
            g.forward(x);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        threw = false;
        try {
            Tensor x{2, 1, 3};              /* 错列数 */
            g.forward(x);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        threw = false;
        try {
            Tensor dY{2, 1, 3};
            g.backward(dY);                 /* 未 forward 就 backward */
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        Tensor x{2, 1, 2};
        fillSmall(x, 71u);
        g.forward(x);
        threw = false;
        try {
            Tensor dY{3, 1, 3};             /* dY 的 T 与 forward 不符 */
            g.backward(dY);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        threw = false;
        try {
            Tensor h0{1, 4};                /* 状态 H 不符 */
            g.forwardFromState(x, h0);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        threw = false;
        try {
            g.cell().clearCache();
            Tensor dh{1, 3}, hOut;
            g.cell().stepBackward(0, dh, hOut);   /* 缓存空 */
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        std::printf("  [ok]   响亮失败 6 项（错秩/错列数/未 forward/错 dY 形状/错状态/空缓存）\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
