/*
 * test_sparse_moe_main.cpp - 稀疏路由 MoE (rl/sparse_moe.hpp) 的正确性与代价
 * ============================================================================
 *
 * 为什么单独一个测试文件
 * ----------------------
 * `rl/moe.hpp` (上游 snakeAI 的) 是**稠密** MoE: forward 把全部 NumExperts 个专家
 * 都算一遍 (`if (gi > 1e-8f)` 只跳过累加)。在 d_model=1260 的象棋状态上, 16 个
 * TransformerBlock 专家 = 152 ms/前向, 直接不可用。`rl/sparse_moe.hpp` 是重写的
 * 稀疏版本: 只算门控选中的 top-k 个专家, 于是算力 ~ k×专家 而与 E 无关。
 *
 * 但"只算一部分"这件事会同时破坏两个原本显然的性质, 所以必须逐条验证:
 *
 *   1. **前向确实跳过了未选中的专家** —— 否则花了稀疏的钱, 得到稠密的结果。
 *   2. **反向的梯度仍然正确** —— 门控的雅可比、被选中专家的参数梯度、以及
 *      未被选中专家"梯度必须恰好为 0"。稀疏 MoE 的经典失败模式 (专家坍缩)
 *      就是反向把未选中专家一路压低造成的, 所以这里连符号都要查。
 *
 * 检查手段与 test_grad_main.cpp 一致: 解析梯度 (backward 填的 g.w) vs 中心差分
 *   (L(w+eps) - L(w-eps)) / (2*eps), 其中 L = Σ MSE 分量。
 *
 * 九个部分:
 *   [1] 门控与 top-k 选择本身 (手算对照)
 *   [2] 稀疏不变量: 未选中的专家改权重, 输出必须**逐位不变**
 *   [3] 与上游稠密 MOE 的等价性 (TopK==E 时前向/反向都要一致)
 *   [4] 反向 vs 有限差分: 门控 wg/bg + 被选中专家 + 未选中专家
 *   [5] 稠密对照 (TopK = E) 的有限差分
 *   [6] 负载均衡辅助损失的梯度 vs 有限差分
 *   [7] 辅助损失真的把坍缩的路由拉回来 (符号 + 多步)
 *   [8] 使用计数 (坍缩诊断) 与权重存取往返
 *   [9] 代价: 稀疏 vs 稠密, MLP 专家 vs TransformerBlock 专家
 *   [10] 上游 MOE / 专家类型 / copyTo 等既有路径不受影响
 *   [11] 实时路由探针 MoERouteProbe (界面呼吸灯): 逐次核对 + MLP 门控 + 多线程读一致性
 */
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <thread>
#include <vector>
#include <chrono>
#include "rl/tensor.hpp"
#include "rl/layer.h"
#include "rl/net.hpp"
#include "rl/loss.h"
#include "rl/moe.hpp"
#include "rl/transformer.hpp"
#include "rl/sparse_moe.hpp"

using namespace RL;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

/* L = 所有 MSE 分量之和; 它的梯度正好是 Loss::MSE::df */
static double lossOf(Net &net, const Tensor &x, const Tensor &t)
{
    Tensor &o = net.forward(x, true);
    Tensor l = Loss::MSE::f(o, t);
    double s = 0;
    for (std::size_t i = 0; i < l.numel(); i++) {
        s += (double)l[i];
    }
    return s;
}

static Tensor randTensor(std::size_t r, std::size_t c, unsigned seed, float amp = 0.5f)
{
    Tensor t(r, c);
    unsigned s = seed;
    for (std::size_t i = 0; i < t.numel(); i++) {
        s = s * 1664525u + 1013904223u;
        t[i] = (float)((double)(s >> 8) / (double)(1u << 24) * 2.0 - 1.0) * amp;
    }
    return t;
}

static bool allFinite(const Tensor &t)
{
    for (std::size_t i = 0; i < t.numel(); i++) {
        const double v = (double)t[i];
        if (!(v == v) || std::fabs(v) > 1e30) {
            return false;
        }
    }
    return true;
}

/* 元素绝对值的最大值（G42 的闸门用它做"脏块"读数：修复前会出现 1e+13 量级） */
static double maxAbs(const Tensor &t)
{
    double m = 0.0;
    for (std::size_t i = 0; i < t.numel(); i++) { m = std::max(m, std::fabs((double)t[i])); }
    return m;
}

/*
 * 中心差分核对一个参数张量。
 *
 * 两个计数分开看 (这是判断"反向漏填"还是"前向本来就没用到"的唯一办法):
 *   |num|max == 0 且 |ana|max == 0  -> 前向没用这个参数 (例如未被选中的专家), 一致
 *   |num|max != 0 而 |ana|max == 0  -> **反向没填梯度**
 * 返回 (最差相对误差, max|num|, max|ana|)。
 */
struct FdResult {
    double worst;
    double maxNum;
    double maxAna;
    std::size_t n;
};

static FdResult checkParam(Net &net, Tensor &w, Tensor &gw,
                           const Tensor &x, const Tensor &t, float eps, int stride)
{
    FdResult r;
    r.worst = 0;
    r.maxNum = 0;
    r.maxAna = 0;
    r.n = 0;
    const std::size_t n = w.numel();
    for (std::size_t i = 0; i < n; i += (std::size_t)stride) {
        const float save = w[i];
        w[i] = save + eps;
        const double lp = lossOf(net, x, t);
        w[i] = save - eps;
        const double lm = lossOf(net, x, t);
        w[i] = save;

        const double num = (lp - lm) / (2.0 * (double)eps);
        const double ana = (double)gw[i];
        r.maxNum = std::fmax(r.maxNum, std::fabs(num));
        r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
        const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
        const double rel = std::fabs(num - ana) / denom;
        if (rel > r.worst) {
            r.worst = rel;
        }
        r.n++;
    }
    return r;
}

/*
 * 只查一个张量的某一行 (按 (row, col) 索引扰动**真身**, 不拷贝)。
 * 必须直接改层里的那个张量: 如果传进来的是一份拷贝, 差分永远是 0, 测试会假装通过。
 */
static FdResult checkRow(Net &net, Tensor &w, Tensor &g, int row,
                         const Tensor &x, const Tensor &t, float eps, int stride)
{
    FdResult r;
    r.worst = 0;
    r.maxNum = 0;
    r.maxAna = 0;
    r.n = 0;
    const int cols = (int)w.shape()[1];
    for (int j = 0; j < cols; j += stride) {
        const float save = w.at(row, j);
        w.at(row, j) = save + eps;
        const double lp = lossOf(net, x, t);
        w.at(row, j) = save - eps;
        const double lm = lossOf(net, x, t);
        w.at(row, j) = save;

        const double num = (lp - lm) / (2.0 * (double)eps);
        const double ana = (double)g.at(row, j);
        r.maxNum = std::fmax(r.maxNum, std::fabs(num));
        r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
        const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
        const double rel = std::fabs(num - ana) / denom;
        if (rel > r.worst) {
            r.worst = rel;
        }
        r.n++;
    }
    return r;
}

static void report(const char *tag, const FdResult &r)
{
    const char *verdict = "";
    if (r.maxNum == 0.0 && r.maxAna == 0.0) {
        verdict = "  [前向未使用/未被选中]";
    } else if (r.maxAna == 0.0) {
        verdict = "  **[反向没填梯度]**";
    } else if (r.maxNum == 0.0) {
        verdict = "  **[数值没感觉: 梯度是假的]**";
    }
    std::printf("    %-30s n=%-5zu max_rel=%.2e  |num|max=%.3e |ana|max=%.3e%s\n",
                tag, r.n, r.worst, r.maxNum, r.maxAna, verdict);
}

/* 把一个 MlpExpert 的权重填成"条件良好"的随机值 (便于做有限差分) */
static void fillExpert(MlpExpert &ex, unsigned seed)
{
    ex.l1.w = randTensor(ex.l1.w.shape()[0], ex.l1.w.shape()[1], seed + 1);
    ex.l1.b = randTensor(ex.l1.b.shape()[0], 1, seed + 2);
    ex.l2.w = randTensor(ex.l2.w.shape()[0], ex.l2.w.shape()[1], seed + 3);
    ex.l2.b = randTensor(ex.l2.b.shape()[0], 1, seed + 4);
    ex.l3.w = randTensor(ex.l3.w.shape()[0], ex.l3.w.shape()[1], seed + 5);
    ex.l3.b = randTensor(ex.l3.b.shape()[0], 1, seed + 6);
}

/* ============================================================
 *  [1] 门控与 top-k 选择
 * ============================================================ */
static void part1()
{
    std::printf("\n[1] 门控与 top-k 选择 (手算对照)\n");
    const int D = 24;
    Net net(std::make_shared<SparseMoE<MlpExpert, 4, 2> >(D, true, 6));
    SparseMoE<MlpExpert, 4, 2> *lay = dynamic_cast<SparseMoE<MlpExpert, 4, 2>*>(net[0]);
    Tensor x = randTensor(D, 1, 777, 1.0f);

    net.forward(x, true);

    /* gate = softmax(wg·x + bg), 手算一遍 */
    double z[4];
    for (int i = 0; i < 4; i++) {
        double s = (double)lay->bg[i];
        for (int j = 0; j < D; j++) {
            s += (double)lay->wg.at(i, j) * (double)x[j];
        }
        z[i] = s;
    }
    const double zmax = std::fmax(std::fmax(z[0], z[1]), std::fmax(z[2], z[3]));
    double zs = 0;
    for (int i = 0; i < 4; i++) {
        zs += std::exp(z[i] - zmax);
    }
    double worst = 0;
    for (int i = 0; i < 4; i++) {
        const double ref = std::exp(z[i] - zmax) / zs;
        worst = std::fmax(worst, std::fabs(ref - (double)lay->gate[i]));
    }
    std::printf("    gate = ");
    for (int i = 0; i < 4; i++) {
        std::printf("%.4f ", (double)lay->gate[i]);
    }
    std::printf(" (Σ=%.5f, 与手算最大差 %.2e)\n", ::RL::linalg::sum(lay->gate), worst);
    CHECK(worst < 1e-5, "gate 与手算 softmax(wg·x+bg) 一致");
    CHECK(std::fabs(::RL::linalg::sum(lay->gate) - 1.0) < 1e-5, "gate 归一化到 1");

    /* top-2 必须正好是概率最大的两个 (按降序) */
    CHECK(lay->nSelected == 2, "topK=2 时选中 2 个专家");
    int rank[2];
    for (int k = 0; k < 2; k++) {
        int best = -1;
        for (int i = 0; i < 4; i++) {
            bool used = false;
            for (int t = 0; t < k; t++) {
                if (rank[t] == i) {
                    used = true;
                }
            }
            if (!used && (best < 0 || lay->gate[i] > lay->gate[best])) {
                best = i;
            }
        }
        rank[k] = best;
    }
    std::printf("    选中 = %d,%d; 概率最大两个 = %d,%d\n",
                lay->selected[0], lay->selected[1], rank[0], rank[1]);
    CHECK(lay->selected[0] == rank[0] && lay->selected[1] == rank[1],
          "选中的是被门控概率最大的两个专家");
    CHECK(lay->gate[rank[0]] >= lay->gate[rank[1]], "选中的两个专家之间也是降序");
    CHECK(lay->topK() == 2 && lay->expertCount() == 4, "topK()/expertCount() 报告正确");

    /* TopK == E 时应该退化成稠密 (全部选中) */
    Net dense(std::make_shared<SparseMoE<MlpExpert, 3, 3> >(D, true, 6));
    SparseMoE<MlpExpert, 3, 3> *dl = dynamic_cast<SparseMoE<MlpExpert, 3, 3>*>(dense[0]);
    dense.forward(x, true);
    CHECK(dl->nSelected == 3, "TopK==E 时 nSelected==E (稠密对照模式)");
    CHECK(dl->topK() == 3, "TopK==E 时 topK() 被夹到 E");
}

/* ============================================================
 *  [2] 稀疏不变量: 未被选中的专家完全不参与计算
 * ============================================================ */
static void part2()
{
    std::printf("\n[2] 稀疏不变量: 改未选中专家的权重, 输出必须逐位不变\n");
    const int D = 32;
    Net net(std::make_shared<SparseMoE<MlpExpert, 4, 1> >(D, true, 8));
    SparseMoE<MlpExpert, 4, 1> *lay = dynamic_cast<SparseMoE<MlpExpert, 4, 1>*>(net[0]);
    Tensor x = randTensor(D, 1, 4242, 1.0f);

    Tensor &o0 = net.forward(x, true);
    /*
       ⚠ 注释原本写的是"深拷贝", 但 v2 的拷贝构造只**共享 Storage**（陷阱 B）:
       不显式 clone 的话 `ref` 会跟着后续每一次 forward 一起变, 于是
       "改权重是否影响输出" 永远读到 0（本轮实测 `test_sparse_moe` 的那一条就栽在这里）。
    */
    Tensor ref = o0.clone();

    const int sel = lay->selected[0];
    int unsel = -1;
    for (int i = 0; i < 4; i++) {
        if (i != sel) {
            unsel = i;
            break;
        }
    }
    CHECK(unsel >= 0, "top-1 时能找到未被选中的专家");

    /* 大幅改动未选中专家的权重 (0.5 的量级, 不是 1e-6 的抖动) */
    lay->experts[unsel].l1.w[0] += 0.5f;
    lay->experts[unsel].l3.b[0] += 0.5f;
    Tensor &o1 = net.forward(x, true);
    double dU = 0;
    for (int j = 0; j < D; j++) {
        dU = std::fmax(dU, std::fabs((double)o0[j] - (double)ref[j]));
    }
    std::printf("    选中专家=%d, 被改的是专家%d: 输出最大变化 = %.3e\n", sel, unsel, dU);
    CHECK(dU == 0.0, "未选中专家的权重对输出没有任何影响 (逐位相同)");

    /* 同样的改动放到被选中的专家上, 必须改变输出 */
    lay->experts[sel].l1.w[0] += 0.5f;
    Tensor &o2 = net.forward(x, true);
    double dS = 0;
    for (int j = 0; j < D; j++) {
        dS = std::fmax(dS, std::fabs((double)o2[j] - (double)ref[j]));
    }
    std::printf("    改成选中专家%d          : 输出最大变化 = %.3e\n", sel, dS);
    CHECK(dS > 1e-6, "选中专家的权重确实影响输出");
    CHECK(allFinite(o2), "输出仍然有限");

    /* 选中集合在改动前后不变 (验证上面这件事测的是稀疏性, 不是路由漂移) */
    CHECK(lay->selected[0] == sel, "改动专家权重不改变路由 (路由只看门控)");
}

/* ============================================================
 *  [3] 与上游稠密 MOE 的等价性 (TopK == E)
 * ============================================================ */
static void part3()
{
    std::printf("\n[3] 与上游稠密 MOE<E,H> 的等价性 (TopK==E 时必须一致)\n");
    const int D = 32;
    const int E = 3;
    const int H = 4;   /* d_k = 8 */

    /*
       两边都要走 Net::forward/Net::backward。**不能**直接调 layer->backward():
       Net::backward 会先把 loss 写进最后一层的 e, 直接调的话层里的 e 还是全 0,
       于是 "两边梯度都是 0, 差值也是 0", 等价性检查会假通过。
    */
    Net netRef(MOE<E, H>::_(D, true));
    Net netMine(std::make_shared<SparseMoE<TransformerBlock<H>, E, E> >(D, true, 0));
    SparseMoE<TransformerBlock<H>, E, E> *my = dynamic_cast<SparseMoE<TransformerBlock<H>, E, E>*>(netMine[0]);
    MOE<E, H> *moe = dynamic_cast<MOE<E, H>*>(netRef[0]);

    /* 把上游 MOE 的权重搬到我的层上 (copyTo 就是干这个的) */
    my->wg = moe->wg;
    my->bg = moe->b;
    for (int i = 0; i < E; i++) {
        moe->experts[i].copyTo(&my->experts[i]);
    }

    Tensor x = randTensor(D, 1, 20240501, 1.0f);
    Tensor t = randTensor(D, 1, 99, 0.3f);

    Tensor outRef = netRef.forward(x, true);
    Tensor outMine = netMine.forward(x, true);
    double dF = 0;
    for (int j = 0; j < D; j++) {
        dF = std::fmax(dF, std::fabs((double)outRef[j] - (double)outMine[j]));
    }
    double scale = 0;
    for (int j = 0; j < D; j++) {
        scale = std::fmax(scale, std::fabs((double)outRef[j]));
    }
    std::printf("    前向: |y|~%.4f, 与 MOE<%d,%d> 的最大差 = %.3e\n", scale, E, H, dF);
    CHECK(scale > 1e-3, "上游 MOE 的输出不是恒 0 (等价性检查不是拿 0 比 0)");
    CHECK(dF < 1e-5 * std::fmax(1.0, scale), "稠密模式下前向与上游 MOE 一致");

    /* 反向的门控梯度也要一致 (这是两套实现的 softmax 雅可比路径) */
    netRef.backward(x, Loss::MSE::df(outRef, t));
    netMine.backward(x, Loss::MSE::df(outMine, t));
    double dW = 0;
    double wScale = 0;
    for (std::size_t i = 0; i < moe->g.wg.numel(); i++) {
        dW = std::fmax(dW, std::fabs((double)moe->g.wg[i] - (double)my->g_wg[i]));
        wScale = std::fmax(wScale, std::fabs((double)moe->g.wg[i]));
    }
    double dB = 0;
    for (std::size_t i = 0; i < moe->g.b.numel(); i++) {
        dB = std::fmax(dB, std::fabs((double)moe->g.b[i] - (double)my->g_bg[i]));
    }
    std::printf("    反向: |dL/dwg|~%.3e, wg 最大差 = %.3e, bg 最大差 = %.3e\n",
                wScale, dW, dB);
    CHECK(allFinite(my->g_wg), "门控梯度有限 (不是 NaN/1e28)");
    CHECK(wScale > 1e-6, "上游 MOE 的门控梯度非零 (等价性检查不是拿 0 比 0)");
    CHECK(dW < 1e-4 * std::fmax(1e-6, wScale), "稠密模式下门控 wg 梯度与上游 MOE 一致");
    CHECK(dB < 1e-4, "稠密模式下门控 bg 梯度与上游 MOE 一致");
}

/* ============================================================
 *  [4] 反向 vs 有限差分 (稀疏, E=4 top=2)
 * ============================================================ */
static void part4()
{
    std::printf("\n[4] 反向 vs 有限差分 (稀疏 MoE + MLP 专家, E=4 top=2)\n");
    const int D = 64;
    const int E = 4;
    const int TOP = 2;
    const int HID = 16;

    Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, HID));
    SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);

    /* 换成条件良好的随机权重, 否则 scaleInit 之后梯度只有 1e-5 量级, 差分会被
       浮点噪声淹没 (反正初始化的缩放不是这里要验的数学)。 */
    lay->wg = randTensor(E, D, 31337);
    lay->bg = randTensor(E, 1, 555);
    for (int i = 0; i < E; i++) {
        fillExpert(lay->experts[i], (unsigned)(1000 + 97 * i));
    }

    Tensor x = randTensor(D, 1, 24680, 1.0f);
    Tensor t = randTensor(D, 1, 13579, 0.3f);

    Tensor &o = net.forward(x, false);
    net.backward(x, Loss::MSE::df(o, t));

    /* 先把路由摊开: 未被选中的专家下标, 以及"路由不会在 eps 抖动下改变"的余量 */
    int selList[TOP];
    bool isSel[E];
    for (int i = 0; i < E; i++) {
        isSel[i] = false;
    }
    for (int s = 0; s < lay->nSelected; s++) {
        selList[s] = lay->selected[s];
        isSel[selList[s]] = true;
    }
    int unsel = -1;
    for (int i = 0; i < E; i++) {
        if (!isSel[i]) {
            unsel = i;
        }
    }
    std::printf("    选中 = %d,%d (gate:", selList[0], selList[1]);
    for (int i = 0; i < E; i++) {
        std::printf(" %.4f", (double)lay->gate[i]);
    }
    std::printf(")\n");
    CHECK(unsel >= 0, "top-2 of 4 时至少有一个专家未被选中");

    /* 路由余量: 第 2 名与第 3 名之间的差要远大于 eps, 否则差分测的就不是同一个函数 */
    double g2 = -1, g3 = -1;
    {
        std::vector<double> gv;
        for (int i = 0; i < E; i++) {
            gv.push_back((double)lay->gate[i]);
        }
        std::sort(gv.begin(), gv.end());
        g3 = gv[E - 3];
        g2 = gv[E - 2];
    }
    std::printf("    路由余量: gate 第2名 %.4f - 第3名 %.4f = %.4f\n", g2, g3, g2 - g3);
    CHECK(g2 - g3 > 1e-2, "第 2/3 名门控概率差距足够大, 差分不会跨过路由切换点");

    const float eps = 1e-3f;
    double worst = 0;
    char tag[96];

    /* --- 门控: 全部 E×D 个 wg 元素都查 (包含未被选中专家的行!) ---
       未被选中专家的门控行**有**非零梯度: 改它会让 softmax 重新分配, 从而改变
       被选中专家的概率。这是最容易写错的一环。 */
    FdResult r = checkParam(net, lay->wg, lay->g_wg, x, t, eps, 1);
    report("wg (全部 4x64)", r);
    CHECK(r.maxNum > 1e-6, "wg 的数值梯度非零 (差分真的看到了 loss 的变化)");
    CHECK(r.maxAna > 1e-6, "wg 的解析梯度非零 (反向确实填了门控梯度)");
    worst = std::fmax(worst, r.worst);

    r = checkParam(net, lay->bg, lay->g_bg, x, t, eps, 1);
    report("bg (全部 4x1)", r);
    worst = std::fmax(worst, r.worst);

    /* 单独看"未被选中专家"的那一行门控权重 */
    {
        FdResult ru = checkRow(net, lay->wg, lay->g_wg, unsel, x, t, eps, 4);
        report("wg 未选中专家的行 (抽样)", ru);
        CHECK(ru.maxAna > 1e-8, "未选中专家的门控行仍有非零解析梯度 (softmax 会重新分配)");
        CHECK(ru.maxNum > 1e-8, "未选中专家的门控行确实影响 loss (差分能看到)");
        CHECK(ru.worst < 5e-3, "未选中专家的门控行解析梯度与差分一致");
        worst = std::fmax(worst, ru.worst);
    }

    /* --- 被选中的专家: 全部参数逐元素 --- */
    for (int s = 0; s < TOP; s++) {
        MlpExpert &ex = lay->experts[selList[s]];
        std::snprintf(tag, sizeof(tag), "选中专家%d l1.w", selList[s]);
        r = checkParam(net, ex.l1.w, ex.l1.g.w, x, t, eps, 1);
        report(tag, r);
        CHECK(r.maxNum > 1e-8, "选中专家 l1.w 的数值梯度非零");
        CHECK(r.maxAna > 1e-8, "选中专家 l1.w 的解析梯度非零");
        worst = std::fmax(worst, r.worst);

        std::snprintf(tag, sizeof(tag), "选中专家%d l3.w", selList[s]);
        r = checkParam(net, ex.l3.w, ex.l3.g.w, x, t, eps, 1);
        report(tag, r);
        worst = std::fmax(worst, r.worst);

        std::snprintf(tag, sizeof(tag), "选中专家%d l2.b", selList[s]);
        r = checkParam(net, ex.l2.b, ex.l2.g.b, x, t, eps, 1);
        report(tag, r);
        worst = std::fmax(worst, r.worst);
    }

    /* --- 未被选中的专家: 解析梯度必须**恰好**是 0 (否则它会自己漂走) --- */
    {
        MlpExpert &ex = lay->experts[unsel];
        std::snprintf(tag, sizeof(tag), "未选中专家%d l1.w", unsel);
        r = checkParam(net, ex.l1.w, ex.l1.g.w, x, t, eps, 7);
        report(tag, r);
        CHECK(r.maxAna == 0.0, "未选中专家的参数梯度恰好为 0");
        CHECK(r.maxNum == 0.0, "未选中专家的参数对 loss 没有影响");
    }

    std::printf("    -> 最差相对误差 = %.3e (eps=%.0e)\n", worst, (double)eps);
    CHECK(worst < 5e-3, "稀疏 MoE 全参数解析梯度与有限差分一致 (相对误差 < 5e-3)");

    /*
       eps 扫描: 中心差分的误差有两项 —— 截断误差 ~ eps²·f'''/6 (eps 越小越好) 和
       舍入噪声 ~ loss·eps_float/(2·eps) (eps 越小越糟)。float32 下前者很快见底,
       剩下的是后者, 所以这里的期望是"eps 越小时误差变大", 而不是"越小越好"。
       实际噪声底可以估出来: loss = Σ(o-t)² 量级在 1e2~1e3, float32 的分辨率约
       loss·6e-8 ~ 1e-4, 于是 eps=1e-4 时 (L(+eps)-L(-eps))/(2eps) 的噪声就有
       1e-4/2e-4 = 0.5 的绝对误差 —— 足以解释下面看到的百分之几的相对误差。
       所以断言只放在 eps >= 1e-3 上 (那里噪声 ~1e-2 而梯度是 6.3, 约 0.2%)。
    */
    {
        std::printf("    eps 扫描 (wg 抽样)      :");
        double worstBig = 0;
        for (float e = 1e-2f; e >= 1e-4f; e *= 0.1f) {
            FdResult rr = checkParam(net, lay->wg, lay->g_wg, x, t, e, 7);
            std::printf("  eps=%.0e -> %.2e", (double)e, rr.worst);
            if (e >= 1e-3f) {
                worstBig = std::fmax(worstBig, rr.worst);
            }
        }
        std::printf("\n");
        CHECK(worstBig < 5e-3, "eps=1e-2/1e-3 时门控梯度与差分一致 (eps=1e-4 只受舍入噪声影响)");
    }
}

/* ============================================================
 *  [5] 稠密对照 (TopK = E)
 * ============================================================ */
static void part5()
{
    std::printf("\n[5] 反向 vs 有限差分 (稠密对照 TopK==E, E=3)\n");
    const int D = 48;
    const int E = 3;
    const int HID = 12;

    Net net(std::make_shared<SparseMoE<MlpExpert, E, E> >(D, true, HID));
    SparseMoE<MlpExpert, E, E> *lay = dynamic_cast<SparseMoE<MlpExpert, E, E>*>(net[0]);
    lay->wg = randTensor(E, D, 8080);
    lay->bg = randTensor(E, 1, 8181);
    for (int i = 0; i < E; i++) {
        fillExpert(lay->experts[i], (unsigned)(2000 + 31 * i));
    }

    Tensor x = randTensor(D, 1, 60606, 1.0f);
    Tensor t = randTensor(D, 1, 51515, 0.3f);
    Tensor &o = net.forward(x, false);
    net.backward(x, Loss::MSE::df(o, t));

    CHECK(lay->nSelected == E, "稠密对照模式下所有专家都被选中");

    const float eps = 1e-3f;
    FdResult r = checkParam(net, lay->wg, lay->g_wg, x, t, eps, 1);
    report("wg (全部 3x48)", r);
    double worst = r.worst;
    CHECK(r.maxNum > 1e-6 && r.maxAna > 1e-6, "稠密模式下门控梯度非零");

    r = checkParam(net, lay->experts[0].l2.w, lay->experts[0].l2.g.w, x, t, eps, 1);
    report("专家0 l2.w", r);
    worst = std::fmax(worst, r.worst);

    r = checkParam(net, lay->experts[2].l3.w, lay->experts[2].l3.g.w, x, t, eps, 1);
    report("专家2 l3.w", r);
    worst = std::fmax(worst, r.worst);

    std::printf("    -> 最差相对误差 = %.3e\n", worst);
    CHECK(worst < 5e-3, "稠密对照的解析梯度与有限差分一致");
}

/* ============================================================
 *  [6] 负载均衡辅助损失的梯度 vs 有限差分
 * ============================================================ */
static void part6()
{
    std::printf("\n[6] 负载均衡辅助损失 L_aux = coef·E·Σ f_i·P_i 的梯度\n");
    const int D = 40;
    const int E = 4;
    const int TOP = 1;
    const float coef = 0.25f;

    Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
    SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);
    lay->wg = randTensor(E, D, 3131);
    lay->bg = randTensor(E, 1, 6262);
    Tensor x = randTensor(D, 1, 909090, 1.0f);

    /* 只做一次前向 -> f_i = 1{被选中}/topK, P_i = gate_i */
    net.forward(x, true);
    const int sel = lay->selected[0];
    const double f[4] = {
        (sel == 0) ? 1.0 / (double)TOP : 0.0,
        (sel == 1) ? 1.0 / (double)TOP : 0.0,
        (sel == 2) ? 1.0 / (double)TOP : 0.0,
        (sel == 3) ? 1.0 / (double)TOP : 0.0
    };
    std::printf("    选中专家=%d; f = {%.1f, %.1f, %.1f, %.1f}\n",
                sel, f[0], f[1], f[2], f[3]);

    /* 参考函数: 直接把 L_aux 按定义算出来 (f 固定为上面的常数) */
    auto auxRef = [&](void) -> double {
        Tensor &oo = net.forward(x, true);
        (void)oo;
        double s = 0;
        for (int i = 0; i < E; i++) {
            s += f[i] * (double)lay->gate[i];
        }
        return (double)coef * (double)E * s;
    };

    lay->addAuxGradient(coef);
    CHECK(allFinite(lay->g_wg), "辅助损失的门控梯度有限");
    CHECK(allFinite(lay->g_bg), "辅助损失的偏置梯度有限");

    /* 这次 addAuxGradient 是在**没有调用主 backward** 的情况下做的, 所以 g_wg
       里只有辅助损失那一项, 可以直接和 L_aux 的中心差分对照。 */
    const float eps = 1e-3f;
    auto fdOn = [&](Tensor &w, Tensor &g, const char *tag, int rows, int cols, int stride) {
        double worst = 0, maxNum = 0, maxAna = 0;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j += stride) {
                const float save = w.at(i, j);
                w.at(i, j) = save + eps;
                const double lp = auxRef();
                w.at(i, j) = save - eps;
                const double lm = auxRef();
                w.at(i, j) = save;
                const double num = (lp - lm) / (2.0 * (double)eps);
                const double ana = (double)g.at(i, j);
                maxNum = std::fmax(maxNum, std::fabs(num));
                maxAna = std::fmax(maxAna, std::fabs(ana));
                const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
                worst = std::fmax(worst, std::fabs(num - ana) / denom);
            }
        }
        std::printf("    %-24s max_rel=%.2e  |num|max=%.3e |ana|max=%.3e\n",
                    tag, worst, maxNum, maxAna);
        return worst;
    };

    double w1 = fdOn(lay->wg, lay->g_wg, "dL_aux/dwg (全部)", E, D, 1);
    double w2 = fdOn(lay->bg, lay->g_bg, "dL_aux/dbg (全部)", E, 1, 1);
    CHECK(w1 < 5e-3, "辅助损失对 wg 的解析梯度与有限差分一致");
    CHECK(w2 < 5e-3, "辅助损失对 bg 的解析梯度与有限差分一致");

    /* 路由在扰动下没有改变 -> 上面用的 f 常数是对的 */
    CHECK(lay->selected[0] == sel, "扰动 eps 内路由没有改变 (f 是常数这件事成立)");

    /* 辅助损失不该碰专家的参数梯度 */
    {
        Net net2(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        SparseMoE<MlpExpert, E, TOP> *l2 = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net2[0]);
        net2.forward(x, true);
        double before = 0;
        for (int i = 0; i < E; i++) {
            for (std::size_t k = 0; k < l2->experts[i].l1.g.w.numel(); k++) {
                before += std::fabs((double)l2->experts[i].l1.g.w[k]);
            }
        }
        l2->addAuxGradient(coef);
        double after = 0;
        for (int i = 0; i < E; i++) {
            for (std::size_t k = 0; k < l2->experts[i].l1.g.w.numel(); k++) {
                after += std::fabs((double)l2->experts[i].l1.g.w[k]);
            }
        }
        CHECK(before == after, "辅助损失只写门控参数, 不碰专家参数梯度");
    }

    /*
       n > 1 (真正的 mini-batch): 这里**不**做有限差分核对。
       实现用的是"平均场"近似 —— 用批均值的 P̄ 和 x̄ 代替逐样本的 (P_b, x_b),
       所以它与 L = coef·E·Σ f_i·P̄_i 的精确导数只在批内门控分布接近时才相等
       (见 sparse_moe.hpp 里 addAuxGradient 的注释)。这里只查两件不会含糊的事:
       梯度有限, 而且纠偏方向仍然正确。
    */
    {
        Net net3(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        SparseMoE<MlpExpert, E, TOP> *l3 = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net3[0]);
        for (int j = 0; j < D; j++) {
            l3->wg.at(0, j) = 0.0f;
            l3->wg.at(1, j) = 0.0f;
            l3->wg.at(2, j) = 0.0f;
            l3->wg.at(3, j) = 0.0f;
        }
        l3->bg[0] = 3.0f;
        l3->bg[1] = 0.0f;
        l3->bg[2] = 0.0f;
        l3->bg[3] = 0.0f;
        for (int b = 0; b < 5; b++) {
            Tensor xb = randTensor(D, 1, (unsigned)(500 + 13 * b), 1.0f);
            net3.forward(xb, true);
        }
        l3->addAuxGradient(coef);
        std::printf("    n=5 的批: dz = {%.4e, %.4e, %.4e, %.4e}\n",
                    (double)l3->g_bg[0], (double)l3->g_bg[1],
                    (double)l3->g_bg[2], (double)l3->g_bg[3]);
        CHECK(allFinite(l3->g_wg) && allFinite(l3->g_bg), "批模式 (n=5) 的辅助梯度有限");
        CHECK((double)l3->g_bg[0] > 0 && (double)l3->g_bg[1] < 0,
              "批模式下纠偏方向不变 (被喂爆的压下去, 饿着的抬起来)");
    }
}

/* ============================================================
 *  [7] 辅助损失真的把坍缩的路由拉回来
 * ============================================================ */
static void part7()
{
    std::printf("\n[7] 专家坍缩与辅助损失的纠偏方向\n");
    const int D = 40;
    const int E = 4;
    const int TOP = 1;
    const float coef = 0.1f;

    Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
    SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);

    /* 人为把路由压到专家 0: 它的 logit 给 +3, 其它给 0 */
    for (int j = 0; j < D; j++) {
        lay->wg.at(0, j) = 0.0f;
        lay->wg.at(1, j) = 0.0f;
        lay->wg.at(2, j) = 0.0f;
        lay->wg.at(3, j) = 0.0f;
    }
    lay->bg[0] = 3.0f;
    lay->bg[1] = 0.0f;
    lay->bg[2] = 0.0f;
    lay->bg[3] = 0.0f;

    Tensor x = randTensor(D, 1, 112233, 1.0f);
    net.forward(x, true);
    const double gBefore[4] = { (double)lay->gate[0], (double)lay->gate[1],
                                (double)lay->gate[2], (double)lay->gate[3] };
    std::printf("    初始 gate = {%.4f, %.4f, %.4f, %.4f}\n",
                gBefore[0], gBefore[1], gBefore[2], gBefore[3]);
    CHECK(gBefore[0] > 0.85, "构造出了一条坍缩到专家0的路由");

    /* 坍缩时: 被喂爆的专家 logit 要被压下去, 饿着的专家要被抬起来 */
    net.forward(x, true);
    lay->addAuxGradient(coef);
    std::printf("    dz = {%.4e, %.4e, %.4e, %.4e}  (被喂爆的应为正, 饿着的应为负)\n",
                (double)lay->g_bg[0], (double)lay->g_bg[1],
                (double)lay->g_bg[2], (double)lay->g_bg[3]);
    CHECK((double)lay->g_bg[0] > 0, "辅助损失把被喂爆的专家的 logit 梯度推成正 (RMSProp 下降)");
    CHECK((double)lay->g_bg[1] < 0, "辅助损失把饿着的专家的 logit 梯度推成负 (概率会被抬起来)");

    /* 多步之后路由必须比原来均匀 (这里只看辅助损失的作用, 不给专家真梯度) */
    for (int it = 0; it < 40; it++) {
        net.forward(x, true);
        lay->addAuxGradient(coef);
        lay->RMSProp(0.05f, 0.9f, 0.0f, true);
    }
    net.forward(x, true);
    const double gAfter[4] = { (double)lay->gate[0], (double)lay->gate[1],
                               (double)lay->gate[2], (double)lay->gate[3] };
    auto entropy = [](const double *g) {
        double h = 0;
        for (int i = 0; i < 4; i++) {
            if (g[i] > 1e-12) {
                h -= g[i] * std::log(g[i]);
            }
        }
        return h;
    };
    const double h0 = entropy(gBefore);
    const double h1 = entropy(gAfter);
    std::printf("    40 步之后 gate = {%.4f, %.4f, %.4f, %.4f}, 熵 %.4f -> %.4f (均匀=%.4f)\n",
                gAfter[0], gAfter[1], gAfter[2], gAfter[3], h0, h1, std::log(4.0));
    CHECK(gAfter[0] < gBefore[0], "被喂爆的专家概率下降");
    CHECK(h1 > h0, "路由的熵上升 (朝着负载均衡走)");
    CHECK(allFinite(lay->wg) && allFinite(lay->bg), "辅助损失更新后参数仍然有限 (没有数值爆炸)");
}

/* ============================================================
 *  [8] 使用计数 (坍缩诊断) 与权重存取往返
 * ============================================================ */
static void part8()
{
    std::printf("\n[8] 使用计数 (坍缩诊断) 与权重存取往返\n");
    const int D = 32;
    const int E = 4;
    const int TOP = 2;

    Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
    SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);
    ISparseMoE *iface = lay;

    Tensor x = randTensor(D, 1, 7, 1.0f);
    const int N = 25;
    for (int i = 0; i < N; i++) {
        net.forward(x, true);
    }
    std::vector<long long> usage;
    iface->usageSnapshot(usage);
    long long total = 0;
    std::printf("    %d 次 top-2 前向的使用计数 = {", N);
    for (int i = 0; i < E; i++) {
        total += usage[(std::size_t)i];
        std::printf("%lld%s", usage[(std::size_t)i], (i + 1 < E) ? ", " : "}\n");
    }
    CHECK(usage.size() == (std::size_t)E, "usageSnapshot 返回 E 个计数");
    CHECK(total == (long long)N * TOP, "使用计数总和 = 前向次数 × topK (= 工作量守恒)");

    iface->resetUsage();
    iface->usageSnapshot(usage);
    long long total2 = 0;
    for (int i = 0; i < E; i++) {
        total2 += usage[(std::size_t)i];
    }
    CHECK(total2 == 0, "resetUsage 把计数清零");

    /* 权重往返: 门控 + 每个专家 */
    const std::string path = "test_sparse_moe_weights.txt";
    CHECK(net.save(path) == 0, "save 成功");

    Net net2(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
    Tensor before = net.forward(x, true);
    CHECK(net2.load(path) == 0, "load 成功");
    Tensor after = net2.forward(x, true);
    double d = 0;
    for (int j = 0; j < D; j++) {
        d = std::fmax(d, std::fabs((double)before[j] - (double)after[j]));
    }
    std::printf("    存取往返: 两次输出最大差 = %.3e\n", d);
    CHECK(d < 1e-6, "save/load 之后前向输出一致 (门控与所有专家都存下来了)");

    /* 载入之后路由也要能正常工作 */
    SparseMoE<MlpExpert, E, TOP> *l2 = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net2[0]);
    CHECK(l2->nSelected == TOP, "载入后的层仍然正常做 top-k 路由");
    CHECK(allFinite(l2->wg) && allFinite(l2->bg), "载入后的门控参数有限 (不是空张量)");
    std::remove(path.c_str());

    /*
       TransformerBlock 专家的序列化也要往返一遍。
       分层的 write/read **顺序**只要有一处不一致, 载入出来的就是另一个网络, 而且是
       静默的 —— 这类错误只能靠"存了再读、比对输出"发现。这里用小 d_model (32) 做,
       因为 1260 维上的 TB 专家有 28.7 M 参数, 而权重是十进制文本, 存一次就是几百 MB。
    */
    {
        const int D2 = 32;
        const std::string path2 = "test_sparse_moe_weights_tb.txt";
        Net tb1(std::make_shared<SparseMoE<TransformerBlock<4, 16>, 2, 1> >(D2, true, 0));
        Tensor x2 = randTensor(D2, 1, 191, 1.0f);
        Tensor before2 = tb1.forward(x2, true);
        CHECK(tb1.save(path2) == 0, "TransformerBlock 专家版本 save 成功");

        Net tb2(std::make_shared<SparseMoE<TransformerBlock<4, 16>, 2, 1> >(D2, true, 0));
        CHECK(tb2.load(path2) == 0, "TransformerBlock 专家版本 load 成功");
        Tensor after2 = tb2.forward(x2, true);
        double d2 = 0;
        for (int j = 0; j < D2; j++) {
            d2 = std::fmax(d2, std::fabs((double)before2[j] - (double)after2[j]));
        }
        SparseMoE<TransformerBlock<4, 16>, 2, 1> *lt1 =
            dynamic_cast<SparseMoE<TransformerBlock<4, 16>, 2, 1>*>(tb1[0]);
        SparseMoE<TransformerBlock<4, 16>, 2, 1> *lt2 =
            dynamic_cast<SparseMoE<TransformerBlock<4, 16>, 2, 1>*>(tb2[0]);
        double dg = 0;
        for (std::size_t i = 0; i < lt1->wg.numel(); i++) {
            dg = std::fmax(dg, std::fabs((double)lt1->wg[i] - (double)lt2->wg[i]));
        }
        std::printf("    TB 专家往返: 输出最大差 = %.3e, 门控 wg 最大差 = %.3e\n", d2, dg);
        CHECK(d2 < 1e-6, "TB 专家版本存取往返后前向输出一致 (读写顺序正确)");
        CHECK(dg < 1e-6, "TB 专家版本的门控权重也往返一致");
        std::remove(path2.c_str());
    }

    /* 初始化缩放: 1260 维输入下 U(-1,1) 会把 Tanh 顶到饱和, 所以必须有这一步 */
    {
        SparseMoE<MlpExpert, 2, 1> raw(1260, true, 64);
        double m = 0;
        for (std::size_t i = 0; i < raw.experts[0].l1.w.numel(); i++) {
            m = std::fmax(m, std::fabs((double)raw.experts[0].l1.w[i]));
        }
        std::printf("    scaleInit 之后 |w|max = %.4f (未缩放应是 ~1.0, 1/sqrt(1260)=%.4f)\n",
                    m, 1.0 / std::sqrt(1260.0));
        CHECK(m < 0.2, "专家权重被 1/sqrt(fan_in) 缩放了 (不会一上来就把 Tanh 顶饱和)");
        CHECK(m > 1e-3, "缩放之后权重没有被清零");
    }
}

/* ============================================================
 *  [9] 代价: 稀疏 vs 稠密, MLP 专家 vs TransformerBlock 专家
 * ============================================================ */
static double timeForward(Net &net, const Tensor &x, int n)
{
    net.forward(x, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++) {
        net.forward(x, true);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ns =
        (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    return ns / 1e6 / (double)n;
}

static void part9()
{
    std::printf("\n[9] 代价: 稀疏 vs 稠密, MLP 专家 vs TransformerBlock 专家\n");
    const int D = 1260;
    Tensor x = randTensor(D, 1, 31415, 0.2f);

    Net mlpSparse(std::make_shared<SparseMoE<MlpExpert, 8, 2> >(D, true, 64));
    const double msA = timeForward(mlpSparse, x, 300);

    Net tbSparse(std::make_shared<SparseMoE<TransformerBlock<15, 315>, 4, 1> >(D, true, 0));
    const double msB = timeForward(tbSparse, x, 10);

    Net tbDense(std::make_shared<SparseMoE<TransformerBlock<15, 315>, 4, 4> >(D, true, 0));
    const double msC = timeForward(tbDense, x, 10);

    std::printf("    稀疏 MoE + MLP 专家 (E=8, top-2, h=64) : %8.4f ms/前向\n", msA);
    std::printf("    稀疏 MoE + TB 专家  (E=4, top-1)       : %8.4f ms/前向\n", msB);
    std::printf("    稠密 MoE + TB 专家  (E=4, 全算)        : %8.4f ms/前向 (稀疏快 %.1fx)\n",
                msC, msC / msB);

    CHECK(msA > 0 && msB > 0 && msC > 0, "三种骨干的耗时都量到了");
    /*
       稀疏的卖点必须真的兑现: 只算 1/4 的专家要显著快于全算。
       留的余量很宽 (只要快 2 倍以上) —— 这里防的是"稀疏退化成稠密"这种回归。
    */
    CHECK(msB * 2.0 < msC, "top-1 的 TB 专家确实显著快于全算 4 个 (稀疏没退化成稠密)");

    /*
       每步走子的预算 (256 次模拟 × 3 个网络) —— 说明为什么 TB 专家只能当
       "低模拟次数"的变体, 而 MLP 专家才是能用在实际对局里的那个。
    */
    std::printf("    每步走子预算 (256 次模拟 × 3 个网络):\n");
    std::printf("      MLP 专家骨干        : %7.1f ms\n", msA * 256 * 3);
    std::printf("      TB 专家骨干 (top-1) : %7.1f ms (只能配很小的模拟次数)\n", msB * 256 * 3);
    std::printf("      TB 专家骨干 (全算)  : %7.1f ms (实际不可用)\n", msC * 256 * 3);
}

/* ============================================================
 *  [10] MOE 的专家模板参数 (2026-09 扩展)
 *
 *  原来 `MOE<NumExperts, NumHeads>` 把专家写死成 `TransformerBlock<NumHeads>`:
 *  想用一种更便宜/更贵的专家就得复制一份这个类。现在专家是模板参数, 走的是
 *  `sparse_moe.hpp` 从第一天就在用的那套机制 (`rl/expert.hpp` 的
 *  ExpertFactory + scaleExpertInit), 所以两种 MoE 能用的专家类型完全一致。
 *
 *  这一节盯三件事:
 *    * 老写法 `MOE<3,4>` **类型与行为都没变** (默认专家仍是 TransformerBlock<4>);
 *    * 换专家之后梯度和以前一样对 (有限差分), 输入梯度的两条累加通路都在;
 *    * `paramCount()` 真的把专家数进去了 (以前 MOE 没实现它, 恒返回 0,
 *      于是 `Net::paramCount()` 对 MOE 主干报 0)。
 * ============================================================ */
static void part10()
{
    std::printf("\n[10] MOE 的专家模板参数: 默认 TB 保兼容 / MlpExpert / Layer<Fn>\n");
    const int D = 24;
    const float eps = 1e-3f;
    Tensor x = randTensor(D, 1, 2468, 1.0f);
    Tensor t = randTensor(D, 1, 1357, 0.3f);

    /* 输入梯度: 扰动 x, 与 Net::inputGrad 比 */
    auto checkInput = [&](Net &net, const Tensor &tt) {
        FdResult r;
        r.worst = 0; r.maxNum = 0; r.maxAna = 0; r.n = 0;
        for (std::size_t j = 0; j < x.numel(); j++) {
            const float save = x[j];
            x[j] = save + eps;
            const double lp = lossOf(net, x, tt);
            x[j] = save - eps;
            const double lm = lossOf(net, x, tt);
            x[j] = save;
            const double num = (lp - lm) / (2.0 * (double)eps);
            const double ana = (double)net.inputGrad[j];
            r.maxNum = std::fmax(r.maxNum, std::fabs(num));
            r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
            const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
            r.worst = std::fmax(r.worst, std::fabs(num - ana) / denom);
            r.n++;
        }
        return r;
    };

    /* (a) 老写法: 类型没变, 行为没变 */
    {
        Net net(MOE<3, 4>::_(D, true));
        auto m = dynamic_cast<MOE<3, 4>*>(net[0]);
        CHECK(m != nullptr, "MOE<3,4> 这个类型仍然存在 (老写法不受影响)");
        Tensor &o = net.forward(x, true);
        CHECK((int)o.numel() == D, "MOE<3,4> 输出宽度 = d_model");
        net.backward(x, Loss::MSE::df(o, t));
        CHECK(allFinite(m->g.wg), "MOE<3,4> 门控梯度有限");
        const long long p = net.paramCount();
        const long long gate = (long long)m->wg.numel() + (long long)m->b.numel();
        std::printf("    MOE<3,4> 参数 = %lld (门控 %lld + 专家 %lld)\n", p, gate, p - gate);
        CHECK(p > gate * 10, "paramCount 把专家数进去了 (以前 MOE 没实现, 恒返回 0)");
        CHECK(m->paramCount() == p, "MOE::paramCount 与 Net::paramCount 一致");
    }

    /* (b) MlpExpert 专家 + 有限差分 */
    {
        Net net(MOE<3, 4, MlpExpert>::_(D, true, 8));
        auto m = dynamic_cast<MOE<3, 4, MlpExpert>*>(net[0]);
        CHECK(m != nullptr, "MOE<3,4,MlpExpert> 能构造 (专家类型是模板参数)");
        Tensor &o = net.forward(x, true);
        net.backward(x, Loss::MSE::df(o, t));
        report("MOE+MLP: wg", checkParam(net, m->wg, m->g.wg, x, t, eps, 3));
        report("MOE+MLP: expert1.l2.w",
               checkParam(net, m->experts[1].l2.w, m->experts[1].l2.g.w, x, t, eps, 7));
        report("MOE+MLP: dL/dx", checkInput(net, t));
        std::printf("    MOE<3,4,MlpExpert> 参数 = %lld\n", net.paramCount());
    }

    /* (c) Layer<Fn> 专家 (最便宜的一档) */
    {
        Net net(MOE<4, 4, Layer<Gelu> >::_(D, true));
        auto m = dynamic_cast<MOE<4, 4, Layer<Gelu> >*>(net[0]);
        CHECK(m != nullptr, "MOE<4,4,Layer<Gelu>> 能构造");
        Tensor &o = net.forward(x, true);
        net.backward(x, Loss::MSE::df(o, t));
        CHECK(allFinite(o) && allFinite(m->g.wg), "Layer<Gelu> 专家: 前向与门控梯度有限");
        report("MOE+Gelu: expert2.w",
               checkParam(net, m->experts[2].w, m->experts[2].g.w, x, t, eps, 5));
        std::printf("    MOE<4,4,Layer<Gelu>> 参数 = %lld (同规模 TB 专家是 %lld 量级)\n",
                    net.paramCount(), MOE<4, 4>::_(D, false)->paramCount());
    }

    /* (d) scaleExperts: 初始化缩放 (默认关, 开了之后量级必须真的变小) */
    {
        auto plain = MOE<2, 4>::_(D, false);
        auto scaled = MOE<2, 4>::_(D, false, 0, true);
        double mp = 0, ms = 0;
        for (std::size_t i = 0; i < plain->experts[0].ffn_up.w.numel(); i++) {
            mp = std::fmax(mp, std::fabs((double)plain->experts[0].ffn_up.w[i]));
            ms = std::fmax(ms, std::fabs((double)scaled->experts[0].ffn_up.w[i]));
        }
        std::printf("    scaleExperts: |ffn_up.w|max %.4f -> %.4f (fan_in=%d, 期望 ~%.3f 倍)\n",
                    mp, ms, D, 1.0/std::sqrt((double)D));
        CHECK(mp > 0.0 && ms > 0.0, "两种初始化都不是全 0");
        CHECK(ms < 0.5 * mp, "scaleExperts=true 把专家权重按 fan-in 缩小了");
        CHECK(plain->paramCount() == scaled->paramCount(), "缩放不改参数量 (只是量级)");
    }

    /*
        (e) copyTo / softUpdateTo 必须把**专家权重**也带过去

        这一条是 2026-09 修完 MlpExpert 的 copyTo/softUpdateTo 之后补的回归。
        原来 MlpExpert **没有实现这两个虚函数**, 而 `iLayer` 的默认实现是空的,
        于是 `SparseMoE::copyTo` 里那句 `experts[i].copyTo(&p->experts[i])` 是个
        **静默空操作**: 门控和应用层照常复制, 专家的权重一个都没过去。后果是
        "目标网络的专家永远停在各自那份随机初始化上、也不随训练演进" ——
        不报错, 只是训练效果变差 (SACAZ 的稀疏 MoE 主干就走这条路)。
        改权重前后差 1.57 -> 0 才是对的; 断言写成"必须真的变过去"而不是
        "没崩", 就是为了挡住这种空实现。
    */
    {
        auto src = SparseMoE<MlpExpert, 3, 2>(D, true, 8);
        auto dst = SparseMoE<MlpExpert, 3, 2>(D, true, 8);
        /* 让源和目标明显不同 */
        for (std::size_t k = 0; k < src.experts[0].l1.w.numel(); k++) {
            src.experts[0].l1.w[k] += 0.5f;
        }
        for (std::size_t k = 0; k < src.experts[1].l3.b.numel(); k++) {
            src.experts[1].l3.b[k] += 0.25f;
        }
        double before = 0;
        for (std::size_t k = 0; k < src.experts[0].l1.w.numel(); k++) {
            before = std::fmax(before, std::fabs((double)src.experts[0].l1.w[k]
                                                 - (double)dst.experts[0].l1.w[k]));
        }
        src.copyTo(&dst);
        double after = 0;
        for (std::size_t k = 0; k < src.experts[0].l1.w.numel(); k++) {
            after = std::fmax(after, std::fabs((double)src.experts[0].l1.w[k]
                                               - (double)dst.experts[0].l1.w[k]));
        }
        std::printf("    copyTo: 专家权重差 %.4f -> %.4f\n", before, after);
        CHECK(before > 1e-3, "复制前两边确实不同 (不是拿 0 比 0)");
        CHECK(after == 0.0, "SparseMoE::copyTo 把专家权重也复制过去了");

        /* softUpdateTo: 目标是 0, 软更新之后必须非 0 (源的一半) */
        SparseMoE<MlpExpert, 3, 2> zero(D, true, 8);
        for (int i = 0; i < 3; i++) {
            zero.experts[i].l1.w.fill(0.0f);
            zero.experts[i].l2.w.fill(0.0f);
            zero.experts[i].l3.w.fill(0.0f);
        }
        src.softUpdateTo(&zero, 0.5f);
        double m = 0, d = 0;
        for (std::size_t k = 0; k < zero.experts[0].l1.w.numel(); k++) {
            m = std::fmax(m, std::fabs((double)zero.experts[0].l1.w[k]));
            d = std::fmax(d, std::fabs((double)zero.experts[0].l1.w[k]
                                       - 0.5*(double)src.experts[0].l1.w[k]));
        }
        std::printf("    softUpdateTo(0.5): 目标 |w|max = %.4f (应为源的一半), 最大偏差 %.2e\n", m, d);
        CHECK(m > 1e-6, "softUpdateTo 真的动了专家权重 (空实现时这里恒为 0)");
        CHECK(d < 1e-6, "softUpdateTo 的结果 = 0.5×源 (lerp 语义)");
    }
}

/* ============================================================
 *  [6b] 回归闸门 (台账 G42): `xSum` 的**首次分配**必须清零
 * ============================================================
 *  症状（2026-12 实测）：`test_sparse_moe` 大约 1/6 概率在 [6] 节失败，失败读数是
 *    `dL_aux/dwg |ana|max = 1.73e+13 / 1.06e+28`（有限但离谱），紧接着再跑一次又回到
 *    2.00e-01 —— 典型的**未初始化读**。
 *  根因：v1 的 `Tensor(rows, cols)` 是零填充，v2 的 `Tensor(shape)` 只分配不填充
 *    （迁移陷阱 A / G13）。`SparseMoE` 的 `xSum = Tensor(d_model, 1)` 没清零，而 forward
 *    里是 `xSum[j] += x[j]` ⇒ 本批第一个样本加到一块未初始化的堆内存上，
 *    `addAuxGradient` 的 `xBar = xSum/n` 就把垃圾带进了 `g_wg`。
 *  复现装置：造几块与 `xSum` 同尺寸的 Tensor 写成 1e30 再释放，随后立刻构造 SparseMoE ——
 *    下一次同尺寸分配极可能拿到那块脏内存（与 `test_rlcore_tokenmoe` 的 [4b] 同一手法）。
 *  判据：aux 梯度与"按定义算的 L_aux 的中心差分"一致（相对误差 < 1e-3），且梯度有限。
 *    修复前：只要一个实例的 xSum 拿到脏块，读数就是 1e+13 量级 ⇒ 立刻 FAIL；
 *    修复后：6 个实例全部落在 1e-5 量级。
 */
static void part6b()
{
    std::printf("\n[6b] 回归闸门 G42: xSum 首次分配清零 (撒脏块 + 有限差分)\n");
    const int D = 40, E = 4, TOP = 1;
    const float coef = 0.25f;
    double worstRatio = 0.0;
    double worstAna = 0.0;
    bool finiteOk = true;
    int wi = -1, wj = -1;
    double wNum = 0.0, wGot = 0.0;

    for (int trial = 0; trial < 6; ++trial) {
        /* 撒脏: 8 块与 xSum 同尺寸的内存 */
        for (int i = 0; i < 8; ++i) {
            Tensor poison(D, 1);
            poison.fill(1e30f * (float)(i + 1));
        }
        Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);
        lay->wg = randTensor(E, D, 3131u + (unsigned)trial);
        lay->bg = randTensor(E, 1, 6262u + (unsigned)trial);
        Tensor x = randTensor(D, 1, 909090u + (unsigned)trial, 1.0f);

        net.forward(x, true);
        lay->addAuxGradient(coef);
        finiteOk = finiteOk && allFinite(lay->g_wg) && allFinite(lay->g_bg);
        worstAna = std::max(worstAna, maxAbs(lay->g_wg));

        /* 参考: 单样本一次前向 ⇒ f_i = 1{被选中}/TOP；
           L_aux(coef) = coef·E·Σ_i f_i·gate_i = coef·E·gate[sel]/TOP */
        auto lossAt = [&](void) -> double {
            Tensor &oo = net.forward(x, true);
            (void)oo;
            return (double)coef * (double)E * ((double)lay->gate[lay->selected[0]] / (double)TOP);
        };
        const double eps = 1e-2;
        for (int i = 0; i < E; ++i) {
            for (int j = 0; j < D; ++j) {
                const float orig = lay->wg[i * D + j];
                const int sel0 = lay->selected[0];
                lay->wg[i * D + j] = orig + (float)eps;
                const int selPlus = lay->selected[0];
                const double lp = lossAt();
                const int selPlus2 = lay->selected[0];
                lay->wg[i * D + j] = orig - (float)eps;
                const double lm = lossAt();
                const int selMinus = lay->selected[0];
                lay->wg[i * D + j] = orig;
                /* 扰动把 top-1 的选择翻掉了 ⇒ 不可微，这个样本不算数 */
                if (sel0 != selPlus || sel0 != selPlus2 || sel0 != selMinus) { continue; }
                const double num = (lp - lm) / (2.0 * eps);
                const double got = (double)lay->g_wg[i * D + j];
                /* 判据 atol 1e-3 + rtol 1e-2：float32 上的中心差分在 eps=1e-2 时噪声就在
                   1e-5 量级（|wg|≈0.5、float 舍入 6e-8 ÷ 2eps），而本闸门要抓的是
                   **1e+13 量级的未初始化垃圾** —— 两个数量级的判别力足够了（另有显式的
                   "|g|max < 1e3" 断言）。 */
                const double den = std::max(std::fabs(num), std::fabs(got));
                const double ratio = std::fabs(num - got) / (1e-3 + 1e-2 * den);
                if (ratio > worstRatio) {
                    worstRatio = ratio;
                    wi = i;
                    wj = j;
                    wNum = num;
                    wGot = got;
                }
            }
        }
    }
    std::printf("    6 个实例: aux 梯度 |g|max = %.4g (修复前会出现 1e+13 量级),"
                " 与差分的最坏判据比 = %.2f (判据 atol 1e-3 + rtol 1e-2, eps=1e-2)\n", worstAna,
                worstRatio);
    std::printf("    最坏点 g_wg[%d][%d]: 差分=%.9g 解析=%.9g\n", wi, wj, wNum, wGot);
    CHECK(finiteOk, "aux 梯度有限");
    CHECK(worstAna < 1e3, "G42: aux 梯度没有 1e+13 量级的堆垃圾（|g|max < 1e3）");
    CHECK(worstRatio <= 1.0, "G42: xSum 清零后 aux 梯度与差分一致（撒脏块也成立）");
}

/* ============================================================
 *  [11] 实时路由探针 MoERouteProbe (界面"哪个专家在工作"的呼吸灯)
 * ============================================================
 *  这个读数的**唯一**用途是显示, 所以它坏了不会有任何功能症状 —— 只会让界面安静地
 *  骗人 ("专家 3 在干活" 而其实是专家 1)。因此这里要钉三件事:
 *
 *   (a) **逐次核对**: 每次 forward 之后探针报的 (下标, 门控概率) 必须与层自己
 *       `selected[]` / `gate[]` 里那一份**逐位相同** —— 拿层的内部状态当真值, 而不是
 *       拿"探针自己说它对"当真值;
 *   (b) **两条门控路径都发**: 线性门控与 MLP 门控 (三个指标都来自同一段代码, 但
 *       MLP 那一支的 `gate` 是另一条写入路径, 漏发的话只有它会静默不亮);
 *   (c) **多线程读不许读到半条路由**: 界面在**搜索线程还在前向**的时候读 (这正是
 *       这个探针存在的理由), 所以另起一个线程猛转发, 主线程猛读 —— 每一条快照都必须
 *       自洽 (picked == topK、下标在 [0,E)、权重在 (0,1]、序号单调不减)。
 *       这一条测的是 seqlock: 少了它, 界面偶尔会把两个专家的下标与权重配错。
 *
 *  另外还要测"热度"的两条语义: 只给被选中的专家加热、以及**按时间衰减**
 *  (后者是"停止思考之后灯自己灭"的全部依据, 用真的 sleep 来测)。
 * ============================================================ */
static void part11()
{
    std::printf("\n[11] 实时路由探针 (界面呼吸灯的数据源)\n");
    const int D = 32;
    const int E = 4;
    const int TOP = 2;

    /* ---- 路由正确性: 线性门控 ---- */
    {
        Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);
        ISparseMoE *iface = lay;
        const MoERouteProbe *probe = iface->routeProbe();
        CHECK(probe != nullptr, "稀疏 MoE 提供实时探针 (routeProbe() 非空)");
        if (probe == nullptr) {
            return;
        }

        MoERouteProbe::Snapshot s;
        CHECK(!probe->read(s), "还没前向 -> 读不到快照 (界面据此不画灯, 而不是画一排 0)");
        MoERouteProbe::Heat h0;
        probe->readHeat(h0);
        CHECK(!h0.ok && h0.experts == E, "没前向时热度为空, 但专家数是已知的");

        Tensor x = randTensor(D, 1, 11, 1.0f);
        const int N = 12;
        int mismatches = 0;
        int serialBad = 0;
        unsigned prev = 0;
        for (int i = 0; i < N; i++) {
            net.forward(x, true);
            if (!probe->read(s)) {
                ++mismatches;
                continue;
            }
            if (s.serial != prev + 1u) {
                ++serialBad;
            }
            prev = s.serial;
            if (s.experts != E || s.picked != TOP || s.dense) {
                ++mismatches;
                continue;
            }
            for (int k = 0; k < TOP; k++) {
                const int idx = s.idx[k];
                if (idx != lay->selected[k]) {
                    ++mismatches;
                    continue;
                }
                /* 门控概率逐位比: 探针必须发**输出加权用的那个** gate[i] */
                if (s.w[k] != (float)lay->gate[(std::size_t)idx]) {
                    ++mismatches;
                }
            }
        }
        std::printf("    %d 次前向: 路由不一致 %d 次, 序号不连续 %d 次 (序号=%u)\n",
                    N, mismatches, serialBad, s.serial);
        CHECK(mismatches == 0, "探针报的路由与层实际选中的逐位一致 (逐次核对 12 次)");
        CHECK(serialBad == 0, "前向序号每次 +1 (界面据此判断读数是不是新的)");
        CHECK(s.serial == (unsigned)N, "前向 N 次 -> 序号 == N");

        /* ---- 热度: 只给被选中的专家加热 ---- */
        std::vector<long long> usage;
        iface->usageSnapshot(usage);
        MoERouteProbe::Heat h;
        probe->readHeat(h);
        int heatMismatch = 0;
        for (int i = 0; i < E; i++) {
            const bool used = usage[(std::size_t)i] > 0;
            const bool hot = h.v[i] > 0.0f;
            if (used != hot) {
                ++heatMismatch;
            }
        }
        CHECK(h.ok && h.total > 0.0f, "有前向 -> 热度非零 (灯会亮)");
        CHECK(heatMismatch == 0, "热度的非零集合 == 被选中过的专家集合 (12 次前向, 衰减可忽略)");
        {
            /* 最热的那个必须就是被选中最多的那个 (同份额按下标取小, 与实现同一约定) */
            int hotMax = 0;
            long long useMax = -1;
            for (int i = 0; i < E; i++) {
                if (h.v[i] > h.v[hotMax]) {
                    hotMax = i;
                }
                if (usage[(std::size_t)i] > useMax) {
                    useMax = usage[(std::size_t)i];
                }
            }
            CHECK(usage[(std::size_t)hotMax] == useMax,
                  "最热的专家 == 被选中次数最多的专家 (呼吸灯的排序口径)");
        }

        /* ---- 按时间衰减: 这是"停止思考之后灯自己灭"的依据 ---- */
        const float before = h.total;
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        MoERouteProbe::Heat h2;
        probe->readHeat(h2);
        std::printf("    静置 400 ms: 热度 %.1f -> %.1f (τ=1s, 理论 ×0.67)\n",
                    (double)before, (double)h2.total);
        CHECK(h2.total > 0.0f && h2.total < before * 0.85f,
              "静置 400 ms 后热度按时间衰减 (τ=1 s; 不衰减的话灯会永远停在最后一次)");
        CHECK(h2.ageSec > 0.3 && h2.ageSec < 5.0, "ageSec 报出了'距上一次前向多久'");

        /* ---- clear() 是真复位。探针本身是只读的, 复位要拿层里那个非 const 对象
           (界面上的"清零"走的也是层这一侧, 见 resetMoeUsage 的说明) ---- */
        lay->liveProbe.clear();
        MoERouteProbe::Heat h3;
        probe->readHeat(h3);
        CHECK(!probe->read(s) && !h3.ok, "clear() 之后快照与热度都回到'没有前向'");
    }

    /* ---- MLP 门控那一支也要发 (另一条 gate 写入路径) ---- */
    {
        Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        SparseMoE<MlpExpert, E, TOP> *lay = dynamic_cast<SparseMoE<MlpExpert, E, TOP>*>(net[0]);
        lay->enableMlpGate(8);
        ISparseMoE *iface = lay;
        const MoERouteProbe *probe = iface->routeProbe();
        Tensor x = randTensor(D, 1, 13, 1.0f);
        int bad = 0;
        for (int i = 0; i < 6; i++) {
            net.forward(x, true);
            MoERouteProbe::Snapshot s;
            if (!probe->read(s)) {
                ++bad;
                continue;
            }
            for (int k = 0; k < TOP; k++) {
                if (s.idx[k] != lay->selected[k]
                    || s.w[k] != (float)lay->gate[(std::size_t)s.idx[k]]) {
                    ++bad;
                }
            }
        }
        CHECK(bad == 0, "MLP 门控那一支同样发布实时路由 (6 次前向逐位一致)");
    }

    /* ---- 稠密对照 (TopK == E): dense 标志必须报出来 ---- */
    {
        Net net(std::make_shared<SparseMoE<MlpExpert, 3, 3> >(D, true, 8));
        ISparseMoE *iface = dynamic_cast<ISparseMoE*>(net[0]);
        const MoERouteProbe *probe = (iface != nullptr) ? iface->routeProbe() : nullptr;
        Tensor x = randTensor(D, 1, 17, 1.0f);
        net.forward(x, true);
        MoERouteProbe::Snapshot s;
        const bool ok = (probe != nullptr) && probe->read(s);
        CHECK(ok && s.picked == 3 && s.dense,
              "稠密对照 (TopK==E) 报 picked==E 且 dense=true (界面要能区分'全算')");
    }

    /* ---- 多线程: 搜索线程一直在前向, 界面线程一直在读 ---- */
    {
        Net net(std::make_shared<SparseMoE<MlpExpert, E, TOP> >(D, true, 8));
        ISparseMoE *iface = dynamic_cast<ISparseMoE*>(net[0]);
        const MoERouteProbe *probe = (iface != nullptr) ? iface->routeProbe() : nullptr;
        if (probe == nullptr) {
            CHECK(false, "多线程那一节拿不到探针");
        } else {
            std::atomic<bool> stop{false};
            std::atomic<long long> forwards{0};
            std::thread writer([&]() {
                Tensor x = randTensor(D, 1, 19, 1.0f);
                while (!stop.load(std::memory_order_relaxed)) {
                    net.forward(x, true);
                    forwards.fetch_add(1, std::memory_order_relaxed);
                }
            });

            long long reads = 0;
            long long torn = 0;
            long long badSerial = 0;
            unsigned last = 0;
            for (int i = 0; i < 200000; i++) {
                MoERouteProbe::Snapshot s;
                if (!probe->read(s)) {
                    continue;               /* 正在写: 允许这一帧读不到 (界面会跳过) */
                }
                ++reads;
                if (s.experts != E || s.picked != TOP || s.dense) {
                    ++torn;
                } else {
                    for (int k = 0; k < TOP; k++) {
                        if (s.idx[k] < 0 || s.idx[k] >= E) {
                            ++torn;
                        }
                        if (!(s.w[k] > 0.0f) || s.w[k] > 1.0f) {
                            ++torn;
                        }
                    }
                }
                if (s.serial < last) {
                    ++badSerial;
                }
                last = s.serial;
            }
            stop.store(true, std::memory_order_relaxed);
            writer.join();
            std::printf("    并发: 前向 %lld 次, 读到 %lld 条快照, 撕裂 %lld 条, 序号回退 %lld 次\n",
                        forwards.load(), reads, torn, badSerial);
            CHECK(reads > 1000, "并发下真的读到了快照 (不是全程都在'正在写')");
            CHECK(torn == 0, "并发读到的每一条快照都自洽 (下标在界内、权重在(0,1]、picked==topK)");
            CHECK(badSerial == 0, "并发下前向序号单调不减 (seqlock 没有让读侧看到旧序号)");
            CHECK(forwards.load() > 100, "写侧确实一直在前向 (这一条不是拿'没并发'当通过)");
        }
    }
}

int main()
{
    /* 关掉 stdout 缓冲: 这个测试里有若干耗时较长的数值检查, 万一卡住或崩掉,
       块缓冲会让"卡在哪一步"完全看不出来 (加这一段就是因为排查时吃过这个亏)。
       其它分钟级的测试基准 (test_grad / test_ppomcts ...) 也都这么做。 */
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== 稀疏路由 MoE (rl/sparse_moe.hpp) 测试 ===\n");
    Random::setSeed(20240501);

    std::printf("[1/11] 前向/反向基础\n"); part1();
    std::printf("[2/11]\n"); part2();
    std::printf("[3/11]\n"); part3();
    std::printf("[4/11]\n"); part4();
    std::printf("[5/11]\n"); part5();
    std::printf("[6/11]\n"); part6();
    part6b();
    std::printf("[7/11]\n"); part7();
    std::printf("[8/11]\n"); part8();
    std::printf("[9/11]\n"); part9();
    std::printf("[10/11]\n"); part10();
    std::printf("[11/11]\n"); part11();

    std::printf("\n=== %d 项断言, %d 项失败 ===\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
