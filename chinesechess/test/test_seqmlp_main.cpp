/*
 * test_seqmlp_main.cpp — 新骨干 "序列Transformer提特征 + 全局摘要适配 -> 稀疏MoE(MLP专家)"
 * 与其唯一的新层 (SeqSummaryAdapter) 的断言测试
 * ============================================================================
 *
 * 为什么单独一个测试文件:
 *   * 这一支的全部新代码只有两处: `rl/seq_adapter.hpp` 的适配层, 与 `rl/ppo.cpp` 的
 *     链式装配 (seq -> adapter -> moe)。其余 (seq 提特征 / SparseMoE / MlpExpert /
 *     头) 都是既有且已被 test_transformer / test_sparse_moe / test_ppo_backbone 钉住的
 *     实现 —— 所以这里只需要把**新增的那两处**钉死。
 *
 * 盯六类事 (每一类都能在"看起来正常"的情况下错):
 *   [1] 适配层结构: planes/sumDim/参数量, 以及摘要统计量 (逐平面均值 / 最大值 / argmax);
 *   [2] **解析梯度 == 中心差分**: 均值路 / 最大值路 / 恒等路三条路都要对
 *       (proj 的 w/b + 输入梯度);
 *   [3] copyTo / softUpdateTo / write->read 往返 (MlpExpert 曾经漏实现 copyTo ⇒ 目标网
 *       专家永不更新且不报错; 新层必须自己能查);
 *   [4] Net 级: 新骨干的参数量指纹 (含/不含适配层 x 1d/2d 位置编码四种组合);
 *   [5] Net 级权重往返逐位一致 + **跨骨干载入必须被拒** (含"带/不带适配层"之间);
 *   [6] **梯度真的能到 trunk 与适配层**: 一次合法列 BC 之后两层的 gradNorm > 0,
 *       一步更新后两层的权重都变了 —— 这是"共享特征提取器被冻结"这类静默缺陷的唯一
 *       当场可见的判据。
 *
 * 计量口径 (与仓库其它测试一致): 只比同一进程、同一轮的成对量; 中心差分用 float 前向
 * + eps=1e-2, 判据看相对误差, 不拿绝对 ms 下结论。
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rl/ilayer.h"
#include "rl/layer.h"
#include "rl/net.hpp"
#include "rl/ppo.h"
#include "rl/seq_adapter.hpp"
#include "rl/seq_transformer.hpp"
#include "rl/sparse_moe.hpp"
#include "rl/tensor.hpp"
#include "rl/util.hpp"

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

static const int D = 1710;     /* 19 x 90 (PPOMCTSAgent::STATE_DIM) */
static const int H = 64;
static const int A = 8100;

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

/* 状态: 每个平面在 c=0 处有一个明显的峰 (argmax 唯一, 有限差分不会被换台) */
static Tensor makeState()
{
    Tensor x((std::size_t)D, 1);
    for (int p = 0; p < 19; p++) {
        for (int c = 0; c < 90; c++) {
            x[(std::size_t)(p * 90 + c)] = 0.05f * (float)((c * 7 + p * 13) % 11) - 0.25f;
        }
        x[(std::size_t)(p * 90)] += 3.0f;
    }
    return x;
}

static double dotWith(const Tensor &o, const Tensor &w)
{
    double s = 0.0;
    for (std::size_t i = 0; i < w.numel(); i++) { s += (double)o[i] * (double)w[i]; }
    return s;
}

/* 解析梯度 vs 中心差分: 只查一个张量里的一大片元素, 返回最差相对误差 */
struct FdResult { double worst; double maxNum; double maxAna; std::size_t n; };

static FdResult fdCheckAdapterParam(SeqSummaryAdapter &ad, Tensor &w, Tensor &gw,
                                    const Tensor &x, const Tensor &e,
                                    float eps, int stride)
{
    FdResult r; r.worst = 0; r.maxNum = 0; r.maxAna = 0; r.n = 0;
    for (std::size_t i = 0; i < w.numel(); i += (std::size_t)stride) {
        const float save = w[i];
        w[i] = save + eps;
        const double lp = dotWith(ad.forward(x, true), e);
        w[i] = save - eps;
        const double lm = dotWith(ad.forward(x, true), e);
        w[i] = save;
        const double num = (lp - lm) / (2.0 * (double)eps);
        const double ana = (double)gw[i];
        r.maxNum = std::fmax(r.maxNum, std::fabs(num));
        r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
        const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
        r.worst = std::fmax(r.worst, std::fabs(num - ana) / denom);
        r.n++;
    }
    return r;
}

static FdResult fdCheckAdapterInput(SeqSummaryAdapter &ad, const Tensor &x,
                                    const Tensor &e, const std::vector<int> &coords,
                                    float eps)
{
    FdResult r; r.worst = 0; r.maxNum = 0; r.maxAna = 0; r.n = 0;
    Tensor xCopy = x.clone();   /* 同上：差分要改这份拷贝，不能改调用方的 x */
    ad.forward(xCopy, true);   /* 契约: 反向用的是最近一次前向的缓存 */
    ad.e = e.clone();   /* v1 的赋值是深拷贝；v2 共享 Storage ⇒ backward 末尾 e.fill(0) 会把测试自己的 e 清零（陷阱 B） */
    Tensor eiT((std::size_t)D, 1);
    eiT.fill(0.0f);
    ad.backward(xCopy, eiT);
    for (std::size_t k = 0; k < coords.size(); k++) {
        const int j = coords[k];
        const float save = xCopy[(std::size_t)j];
        xCopy[(std::size_t)j] = save + eps;
        const double lp = dotWith(ad.forward(xCopy, true), e);
        xCopy[(std::size_t)j] = save - eps;
        const double lm = dotWith(ad.forward(xCopy, true), e);
        xCopy[(std::size_t)j] = save;
        const double num = (lp - lm) / (2.0 * (double)eps);
        const double ana = (double)eiT[(std::size_t)j];
        r.maxNum = std::fmax(r.maxNum, std::fabs(num));
        r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
        const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
        r.worst = std::fmax(r.worst, std::fabs(num - ana) / denom);
        r.n++;
    }
    return r;
}

static void report(const char *tag, const FdResult &r)
{
    const char *verdict = "";
    if (r.maxNum == 0.0 && r.maxAna == 0.0) {
        verdict = "  [前向未使用]";
    } else if (r.maxAna == 0.0) {
        verdict = "  **[反向没填梯度]**";
    } else if (r.maxNum == 0.0) {
        verdict = "  **[数值没感觉: 梯度是假的]**";
    }
    std::printf("    %-30s n=%-4zu max_rel=%.2e |num|max=%.3e |ana|max=%.3e%s\n",
                tag, r.n, r.worst, r.maxNum, r.maxAna, verdict);
}

/* ============================================================
 *  [1] 适配层的结构与摘要
 * ============================================================ */
static void part1()
{
    std::printf("\n[1] SeqSummaryAdapter 结构 (dIn=1710 = 19 x 90)\n");
    SeqSummaryAdapter ad(D, true);
    std::printf("    planes=%d sumDim=%d 参数量=%lld (期望 19*38+19=741)\n",
                ad.planeCount(), ad.summaryDim(), ad.paramCount());
    CHECK(ad.planeCount() == 19, "planes == 19");
    CHECK(ad.summaryDim() == 38, "sumDim == 38 (均值 19 + 最大值 19)");
    CHECK(ad.paramCount() == 741LL, "参数量 == 741 (proj: 19*38 权重 + 19 偏置)");
    CHECK(ad.gradNorm2() == 0.0, "构造后梯度范数 == 0 (g/v/m 是零初值)");

    /* 摘要值: 对 makeState 的每个平面, mean = (Σ)/90, max = 峰 (在格 0) */
    const Tensor x = makeState();
    ad.forward(x, true);
    int badMean = 0, badMax = 0;
    for (int p = 0; p < 19; p++) {
        double sum = 0.0;
        float mx = -1e30f;
        for (int c = 0; c < 90; c++) {
            const float v = x[(std::size_t)(p * 90 + c)];
            sum += (double)v;
            if (v > mx) { mx = v; }
        }
        if (std::fabs((double)ad.stat[(std::size_t)p] - sum / 90.0) > 1e-5) { badMean++; }
        if (std::fabs((double)ad.stat[(std::size_t)(19 + p)] - (double)mx) > 1e-6) { badMax++; }
        if (ad.argmax[(std::size_t)p] != 0) { badMax++; }
    }
    CHECK(badMean == 0, "前 19 个统计量 == 各平面均值");
    CHECK(badMax == 0, "后 19 个统计量 == 各平面最大值, 且 argmax 记在格 0");
}

/* ============================================================
 *  [2] 解析梯度 == 中心差分
 * ============================================================ */
static void part2()
{
    std::printf("\n[2] 适配层解析梯度 vs 中心差分\n");
    SeqSummaryAdapter ad(D, true);
    ad.proj.w = randTensor(std::size_t(19), std::size_t(38), 11u, 0.4f);
    ad.proj.b = randTensor(std::size_t(19), std::size_t(1), 12u, 0.4f);
    const Tensor x = makeState();
    const Tensor e = randTensor((std::size_t)D, 1, 21u, 0.1f);

    /*
       ⚠ 先前向再反向: 适配层的 stat/argmax/shift 都是**最近一次前向**的缓存,
       直接 backward 会用到构造时的全零缓存 (于是 g.w 看起来恰好为 0 —— 第一版
       就栽在这里, 被本节自己的"|ana|max=0 **[反向没填梯度]**"抓了出来)。
    */
    const float eps = 1e-2f;
    Tensor ei((std::size_t)D, 1);
    ei.fill(0.0f);
    ad.forward(x, true);
    ad.e = e.clone();   /* v1 的赋值是深拷贝；v2 共享 Storage ⇒ backward 末尾 e.fill(0) 会把测试自己的 e 清零（陷阱 B） */
    ad.backward(x, ei);

    const FdResult rw = fdCheckAdapterParam(ad, ad.proj.w, ad.proj.g.w, x, e, eps, 3);
    const FdResult rb = fdCheckAdapterParam(ad, ad.proj.b, ad.proj.g.b, x, e, eps, 1);
    report("proj.w (逐平面偏置)", rw);
    report("proj.b", rb);
    CHECK(rw.maxAna > 0.0, "proj.w 的解析梯度非零 (均值/最大值两条路都进到了它)");
    CHECK(rb.maxAna > 0.0, "proj.b 的解析梯度非零");
    CHECK(rw.worst < 2e-2, "proj.w 的解析梯度 == 中心差分 (相对误差 < 2e-2)");
    CHECK(rb.worst < 2e-2, "proj.b 的解析梯度 == 中心差分 (相对误差 < 2e-2)");

    /* 输入梯度: 每个平面取 3 个坐标 (argmax 格 + 两个普通格) */
    std::vector<int> coords;
    for (int p = 0; p < 3; p++) {
        coords.push_back(p * 90 + 0);
        coords.push_back(p * 90 + 17);
        coords.push_back(p * 90 + 71);
    }
    const FdResult ri = fdCheckAdapterInput(ad, x, e, coords, eps);
    report("输入梯度 (恒等+均值+最大值)", ri);
    CHECK(ri.maxAna > 0.0, "输入梯度非零 (恒等路至少为 1)");
    CHECK(ri.worst < 2e-2, "输入梯度 == 中心差分 (相对误差 < 2e-2)");
    /* 恒等路的存在性: 普通格的 dx == e + 均值路, 不能恰好等于 e */
    double dmax = 0.0;
    for (int c = 1; c < 90; c++) {
        dmax = std::fmax(dmax, std::fabs((double)ei[(std::size_t)c] - (double)e[(std::size_t)c]));
    }
    CHECK(dmax > 1e-6, "普通格的输入梯度**不**等于 e (均值路真的加进来了)");
}

/* ============================================================
 *  [3] copyTo / softUpdateTo / 权重往返
 * ============================================================ */
static void part3()
{
    std::printf("\n[3] 适配层 copyTo / softUpdateTo / write->read\n");
    SeqSummaryAdapter src(D, true);
    src.proj.w = randTensor(std::size_t(19), std::size_t(38), 31u, 0.3f);
    src.proj.b = randTensor(std::size_t(19), std::size_t(1), 32u, 0.3f);
    const Tensor x = makeState();

    Tensor o1 = src.forward(x, true);
    std::vector<float> v1(o1.numel());
    for (std::size_t i = 0; i < o1.numel(); i++) { v1[i] = o1[i]; }

    /* copyTo(layer) 的语义: 把 **this** 复制到 layer (与 iFcLayer 一致) */
    SeqSummaryAdapter dst(D, true);
    src.copyTo(&dst);
    Tensor o2 = dst.forward(x, true);
    double maxd = 0.0;
    for (std::size_t i = 0; i < o2.numel(); i++) {
        maxd = std::fmax(maxd, std::fabs((double)o2[i] - (double)v1[i]));
    }
    std::printf("    copyTo 后同输入输出最大差 = %.3e\n", maxd);
    CHECK(maxd == 0.0, "copyTo 真的复制了 proj 的权重 (输出逐位相同)");

    /* softUpdateTo: 目标 = 目标*(1-alpha) + 源*alpha —— 用 alpha=1 应等于源 */
    SeqSummaryAdapter dst2(D, true);
    src.softUpdateTo(&dst2, 1.0f);
    Tensor o3 = dst2.forward(x, true);
    maxd = 0.0;
    for (std::size_t i = 0; i < o3.numel(); i++) {
        maxd = std::fmax(maxd, std::fabs((double)o3[i] - (double)v1[i]));
    }
    CHECK(maxd == 0.0, "softUpdateTo(alpha=1) 逐位等于源");

    /* write/read 往返 */
    std::ostringstream os;
    src.write(os);
    const std::string blob = os.str();
    SeqSummaryAdapter dst3(D, true);
    std::istringstream is(blob);
    dst3.read(is);
    Tensor o4 = dst3.forward(x, true);
    maxd = 0.0;
    for (std::size_t i = 0; i < o4.numel(); i++) {
        maxd = std::fmax(maxd, std::fabs((double)o4[i] - (double)v1[i]));
    }
    std::printf("    write->read 同输入输出最大差 = %.3e\n", maxd);
    CHECK(maxd == 0.0, "write->read 往返逐位相同");

    std::size_t lines = 0;
    {
        std::istringstream in(blob);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty()) { lines++; }
        }
    }
    CHECK(lines == 2, "写出 2 个张量 (w, b)");
}

/* ============================================================
 *  [4] Net 级: 参数量指纹 (四种组合) + 链结构
 * ============================================================ */
static void part4()
{
    std::printf("\n[4] 新骨干的参数量指纹 (Net 级)\n");
    /*
       参数量拆解 (seqTok=64, expertHidden=64):
         seq trunk (1d)        91,731
         适配层 (19*38+19)        741
         MoE: 8 个 MlpExpert 1,798,512 + 门控 13,688
         Tanh 头 109,504 + Softmax 头 526,500 = 636,004
       合计 2,540,676 (actor); 2d 位置编码少 5,760-1,216 = 4,544 ⇒ 2,536,132。
       seqAdaptive=false 时少 741 ⇒ 2,539,935 / 2,535,391。
    */
    {
        PPO p(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts);
        std::printf("    actor (seq-mlp, 1d, adapt)   = %lld\n", p.actorParamCount());
        CHECK(p.actorParamCount() == 2540676LL, "actor 参数量 == 2,540,676 (1d + 适配层)");
        CHECK(p.backbone == PPO::Backbone::SeqThenMlpExperts, "backbone 记录正确");
        CHECK(p.actorP.size() == 5, "链层数 == 5 (seq, adapter, moe, tanh, softmax)");
        CHECK(dynamic_cast<SeqSummaryAdapter*>(p.actorP[1]) != nullptr && p.actorP[1]->type == iLayer::LAYER_SEQADAPTER,
              "第 1 层是 SeqSummaryAdapter (LAYER_SEQADAPTER)");
        CHECK(dynamic_cast<ISparseMoE*>(p.actorP[2]) != nullptr, "第 2 层是 SparseMoE");
        CHECK(p.action(makeState()).numel() == (std::size_t)A, "actor 输出 8100 维");

        Tensor st = makeState();
        Tensor &pol = p.action(st);
        double sum = 0.0;
        bool finite = true;
        for (std::size_t i = 0; i < pol.numel(); i++) {
            sum += (double)pol[i];
            if (!std::isfinite((double)pol[i])) { finite = false; }
        }
        std::printf("    策略输出和 = %.6f (应 ~1)\n", sum);
        CHECK(finite, "前向输出有限");
        CHECK(std::fabs(sum - 1.0) < 1e-4, "策略概率和为 1 (Softmax 头正常)");
        Tensor &pol2 = p.action(st);
        double d2 = 0.0;
        for (std::size_t i = 0; i < pol.numel(); i++) {
            d2 = std::fmax(d2, std::fabs((double)pol[i] - (double)pol2[i]));
        }
        CHECK(d2 == 0.0, "同输入两次前向逐位相同");
    }
    {
        PPO p(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts);
        CHECK(p.setExpertPosMode("2d"), "setExpertPosMode 真的到达了 MoE 外面的 seq trunk");
        std::printf("    actor (seq-mlp, 2d, adapt)   = %lld\n", p.actorParamCount());
        CHECK(p.actorParamCount() == 2536132LL, "2d 位置编码的参数量 == 2,536,132 (trunk 真的换了模式)");
    }
    {
        PPO p(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts,
              0, true, 0, false);
        std::printf("    actor (seq-mlp, 1d, plain)   = %lld\n", p.actorParamCount());
        CHECK(p.actorParamCount() == 2539935LL, "对照臂 (无适配层) 参数量 == 2,539,935");
        CHECK(p.actorP.size() == 4, "对照臂链层数 == 4 (seq, moe, tanh, softmax)");
        CHECK(dynamic_cast<ISparseMoE*>(p.actorP[1]) != nullptr, "对照臂第 1 层直接是 SparseMoE");
    }
    {
        PPO p(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts,
              0, true, 0, false);
        CHECK(p.setExpertPosMode("2d"), "对照臂的 trunk 也能切 2d");
        CHECK(p.actorParamCount() == 2535391LL, "对照臂 + 2d == 2,535,391");
    }
}

/* ============================================================
 *  [5] Net 级权重往返 + 跨骨干拒绝
 * ============================================================ */
static std::vector<float> actorOut(PPO &p, const Tensor &st)
{
    Tensor &o = p.action(st);
    std::vector<float> v(o.numel());
    for (std::size_t i = 0; i < o.numel(); i++) { v[i] = o[i]; }
    return v;
}

static double maxAbsDiff(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size()) { return 1e30; }
    double m = 0.0;
    for (std::size_t k = 0; k < a.size(); k++) {
        m = std::fmax(m, std::fabs((double)a[k] - (double)b[k]));
    }
    return m;
}

static void part5()
{
    std::printf("\n[5] Net 级权重往返 + 跨骨干拒绝\n");
    const std::string ap = "test_seqmlp_a.wgt";
    const std::string cp = "test_seqmlp_c.wgt";
    const Tensor x = makeState();

    PPO src(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts);
    CHECK(src.setExpertPosMode("2d"), "2d 设置成功");
    const std::vector<float> before = actorOut(src, x);
    CHECK(src.save(ap, cp), "save 成功");
    {
        PPO dst(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts);
        CHECK(dst.setExpertPosMode("2d"), "目标网切到同一模式");
        CHECK(dst.load(ap, cp), "Net 级载入成功");
        CHECK(dst.actorParamCount() == src.actorParamCount(), "载入后参数量一致");
        const double d = maxAbsDiff(before, actorOut(dst, x));
        std::printf("    往返后同输入输出最大差 = %.3e\n", d);
        CHECK(d == 0.0, "往返后同一输入**逐位相同**");
    }
    {
        /* 跨骨干: 参数量/层类型指纹都不同 ⇒ 必须被拒 (不是静默错位) */
        PPO mlp(D, H, A, 64, 0.1f, false, PPO::Backbone::MlpExperts);
        CHECK(mlp.load(ap, cp) == false, "seq-mlp 权重载进 MlpExperts 骨干必须被拒");
        PPO seq(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqExperts);
        CHECK(seq.load(ap, cp) == false, "seq-mlp 权重载进 SeqExperts 骨干必须被拒");
        PPO plain(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts,
                  0, true, 0, false);
        CHECK(plain.setExpertPosMode("2d"), "对照臂切 2d");
        CHECK(plain.load(ap, cp) == false, "带适配层的权重载进无适配层对照臂必须被拒 (差 741)");
        PPO oneD(D, H, A, 64, 0.1f, false, PPO::Backbone::SeqThenMlpExperts);
        CHECK(oneD.load(ap, cp) == false, "2d 权重载进 1d 的网必须被拒 (参数量不同)");
    }
    std::remove(ap.c_str());
    std::remove(cp.c_str());
}

/* ============================================================
 *  [6] 梯度真的能到 trunk 与适配层
 * ============================================================ */
static void part6()
{
    std::printf("\n[6] 合法列 BC: 梯度到达 trunk 与适配层, 一步更新两层都动\n");
    PPO p(D, H, A, 64, 0.1f, true, PPO::Backbone::SeqThenMlpExperts);
    p.maskedTrainHead = true;
    CHECK(p.actorP.size() == 5, "链层数 5 (withGrad)");

    Tensor state((std::size_t)D, 1);
    for (int i = 0; i < D; i++) { state[(std::size_t)i] = ((i % 17) == 0) ? 1.0f : 0.0f; }
    std::vector<int> legal, tgt;
    std::vector<float> tp;
    for (int k = 0; k < 32; k++) { legal.push_back(k * 251 % A); }
    tgt.push_back(legal[3]);
    tgt.push_back(legal[7]);
    tp.push_back(0.7f);
    tp.push_back(0.3f);

    SeqTransformerExpert<RL::PPO::SEQ_LEN, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS> *trunk =
        dynamic_cast<SeqTransformerExpert<RL::PPO::SEQ_LEN, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS>*>(p.actorP[0]);
    SeqSummaryAdapter *ad = dynamic_cast<SeqSummaryAdapter*>(p.actorP[1]);
    CHECK(trunk != nullptr, "第 0 层是 SeqTransformerExpert (trunk)");
    CHECK(ad != nullptr, "第 1 层是 SeqSummaryAdapter");
    if (trunk == nullptr || ad == nullptr) { return; }

    const float embed0 = trunk->embed.w[0];
    const float embed1 = trunk->embed.w[1];
    const float proj0 = ad->proj.w[0];
    const float proj1 = ad->proj.w[1];

    p.resetMoeBatchStats();
    const PPO::BcOutcome oc = p.bcGradSparse(state, legal, tgt, tp);
    CHECK(oc == PPO::BcOutcome::Sparse, "BC 走合法列稀疏口径");
    const double gTrunk = trunk->gradNorm2();
    const double gAd = ad->gradNorm2();
    std::printf("    |g|(trunk) = %.6g |g|(adapter) = %.6g\n", gTrunk, gAd);
    CHECK(gTrunk > 0.0, "trunk 收到了梯度 (不是被冻结的共享特征提取器)");
    CHECK(gAd > 0.0, "适配层收到了梯度");

    p.finalizeMoeBatch();
    p.bcApplyGradients(0.002f);
    const bool changed = (trunk->embed.w[0] != embed0) || (trunk->embed.w[1] != embed1);
    const bool adChanged = (ad->proj.w[0] != proj0) || (ad->proj.w[1] != proj1);
    std::printf("    trunk 前两个权重变化: %d / adapter: %d\n",
                (int)changed, (int)adChanged);
    CHECK(changed, "一步更新后 trunk 权重真的变了");
    CHECK(adChanged, "一步更新后适配层权重真的变了");
}

/* ============================================================
 *  [7] 层约定: 序列 Transformer 反向之后 o/e 归零
 * ============================================================ */
static void part7()
{
    std::printf("\n[7] 层约定: 反向之后 trunk 的 o/e 归零\n");
    /*
       为什么必须有这一条: 2026-10 第五轮把它直接放进 `Net` 的链里 (seq -> adapter ->
       moe -> 头), 下一个层的反向是 `kikj` **累加**到它的 e 上的。以前它只当 MoE 专家
       用, 而 `SparseMoE` 每次都**赋值**刷新专家的 e, 所以"反向不清 e"一直没暴露;
       不清就会把上一轮的输出梯度一起加进本轮 —— RMSProp 的逐坐标归一会把整体倍率
       吃掉, 于是它看起来"训练正常", 属于最难查的静默错。
    */
    typedef SeqTransformerExpert<RL::PPO::SEQ_LEN, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS> Trunk;
    Trunk ex(D, 64, true);
    const Tensor x = makeState();
    ex.forward(x, true);
    ex.e.fill(0.25f);
    Tensor ei((std::size_t)D, 1);
    ei.fill(0.0f);
    ex.backward(x, ei);
    bool eZero = true, oZero = true;
    float eMax = 0.0f, oMax = 0.0f;
    for (std::size_t i = 0; i < ex.e.numel(); i++) {
        eMax = std::fmax(eMax, std::fabs(ex.e[i]));
        if (ex.e[i] != 0.0f) { eZero = false; }
    }
    for (std::size_t i = 0; i < ex.o.numel(); i++) {
        oMax = std::fmax(oMax, std::fabs(ex.o[i]));
        if (ex.o[i] != 0.0f) { oZero = false; }
    }
    std::printf("    反向之后 |e|max=%.3g |o|max=%.3g\n", (double)eMax, (double)oMax);
    CHECK(eZero, "反向之后 e 归零 (下一个层不会累加到上一轮的输出梯度上)");
    CHECK(oZero, "反向之后 o 归零 (输出缓存失效, 与 iFcLayer 同一约定)");
}

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    RL::Random::setSeed(20240901u);
    std::printf(" test_seqmlp — 新骨干的适配层与链式装配\n");
    std::printf(" [g] D=%d H=%d A=%d\n", D, H, A);

    part1();
    part2();
    part3();
    part4();
    part5();
    part6();
    part7();

    std::printf("\n=== test_seqmlp: %d 项断言, %d 失败 ===\n", g_checks, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
